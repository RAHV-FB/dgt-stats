"""Vehicle groups and the 2022 rates per kilometre driven.

The yearbook tables list 22 unit types, the kilometre table 7 vehicle types, the series 9 columns and
the microdata 12 death columns. One dictionary maps all four onto the same groups so that a rate's
numerator and denominator always describe the same vehicles. The rates combine the 2022 yearbook
tables (vehicles involved, occupant deaths) with the 2022 kilometre estimates (fleet × mean km).
Each type's ratio to cars is also given for every year of the yearbook tables, with the 2022 fleet
and kilometres held fixed, to show how far 2022 stands for the other years; and for every year DGT
estimated the kilometres for, on that year's own kilometres, each marked by the method of DGT's
estimation exercise (``ratios_by_exercise``). The crash records give what the tables do not: how
many occupants each crash killed, which the intervals of a year's occupant deaths allow for
(``_deaths_per_crash``).
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd
from scipy import stats

from dgt_stats import io_exposure, io_tables, rates, risk_trends
from dgt_stats.paths import DGT_PROCESSED_CRASHES

KM_YEAR = 2022
BILLION = 1_000_000_000
PER_VEHICLES = 100_000
AGE_BANDS = {
    "De 0 a 4 años": "0-4 years",
    "De 5 a 9 años": "5-9 years",
    "De 10 a 14 años": "10-14 years",
    "De 15 a 19 años": "15-19 years",
    "20 años y más": "20 years and over",
}
MEASURES = {
    "injury_involvement": "Vehicles involved in injury crashes",
    "fatal_involvement": "Vehicles involved in fatal crashes",
    "occupant_deaths": "Occupants killed (drivers and passengers)",
}

# Group -> the names it takes in each source. ``units`` are the row labels of TABLA 2.2 and 2.3
# (whitespace collapsed), ``km_type`` the vehicle type of the 2022 kilometre table (``None`` when the
# group has no kilometre denominator), ``microdata`` the 30-day death column, ``series`` the column of
# the ``Cond-Pasj_MU`` sheets (``None`` when the series merges the group with another).
VEHICLE_GROUPS: dict[str, dict[str, object]] = {
    "moped": {
        "label": "Mopeds",
        "units": ("Ciclomotor",),
        "km_type": "Ciclomotor",
        "microdata": "TOT_CICLO_MU30DF",
        "series": "Ciclomotores",
    },
    "motorcycle": {
        "label": "Motorcycles",
        "units": ("Motocicleta",),
        "km_type": "Motocicleta",
        "microdata": "TOT_MOTO_MU30DF",
        "series": "Motocicletas",
    },
    "car": {
        "label": "Cars",
        "units": ("Turismo sin remolque", "Turismo con remolque", "Turismo de SP hasta 9 plazas"),
        "km_type": "Turismo",
        "microdata": "TOT_TUR_MU30DF",
        "series": "Turismos",
    },
    "van": {
        "label": "Vans",
        "units": ("Furgoneta",),
        "km_type": "Furgoneta",
        "microdata": "TOT_FURG_MU30DF",
        "series": None,
    },
    "light_truck": {
        "label": "Trucks up to 3,500 kg",
        "units": ("Camión <=3.500 kg sin remolque", "Camión <=3.500 kg con remolque"),
        "km_type": "Camión hasta 3.500Kg",
        "microdata": "TOT_CAM_MENOS3500_MU30DF",
        "series": None,
    },
    "heavy_truck": {
        "label": "Trucks over 3,500 kg",
        "units": (
            "Camión >3.500 kg sin remolque",
            "Camión >3.500 kg con remolque",
            "Tractocamión (cabeza tractora)",
            "Vehículo articulado",
        ),
        "km_type": "Camión más de 3.500Kg",
        "microdata": "TOT_CAM_MAS3500_MU30DF",
        "series": "Camiones más de 3.500 kg",
    },
    "bus": {
        "label": "Buses",
        "units": ("Autobús (no escolar)", "Autobús escolar"),
        "km_type": "Autobús",
        "microdata": "TOT_BUS_MU30DF",
        "series": "Autobuses",
    },
    "pedestrian": {
        "label": "Pedestrians",
        "units": ("Peatón",),
        "km_type": None,
        "microdata": "TOT_PEAT_MU30DF",
        "series": None,
    },
    "bicycle": {
        "label": "Bicycles",
        "units": ("Bicicleta",),
        "km_type": None,
        "microdata": "TOT_BICI_MU30DF",
        "series": "Bicicletas",
    },
    "vmp": {
        "label": "Personal mobility vehicles",
        "units": ("VMP",),
        "km_type": None,
        "microdata": "TOT_VMP_MU30DF",
        "series": "VMP",
    },
    "other": {
        "label": "Other vehicles",
        "units": (
            "Maquinaria obras y agrícola y tractores agrícolas",
            "Cuadriciclo",
            "Tren/metro/tranvía",
            "Otro vehículo",
        ),
        "km_type": None,
        "microdata": "TOT_OTRO_MU30DF",
        "series": "Otros",
    },
    "unknown": {
        "label": "Unknown vehicle",
        "units": ("Se desconoce",),
        "km_type": None,
        "microdata": "TOT_SINESPECIF_MU30DF",
        "series": None,
    },
}

# Groups with a kilometre denominator, in the order the page shows them.
KM_GROUPS = tuple(name for name, spec in VEHICLE_GROUPS.items() if spec["km_type"] is not None)

# The series merges vans with light trucks in one column, and so do the rates: the crash record
# codes most light commercial vehicles as "Furgoneta" while the register splits them into vans and
# trucks up to 3,500 kg, so only their sum has the same meaning in numerator and denominator.
SERIES_MERGED_GROUPS = ("van", "light_truck")
MERGED_GROUP = "van_light_truck"
MERGED_LABEL = "Vans and trucks up to 3,500 kg"
RATE_GROUP_OF = {
    name: (MERGED_GROUP if name in SERIES_MERGED_GROUPS else name) for name in VEHICLE_GROUPS
}
RATE_GROUPS = tuple(dict.fromkeys(RATE_GROUP_OF[name] for name in KM_GROUPS))

UNIT_TO_GROUP: dict[str, str] = {
    unit: name
    for name, spec in VEHICLE_GROUPS.items()
    for unit in spec["units"]  # type: ignore[attr-defined]
}


def label(group: str) -> str:
    if group == MERGED_GROUP:
        return MERGED_LABEL
    return str(VEHICLE_GROUPS[group]["label"])


# --------------------------------------------------------------------------- Q6 summaries


def _group_column(unit_type: pd.Series) -> pd.Series:
    """The group of each unit type of DGT's tables. A type without one raises: the counts by group
    would leave its vehicles and their occupants out."""
    unknown = set(unit_type) - set(UNIT_TO_GROUP)
    if unknown:
        raise ValueError(f"DGT's tables: unit types without a group: {sorted(map(str, unknown))}")
    return unit_type.map(UNIT_TO_GROUP)


def km_by_age() -> pd.DataFrame:
    """Fleet, mean km and vehicle-km by group and vehicle age band, 2022."""
    km = io_exposure.read_exposure("km_medios_2022")
    type_to_group = {
        spec["km_type"]: name for name, spec in VEHICLE_GROUPS.items() if spec["km_type"]
    }
    unknown = set(km.vehicle_type) - set(type_to_group)
    if unknown:
        raise ValueError(f"km table vehicle types without a group: {sorted(unknown)}")
    out = pd.DataFrame(
        {
            "group": km.vehicle_type.map(type_to_group),
            "age_band": km.age_band.map(AGE_BANDS),
            "n_vehicles": km.n_vehicles.astype("int64"),
            "mean_km_year": km.mean_km_year.astype(float),
            "vehicle_km": km.vehicle_km.astype(float),
        }
    )
    if out.age_band.isna().any():
        raise ValueError("km table age band without a label")
    out["label"] = out.group.map(label)
    out["km_share_within_group"] = (
        out.vehicle_km / out.groupby("group").vehicle_km.transform("sum")
    ).round(4)
    order = {name: index for index, name in enumerate(KM_GROUPS)}
    bands = {name: index for index, name in enumerate(AGE_BANDS.values())}
    out = out.sort_values(
        ["group", "age_band"], key=lambda s: s.map(order if s.name == "group" else bands)
    )
    return out[
        [
            "group",
            "label",
            "age_band",
            "n_vehicles",
            "mean_km_year",
            "vehicle_km",
            "km_share_within_group",
        ]
    ].reset_index(drop=True)


def vehicle_km(by_rate_group: bool = False) -> pd.DataFrame:
    """Fleet, vehicle-km and km per vehicle by group for 2022, with shares and a total row.

    With ``by_rate_group`` vans and trucks up to 3,500 kg are one row, as in the rates.
    """
    by_age = km_by_age()
    groups = list(RATE_GROUPS) if by_rate_group else list(KM_GROUPS)
    if by_rate_group:
        by_age = by_age.assign(group=by_age.group.map(RATE_GROUP_OF))
    out = by_age.groupby("group", sort=False).agg(
        n_vehicles=("n_vehicles", "sum"), vehicle_km=("vehicle_km", "sum")
    )
    out = out.reindex(groups).reset_index()
    total = pd.DataFrame(
        {
            "group": ["total"],
            "n_vehicles": [out.n_vehicles.sum()],
            "vehicle_km": [out.vehicle_km.sum()],
        }
    )
    out = pd.concat([out, total], ignore_index=True)
    out["label"] = out.group.map(lambda g: "All seven types" if g == "total" else label(g))
    out["km_per_vehicle"] = (out.vehicle_km / out.n_vehicles).round(0)
    fleet, km = out.loc[out.group == "total", ["n_vehicles", "vehicle_km"]].iloc[0]
    out["fleet_share"] = (out.n_vehicles / fleet).round(4)
    out["km_share"] = (out.vehicle_km / km).round(4)
    return out[
        ["group", "label", "n_vehicles", "vehicle_km", "km_per_vehicle", "fleet_share", "km_share"]
    ]


def _counts(year: int) -> pd.DataFrame:
    """Vehicles involved (injury and fatal crashes) and occupant deaths by group and year, all
    roads."""
    units = io_tables.read_table("tables_units_by_type")
    victims = io_tables.read_table("tables_victims_by_mode")
    units = units[(units.year == year) & ~units.is_total & (units.zone == "all")].assign(
        group=lambda d: _group_column(d.unit_type).map(RATE_GROUP_OF)
    )
    involved = (
        units[units.metric.isin(["crashes", "fatal_crashes"])]
        .groupby(["group", "metric"])
        .value.sum()
        .unstack("metric")
        .rename(columns={"crashes": "injury_involvement", "fatal_crashes": "fatal_involvement"})
    )
    # The victims table is by zone; the deaths of both zones make the all-roads count.
    victims = victims[(victims.year == year) & ~victims.is_total & (victims.metric == "deaths_30d")]
    victims = victims.assign(group=lambda d: _group_column(d.unit_type).map(RATE_GROUP_OF))
    occupants = (
        victims[victims.role.isin(["driver", "passenger"])]
        .groupby("group")
        .value.sum()
        .rename("occupant_deaths")
    )
    out = involved.join(occupants, how="left").reset_index()
    out["year"] = year
    return out.rename_axis(columns=None)


@cache
def _occupants_killed() -> pd.DataFrame:
    """Occupants of each rate group killed within 30 days in every crash of the yearbook tables'
    years, from the crash records: one row per crash, with its year and a column per group."""
    fields = {name: str(VEHICLE_GROUPS[name]["microdata"]) for name in KM_GROUPS}
    records = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=["ANYO", *fields.values()])
    records = records[records.ANYO.isin(io_tables.VEHICLE_TABLE_YEARS)].astype("int64")
    return pd.DataFrame(
        {"year": records.ANYO}
        | {
            group: sum(records[fields[name]] for name in KM_GROUPS if RATE_GROUP_OF[name] == group)
            for group in RATE_GROUPS
        }
    )


@cache
def _deaths_per_crash(year: int) -> pd.DataFrame:
    """How each rate group's occupant deaths of ``year`` fall into crashes, by group: the crashes
    that killed at least one, the most killed in one crash, and ``dispersion``, the sum of the
    squared deaths per crash ÷ the deaths. One crash can kill several occupants, so the variance of
    the count of deaths is that sum of squares (each crash, not each death, happens on its own):
    ``dispersion`` times a Poisson count's. The records' deaths must be the yearbook tables'."""
    killed = _occupants_killed()
    killed = killed[killed.year == year]
    counts = _counts(year).set_index("group").occupant_deaths
    rows = []
    for group in RATE_GROUPS:
        deaths = killed[group]
        total = int(deaths.sum())
        if total != counts[group]:
            raise ValueError(
                f"{year}, {label(group)}: the crash records count {total} occupants killed and the "
                f"yearbook tables {counts[group]:g}"
            )
        rows.append(
            {
                "group": group,
                "crashes_with_occupant_killed": int((deaths > 0).sum()),
                "most_killed_in_one_crash": int(deaths.max()),
                "dispersion": float((deaths**2).sum()) / total if total else 1.0,
            }
        )
    return pd.DataFrame(rows).set_index("group")


def _clustered_interval(count: float, dispersion: float) -> tuple[float, float]:
    """The exact 95% interval of a count whose variance is ``dispersion`` times a Poisson count's:
    that of the ``count`` ÷ ``dispersion`` independent events it amounts to, times ``dispersion``.
    At a dispersion of 1 it is the count's Poisson interval."""
    low, high = rates.poisson_interval(count / dispersion)
    return (low * dispersion, high * dispersion)


DENOMINATOR = "circulating fleet and vehicle-km on all roads, 2022"


def rates_2022() -> pd.DataFrame:
    """Long table: group × measure, all roads, with counts, denominators, rates and exact
    intervals.

    The fleet and the kilometres are national. Per 100,000 circulating vehicles and per billion
    vehicle-km are both given. The intervals cover the counts only, not the uncertainty of the
    modelled kilometres. Those of the occupant deaths allow for several deaths in one crash
    (:func:`_clustered_interval`); their rows give the crashes and the most killed in one, with the
    ``dispersion`` that follows (:func:`_deaths_per_crash`).
    """
    counts = _counts(KM_YEAR)
    km = vehicle_km(by_rate_group=True).set_index("group")
    records = []
    for measure in MEASURES:
        block = counts[counts.group.isin(RATE_GROUPS)][["group", measure]].rename(
            columns={measure: "count"}
        )
        block = block.assign(
            measure=measure,
            n_vehicles=block.group.map(km.n_vehicles),
            vehicle_km=block.group.map(km.vehicle_km),
        )
        records.append(block)
    out = pd.concat(records, ignore_index=True)
    out = rates.add_rate(out, "count", "vehicle_km", "per_billion_km", per=BILLION)
    out = rates.add_rate(out, "count", "n_vehicles", "per_100k_vehicles", per=PER_VEHICLES)
    by_crash = _deaths_per_crash(KM_YEAR)
    killed = out.measure == "occupant_deaths"
    for column in by_crash:
        out[column] = out.group.map(by_crash[column]).where(killed)
    for column in ("crashes_with_occupant_killed", "most_killed_in_one_crash"):
        out[column] = out[column].astype("Int64")
    for row in out[killed].itertuples():
        ends = _clustered_interval(float(out.loc[row.Index, "count"]), row.dispersion)
        for name, exposure, per in (
            ("per_billion_km", row.vehicle_km, BILLION),
            ("per_100k_vehicles", row.n_vehicles, PER_VEHICLES),
        ):
            out.loc[row.Index, [f"{name}_low", f"{name}_high"]] = [
                end * per / exposure for end in ends
            ]
    out["label"] = out.group.map(label)
    out["measure_label"] = out.measure.map(MEASURES)
    out["denominator"] = DENOMINATOR
    order = {name: index for index, name in enumerate(RATE_GROUPS)}
    measures = {name: index for index, name in enumerate(MEASURES)}
    out = out.sort_values(
        ["measure", "group"], key=lambda s: s.map({"measure": measures, "group": order}[s.name])
    )
    columns = [
        "year",
        "group",
        "label",
        "measure",
        "measure_label",
        "count",
        "n_vehicles",
        "vehicle_km",
        "per_billion_km",
        "per_billion_km_low",
        "per_billion_km_high",
        "per_100k_vehicles",
        "per_100k_vehicles_low",
        "per_100k_vehicles_high",
        "crashes_with_occupant_killed",
        "most_killed_in_one_crash",
        "dispersion",
        "denominator",
    ]
    out["year"] = KM_YEAR
    out["count"] = out["count"].astype("int64")
    return out[columns].reset_index(drop=True)


def summary_2022() -> pd.DataFrame:
    """Wide table for the page: one row per group, all roads, with both rankings and the
    occupant-death share of fatal-crash involvements.

    Rates are kept unrounded and rounded only where they are printed, so that a value is never
    rounded twice (4.445 printed as 4.5).
    """
    long = rates_2022()
    wide = long.pivot(index="group", columns="measure", values="count")
    km = vehicle_km(by_rate_group=True).set_index("group")
    groups = list(RATE_GROUPS)
    out = pd.DataFrame(
        {
            "group": groups,
            "label": [label(g) for g in groups],
            "n_vehicles": km.n_vehicles.reindex(groups).values,
            "km_per_vehicle": km.km_per_vehicle.reindex(groups).values,
            "vehicle_km_bn": (km.vehicle_km.reindex(groups) / BILLION).values,
        }
    )
    for measure in MEASURES:
        out[measure] = wide[measure].reindex(groups).astype("int64").values
        rows = long[long.measure == measure].set_index("group")
        out[f"{measure}_per_bn_km"] = rows.per_billion_km.reindex(groups).values
        out[f"{measure}_per_100k_vehicles"] = rows.per_100k_vehicles.reindex(groups).values
    out["occupant_deaths_per_fatal_involvement"] = out.occupant_deaths / out.fatal_involvement
    out["rank_fatal_per_100k_vehicles"] = out.fatal_involvement_per_100k_vehicles.rank(
        ascending=False, method="first"
    ).astype(int)
    out["rank_fatal_per_bn_km"] = out.fatal_involvement_per_bn_km.rank(
        ascending=False, method="first"
    ).astype(int)
    return out


REFERENCE_GROUP = "car"

# The study the vehicles page cites as context for the motorcycle-car ratio from one year to the
# next (:func:`ratios_by_year`), as it is cited and its DOI link (Javier Moreno-González and José M.
# Labeaga, "A matter of wheels: How fuel prices affect motorcyclists differently, evidence from
# Spain", Accident Analysis & Prevention 241, January 2027, 108895, whose DOI was registered in
# November 2026). The name is the byline's and the year the issue's, as for every paper cited.
# Across Spain's provinces, higher fuel prices went with fewer car crashes and more motorcycle
# crashes, which its authors find consistent with, but not proof of, a shift of travel between the
# two. It estimates crash counts, not kilometres; it is read from its abstract, and no figure is
# taken from it.
MORENO_GONZALEZ_LABEAGA_2027_CITATION = "Moreno-González and Labeaga, 2027"
MORENO_GONZALEZ_LABEAGA_2027_URL = "https://doi.org/10.1016/j.aap.2026.108895"


def _widened_half(dispersion: float, df: int, *counts: float) -> float:
    """Half the width, on the log scale, of the 95% log-normal interval of a ratio of the Poisson
    ``counts``: their standard error widened by the square root of ``dispersion``, with Student's
    t on the dispersion's ``df``."""
    return float(
        risk_trends.t_quantile(df) * np.sqrt(dispersion * sum(1 / count for count in counts))
    )


def _pooled_interval(
    ratio: float, count: float, car_count: float, dispersion: float, df: int
) -> tuple[float, float, float]:
    """A pooled ratio with its log-normal interval: the Poisson standard error of the log ratio
    widened by the square root of ``dispersion``, with Student's t on the dispersion's ``df``."""
    half = _widened_half(dispersion, df, count, car_count)
    return (ratio, float(ratio * np.exp(-half)), float(ratio * np.exp(half)))


def _ratio_dispersion(year: int, group: str, counts: tuple[float, float]) -> float:
    """What several deaths in one crash do to the ratio of a group's occupant deaths of ``year`` to
    cars': the variance of its logarithm, each count's by its own ``dispersion``
    (:func:`_deaths_per_crash`), over that of two Poisson ``counts`` (the group's and the cars')."""
    dispersion = _deaths_per_crash(year).dispersion
    count, car_count = counts
    return float(
        (dispersion[group] / count + dispersion[REFERENCE_GROUP] / car_count)
        / (1 / count + 1 / car_count)
    )


def _widened(ratio: tuple[float, float, float], dispersion: float) -> tuple[float, float, float]:
    """A ratio with its log-normal interval widened, on the log scale, by the square root of
    ``dispersion``."""
    value, low, high = ratio
    power = np.sqrt(dispersion)
    return (value, float(value * (low / value) ** power), float(value * (high / value) ** power))


def ratios_by_year() -> pd.DataFrame:
    """Each type's ratio to cars in every year of the yearbook tables and over all of them, with
    the fleet and the kilometres held at 2022.

    Long table: group × measure × period, where ``period`` is a year or, in the ``pooled`` rows,
    the span of years summed ("2020-2025"). Every year's counts are set against the 2022 fleet and
    vehicle-km, so a ratio changes from year to year only through the crash counts; it assumes
    that each type's share of the fleet and of the kilometres stayed as in 2022. In 2022 the
    ratios are those of :func:`summary_2022`.

    The intervals are log-normal (95%). A year's interval is Poisson, except that of its occupant
    deaths, widened by the square root of a ``dispersion`` for the several people one crash can
    kill (:func:`_ratio_dispersion`). The pooled interval is widened by the square root of another
    ``dispersion``: the Pearson chi-square of the type's and the cars' counts by year, divided by
    its degrees of freedom (``df``, the number of years less one) and floored at 1, so it allows
    for the ratio varying from year to year by more than chance, crashes that killed several
    included: widening it for them too would count them twice. That dispersion is estimated from
    the same few years, so the pooled interval uses Student's t on ``df``
    (:func:`risk_trends.t_quantile`) rather than the normal quantile. ``homogeneity_p`` is that
    chi-square's test of one ratio for every year.
    """
    units = io_tables.read_table("tables_units_by_type")
    years = sorted(int(year) for year in units.year.unique())
    counts = pd.concat([_counts(year) for year in years], ignore_index=True)
    km = vehicle_km(by_rate_group=True).set_index("group")
    span = f"{years[0]}-{years[-1]}"
    records = []
    for measure in MEASURES:
        by_year = counts.pivot(index="year", columns="group", values=measure).reindex(years)
        cars = by_year[REFERENCE_GROUP].astype(float)
        for group in RATE_GROUPS:
            if group == REFERENCE_GROUP:
                continue
            own = by_year[group].astype(float)
            periods = [(str(year), False, own[year], cars[year]) for year in years]
            periods.append((span, True, own.sum(), cars.sum()))
            chi2 = float(stats.chi2_contingency(np.vstack([own, cars]), correction=False).statistic)
            df = len(years) - 1
            for period, pooled, count, car_count in periods:
                per_km = rates.rate_ratio(
                    count, km.vehicle_km[group], car_count, km.vehicle_km[REFERENCE_GROUP]
                )
                per_vehicle = rates.rate_ratio(
                    count, km.n_vehicles[group], car_count, km.n_vehicles[REFERENCE_GROUP]
                )
                dispersion = np.nan
                if pooled:
                    dispersion = max(1.0, chi2 / df)
                    per_km = _pooled_interval(per_km[0], count, car_count, dispersion, df)
                    per_vehicle = _pooled_interval(per_vehicle[0], count, car_count, dispersion, df)
                elif measure == "occupant_deaths":
                    dispersion = _ratio_dispersion(int(period), group, (count, car_count))
                    per_km = _widened(per_km, dispersion)
                    per_vehicle = _widened(per_vehicle, dispersion)
                records.append(
                    {
                        "period": period,
                        "pooled": pooled,
                        "group": group,
                        "label": label(group),
                        "measure": measure,
                        "measure_label": MEASURES[measure],
                        "count": int(count),
                        "car_count": int(car_count),
                        "ratio_per_bn_km": per_km[0],
                        "ratio_per_bn_km_low": per_km[1],
                        "ratio_per_bn_km_high": per_km[2],
                        "ratio_per_100k_vehicles": per_vehicle[0],
                        "ratio_per_100k_vehicles_low": per_vehicle[1],
                        "ratio_per_100k_vehicles_high": per_vehicle[2],
                        "dispersion": dispersion,
                        "df": df if pooled else np.nan,
                        "homogeneity_p": float(stats.chi2.sf(chi2, df)) if pooled else np.nan,
                        "denominator": DENOMINATOR,
                    }
                )
    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------- each year's own km

# The eight categories of DGT's later kilometre tables (tables 5 and 6,
# ``io_exposure.KM_SERIES_CATEGORIES``) as rate groups. Heavy trucks take the tractor units, as the
# 2022 release's heavy trucks do and as the crash tables' heavy trucks count tractor units and
# articulated vehicles; vans and light trucks are one group, as in the rates.
EXERCISE_RATE_GROUPS = {
    "moped": "moped",
    "motorcycle": "motorcycle",
    "car": "car",
    "van": MERGED_GROUP,
    "light_truck": MERGED_GROUP,
    "heavy_truck": "heavy_truck",
    "tractor_unit": "heavy_truck",
    "bus": "bus",
}


def km_by_exercise() -> pd.DataFrame:
    """Vehicle-kilometres by rate group in every year DGT estimated them for.

    Table 5 of DGT's latest kilometre release sets the vehicle-kilometres of every estimation
    exercise side by side (``io_exposure.read_km_vehicle_km``), by its eight categories, which
    :data:`EXERCISE_RATE_GROUPS` sums into the rate groups. One row per year and group, with the
    release the row is read from.
    """
    table = io_exposure.read_exposure("km_vehiculos_km")
    release = int(table.release.max())
    table = table[table.release == release]
    if set(table.vehicle_group) != set(EXERCISE_RATE_GROUPS):
        raise ValueError(
            f"km table 5: categories {sorted(set(table.vehicle_group))} are not "
            f"{sorted(EXERCISE_RATE_GROUPS)}"
        )
    years = sorted(int(year) for year in table.year.unique())
    if not set(years) <= set(risk_trends.KM_METHODS):
        raise ValueError(f"km table 5: years {years} are not all exercises in KM_METHODS")
    out = (
        table.assign(group=table.vehicle_group.map(EXERCISE_RATE_GROUPS))
        .groupby(["year", "group"])
        .vehicle_km.sum()
        .reset_index()
    )
    out["year"] = out.year.astype(int)
    out["release"] = release
    return out[["release", "year", "group", "vehicle_km"]]


def ratios_by_exercise() -> pd.DataFrame:
    """Each group's rate per kilometre against cars' in every year DGT estimated the kilometres
    for, on that year's own kilometres, each year marked by the method of its exercise.

    Long table: year × measure × group. A year's counts, and its intervals, are those of
    :func:`ratios_by_year`, set against the same year's vehicle-kilometres from table 5 of DGT's
    latest kilometre release (:func:`km_by_exercise`). The years are separate estimation exercises
    (``method``, from ``risk_trends.KM_METHODS``): ``same_approach_as_base`` is true for a year
    estimated by the approach of the ``KM_YEAR`` exercise, whose kilometres the main rates use (the
    2023 exercise followed it with the models refitted and some variables changed). Only
    such a year is set against ``KM_YEAR``: ``change_from_base`` is its ratio ÷ ``KM_YEAR``'s. A
    change between years is read against the ratio's ordinary variation from year to year, as the
    pooled ratios of :func:`ratios_by_year` are: its log-normal interval from the four counts, which
    takes the kilometres as exact, is widened by the square root of that table's ``dispersion`` of
    the same group and measure, the ratio's year-to-year scatter beyond Poisson chance on the
    ``KM_YEAR`` kilometres, with Student's t on its ``df``; both are given on the row. A year
    estimated by another method is given on its own kilometres and compared with no other year,
    since a difference would mix any change in travel with the change of method.

    Table 5's ``KM_YEAR`` row is the ``KM_YEAR`` release's kilometres but for a few vehicles it
    counts among the heavy trucks rather than the light ones (``validate.check_km_table_5``), so its
    ratios equal those of :func:`rates_2022` to the precision the page prints, not exactly.
    """
    km = km_by_exercise()
    release = int(km.release.iloc[0])
    km = km.set_index(["year", "group"]).vehicle_km
    tables = {int(year) for year in io_tables.read_table("tables_units_by_type").year.unique()}
    years = sorted({int(year) for year in km.index.get_level_values("year")} & tables)
    if KM_YEAR not in years:
        raise ValueError(f"km table 5 and the yearbook tables share no {KM_YEAR}")
    counts = pd.concat([_counts(year) for year in years], ignore_index=True)
    counts = counts.set_index(["year", "group"])
    # Each ratio's year-to-year scatter on the KM_YEAR kilometres, from the pooled rows.
    by_year = ratios_by_year()
    scatter = by_year[by_year.pooled].set_index(["group", "measure"])
    methods = risk_trends.KM_METHODS
    denominator = (
        f"vehicle-km on all roads in the same year, table 5 of DGT's {release} kilometre release"
    )
    records = []
    for measure in MEASURES:
        for group in RATE_GROUPS:
            if group == REFERENCE_GROUP:
                continue
            base_count = float(counts.loc[(KM_YEAR, group), measure])
            base_cars = float(counts.loc[(KM_YEAR, REFERENCE_GROUP), measure])
            base_ratio = rates.rate_ratio(
                base_count, km[(KM_YEAR, group)], base_cars, km[(KM_YEAR, REFERENCE_GROUP)]
            )[0]
            for year in years:
                count = float(counts.loc[(year, group), measure])
                car_count = float(counts.loc[(year, REFERENCE_GROUP), measure])
                ratio = rates.rate_ratio(
                    count, km[(year, group)], car_count, km[(year, REFERENCE_GROUP)]
                )
                if measure == "occupant_deaths":
                    ratio = _widened(ratio, _ratio_dispersion(year, group, (count, car_count)))
                same = methods[year] == methods[KM_YEAR]
                change = (np.nan, np.nan, np.nan)
                dispersion, df = np.nan, np.nan
                if same and year != KM_YEAR:
                    value = ratio[0] / base_ratio
                    dispersion = float(scatter.loc[(group, measure), "dispersion"])
                    df = int(scatter.loc[(group, measure), "df"])
                    half = _widened_half(dispersion, df, count, car_count, base_count, base_cars)
                    change = (value, value * np.exp(-half), value * np.exp(half))
                records.append(
                    {
                        "year": year,
                        "release": release,
                        "method": methods[year],
                        "same_approach_as_base": same,
                        "group": group,
                        "label": label(group),
                        "measure": measure,
                        "measure_label": MEASURES[measure],
                        "count": int(count),
                        "car_count": int(car_count),
                        "vehicle_km": float(km[(year, group)]),
                        "car_vehicle_km": float(km[(year, REFERENCE_GROUP)]),
                        "ratio_per_bn_km": ratio[0],
                        "ratio_per_bn_km_low": ratio[1],
                        "ratio_per_bn_km_high": ratio[2],
                        "change_from_base": change[0],
                        "change_from_base_low": change[1],
                        "change_from_base_high": change[2],
                        "dispersion": dispersion,
                        "df": df,
                        "denominator": denominator,
                    }
                )
    return pd.DataFrame.from_records(records)
