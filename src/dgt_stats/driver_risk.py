"""Car-driver crashes and deaths by sex, against licence holders.

DGT's driver tables give, by sex and the driver's age band, drivers involved in injury crashes
(table 4.2) and drivers killed within 30 days (table 4.1.1). Against licence holders from the
driver census, three rates follow for the three latest years pooled: drivers involved and drivers
killed per licence holder, and drivers killed per driver involved (which needs no exposure at all).
Car drivers are counted against holders of a car (B) licence, all motor-vehicle drivers against
holders of a licence of any class. No national source measures driving by sex: these rates are
per licence holder and per driver involved, and the per-kilometre comparison of men and women,
on the survey kilometres split by sex, is :func:`dgt_stats.exposure_risk.national.sex_per_km`.

Men's rates are compared with women's in each age band and at 18 and over, both crude and at
equal age (:func:`sex_ratios`): men licence holders and men involved are older than women, so
the crude ratio at 18 and over mixes the sex difference with the difference in age.

The bands are ``agebands.EXPOSURE_BANDS``: 18-24 and 25-34 apart, 35-54, then 55-64, 65-74 and 75
and over.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dgt_stats import agebands, io_exposure, io_tables, rates
from dgt_stats.paths import TABLE_YEARS

KM_YEAR = 2024

# The car rows of DGT's driver tables. Both publication spellings appear across the years.
CAR_VEHICLE_TYPES = (
    "TURISMO SIN REMOLQUE",
    "TURISMO CON REMOLQUE",
    "TURISMO DE SP HASTA 9 PLAZAS",
    "Turismo sin remolque",
    "Turismo con remolque",
    "Turismo de SP hasta 9 plazas",
)
# Private cars only: taxi and ride-hailing drivers ("de SP", public service) drive for a living and
# are left out of the comparison of men and women, as of the driver-age rates per kilometre.
PRIVATE_CAR_TYPES = tuple(t for t in CAR_VEHICLE_TYPES if " SP " not in f" {t} ".upper())


def _exposure_band_key(band: str) -> str | None:
    if band not in agebands.DGT_BANDS:
        return None
    return agebands.band_for(*agebands.DGT_BANDS[band], agebands.EXPOSURE_BANDS)


# --------------------------------------------------------------------------- sex


SEX_BANDS = ("18-24", "25-34", "35-54", "55-64", "65-74", "75+")
ADULT_BAND = "18+"
# The three latest years of the driver tables pooled, so that the rates for women over 65, a few
# deaths a year, are readable.
SEX_POOL_YEARS = TABLE_YEARS[-3:]
SEX_LABELS = {"male": "Men", "female": "Women"}
VEHICLE_SCOPES = {
    "motor": "Drivers of motor vehicles",
    "car": "Drivers of private cars (taxis and ride-hailing cars excluded)",
}
# The licence holders each scope is counted against: a car needs a B licence; motorcycles, vans,
# trucks and buses need other classes.
LICENCE_HOLDERS = {
    "motor": "licence holders of any class",
    "car": "car-licence holders",
}
CAR_LICENCE = "car-licence holders"
ANY_LICENCE = "licence holders of any class"
# Rows of DGT's driver tables that are not a licensed motor vehicle: cyclists and personal
# mobility vehicles need no licence, and the rest are not vehicles or not known.
NOT_MOTOR = frozenset(
    {
        "bicicleta",
        "vmp",
        "peatón",
        "tren/metro/tranvía",
        "tren/metro",
        "tranvía",
        "se desconoce",
        "sin especificar",
        "otras categorías",
        "total",
    }
)
SEX_MEASURES = {
    "involved_per_1000_licences": ("drivers_involved", "licence_holder_years", 1000),
    "deaths_per_million_licences": ("driver_deaths", "licence_holder_years", 1e6),
    "deaths_per_1000_involved": ("driver_deaths", "drivers_involved", 1000),
}
PER_LICENCE_MEASURES = ("involved_per_1000_licences", "deaths_per_million_licences")


def measure_label(measure: str, scope: str) -> str:
    """What a measure counts, with the licence holders of ``scope``."""
    holders = LICENCE_HOLDERS[scope]
    return {
        "involved_per_1000_licences": f"Involved in an injury crash, per 1,000 {holders}",
        "deaths_per_million_licences": f"Killed, per million {holders}",
        "deaths_per_1000_involved": "Killed, per 1,000 drivers involved",
    }[measure]


def _in_scope(vehicle_type: pd.Series, scope: str) -> pd.Series:
    if scope == "car":
        return vehicle_type.isin(PRIVATE_CAR_TYPES)
    return ~vehicle_type.str.casefold().isin(NOT_MOTOR)


def licence_holders(years: tuple[int, ...], holders: str) -> pd.DataFrame:
    """Licence holders by year, sex (male, female) and fine age band: holders of a car (B) licence
    (:data:`CAR_LICENCE`; :func:`io_exposure.b_permit_holders_by_age`) or of a licence of any
    class (:data:`ANY_LICENCE`; the census total, ``conductores_por_edad``). Both come from the
    published census tables to 2023 and from the census text files from 2024."""
    if holders == CAR_LICENCE:
        frame = pd.concat([io_exposure.b_permit_holders_by_age(year) for year in years])
        frame = frame.rename(columns={"n_b_permit_holders": "n_drivers"})
    elif holders == ANY_LICENCE:
        frame = io_exposure.read_exposure("conductores_por_edad")
        frame = frame[frame.year.isin(years)]
    else:
        raise ValueError(f"licence holders: unknown kind {holders!r}")
    frame = frame[frame.sex.isin(SEX_LABELS)]
    return frame[["year", "sex", "band", "n_drivers"]].reset_index(drop=True)


def driver_counts_by_sex(
    years: tuple[int, ...], scope: str, holders: str | None = None
) -> pd.DataFrame:
    """Drivers involved and killed, and licence holders, by sex and exposure band, summed over years.

    Licence holders summed over the years are licence-holder-years, the denominator for a pooled
    rate: holders of a car (B) licence for car drivers, of a licence of any class for all
    motor-vehicle drivers (:data:`LICENCE_HOLDERS`), unless ``holders`` names the other kind. The
    numerator counts every driver involved, including unlicensed and foreign drivers. Drivers
    whose sex or age the tables do not record are left out (under 1 % and about 2 % of car drivers
    involved in the pooled years).
    """
    victims = io_tables.read_table("tables_driver_victims")
    involved = io_tables.read_table("tables_drivers_involved")
    licences = licence_holders(years, holders or LICENCE_HOLDERS[scope])
    victims = victims[
        victims.year.isin(years)
        & (victims.severity == "deaths_30d")
        & _in_scope(victims.vehicle_type, scope)
    ]
    involved = involved[involved.year.isin(years) & _in_scope(involved.vehicle_type, scope)]
    frames = {}
    for name, frame, value in (
        ("driver_deaths", victims, "value"),
        ("drivers_involved", involved, "value"),
        ("licence_holder_years", licences, "n_drivers"),
    ):
        keyed = frame.assign(exposure_band=frame.band.map(_exposure_band_key))
        keyed = keyed[keyed.sex.isin(SEX_LABELS) & keyed.exposure_band.isin(SEX_BANDS)]
        frames[name] = keyed.groupby(["sex", "exposure_band"])[value].sum()
    out = pd.DataFrame(frames).fillna(0.0)
    out.index.names = ["sex", "band"]
    adult = out.groupby(level="sex").sum()
    adult.index = pd.MultiIndex.from_product([adult.index, [ADULT_BAND]], names=["sex", "band"])
    return pd.concat([out, adult]).reset_index()


def sex_age_rates(years: tuple[int, ...] = SEX_POOL_YEARS) -> pd.DataFrame:
    """The three driver rates by sex and age band, for motor-vehicle drivers and car drivers."""
    frames = []
    for scope, scope_label in VEHICLE_SCOPES.items():
        counts = driver_counts_by_sex(years, scope)
        for measure, (count, exposure, per) in SEX_MEASURES.items():
            counts = rates.add_rate(counts, count, exposure, measure, per=per)
        counts.insert(0, "scope", scope)
        counts.insert(1, "scope_label", scope_label)
        counts["sex_label"] = counts.sex.map(SEX_LABELS)
        counts["band_label"] = [
            "18 and over" if band == ADULT_BAND else agebands.band_label(band)
            for band in counts.band
        ]
        counts["years"] = f"{min(years)}-{max(years)}"
        counts["licence_holders"] = LICENCE_HOLDERS[scope]
        frames.append(counts)
    return pd.concat(frames, ignore_index=True)


def _men_against_women(
    table: pd.DataFrame, band: str, count: str, exposure: str
) -> tuple[float, float, float]:
    men, women = table.loc[(band, "male")], table.loc[(band, "female")]
    return rates.rate_ratio(
        float(men[count]), float(men[exposure]), float(women[count]), float(women[exposure])
    )


def age_adjusted_ratio(
    table: pd.DataFrame, count: str, exposure: str
) -> tuple[float, float, float]:
    """Men against women at 18 and over at equal age: the Mantel-Haenszel ratio over
    :data:`SEX_BANDS` (:func:`rates.mh_rate_ratio`), each band's comparison weighted by its
    exposure. ``table`` is indexed by (band, sex) and holds ``count`` and ``exposure``."""
    strata = [
        (
            float(table.loc[(band, "male"), count]),
            float(table.loc[(band, "male"), exposure]),
            float(table.loc[(band, "female"), count]),
            float(table.loc[(band, "female"), exposure]),
        )
        for band in SEX_BANDS
    ]
    return rates.mh_rate_ratio(strata)


def sex_ratios(years: tuple[int, ...] = SEX_POOL_YEARS) -> pd.DataFrame:
    """Men against women on each measure, by band, with 95 % log-normal intervals.

    The 18-and-over rows also carry the ratio at equal age (``ratio_age_adjusted``, with
    ``age_adjusted_low`` and ``age_adjusted_high``; :func:`age_adjusted_ratio`): the crude ratio
    sums over bands in which men and women are of different ages. The band rows leave them empty.
    """
    table = sex_age_rates(years).set_index(["scope", "band", "sex"])
    records = []
    for scope, scope_label in VEHICLE_SCOPES.items():
        part = table.xs(scope, level="scope")
        for band in (*SEX_BANDS, ADULT_BAND):
            for measure, (count, exposure, _) in SEX_MEASURES.items():
                ratio, low, high = _men_against_women(part, band, count, exposure)
                adjusted = (
                    age_adjusted_ratio(part, count, exposure)
                    if band == ADULT_BAND
                    else (np.nan, np.nan, np.nan)
                )
                records.append(
                    {
                        "scope": scope,
                        "scope_label": scope_label,
                        "band": band,
                        "band_label": part.loc[(band, "male")].band_label,
                        "measure": measure,
                        "measure_label": measure_label(measure, scope),
                        "ratio": ratio,
                        "low": low,
                        "high": high,
                        "ratio_age_adjusted": adjusted[0],
                        "age_adjusted_low": adjusted[1],
                        "age_adjusted_high": adjusted[2],
                    }
                )
    return pd.DataFrame.from_records(records)


def sex_licence_class(years: tuple[int, ...] = SEX_POOL_YEARS) -> pd.DataFrame:
    """Private-car drivers, men against women per licence holder, by band and at 18 and over,
    with the two kinds of licence holder: holders of a car (B) licence, the published measure,
    and holders of a licence of any class, which adds people whose licences are all for other
    vehicles (a moped, a motorcycle, the LCM and LVA licences)."""
    rows = []
    for holders in (CAR_LICENCE, ANY_LICENCE):
        table = driver_counts_by_sex(years, "car", holders).set_index(["band", "sex"])
        for band in (*SEX_BANDS, ADULT_BAND):
            men, women = table.loc[(band, "male")], table.loc[(band, "female")]
            for measure in PER_LICENCE_MEASURES:
                count, exposure, _ = SEX_MEASURES[measure]
                ratio, low, high = _men_against_women(table, band, count, exposure)
                rows.append(
                    {
                        "years": f"{min(years)}-{max(years)}",
                        "denominator": holders,
                        "band": band,
                        "measure": measure,
                        "count_men": float(men[count]),
                        "count_women": float(women[count]),
                        "holder_years_men": float(men[exposure]),
                        "holder_years_women": float(women[exposure]),
                        "ratio": ratio,
                        "low": low,
                        "high": high,
                    }
                )
    return pd.DataFrame(rows)
