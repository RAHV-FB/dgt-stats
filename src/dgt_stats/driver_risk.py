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
from scipy import stats

from dgt_stats import agebands, io_exposure, io_tables, rates, risk_trends
from dgt_stats.paths import TABLE_YEARS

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
# The vehicle types of DGT's driver tables whose drivers are drivers of motor vehicles, in every
# spelling the tables print (in lower case). "Otro vehículo", the type DGT gives a vehicle that is
# none of the others, is among them, and what describes the scope says so.
MOTOR_TYPES = frozenset(
    {
        # Cars, the taxis and ride-hailing cars of the public service ("de SP") among them.
        "turismo sin remolque",
        "turismo con remolque",
        "turismo de sp hasta 9 plazas",
        # Motorcycles, mopeds and quadricycles.
        "motocicleta",
        "ciclomotor",
        "cuadriciclo",
        "quad",
        # Vans, trucks, tractor units, buses and motorhomes.
        "furgoneta",
        "camión <=3.500 kg sin remolque",
        "camión <=3.500 kg con remolque",
        "camión <=3500 kg sin remolque",
        "camión <=3500 kg con remolque",
        "camión >3.500 kg sin remolque",
        "camión >3.500 kg con remolque",
        "camión >3500 kg sin remolque",
        "camión >3500 kg con remolque",
        "tractocamión (cabeza tractora)",
        "vehículo articulado",
        "autobús (no escolar)",
        "autobus (no escolar)",
        "autobús no escolar",
        "autobús escolar",
        "autobus escolar",
        "microbús",
        "microbus",
        "autocaravana",
        # Tractors and farm and works machinery.
        "maquinaria obras y agrícola y tractores agrícolas",
        "maquinaria obras y agrícola y tractores grícolas",
        "maquinaria de obras y agrícola y tractores agricolas",
        "maquinaria de obras y agricola y tractores agrícolas",
        # Vehicles DGT leaves unclassified.
        "otro vehículo",
    }
)
# Those of the pooled years' tables in words, which every description of the scope uses.
MOTOR_SCOPE = (
    "cars, taxis and ride-hailing cars, motorcycles, mopeds, quadricycles, vans, trucks, buses, "
    "tractors and other machinery, and vehicles DGT leaves unclassified"
)
# The rows that are not a licensed motor vehicle: cyclists and personal mobility vehicles need no
# licence, and the rest are not vehicles or not known.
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
    """Whether each row's vehicle type is in ``scope``. A type (or a spelling) in neither
    :data:`MOTOR_TYPES` nor :data:`NOT_MOTOR` is refused: its drivers would be counted, or left out,
    without anyone deciding it."""
    types = vehicle_type.str.casefold()
    unplaced = sorted(map(str, set(types) - MOTOR_TYPES - NOT_MOTOR))
    if unplaced:
        raise ValueError(f"driver tables: vehicle types neither motor nor not: {unplaced}")
    if scope == "car":
        return vehicle_type.isin(PRIVATE_CAR_TYPES)
    return types.isin(MOTOR_TYPES)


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
    numerator counts every driver involved, those with a foreign licence or none included. Drivers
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


# The measure whose ratio of men to women is also given for each pooled year: with tens of
# thousands of drivers a year, its differences between years stand out from chance in the counts.
# The deaths' yearly ratios rest on far fewer women and scatter widely by chance alone.
YEARLY_MEASURE = "involved_per_1000_licences"


def _across_years(ratios: list[tuple[float, float, float]]) -> tuple[float, float, float, float]:
    """The lowest and the highest of single years' ratios, each given with its 95 % log-normal
    interval, and how far they scatter: Cochran's Q of their logarithms about their
    inverse-variance mean, divided by its degrees of freedom (the years less one), and the p-value
    of that test of one ratio for every year."""
    points, _, highs = (np.array(column) for column in zip(*ratios, strict=True))
    weights = (stats.norm.ppf(0.975) / np.log(highs / points)) ** 2
    logs = np.log(points)
    q = float(np.sum(weights * (logs - np.average(logs, weights=weights)) ** 2))
    df = len(ratios) - 1
    return float(points.min()), float(points.max()), q / df, float(stats.chi2.sf(q, df))


def widened_interval(
    ratio: float, high: float, dispersion: float, df: float
) -> tuple[float, float]:
    """The 95 % interval of a pooled ratio that also allows for the scatter of its years, by the
    rule of the vehicle and speed ratios: the standard error of its logarithm, from the upper end
    ``high`` of the interval for chance in the counts, times the square root of ``dispersion``
    (floored at 1), with Student's t on the dispersion's ``df`` degrees of freedom."""
    se = np.log(high / ratio) / risk_trends.NORMAL_QUANTILE * np.sqrt(max(1.0, dispersion))
    reach = risk_trends.t_quantile(df) * se
    return float(ratio * np.exp(-reach)), float(ratio * np.exp(reach))


def sex_ratios(years: tuple[int, ...] = SEX_POOL_YEARS) -> pd.DataFrame:
    """Men against women on each measure, by band, with 95 % log-normal intervals.

    The 18-and-over rows also carry the ratio at equal age (``ratio_age_adjusted``, with
    ``age_adjusted_low`` and ``age_adjusted_high``; :func:`age_adjusted_ratio`): the crude ratio
    sums over bands in which men and women are of different ages. The band rows leave them empty.

    The intervals allow for chance in the counts of the years pooled, not for differences between
    those years. The rows of :data:`YEARLY_MEASURE` therefore carry the lowest and the highest of
    the single years' ratios too, with their scatter relative to chance (``dispersion``, on ``df``
    degrees of freedom) and its test (``homogeneity_p``; :func:`_across_years`), crude and, at 18
    and over, at equal age.
    """
    table = sex_age_rates(years).set_index(["scope", "band", "sex"])
    records = []
    for scope, scope_label in VEHICLE_SCOPES.items():
        part = table.xs(scope, level="scope")
        single_years = [
            driver_counts_by_sex((year,), scope).set_index(["band", "sex"]) for year in years
        ]
        for band in (*SEX_BANDS, ADULT_BAND):
            for measure, (count, exposure, _) in SEX_MEASURES.items():
                ratio, low, high = _men_against_women(part, band, count, exposure)
                adjusted = (
                    age_adjusted_ratio(part, count, exposure)
                    if band == ADULT_BAND
                    else (np.nan, np.nan, np.nan)
                )
                across = across_adjusted = (np.nan, np.nan, np.nan, np.nan)
                yearly = measure == YEARLY_MEASURE and len(years) > 1
                if yearly:
                    across = _across_years(
                        [_men_against_women(year, band, count, exposure) for year in single_years]
                    )
                if yearly and band == ADULT_BAND:
                    across_adjusted = _across_years(
                        [age_adjusted_ratio(year, count, exposure) for year in single_years]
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
                        "ratio_lowest_year": across[0],
                        "ratio_highest_year": across[1],
                        "dispersion": across[2],
                        "homogeneity_p": across[3],
                        "age_adjusted_lowest_year": across_adjusted[0],
                        "age_adjusted_highest_year": across_adjusted[1],
                        "age_adjusted_dispersion": across_adjusted[2],
                        "age_adjusted_homogeneity_p": across_adjusted[3],
                        "df": len(years) - 1 if yearly else np.nan,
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
