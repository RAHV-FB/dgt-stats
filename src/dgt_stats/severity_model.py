"""Penalised logistic regression of whether a Catalan severe crash was fatal.

**Question.** Among crashes in Catalonia in which someone was killed or seriously injured, how
does the share that were fatal vary with the recorded road, conditions and crash? "Fatal" is the
file's definition: someone died within 24 hours (the file's fatal crashes equal DGT's 24-hour
counts for the four Catalan provinces in every year of 2016-2023, the years both cover). The model
is fitted on the Servei Català de Trànsit file, 2010-2023. It is a model of severity *given* a
severe crash: it cannot say how likely a crash is to happen, because the file holds only crashes,
and its differences between scenarios are associations in these records, not the effect of
changing a road or a condition.

**Inputs.** Each input is a circumstance the police record about the road, the conditions or the
crash:

* *road*: the zone, the type of road and, for conventional roads, the network that owns it
  (State, regional, provincial, local). Crashes on conventional roads whose owner is recorded as
  "other" or left blank (``EXCLUDED_ROADS``) are left out of the model altogether: they were fatal
  in 3% and 53% of cases against 13-26% for the named networks (local 13%, provincial 15%,
  regional 21%, State 26%), so the field records how a crash was documented rather than the road.
  The choice to leave them out was made after results on every year, the test years included,
  had been seen; :func:`sensitivity` refits the model with them kept, their network read from
  the road's name (:func:`road_of_left_out_by_name`).
  The file codes motorways and dual carriageways as such
  almost only in 2013-2015 (``catalonia.road_type_years``); in the other years it codes crashes on
  them as on conventional roads, which then count under their owner network. The motorway and
  dual-carriageway terms therefore rest almost only on those three years, and the State and
  regional levels hold motorway and dual-carriageway crashes of the other years
  (:func:`road_levels`, :func:`road_coding_check`);
* *crash type*, *lighting*, *weather*, *surface*, *junction*, *posted speed limit* (the signposted
  limit where the record has one: never a vehicle's speed), *time of day*;
* *road users involved*: pedestrian, bicycle, moped, motorcycle, car or van, heavy vehicle,
  other, and the number of units (vehicles and pedestrians). Each enters as a flag whose term adds
  to the others'; on urban streets the records reject that for heavy vehicles (:func:`additivity`),
  so no road-user contrast is written from an urban base (:func:`_variants`);
* *province*: Barcelona, Girona, Lleida or Tarragona.

A value the file gives as not specified ("Sense especificar") is read as its field's reference
level: daylight, fine weather or a dry surface; for the crash type, as "other". A posted limit
that cannot be right (0 or 99 km/h, say) is read as none recorded. A handful of crashes have such
a value and none of them was fatal, so no term for it could be estimated
(:func:`unspecified_values` counts them).

The file codes the surface and the lighting unreliably, and differently from one year to another
(:func:`condition_coding`): since 2012, for one, most crashes in rain on interurban roads are
coded as on a dry surface. The miscoding does not follow the outcome beyond chance, as the owner
field's does, so both inputs stay in; :func:`sensitivity` refits the model without them.

Police judgements of what influenced the crash, whether a driver fled, the date and the fog field
(recorded present in a tenth of urban crashes) are left out.

**Model.** A logistic regression with one intercept per zone (urban street, road through a town,
interurban road) and province, an effect for each interurban road type, and an effect for each
other input, either common to all zones or allowed to differ on urban streets and on interurban
roads. Four choices are made on data: the strength of the L2 penalty, which of the two
specifications, whether roads through towns get the model's estimate or the average fatal share
of such roads in the province, and whether each province has intercepts of its own.
:func:`select` makes all four with the crashes it is given only: it fits on all but their last two
years and scores those two years by log loss, on a grid of penalties extended by a half-decade
while the best value is at an end, up to ``C_LIMITS`` (at C = 1,000 the fit is in effect
unpenalised and the best value need not be bracketed). The options it chooses from were set after
earlier, unnested results on the test years had been seen. The evaluation is nested: each year
2016-2023 is predicted by a model whose four choices were made, and whose coefficients were
fitted, on the years before it (:func:`nested_rolling`), and the table of fatal shares by road
and crash type is fitted on the same years. The published model is chosen by the same rule on
every year (validation on the last two) and refitted on all of them (:func:`final_choice`). The
covariance of its coefficients comes from a bootstrap of the training crashes; every interval is
``expit(x'b +- 1.96 sqrt(x'Vx))`` or its delta-method extension to a ratio or difference of two
scenarios. The intervals are conditional on the chosen specification and penalty, and centred on
shrunken coefficients; :func:`interval_coverage` measures how often they hold the model's own
values, which for an urban street is less often than 95%.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from dgt_stats.paths import FEATURES_DATA_DIR

SEED = 20261008
FEATURES_PATH = FEATURES_DATA_DIR / "catalonia_crash_severity.parquet"
# The inner validation: the last two years of the crashes a choice may use.
VALIDATION_SPAN = 2
# The penalty grid: C = 10 ** (k / 2), half-decades from 0.001 to about 32. While the best value
# is at either end, the grid is extended by a half-decade on that side, within C_LIMITS, so that
# the chosen penalty is bracketed by worse ones.
C_EXPONENTS: tuple[int, ...] = tuple(range(-6, 4))
C_LIMITS = (1e-4, 1e3)
N_BOOTSTRAP = 500
# The four fits on part of the crashes (:func:`stability`) take fewer draws each, which keeps the
# step short.
N_BOOTSTRAP_STABILITY = 200

# --------------------------------------------------------------------------- inputs

ZONES: dict[str, str] = {
    "urban": "Urban street",
    "through_town": "Road through a town",
    "interurban": "Interurban road",
}

# value -> (label, zone): the roads a reader can choose, and the only ones the model is fitted on.
ROADS: dict[str, tuple[str, str]] = {
    "urban_street": ("Urban street", "urban"),
    "through_town": ("Road through a town (travessera)", "through_town"),
    "motorway": ("Motorway (autopista)", "interurban"),
    "dual_carriageway": ("Dual carriageway (autovia)", "interurban"),
    "conventional_state": ("Conventional road, State network", "interurban"),
    "conventional_regional": ("Conventional road, regional network", "interurban"),
    "conventional_provincial": ("Conventional road, provincial network", "interurban"),
    "conventional_local": ("Conventional road, local (municipal)", "interurban"),
    "rural_track": ("Rural or forest track", "interurban"),
    "other_interurban": ("Other interurban road", "interurban"),
}
# The four provinces (the file's demarcations). The share of severe crashes that were fatal differs
# between them within each zone, so the model may have one intercept per province and zone
# (Barcelona the reference); whether it does is chosen on the training years, like the penalty
# (:func:`select`).
PROVINCES: dict[str, str] = {
    "Barcelona": "Barcelona",
    "Girona": "Girona",
    "Lleida": "Lleida",
    "Tarragona": "Tarragona",
}
REFERENCE_PROVINCE = "Barcelona"

# Conventional roads whose owner is recorded as "other" or left blank: a recording artefact (the
# blank is far commoner on fatal records, ``sev_population``), excluded from fitting, evaluation
# and every count shown. :func:`sensitivity` and :func:`nested_rolling` also keep them, with the
# network read from the road's name, to show what the exclusion changes.
EXCLUDED_ROADS = ("conventional_owner_other", "conventional_owner_blank")

CRASH_TYPES: dict[str, str] = {
    "pedestrian_struck": "Pedestrian struck",
    "head_on": "Head-on collision",
    "side_impact": "Front-side collision",
    "rear_end": "Rear-end collision",
    "sideswipe": "Side collision",
    "run_off_road": "Ran off the road",
    "fixed_object": "Hit an object, no run-off",
    "fall": "Rider or occupant fell (no collision)",
    "other": "Other (including animals)",
}
LIGHTING: dict[str, str] = {
    "day": "Daylight",
    "overcast": "Daylight, overcast",
    "dawn_dusk": "Dawn or dusk",
    "night_lit": "Night, adequate street lighting",
    "night_poorly_lit": "Night, poor street lighting",
    "night_unlit": "Night, no street lighting",
}
WEATHER: dict[str, str] = {
    "fine": "Fine",
    "light_rain": "Light rain",
    "heavy_rain_snow": "Heavy rain, hail or snow",
}
SURFACE: dict[str, str] = {
    "dry": "Dry and clean",
    "wet": "Wet",
    "slippery": "Slippery, flooded, icy or snowy",
}
JUNCTION: dict[str, str] = {
    "section": "Between junctions",
    "junction": "Within a junction",
    "approach": "Within 50 m of a junction",
}
SPEED_LIMITS: dict[str, str] = {
    "not_recorded": "Generic limit for the type of road (none posted)",
    "10_30": "Posted 10–30 km/h",
    "40_50": "Posted 40–50 km/h",
    "60_70": "Posted 60–70 km/h",
    "80_90": "Posted 80–90 km/h",
    "100_120": "Posted 100–120 km/h",
}
HOURS: dict[str, str] = {
    "00-05": "00:00–05:59",
    "06-09": "06:00–09:59",
    "10-13": "10:00–13:59",
    "14-17": "14:00–17:59",
    "18-21": "18:00–21:59",
    "22-23": "22:00–23:59",
}
UNITS: dict[str, str] = {"1": "One", "2": "Two", "3": "Three", "4+": "Four or more"}
USERS: dict[str, str] = {
    "pedestrian": "A pedestrian",
    "bicycle": "A bicycle",
    "moped": "A moped",
    "motorcycle": "A motorcycle",
    "light_vehicle": "A car or van",
    "heavy_vehicle": "A heavy vehicle (truck, bus)",
    "other_unit": "Another vehicle (tram, tractor, other)",
}
# The road users without a vehicle's body around them.
VULNERABLE_USERS = ("pedestrian", "bicycle", "moped", "motorcycle")

CATEGORICAL: dict[str, dict[str, str]] = {
    "crash_type": CRASH_TYPES,
    "lighting": LIGHTING,
    "weather": WEATHER,
    "surface": SURFACE,
    "junction": JUNCTION,
    "speed_limit": SPEED_LIMITS,
    "hour": HOURS,
    "units": UNITS,
}
# The reference (omitted) level of every categorical input, and the reference crash's levels.
REFERENCE: dict[str, str] = {
    "road": "urban_street",
    "crash_type": "side_impact",
    "lighting": "day",
    "weather": "fine",
    "surface": "dry",
    "junction": "section",
    "speed_limit": "not_recorded",
    "hour": "10-13",
    "units": "2",
}

# --------------------------------------------------------------------------- recoding
#
# Every value the file uses is named here, and one that is not stops the recoding: left unnamed,
# it would pass for the reference level or for a blank owner.

# A zone's road, an interurban road's type and a conventional road's owner network: road_of reads
# them in that order.
_ZONE = {"Zona urbana": "urban_street", "Travessera": "through_town", "Carretera": "interurban"}
_ROAD_TYPE = {
    "Autopista": "motorway",
    "Autovia": "dual_carriageway",
    "Camí rural/pista forestal": "rural_track",
    "Altres": "other_interurban",
    "Carretera convencional": "conventional",
}
# A blank owner is written "NA".
_OWNER = {
    "Estatal": "conventional_state",
    "Autonòmica": "conventional_regional",
    "Provincial": "conventional_provincial",
    "Municipal": "conventional_local",
    "Altres": "conventional_owner_other",
    "Sense Especificar": "conventional_owner_blank",
    "NA": "conventional_owner_blank",
}
_CRASH = {
    "Atropellament": "pedestrian_struck",
    "Sortida de via amb atropellament": "pedestrian_struck",
    "Col·lisió frontal": "head_on",
    "Envestida (frontal lateral)": "side_impact",
    "Encalç": "rear_end",
    "Fregament o col·lisió lateral": "sideswipe",
    "Resta sortides de via": "run_off_road",
    "Sortida de via amb bolcada": "run_off_road",
    "Sortida de via amb xoc o col·lisió": "run_off_road",
    "Xoc contra objecte/obstacle sense sortida prèvia de via": "fixed_object",
    "Caiguda en la via": "fall",
    "Altres": "other",
    "Xoc amb animal a la calçada": "other",
    "Sense Especificar": "other",
}
_LIGHT = {
    "De dia, dia clar": "day",
    "De dia, dia fosc": "overcast",
    "Alba o capvespre": "dawn_dusk",
    "De nit, il·luminació artificial suficient": "night_lit",
    "De nit, il·luminació artificial insuficient": "night_poorly_lit",
    "De nit, sense llum artificial": "night_unlit",
    "Sense especificar": "day",
}
_WEATHER = {
    "Bon temps": "fine",
    "Pluja dèbil": "light_rain",
    "Pluja forta": "heavy_rain_snow",
    "Calamarsa": "heavy_rain_snow",
    "Nevant": "heavy_rain_snow",
    "Sense especificar": "fine",
}
_SURFACE = {
    "Sec i net": "dry",
    "Mullat": "wet",
    "Relliscós": "slippery",
    "Inundat": "slippery",
    "Gelat": "slippery",
    "Nevat": "slippery",
    "Sense especificar": "dry",
}
_JUNCTION = {
    "En secció": "section",
    "Dintre intersecció": "junction",
    "Arribant o eixint intersecció fins 50m": "approach",
}
_LIMIT = {
    "generic limit for the road (value not recorded)": "not_recorded",
    "posted, implausible value": "not_recorded",
    "posted 10-30 km/h": "10_30",
    "posted 40-50 km/h": "40_50",
    "posted 60-70 km/h": "60_70",
    "posted 80-90 km/h": "80_90",
    "posted 100-120 km/h": "100_120",
}
_USER_COLUMNS = {
    "pedestrian": "involves_pedestrian",
    "bicycle": "involves_bicycle",
    "moped": "involves_moped",
    "motorcycle": "involves_motorcycle",
    "light_vehicle": "involves_light_vehicle",
    "heavy_vehicle": "involves_heavy_vehicle",
    "other_unit": "involves_other_unit",
}


def _recode(series: pd.Series, mapping: dict[str, str], name: str) -> pd.Series:
    out = series.map(mapping)
    if out.isna().any():
        unknown = sorted(series[out.isna()].astype(str).unique())
        raise ValueError(f"{name}: unmapped source values {unknown}")
    return out


def road_of(frame: pd.DataFrame) -> pd.Series:
    """Each crash's road: a key of ``ROADS`` or one of ``EXCLUDED_ROADS``."""
    road = _recode(frame.D_SUBZONA, _ZONE, "zone").astype(object)
    interurban = road == "interurban"
    road[interurban] = _recode(frame.D_TIPUS_VIA[interurban], _ROAD_TYPE, "road type")
    conventional = road == "conventional"
    owner = frame.D_TITULARITAT_VIA[conventional].fillna("NA")
    road[conventional] = _recode(owner, _OWNER, "road owner")
    return road


def scenarios_from_records(frame: pd.DataFrame) -> pd.DataFrame:
    """The Catalan feature table recoded to the model's inputs, one row per crash."""
    flags = list(_USER_COLUMNS.values())
    missing = frame[flags].isna().sum()
    if missing.any():
        raise ValueError(f"crashes with no record of a road user: {missing[missing > 0].to_dict()}")
    units = frame.n_units.astype(int).clip(upper=4).astype(str).replace({"4": "4+"})
    out = pd.DataFrame(
        {
            "road": road_of(frame),
            "province": _recode(frame.demarcation, {name: name for name in PROVINCES}, "province"),
            "crash_type": _recode(frame.D_SUBTIPUS_ACCIDENT, _CRASH, "crash type"),
            "lighting": _recode(frame.D_LLUMINOSITAT, _LIGHT, "lighting"),
            "weather": _recode(frame.D_CLIMATOLOGIA, _WEATHER, "weather"),
            "surface": _recode(frame.D_SUPERFICIE, _SURFACE, "surface"),
            "junction": _recode(frame.D_INTER_SECCIO, _JUNCTION, "junction"),
            "speed_limit": _recode(frame.speed_limit_category, _LIMIT, "speed limit"),
            "hour": _recode(frame.hour_band, {band: band for band in HOURS}, "hour"),
            "units": units,
        },
        index=frame.index,
    )
    for user, column in _USER_COLUMNS.items():
        out[user] = frame[column].astype(int)
    return out


# --------------------------------------------------------------------------- design
#
# Columns, by group:
#   intercept     zone=<zone>                 one per zone (urban, through_town, interurban)
#   province      zone_province=<zone>|<prov> each zone's departure in Girona, Lleida and Tarragona
#                                             from Barcelona province
#   road          road=<road>                 interurban roads, against the regional network
#   main          all:<input>=<level>, all:<user>
#                                             every other input, the same in every zone
#   zone effects  urban:<input>=<level>, interurban:<input>=<level>, urban:<user>, ...
#                                             (specification "by_zone" only) how each input's
#                                             association departs from the common one on urban
#                                             streets and on interurban roads
# The intercepts are barely penalised (INTERCEPT_SCALE); every other column takes the same L2
# penalty. Which specification is used is chosen on data (:func:`select`).

SPECIFICATIONS: dict[str, str] = {
    "common": "effects common to all zones",
    "by_zone": "effects that may differ on urban streets and on interurban roads",
}
DEVIATION_ZONES = ("urban", "interurban")


def zone_of(road: pd.Series) -> pd.Series:
    return road.map({key: zone for key, (_, zone) in ROADS.items()})


INTERCEPT_SCALE = 10.0


def design_columns(provinces: bool = True) -> list[str]:
    columns = [f"zone={zone}" for zone in ZONES]
    if provinces:
        columns += [
            f"zone_province={zone}|{province}"
            for zone in ZONES
            for province in PROVINCES
            if province != REFERENCE_PROVINCE
        ]
    columns += [
        f"road={road}"
        for road, (_, zone) in ROADS.items()
        if zone == "interurban" and road != REFERENCE_INTERURBAN_ROAD
    ]
    for name, levels in CATEGORICAL.items():
        columns += [f"all:{name}={level}" for level in levels if level != REFERENCE[name]]
    columns += [f"all:{user}" for user in USERS]
    return columns


REFERENCE_INTERURBAN_ROAD = "conventional_regional"


def column_group(column: str) -> str:
    if column.startswith("zone="):
        return "intercept"
    if column.startswith("zone_province="):
        return "province"
    if column.startswith("road="):
        return "road"
    return "main" if column.startswith("all:") else "zone effect"


def specification_columns(specification: str = "common", provinces: bool = True) -> list[str]:
    """The design of a specification: ``design_columns`` and, for "by_zone", every input's
    departure on urban streets and on interurban roads."""
    if specification not in SPECIFICATIONS:
        raise ValueError(f"unknown specification: {specification}")
    columns = design_columns(provinces)
    if specification == "by_zone":
        for zone in DEVIATION_ZONES:
            for name, levels in CATEGORICAL.items():
                columns += [
                    f"{zone}:{name}={level}" for level in levels if level != REFERENCE[name]
                ]
            columns += [f"{zone}:{user}" for user in USERS]
    return columns


def _involved(scenarios: pd.DataFrame, *users: str) -> np.ndarray:
    """Whether at least one of ``users`` is involved in each crash."""
    return (scenarios[list(users)].to_numpy() == 1).any(axis=1)


def _front_side_of_two(scenarios: pd.DataFrame) -> np.ndarray:
    """The front-side collisions of two vehicles with no pedestrian or rider involved."""
    return (
        (scenarios.crash_type.astype(str).to_numpy() == "side_impact")
        & (scenarios.units.astype(str).to_numpy() == "2")
        & ~_involved(scenarios, *VULNERABLE_USERS)
    )


# Combinations of inputs that the published model has no term for: with one, a combination goes
# with more or less than its inputs' terms add up to. :func:`additivity` tests the first and
# :func:`sensitivity` refits the model with each. A column names the zone and the combination, as
# in "interurban:front_side_two_cars".
HEAVY_WITH_VULNERABLE = "heavy_vehicle_with_vulnerable_user"
FRONT_SIDE_CARS = "front_side_two_cars"
FRONT_SIDE_VEHICLES = "front_side_two_vehicles"
FRONT_SIDE_WITH_HEAVY = "front_side_two_vehicles_one_heavy"
COMBINATIONS: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    HEAVY_WITH_VULNERABLE: lambda s: (
        _involved(s, "heavy_vehicle") & _involved(s, *VULNERABLE_USERS)
    ),
    # Two units, a car or van among them and no other road user: both are cars or vans.
    FRONT_SIDE_CARS: lambda s: (
        _front_side_of_two(s)
        & _involved(s, "light_vehicle")
        & ~_involved(s, "heavy_vehicle", "other_unit")
    ),
    FRONT_SIDE_VEHICLES: _front_side_of_two,
    FRONT_SIDE_WITH_HEAVY: lambda s: _front_side_of_two(s) & _involved(s, "heavy_vehicle"),
}


def design_matrix(scenarios: pd.DataFrame, columns: list[str] | None = None) -> np.ndarray:
    """The 0/1 design of each scenario; one row of 0/1 per scenario."""
    columns = columns or design_columns()
    zones = zone_of(scenarios.road).to_numpy()
    roads = scenarios.road.astype(str).to_numpy()
    x = np.zeros((len(scenarios), len(columns)))
    for j, column in enumerate(columns):
        if column.startswith("zone="):
            x[:, j] = zones == column[5:]
            continue
        if column.startswith("zone_province="):
            zone, province = column[len("zone_province=") :].split("|")
            x[:, j] = (zones == zone) & (scenarios.province.astype(str).to_numpy() == province)
            continue
        if column.startswith("road="):
            x[:, j] = roads == column[5:]
            continue
        prefix, term = column.split(":", 1)
        in_zone = np.ones(len(scenarios), bool) if prefix == "all" else zones == prefix
        if term in COMBINATIONS:
            x[:, j] = in_zone & COMBINATIONS[term](scenarios)
        elif "=" in term:
            name, level = term.split("=", 1)
            x[:, j] = in_zone & (scenarios[name].astype(str).to_numpy() == level)
        else:
            x[:, j] = in_zone & _involved(scenarios, term)
    return x


# --------------------------------------------------------------------------- fitting


@dataclass(frozen=True)
class Fitted:
    columns: list[str]
    coef: np.ndarray
    c: float


def expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def column_scales(columns: list[str]) -> np.ndarray:
    return np.array(
        [INTERCEPT_SCALE if column_group(c) == "intercept" else 1.0 for c in columns], dtype=float
    )


def fit_logistic(x: np.ndarray, y: np.ndarray, c: float, columns: list[str]) -> Fitted:
    """L2-penalised logistic regression whose intercepts are barely penalised.

    Multiplying a column by ``s`` before fitting and the fitted coefficient by ``s`` afterwards
    leaves the model unchanged but divides that coefficient's penalty by ``s**2``: the zone
    intercepts (``s`` = 10) are shrunk hardly at all. The returned coefficients apply to the plain
    0/1 design.
    """
    scales = column_scales(columns)
    model = LogisticRegression(
        C=c, fit_intercept=False, solver="newton-cholesky", max_iter=1_000, tol=1e-10
    )
    model.fit(x * scales, y)
    return Fitted(columns=columns, coef=model.coef_[0] * scales, c=c)


def load_all() -> pd.DataFrame:
    """Every crash of the feature table, the excluded roads included (for counting them)."""
    return pd.read_parquet(FEATURES_PATH)


def load() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The crashes the model is fitted and evaluated on: every road but ``EXCLUDED_ROADS``."""
    frame = load_all()
    frame = frame[~road_of(frame).isin(EXCLUDED_ROADS).to_numpy()].reset_index(drop=True)
    return frame, frame.year.astype(int).to_numpy(), frame.fatal.to_numpy().astype(int)


@dataclass
class Records:
    """The fitted crashes, recoded, with their design matrices built once per specification."""

    frame: pd.DataFrame
    scenarios: pd.DataFrame
    years: np.ndarray
    y: np.ndarray
    _designs: dict[tuple[str, bool], np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def zones(self) -> np.ndarray:
        return zone_of(self.scenarios.road).to_numpy()

    def design(self, specification: str, provinces: bool = True) -> tuple[list[str], np.ndarray]:
        columns = specification_columns(specification, provinces)
        key = (specification, provinces)
        if key not in self._designs:
            self._designs[key] = design_matrix(self.scenarios, columns)
        return columns, self._designs[key]


def records() -> Records:
    frame, years, y = load()
    return Records(frame, scenarios_from_records(frame), years, y)


# --------------------------------------------------------------------------- left-out crashes
#
# The crashes on ``EXCLUDED_ROADS`` are real crashes on named roads; only their owner field is
# unusable. To show what leaving them out changes, they can be kept with the network read from the
# road's name, which the file records whatever the outcome.

# The ways of keeping them: which of the two groups is kept, and how its network is read.
LEFT_OUT_HANDLINGS: dict[str, tuple[tuple[str, ...], str]] = {
    "kept, network read from the road's name": (EXCLUDED_ROADS, "name"),
    "kept, all on the regional network": (EXCLUDED_ROADS, "regional"),
    "only the blank owners kept, network read from the road's name": (
        ("conventional_owner_blank",),
        "name",
    ),
    "only the owners recorded as other kept, network read from the road's name": (
        ("conventional_owner_other",),
        "name",
    ),
}
# The rules for placing the left-out crashes on a network when the nested test scores them too,
# as the ``network`` column of ``sev_left_out_scores`` names them.
LEFT_OUT_NETWORKS: dict[str, str] = {
    "read from the road's name": "name",
    "all on the regional network": "regional",
}


def road_names(frame: pd.DataFrame) -> pd.Series:
    """The name of each crash's road as the file records it (``via``). The feature table leaves the
    name out so that no model memorises roads; here it only places a crash on a network."""
    from dgt_stats.microdata import catalonia

    names = catalonia.read().set_index("cat_crash_id").road.astype(str)
    return frame.cat_crash_id.map(names).astype(str)


def road_of_left_out_by_name(frame: pd.DataFrame) -> pd.Series:
    """:func:`road_of`, except that a crash on ``EXCLUDED_ROADS`` is put on the owner network named
    most often on the file's other crashes on a conventional road of the same name (ties go to the
    network listed first in ``ROADS``), or on the regional network where none of them names one."""
    road = road_of(frame)
    names = road_names(frame)
    networks = [r for r in ROADS if r.startswith("conventional_")]
    named = road.isin(networks)
    counts = pd.crosstab(names[named], road[named]).reindex(columns=networks, fill_value=0)
    modal = counts.idxmax(axis=1)
    left_out = road.isin(EXCLUDED_ROADS)
    out = road.copy()
    out[left_out] = names[left_out].map(modal).fillna(REFERENCE_INTERURBAN_ROAD)
    return out


def records_keeping(
    keep: tuple[str, ...] = EXCLUDED_ROADS, network: str = "name", only_left_out: bool = False
) -> Records:
    """The fitted crashes and the left-out crashes of the groups in ``keep``, whose network is read
    from the road's name (``network`` "name") or set to the regional network ("regional"); with
    ``only_left_out``, those left-out crashes alone."""
    frame = load_all()
    road = road_of(frame)
    if network == "name":
        assigned = road_of_left_out_by_name(frame)
    elif network == "regional":
        assigned = road.mask(road.isin(EXCLUDED_ROADS), REFERENCE_INTERURBAN_ROAD)
    else:
        raise ValueError(f"unknown network rule: {network}")
    kept = road.isin(keep) if only_left_out else ~road.isin(set(EXCLUDED_ROADS) - set(keep))
    kept = kept.to_numpy()
    frame = frame[kept].reset_index(drop=True)
    scenarios = scenarios_from_records(frame).assign(road=assigned[kept].to_numpy())
    return Records(
        frame, scenarios, frame.year.astype(int).to_numpy(), frame.fatal.to_numpy().astype(int)
    )


def penalty(exponent: int) -> float:
    """The penalty C of a grid point: 10 ** (exponent / 2)."""
    return float(10.0 ** (exponent / 2))


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import log_loss

    return float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1]))


def _crash_losses(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Each crash's log loss, clipped as in :func:`_log_loss` (whose mean it is)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


MARGIN_BOOTSTRAP = 2_000


def _margin(rejected: np.ndarray, chosen: np.ndarray) -> tuple[float, float]:
    """95% interval of the mean per-crash log loss of the rejected option minus the chosen one's,
    from a paired bootstrap of the validation crashes: above 0 throughout, the chosen option
    predicted those crashes better beyond chance; an interval that holds 0 cannot tell them
    apart."""
    if len(chosen) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(SEED)
    difference = rejected - chosen
    index = rng.integers(0, len(difference), (MARGIN_BOOTSTRAP, len(difference)))
    means = difference[index].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def zone_average_predictions(
    rec: Records, train: np.ndarray, test: np.ndarray, provinces: bool = True
) -> np.ndarray:
    """Each test crash given the fatal share of the training crashes in its zone and, with
    ``provinces``, its province (the zone's share where the training has none there)."""
    zones = rec.zones
    keys = pd.Series(zones)
    if provinces:
        keys = keys + "|" + rec.scenarios.province.astype(str).reset_index(drop=True)
    by_key = pd.Series(rec.y[train]).groupby(keys[train].to_numpy()).mean()
    by_zone = pd.Series(rec.y[train]).groupby(zones[train]).mean()
    out = keys[test].map(by_key).to_numpy(dtype=float, copy=True)
    missing = np.isnan(out)
    out[missing] = pd.Series(zones[test][missing]).map(by_zone).fillna(rec.y[train].mean())
    return out


# --------------------------------------------------------------------------- choices


@dataclass(frozen=True)
class Choice:
    """The four choices made on data, and the years they were made with."""

    specification: str  # a key of SPECIFICATIONS
    c: float
    through_town: str  # "average": roads through towns get the training average; "model"
    provinces: bool
    train_years: tuple[int, int]  # the inner fit
    validation_years: tuple[int, int]  # the inner validation
    c_bracketed: bool  # the chosen penalty has a worse value on each side in the grid

    @property
    def columns(self) -> list[str]:
        return specification_columns(self.specification, self.provinces)


def select(
    rec: Records, rows: np.ndarray, provinces: bool | None = None, label: str = ""
) -> tuple[Choice, pd.DataFrame]:
    """The penalty, the specification, the through-town rule and whether the model has one
    intercept per province and zone, chosen from ``rows`` alone.

    With ``provinces`` None (every test year and the published model), both designs are chosen
    as in :func:`_select_given` and the one whose chosen fit has the lower validation log loss is
    kept; the grid returned is the kept design's, with both losses. A fixed ``provinces`` is for
    tests that leave a province out, where it has no intercept of its own to learn."""
    if provinces is not None:
        choice, grid, _ = _select_given(rec, rows, provinces, label)
        return choice, grid
    choice, grid, _ = select_with_alternative(rec, rows, label)
    return choice, grid


def select_with_alternative(
    rec: Records, rows: np.ndarray, label: str = ""
) -> tuple[Choice, pd.DataFrame, Choice]:
    """:func:`select` with ``provinces`` None, and the choice the same rule makes when the model
    may not have intercepts of its own for each province: the choice it would have made had that
    option not been offered."""
    candidates = {flag: _select_given(rec, rows, flag, label) for flag in (True, False)}
    losses = {
        flag: float(grid[grid.chosen].validation_log_loss.iloc[0])
        for flag, (_, grid, _) in candidates.items()
    }
    kept = min(losses, key=losses.get)
    choice, grid, crash_losses = candidates[kept]
    low, high = _margin(candidates[not kept][2], crash_losses)
    grid = grid.assign(
        validation_log_loss_with_provinces=losses[True],
        validation_log_loss_without_provinces=losses[False],
        provinces_margin_low=low,
        provinces_margin_high=high,
    )
    return choice, grid, candidates[False][0]


def _select_given(
    rec: Records, rows: np.ndarray, provinces: bool, label: str = ""
) -> tuple[Choice, pd.DataFrame, np.ndarray]:
    """The penalty, the specification and the through-town rule, chosen from ``rows`` alone for
    a given choice of province intercepts.

    Each specification is fitted on all but the last ``VALIDATION_SPAN`` years of ``rows`` at
    every penalty of the grid (extended while its best value is at an end), and scored by log
    loss on those last years. The specification and penalty with the lowest loss are chosen.
    Roads through towns then get the average fatal share of the inner training crashes on such
    roads in the same province if that average has a lower log loss on the validation crashes
    on such roads than the chosen model's estimates; otherwise the model's estimates. Returns
    the choice, every grid point's validation scores with the margins of :func:`_margin` by which
    the chosen specification and through-town rule beat the others, and each validation crash's
    log loss under the chosen fit.
    """
    from sklearn.metrics import roc_auc_score

    available = np.unique(rec.years[rows])
    validation_years = available[-VALIDATION_SPAN:]
    inner_train = rows & (rec.years < validation_years[0])
    inner_valid = rows & np.isin(rec.years, validation_years)
    y_valid = rec.y[inner_valid]
    grid = []
    best: dict[str, tuple[int, float, np.ndarray, bool]] = {}
    for specification in SPECIFICATIONS:
        columns, x = rec.design(specification, provinces)
        scored: dict[int, tuple[float, float, np.ndarray]] = {}

        def score(exponent: int) -> None:
            fitted = fit_logistic(x[inner_train], rec.y[inner_train], penalty(exponent), columns)
            p = expit(x[inner_valid] @ fitted.coef)
            scored[exponent] = (_log_loss(y_valid, p), float(roc_auc_score(y_valid, p)), p)

        for exponent in C_EXPONENTS:
            score(exponent)
        while True:
            tried = sorted(scored)
            winner = min(tried, key=lambda e: scored[e][0])
            if winner == tried[0] and penalty(tried[0] - 1) >= C_LIMITS[0]:
                score(tried[0] - 1)
            elif winner == tried[-1] and penalty(tried[-1] + 1) <= C_LIMITS[1]:
                score(tried[-1] + 1)
            else:
                break
        tried = sorted(scored)
        bracketed = tried[0] < winner < tried[-1]
        best[specification] = (winner, scored[winner][0], scored[winner][2], bracketed)
        for exponent in tried:
            grid.append(
                {
                    "fit": label,
                    "specification": specification,
                    "c": penalty(exponent),
                    "validation_log_loss": scored[exponent][0],
                    "validation_roc_auc": scored[exponent][1],
                    "best_for_specification": exponent == winner,
                }
            )
    specification = min(best, key=lambda s: best[s][1])
    exponent, _, p_valid, bracketed = best[specification]
    other = next(s for s in SPECIFICATIONS if s != specification)
    crash_losses = _crash_losses(y_valid, p_valid)
    specification_margin = _margin(_crash_losses(y_valid, best[other][2]), crash_losses)
    town = rec.zones[inner_valid] == "through_town"
    average = zone_average_predictions(rec, inner_train, inner_valid, provinces)
    town_model = _log_loss(y_valid[town], p_valid[town]) if town.any() else np.nan
    town_average = _log_loss(y_valid[town], average[town]) if town.any() else np.nan
    through_town = "average" if town.any() and town_average <= town_model else "model"
    town_losses = {
        "model": crash_losses[town],
        "average": _crash_losses(y_valid[town], average[town]),
    }
    rejected_town = "model" if through_town == "average" else "average"
    through_town_margin = _margin(town_losses[rejected_town], town_losses[through_town])
    first_train = int(rec.years[inner_train].min())
    choice = Choice(
        specification=specification,
        c=penalty(exponent),
        through_town=through_town,
        provinces=provinces,
        train_years=(first_train, int(validation_years[0]) - 1),
        validation_years=(int(validation_years[0]), int(validation_years[-1])),
        c_bracketed=bool(bracketed),
    )
    grid = pd.DataFrame(grid)
    grid["chosen"] = (grid.specification == specification) & grid.best_for_specification
    summary = {
        "through_town_validation_crashes": int(town.sum()),
        "through_town_validation_fatal": int(y_valid[town].sum()),
        "through_town_log_loss_model": town_model,
        "through_town_log_loss_average": town_average,
        "validation_crashes": int(inner_valid.sum()),
        "specification_margin_low": specification_margin[0],
        "specification_margin_high": specification_margin[1],
        "through_town_margin_low": through_town_margin[0],
        "through_town_margin_high": through_town_margin[1],
    }
    return choice, grid.assign(**{k: v for k, v in summary.items()}), crash_losses


def at_weak_limit(grid: pd.DataFrame, specification: str) -> bool:
    """The best penalty of a specification is the weakest the grid allows (C_LIMITS) and the
    validation loss had stopped changing there (by less than FLAT_LOSS over the last
    half-decade): the best model is, in effect, the unpenalised one, which no finite grid can
    bracket."""
    part = grid[grid.specification == specification].sort_values("c")
    best = part[part.best_for_specification]
    return bool(
        float(best.c.iloc[0]) == float(part.c.max()) >= C_LIMITS[1] * (1 - 1e-9)
        and abs(float(part.validation_log_loss.iloc[-1] - part.validation_log_loss.iloc[-2]))
        < FLAT_LOSS
    )


FLAT_LOSS = 1e-5


def choice_row(choice: Choice, grid: pd.DataFrame, label: str) -> dict[str, object]:
    """One row of ``sev_choices``: what was chosen for a fit, on which years, and why."""
    best = grid[grid.best_for_specification].set_index("specification")
    tried = grid[grid.specification == choice.specification].c
    return {
        "fit": label,
        "train_years": f"{choice.train_years[0]}-{choice.train_years[1]}",
        "validation_years": f"{choice.validation_years[0]}-{choice.validation_years[1]}",
        "specification": choice.specification,
        "c": choice.c,
        "c_bracketed": choice.c_bracketed,
        "c_at_weak_limit": at_weak_limit(grid, choice.specification),
        "c_lowest_tried": float(tried.min()),
        "c_highest_tried": float(tried.max()),
        **{
            f"validation_log_loss_{spec}": float(best.loc[spec, "validation_log_loss"])
            for spec in SPECIFICATIONS
        },
        **{f"c_best_{spec}": float(best.loc[spec, "c"]) for spec in SPECIFICATIONS},
        **{
            f"c_bracketed_{spec}": bool(
                grid[grid.specification == spec].c.min()
                < best.loc[spec, "c"]
                < grid[grid.specification == spec].c.max()
            )
            for spec in SPECIFICATIONS
        },
        "through_town": choice.through_town,
        "provinces": choice.provinces,
        **{
            column: float(grid[column].iloc[0])
            for column in (
                "validation_log_loss_with_provinces",
                "validation_log_loss_without_provinces",
            )
            if column in grid
        },
        **{
            column: grid[column].iloc[0]
            for column in (
                "through_town_validation_crashes",
                "through_town_validation_fatal",
                "through_town_log_loss_model",
                "through_town_log_loss_average",
                "validation_crashes",
            )
        },
        # How far each chosen option beat the rejected one on the validation crashes: the 95%
        # interval of the rejected option's mean log loss minus the chosen one's (:func:`_margin`).
        **{
            f"{name}_margin_{end}": float(grid[f"{name}_margin_{end}"].iloc[0])
            if f"{name}_margin_{end}" in grid
            else np.nan
            for name in ("specification", "through_town", "provinces")
            for end in ("low", "high")
        },
    }


def fit_chosen(rec: Records, choice: Choice, train: np.ndarray) -> Fitted:
    columns, x = rec.design(choice.specification, choice.provinces)
    return fit_logistic(x[train], rec.y[train], choice.c, columns)


def predict_chosen(
    rec: Records,
    choice: Choice,
    train: np.ndarray,
    test: np.ndarray,
    fitted: Fitted | None = None,
) -> np.ndarray:
    """The prediction for each test crash, fitted on ``train`` with ``choice`` (or ``fitted``, the
    same fit made already): the model's estimate, or on roads through towns the training average if
    the choice says so."""
    _, x = rec.design(choice.specification, choice.provinces)
    fitted = fitted or fit_chosen(rec, choice, train)
    p = expit(x[test] @ fitted.coef)
    if choice.through_town == "average":
        town = rec.zones[test] == "through_town"
        p[town] = zone_average_predictions(rec, train, test, choice.provinces)[town]
    return p


# --------------------------------------------------------------------------- evaluation

# The test years. The first has six years of crashes before it; the last is the file's last, which
# nested_rolling checks.
ROLLING_TEST_YEARS: tuple[int, ...] = tuple(range(2016, 2024))
# The benchmark table: fatal shares by road and crash type. A second
# table also splits by whether a heavy vehicle was involved, which the model associates with about
# twice the fatal share. That input was picked after results on every year had been seen: the
# table shows how much of the model's lead a single further column takes.
TABLE_KEYS = ("road", "crash_type")
HEAVY_TABLE_KEYS = (*TABLE_KEYS, "heavy_vehicle")


def _trees(seed: int = SEED):
    """Gradient-boosted trees on the model's inputs, with fixed settings. Each fit stops
    adding rounds, at most 250, once ten in a row bring no gain on a random tenth of its training
    crashes: scikit-learn's default for this many crashes, written out here."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder

    categorical = ["road", "province", *CATEGORICAL]
    prep = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical,
            ),
            ("num", "passthrough", list(USERS)),
        ]
    )
    model = HistGradientBoostingClassifier(
        categorical_features=[True] * len(categorical) + [False] * len(USERS),
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        max_iter=250,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=seed,
    )
    return Pipeline([("prep", prep), ("model", model)])


def _table(
    train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame, keys: tuple[str, ...] = TABLE_KEYS
) -> np.ndarray:
    """The fatal share of the training crashes in each cell of ``keys``, shrunk towards the
    overall share as if each cell held 20 more crashes at that share."""
    prior = y.mean()
    grouped = train[list(keys)].assign(y=y).groupby(list(keys)).y
    rates = grouped.agg(["sum", "size"])
    rates["rate"] = (rates["sum"] + 20 * prior) / (rates["size"] + 20)
    merged = test[list(keys)].merge(rates.rate.reset_index(), on=list(keys), how="left")
    return merged.rate.fillna(prior).to_numpy()


@dataclass(frozen=True)
class Nested:
    predictions: pd.DataFrame  # one row per test crash, one column per estimator
    choices: pd.DataFrame  # sev_choices: one row per test year
    # The crashes left out for their owner field, scored by the same yearly fits under each rule
    # of ``LEFT_OUT_NETWORKS`` (the ``network`` column): their network read from the road's name
    # (:func:`road_of_left_out_by_name`), or all on the regional network.
    left_out: pd.DataFrame = field(default_factory=pd.DataFrame)


def _test_frame(rec: Records, test: np.ndarray, year: int) -> dict[str, object]:
    return {
        "cat_crash_id": rec.frame.cat_crash_id[test].to_numpy(),
        "year": year,
        "road": rec.scenarios.road[test].to_numpy(),
        "zone": rec.zones[test],
        "province": rec.scenarios.province[test].astype(str).to_numpy(),
        "barcelona_city": (rec.frame.municipality[test] == "Barcelona").to_numpy(),
        "fatal": rec.y[test],
    }


def nested_rolling(rec: Records | None = None, comparators: bool = True) -> Nested:
    """Each year 2016-2023 predicted from the years before it, every choice nested.

    For test year ``t`` the penalty, the specification, the through-town rule and the province
    intercepts are chosen by :func:`select` on the years before ``t`` (fit on all but the last
    two, score those two), the model is refitted on all years before ``t`` and predicts ``t``.
    The table of fatal shares by road and crash type is fitted on the same years. With
    ``comparators``, also the table that splits by heavy vehicle as well, gradient-boosted trees
    on the same inputs and years (fixed settings; at most 250 rounds, stopped early on a
    random tenth of each year's training crashes), the model chosen by the same rule without the
    option of province intercepts, and the crashes left out for their owner field, scored by each
    year's fit under each rule of ``LEFT_OUT_NETWORKS`` for placing them on a network."""
    rec = rec or records()
    if rec.years.max() != ROLLING_TEST_YEARS[-1]:
        raise ValueError(
            f"the crashes run to {rec.years.max()}, the test years to {ROLLING_TEST_YEARS[-1]}"
        )
    lefts = (
        {
            label: records_keeping(network=rule, only_left_out=True)
            for label, rule in LEFT_OUT_NETWORKS.items()
        }
        if comparators
        else {}
    )
    pieces, choices, left_pieces = [], [], []
    for year in ROLLING_TEST_YEARS:
        train, test = rec.years < year, rec.years == year
        choice, grid, without_provinces = select_with_alternative(rec, train, label=str(year))
        choices.append(choice_row(choice, grid, str(year)) | {"test_year": year})
        fitted = fit_chosen(rec, choice, train)
        frame = _test_frame(rec, test, year) | {
            "model": predict_chosen(rec, choice, train, test, fitted),
            "road_x_crash_table": _table(rec.scenarios[train], rec.y[train], rec.scenarios[test]),
        }
        if comparators:
            frame["road_x_crash_x_heavy_table"] = _table(
                rec.scenarios[train], rec.y[train], rec.scenarios[test], HEAVY_TABLE_KEYS
            )
            trees = _trees().fit(rec.scenarios[train], rec.y[train])
            frame["boosted_trees"] = trees.predict_proba(rec.scenarios[test])[:, 1]
            frame["model_without_province_option"] = predict_chosen(
                rec, without_provinces, train, test
            )
            for label, left in lefts.items():
                scored = left.years == year
                left_pieces.append(
                    pd.DataFrame(
                        _test_frame(left, scored, year)
                        | {
                            "model": expit(
                                design_matrix(left.scenarios[scored], fitted.columns) @ fitted.coef
                            ),
                            "network": label,
                        }
                    )
                )
        pieces.append(pd.DataFrame(frame))
    return Nested(
        predictions=pd.concat(pieces, ignore_index=True),
        choices=pd.DataFrame(choices),
        left_out=pd.concat(left_pieces, ignore_index=True) if left_pieces else pd.DataFrame(),
    )


# --------------------------------------------------------------------------- final model


def geography(rec: Records | None = None) -> pd.DataFrame:
    """How the model and the road x crash-type table hold in places they were not
    fitted on: each demarcation predicted from the other three, and Barcelona city's urban
    streets predicted from the urban streets of the rest of Catalonia (all years). Every choice
    is made by :func:`select` on the training crashes alone, and every test here is fitted
    without province intercepts: a demarcation left out has none to learn. Barcelona city's
    streets could have one, from the rest of the province; the test of the whole city in
    :func:`severity_tests.held_out_tests` keeps it."""
    from dgt_stats.metrics import scores, wilson

    rec = rec or records()
    urban = rec.zones == "urban"
    city = (rec.frame.municipality == "Barcelona").to_numpy()
    rows = [
        (f"{name} from the other demarcations", ~test, test)
        for name, test in (
            (name, (rec.frame.demarcation == name).to_numpy())
            for name in sorted(rec.frame.demarcation.unique())
        )
    ]
    rows.append(
        ("Barcelona city's urban streets from the rest of Catalonia's", urban & ~city, urban & city)
    )
    out = []
    for label, train, test in rows:
        choice, _ = select(rec, train, provinces=False, label=label)
        predictions = {
            "model": predict_chosen(rec, choice, train, test),
            "road_x_crash_table": _table(rec.scenarios[train], rec.y[train], rec.scenarios[test]),
        }
        low, high = wilson(rec.y[test].sum(), test.sum())
        for name, p in predictions.items():
            out.append(
                {"test": label, "estimator": name}
                | scores(rec.y[test], p)
                | {
                    "observed_low": low,
                    "observed_high": high,
                    "specification": choice.specification,
                    "c": choice.c,
                    "through_town": choice.through_town,
                }
            )
    return pd.DataFrame(out)


def final_choice(rec: Records | None = None) -> tuple[Choice, pd.DataFrame]:
    """The published model's choices, by the rule of every test year: :func:`select` on all the
    crashes, so the last two years validate a fit on the years before them."""
    rec = rec or records()
    return select(rec, np.ones(len(rec.y), dtype=bool), label="published model")


def final_fit(choice: Choice, rec: Records | None = None) -> tuple[Fitted, np.ndarray]:
    """The model on every crash, and the training design matrix."""
    rec = rec or records()
    columns, x = rec.design(choice.specification, choice.provinces)
    return fit_logistic(x, rec.y, choice.c, columns), x


def bootstrap_draws(
    x: np.ndarray, y: np.ndarray, c: float, columns: list[str], n_boot: int = N_BOOTSTRAP
) -> np.ndarray:
    """Coefficients refitted on crashes resampled with replacement, one row per draw."""
    rng = np.random.default_rng(SEED)
    draws = np.empty((n_boot, x.shape[1]))
    for b in range(n_boot):
        index = rng.integers(0, len(y), len(y))
        draws[b] = fit_logistic(x[index], y[index], c, columns).coef
    return draws


def prediction_interval(
    x: np.ndarray, coef: np.ndarray, covariance: np.ndarray, z: float = 1.959964
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point prediction and 95% interval: logit +- z * sqrt(x' V x), mapped to probabilities."""
    logit = x @ coef
    se = np.sqrt(np.einsum("ij,jk,ik->i", x, covariance, x))
    return expit(logit), expit(logit - z * se), expit(logit + z * se)


def scenario_frame(scenario: dict[str, object]) -> pd.DataFrame:
    """One scenario as a one-row frame; an unknown road or input level is an error, never silently
    the reference level."""
    if str(scenario["road"]) not in ROADS:
        raise ValueError(f"unknown road: {scenario['road']}")
    if str(scenario["province"]) not in PROVINCES:
        raise ValueError(f"unknown province: {scenario['province']}")
    for name, levels in CATEGORICAL.items():
        if str(scenario[name]) not in levels:
            raise ValueError(f"unknown {name}: {scenario[name]}")
    row = {name: scenario[name] for name in ("road", "province", *CATEGORICAL)}
    row |= {user: int(bool(scenario.get(user))) for user in USERS}
    return pd.DataFrame([row])


# --------------------------------------------------------------------------- findings

# The reference crash: a front-side collision between two cars or vans on a regional conventional
# road, between junctions, at 10:00-13:59 in daylight and fine weather on a dry surface, with no
# posted limit recorded. The model puts collisions of this kind too low (:func:`nearest_crashes`),
# which raises the ratios to the reference. The urban street's lies below that of the recorded
# shares all the same, within chance: the model puts that crash too low by a larger factor.
# :func:`sensitivity` refits the model with terms for the reference's kind of collision.
REFERENCE_SCENARIO: dict[str, object] = {
    "road": "conventional_regional",
    "province": REFERENCE_PROVINCE,
    "crash_type": "side_impact",
    "lighting": "day",
    "weather": "fine",
    "surface": "dry",
    "junction": "section",
    "speed_limit": "not_recorded",
    "hour": "10-13",
    "units": "2",
    "light_vehicle": 1,
}
URBAN_REFERENCE: dict[str, object] = REFERENCE_SCENARIO | {"road": "urban_street"}
# The base of the rows that average over the crashes a model was fitted on instead of starting
# from a reference crash.
AVERAGE_BASE = "every fitted crash"
# The bases of the same average within one kind of road, in ``sev_contrasts``.
AVERAGE_ZONE_BASES = {
    "urban": f"{AVERAGE_BASE} on urban streets",
    "through_town": f"{AVERAGE_BASE} on roads through towns",
    "interurban": f"{AVERAGE_BASE} on interurban roads",
}
# The changes of the interurban reference crash that the model page quotes, as (input, level). None
# is a change of the light or of the hour, some of which pair conditions that do not occur together
# (:func:`_variants`), or one to heavy rain, which would rest on a single crash recorded in the
# reference's light and hours.
WORKED_EXAMPLES: tuple[tuple[str, str], ...] = (
    ("users", "heavy_vehicle"),
    ("crash_type", "run_off_road"),
    ("crash_type", "pedestrian_struck"),
    ("crash_type", "head_on"),
    ("junction", "junction"),
    ("speed_limit", "40_50"),
    ("road", "urban_street"),
)
# What a change of the reference crash brings with it: a pedestrian struck involves a pedestrian;
# most run-offs, collisions with an object and falls in the records involve one vehicle; and the
# road is wet in rain and in hail or snow. A change of the light brings no change of the hour with
# it, nor one of the hour a change of the light (:func:`_variants`).
IMPLIED: dict[tuple[str, str], dict[str, object]] = {
    ("crash_type", "pedestrian_struck"): {"pedestrian": 1},
    ("crash_type", "run_off_road"): {"units": "1"},
    ("crash_type", "fixed_object"): {"units": "1"},
    ("crash_type", "fall"): {"units": "1"},
    ("weather", "light_rain"): {"surface": "wet"},
    ("weather", "heavy_rain_snow"): {"surface": "wet"},
}


def _variants(base: dict[str, object]) -> list[tuple[str, str, dict[str, object]]]:
    """``base`` with one circumstance changed at a time, and with it what the change implies
    (``IMPLIED``). The light and the hour are changed one without the other, so the rows for dawn
    or dusk, for night and for 22:00-05:59 pair conditions that do not occur together, such as
    night at 10:00-13:59. They show what a term of the model does to the estimate, not a crash that
    can happen; no page quotes one (``WORKED_EXAMPLES``).

    The road users enter as flags whose terms add up. On urban streets the records reject that for
    heavy vehicles: with a pedestrian, cyclist, moped or motorcycle involved, a heavy vehicle goes
    with a higher fatal share than the terms add up to (:func:`additivity`). A road-user row from
    an urban base, such as a truck added to a collision between two cars, would carry the average
    of unlike urban crashes to one kind of them, so none is written."""
    out = []
    zone = ROADS[str(base["road"])][1]
    for road, (_, road_zone) in ROADS.items():
        if road == base["road"]:
            continue
        if zone == "urban" and road_zone == "interurban":
            continue
        out.append(("road", road, base | {"road": road}))
    for province in PROVINCES:
        if province != base["province"]:
            out.append(("province", province, base | {"province": province}))
    for name, levels in CATEGORICAL.items():
        for level in levels:
            if level == base[name] or name == "units":
                continue
            out.append((name, level, base | {name: level} | IMPLIED.get((name, level), {})))
    for user in USERS:
        if user == "light_vehicle" or zone == "urban":
            continue
        out.append(("users", user, base | {user: 1}))
    return out


def _support(
    scenarios: pd.DataFrame, base: dict[str, object], name: str, level: str
) -> tuple[int, int]:
    """How many recorded crashes have the changed level of a row of :func:`scenario_contrasts` (on
    the changed road, or in the base's zone), and how many of them also share the base's lighting
    and time of day, the two inputs that only some combinations allow; where the row changes one
    of these, they share the other. Their crash type, number of vehicles and road users may differ
    from the row's; :func:`nearest_crashes` matches those."""
    zones = zone_of(scenarios.road).to_numpy()
    if name == "road":
        with_level = (scenarios.road == level).to_numpy()
    else:
        in_zone = zones == ROADS[str(base["road"])][1]
        column = level if name == "users" else name
        value = 1 if name == "users" else level
        with_level = in_zone & (scenarios[column].astype(str).to_numpy() == str(value))
    like = with_level.copy()
    for held in ("lighting", "hour"):
        if name != held:
            like &= scenarios[held].astype(str).to_numpy() == str(base[held])
    return int(with_level.sum()), int(like.sum())


def scenario_contrasts(
    fitted: Fitted,
    covariance: np.ndarray,
    base: dict[str, object],
    scenarios: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Predicted fatal share of ``base`` and of each change of it (:func:`_variants`), and the
    ratio of the two, with the intervals of :func:`prediction_interval` and :func:`contrast`;
    given the fitted crashes' ``scenarios``, also how many of them have each changed level
    (:func:`_support`). Every row is the regression's estimate, that of a road through a town too,
    even where the published model gives such crashes the average of their province. Associations
    between modelled scenarios, not effects."""
    variants = _variants(base)
    frames = [scenario_frame(base)] + [scenario_frame(s) for _, _, s in variants]
    x = design_matrix(pd.concat(frames, ignore_index=True), fitted.columns)
    point, low, high = prediction_interval(x, fitted.coef, covariance)
    rows = []
    for i, (name, level, _) in enumerate(variants, start=1):
        compared = contrast(x[i], x[0], fitted.coef, covariance)
        rows.append(
            {
                "input": name,
                "level": level,
                "probability": point[i],
                "probability_low": low[i],
                "probability_high": high[i],
                "base_probability": point[0],
                "base_probability_low": low[0],
                "base_probability_high": high[0],
                "ratio": compared["ratio"],
                "ratio_low": compared["ratio_low"],
                "ratio_high": compared["ratio_high"],
            }
        )
        if scenarios is not None:
            with_level, like = _support(scenarios, base, name, level)
            rows[-1] |= {"crashes_with_level": with_level, "crashes_like_scenario": like}
    return pd.DataFrame(rows)


def standardised_contrast(
    fitted: Fitted, covariance: np.ndarray, scenarios: pd.DataFrame, user: str
) -> dict[str, float]:
    """The model's estimates averaged over the recorded crashes with ``user`` involved and without,
    every other input as recorded, and the ratio of the two averages with a 95% interval from the
    delta method on the coefficient covariance. An average of associations over the crashes as
    recorded, not the effect of adding or removing a vehicle. Every crash enters at the
    regression's estimate, those on roads through towns too, even where the published model gives
    them the provincial average of such roads."""
    x1 = design_matrix(scenarios.assign(**{user: 1}), fitted.columns)
    x0 = design_matrix(scenarios.assign(**{user: 0}), fitted.columns)
    p1, p0 = expit(x1 @ fitted.coef), expit(x0 @ fitted.coef)
    ratio = float(p1.mean() / p0.mean())
    gradient = (p1 * (1 - p1)) @ x1 / p1.sum() - (p0 * (1 - p0)) @ x0 / p0.sum()  # of log ratio
    se = float(np.sqrt(gradient @ covariance @ gradient))
    z = 1.959964
    return {
        "probability": float(p1.mean()),
        "base_probability": float(p0.mean()),
        "ratio": ratio,
        "ratio_low": float(np.exp(np.log(ratio) - z * se)),
        "ratio_high": float(np.exp(np.log(ratio) + z * se)),
        "crashes_with_level": int((scenarios[user] == 1).sum()),
    }


def interval_coverage(rec: Records, fitted: Fitted, n_sets: int = 300) -> pd.DataFrame:
    """How often the intervals of the reference crash and the worked examples hold the model's own
    values: ``n_sets`` sets of outcomes are drawn from ``fitted``'s chances for the recorded
    crashes, the model is refitted to each with the same penalty, and each interval is built as the
    published one, with the sandwich covariance in place of the bootstrap's to save time.

    The penalty pulls the refitted terms towards zero, so an interval centred on them can hold the
    value the outcomes were drawn from less often than 95% where the terms are large and rest on few
    deaths. The outcomes are drawn from the shrunken model: were the true terms further from zero,
    the intervals would hold them less often still."""
    x = design_matrix(rec.scenarios, fitted.columns)
    chance = expit(x @ fitted.coef)
    shrinkage = np.diag(1 / (fitted.c * column_scales(fitted.columns) ** 2))
    examples = [("reference", "reference"), *WORKED_EXAMPLES]

    def rows(fit: Fitted, covariance: np.ndarray) -> pd.DataFrame:
        out = scenario_contrasts(fit, covariance, REFERENCE_SCENARIO).set_index(["input", "level"])
        base = out.iloc[0]
        shares = ["probability", "probability_low", "probability_high"]
        out.loc[examples[0], shares] = base[[f"base_{name}" for name in shares]].to_numpy()
        return out.loc[examples]

    truth = rows(fitted, np.zeros_like(shrinkage))
    rng = np.random.default_rng(SEED)
    held, shift = np.zeros((len(examples), 2)), np.zeros(len(examples))
    for _ in range(n_sets):
        drawn = (rng.random(len(chance)) < chance).astype(int)
        refit = fit_logistic(x, drawn, fitted.c, fitted.columns)
        p = expit(x @ refit.coef)
        information = (x * (p * (1 - p))[:, None]).T @ x
        inverse = np.linalg.inv(information + shrinkage)
        found = rows(refit, inverse @ information @ inverse)
        for j, name in enumerate(("probability", "ratio")):
            low, high = found[f"{name}_low"], found[f"{name}_high"]
            held[:, j] += low.le(truth[name]) & truth[name].le(high)
        shift += np.log((found.ratio / truth.ratio).to_numpy(dtype=float))
    out = pd.DataFrame(examples, columns=["input", "level"])
    changed = out.input.ne("reference").to_numpy()
    out["simulated_sets"] = n_sets
    out["probability_coverage"] = held[:, 0] / n_sets
    out["ratio_coverage"] = np.where(changed, held[:, 1] / n_sets, np.nan)
    out["ratio"] = np.where(changed, truth.ratio.to_numpy(dtype=float), np.nan)
    out["mean_refitted_ratio"] = out.ratio * np.exp(shift / n_sets)
    return out


# The inputs that make a recorded crash one of the kind a scenario describes, besides its zone.
KIND_OF_CRASH = ("crash_type", "junction", "units", *USERS)


def nearest_crashes(rec: Records, estimates: np.ndarray) -> pd.DataFrame:
    """The recorded crashes nearest the interurban reference crash and each worked example, beside
    the model's mean estimate (``estimates``, one per crash of ``rec``) for the same crashes.

    Nearest means the same zone, crash type, position at a junction, number of vehicles and road
    users, and the changed level where it is none of these, such as a posted limit. The road, the
    province, the light, the weather, the surface and the hour are as recorded: with all of them
    held too, two crashes would be left for the reference and none for a pedestrian struck. A model
    mean outside the 95% interval of the recorded share says that the model puts that kind of crash
    too high or too low."""
    from dgt_stats.metrics import wilson

    scenarios = {(name, level): s for name, level, s in _variants(REFERENCE_SCENARIO)}
    crashes = {("reference", "reference"): REFERENCE_SCENARIO}
    crashes |= {example: scenarios[example] for example in WORKED_EXAMPLES}
    rows = []
    for (name, level), scenario in crashes.items():
        wanted = scenario_frame(scenario).iloc[0]
        changed = [name] if name in rec.scenarios and name not in KIND_OF_CRASH else []
        like = rec.zones == ROADS[str(scenario["road"])][1]
        for column in (*KIND_OF_CRASH, *changed):
            like &= rec.scenarios[column].astype(str).to_numpy() == str(wanted[column])
        n, k = int(like.sum()), int(rec.y[like].sum())
        low, high = wilson(k, n)
        rows.append(
            {
                "input": name,
                "level": level,
                "crashes": n,
                "fatal": k,
                "fatal_share": k / n,
                "fatal_share_low": low,
                "fatal_share_high": high,
                "model_mean": float(estimates[like].mean()),
            }
        )
    return pd.DataFrame(rows)


# Fitted without a penalty for the likelihood-ratio test of :func:`additivity`: at this C the
# penalty no longer changes the log-likelihood to the precision shown.
UNPENALISED_C = 1e6


def additivity(choice: Choice, rec: Records | None = None) -> pd.DataFrame:
    """Whether a heavy vehicle's term adds to the other road users' terms as the model assumes.

    For each zone, the fatal share of crashes with and without a heavy vehicle: among those with a
    pedestrian, cyclist, moped or motorcycle involved, and among those without, the crashes of one
    vehicle apart from those of two or more, which on urban streets are fatal less often. And the
    likelihood-ratio test of one term for a heavy vehicle together with such a road user in that
    zone, added to the published design, both fits without a penalty."""
    from scipy import stats

    from dgt_stats.metrics import share_ratio, wilson

    rec = rec or records()
    columns, x = rec.design(choice.specification, choice.provinces)
    vulnerable = _involved(rec.scenarios, *VULNERABLE_USERS)
    heavy = _involved(rec.scenarios, "heavy_vehicle")
    alone = rec.scenarios.units.astype(str).to_numpy() == "1"
    groups = [
        (True, "any", vulnerable),
        (False, "one", ~vulnerable & alone),
        (False, "two or more", ~vulnerable & ~alone),
    ]

    def log_likelihood(extra: list[str]) -> float:
        design = np.hstack([x, design_matrix(rec.scenarios, extra)]) if extra else x
        fitted = fit_logistic(design, rec.y, UNPENALISED_C, columns + extra)
        p = np.clip(expit(design @ fitted.coef), 1e-15, 1 - 1e-15)
        return float(np.sum(rec.y * np.log(p) + (1 - rec.y) * np.log(1 - p)))

    baseline = log_likelihood([])
    rows = []
    for zone in DEVIATION_ZONES:
        statistic = 2 * (log_likelihood([f"{zone}:{HEAVY_WITH_VULNERABLE}"]) - baseline)
        for with_vulnerable, units, crashes in groups:
            group = (rec.zones == zone) & crashes
            row: dict[str, object] = {
                "zone": zone,
                "vulnerable_user": with_vulnerable,
                "units": units,
            }
            counts = []
            for name, part in (("with", group & heavy), ("without", group & ~heavy)):
                n, k = int(part.sum()), int(rec.y[part].sum())
                low, high = wilson(k, n)
                counts += [k, n]
                row |= {
                    f"crashes_{name}_heavy_vehicle": n,
                    f"fatal_{name}_heavy_vehicle": k,
                    f"share_{name}_heavy_vehicle": k / n,
                    f"share_{name}_heavy_vehicle_low": low,
                    f"share_{name}_heavy_vehicle_high": high,
                }
            ratio, ratio_low, ratio_high = share_ratio(*counts)
            rows.append(
                row
                | {
                    "ratio": ratio,
                    "ratio_low": ratio_low,
                    "ratio_high": ratio_high,
                    "likelihood_ratio": statistic,
                    "p_value": float(stats.chi2.sf(statistic, 1)),
                }
            )
    return pd.DataFrame(rows)


def average_contrast(
    fitted: Fitted, covariance: np.ndarray, scenarios: pd.DataFrame, user: str = "heavy_vehicle"
) -> dict[str, object]:
    """:func:`standardised_contrast` as a row of the contrast tables."""
    return {"base": AVERAGE_BASE, "input": "users", "level": user} | standardised_contrast(
        fitted, covariance, scenarios, user
    )


def average_contrasts(fitted: Fitted, covariance: np.ndarray, rec: Records) -> pd.DataFrame:
    """A heavy vehicle's :func:`average_contrast` over every fitted crash, and over those on each
    kind of road, where the model's terms may differ."""
    rows = [average_contrast(fitted, covariance, rec.scenarios)]
    for zone, base in AVERAGE_ZONE_BASES.items():
        within = rec.scenarios[rec.zones == zone]
        rows.append(average_contrast(fitted, covariance, within) | {"base": base})
    return pd.DataFrame(rows)


# The variants of :func:`sensitivity`, as the ``variant`` column of ``sev_sensitivity`` names them,
# beside the ways of keeping the crashes left out (``LEFT_OUT_HANDLINGS``).
PUBLISHED = "published"
WITH_HEAVY_AND_VULNERABLE = "with a term for a heavy vehicle together with a vulnerable road user"
WITH_FRONT_SIDE_CARS = (
    "with a term for a front-side collision between two cars or vans on an interurban road"
)
WITH_FRONT_SIDE_VEHICLES = (
    "with terms for a front-side collision between two vehicles on an interurban road, with no "
    "pedestrian or rider, and for a heavy vehicle in it"
)
WITHOUT_SURFACE_AND_LIGHTING = "without road surface and lighting"
OTHER_SPECIFICATION = "the other specification at its own best penalty"
UNRELIABLE_INPUTS = ("surface", "lighting")


def sensitivity(choice: Choice, other_c: float, rec: Records | None = None) -> pd.DataFrame:
    """The contrasts from the interurban reference crash, and a heavy vehicle's averaged over the
    crashes fitted, when one choice is made otherwise. Each model is refitted on every year with
    the published penalty: with the crashes left out for their owner field kept in each of the
    ways of ``LEFT_OUT_HANDLINGS``; with a term for a heavy vehicle together with a pedestrian,
    cyclist, moped or motorcycle in each zone (:func:`additivity`); with terms, written in two
    ways, for the reference crash's kind of collision, which the published form puts too low
    (:func:`nearest_crashes`); without the two inputs that the file codes unreliably
    (:func:`condition_coding`); and in the other specification, at its own best penalty ``other_c``
    on the published validation years. Point estimates, beside the published model's.

    No term is added to the published model: each was found on every year, the test years
    included."""
    rec = rec or records()
    other = next(s for s in SPECIFICATIONS if s != choice.specification)
    columns = choice.columns
    unreliable = tuple(f"{name}=" for name in UNRELIABLE_INPUTS)
    refits: dict[str, tuple[Records, list[str]]] = {
        PUBLISHED: (rec, columns),
        **{
            label: (records_keeping(keep, network), columns)
            for label, (keep, network) in LEFT_OUT_HANDLINGS.items()
        },
        WITH_HEAVY_AND_VULNERABLE: (
            rec,
            columns + [f"{zone}:{HEAVY_WITH_VULNERABLE}" for zone in DEVIATION_ZONES],
        ),
        WITH_FRONT_SIDE_CARS: (rec, columns + [f"interurban:{FRONT_SIDE_CARS}"]),
        WITH_FRONT_SIDE_VEHICLES: (
            rec,
            columns + [f"interurban:{FRONT_SIDE_VEHICLES}", f"interurban:{FRONT_SIDE_WITH_HEAVY}"],
        ),
        WITHOUT_SURFACE_AND_LIGHTING: (
            rec,
            [col for col in columns if not col.split(":", 1)[-1].startswith(unreliable)],
        ),
        OTHER_SPECIFICATION: (rec, specification_columns(other, choice.provinces)),
    }
    tables = []
    for label, (records_, design) in refits.items():
        alternative = label == OTHER_SPECIFICATION
        c = other_c if alternative else choice.c
        fitted = fit_logistic(design_matrix(records_.scenarios, design), records_.y, c, design)
        no_covariance = np.zeros((len(design), len(design)))
        table = scenario_contrasts(fitted, no_covariance, REFERENCE_SCENARIO)
        if label == WITHOUT_SURFACE_AND_LIGHTING:  # which says nothing of either
            table = table[~table.input.isin(UNRELIABLE_INPUTS)]
        average = average_contrast(fitted, no_covariance, records_.scenarios)
        table = pd.concat(
            [table.assign(base="interurban"), pd.DataFrame([average])], ignore_index=True
        )
        tables.append(
            table[["base", "input", "level", "probability", "base_probability", "ratio"]].assign(
                variant=label,
                specification=other if alternative else choice.specification,
                c=c,
                crashes=len(records_.y),
                fatal=int(records_.y.sum()),
            )
        )
    out = pd.concat(tables, ignore_index=True)
    first = ["variant", "specification", "c", "crashes", "fatal"]
    return out[first + [col for col in out.columns if col not in first]]


def stability(choice: Choice, rec: Records | None = None) -> pd.DataFrame:
    """Key contrasts, and a heavy vehicle's averaged over the crashes fitted, from models fitted
    separately on two periods, the halves of the file's years, and on two areas, with the published
    model's specification and penalty. A province's row compares it with the base's province, so a
    subset without crashes of both, as each of the two areas is, has none. Each row has the number
    of the subset's crashes with its level: where they are few, the penalty holds the ratio near 1
    and its interval is narrow."""
    rec = rec or records()
    years, y, frame = rec.years, rec.y, rec.frame
    first, last = years.min(), years.max()
    middle = (first + last) // 2
    columns, x = rec.design(choice.specification, choice.provinces)
    c = choice.c
    splits = {
        f"{first}-{middle}": years <= middle,
        f"{middle + 1}-{last}": years > middle,
        "Barcelona province": (frame.demarcation == "Barcelona").to_numpy(),
        "Girona, Lleida, Tarragona": (frame.demarcation != "Barcelona").to_numpy(),
    }
    rows = []
    for label, mask in splits.items():
        fitted = fit_logistic(x[mask], y[mask], c, columns)
        draws = bootstrap_draws(x[mask], y[mask], c, columns, n_boot=N_BOOTSTRAP_STABILITY)
        covariance = np.cov(draws, rowvar=False)
        fitted_provinces = set(rec.scenarios.province[mask])
        for base_name, base in (("interurban", REFERENCE_SCENARIO), ("urban", URBAN_REFERENCE)):
            table = scenario_contrasts(fitted, covariance, base, rec.scenarios[mask])
            table = table.drop(columns="crashes_like_scenario")
            absent = [
                name == "province" and not {level, base["province"]} <= fitted_provinces
                for name, level in zip(table.input, table.level)
            ]
            table = table[~np.array(absent)].reset_index(drop=True)
            table.insert(0, "base", base_name)
            rows.append(table.assign(subset=label, crashes=int(mask.sum())))
        average = average_contrast(fitted, covariance, rec.scenarios[mask])
        rows.append(pd.DataFrame([average]).assign(subset=label, crashes=int(mask.sum())))
    out = pd.concat(rows, ignore_index=True)
    return out[["subset", *[col for col in out.columns if col != "subset"]]]


# --------------------------------------------------------------------------- road-type coding

# The road types the file codes as such almost only in 2013-2015, and what it codes them as in
# the other years.
CODED_ONLY_SOME_YEARS = {
    "Autopista": "Carretera convencional",
    "Autovia": "Carretera convencional",
}


def road_levels(rec: Records | None = None) -> pd.DataFrame:
    """The fitted crashes and fatal crashes by road level and year."""
    rec = rec or records()
    frame = pd.DataFrame({"road": rec.scenarios.road.to_numpy(), "year": rec.years, "fatal": rec.y})
    out = frame.groupby(["road", "year"]).fatal.agg(crashes="size", fatal="sum").reset_index()
    return out.astype({"crashes": int, "fatal": int})


def road_of_as_other_years(frame: pd.DataFrame) -> pd.Series:
    """:func:`road_of` with every crash the file codes as on a motorway or dual carriageway read as
    on a conventional road, the file's coding outside 2013-2015: such a crash then counts under
    the conventional road of its owner network, or among ``EXCLUDED_ROADS`` where none is named."""
    return road_of(frame.assign(D_TIPUS_VIA=frame.D_TIPUS_VIA.replace(CODED_ONLY_SOME_YEARS)))


def road_coding_check(choice: Choice) -> pd.DataFrame:
    """The published model's contrasts from the interurban reference crash, refitted with its
    specification and penalty on every crash as :func:`road_of_as_other_years` codes it: one
    coding for every year. Point estimates; the motorway and dual-carriageway levels, left with no
    crash, are not shown."""
    frame = load_all()
    road = road_of_as_other_years(frame)
    kept = ~road.isin(EXCLUDED_ROADS).to_numpy()
    frame = frame[kept].reset_index(drop=True)
    scenarios = scenarios_from_records(frame).assign(road=road[kept].to_numpy())
    y = frame.fatal.to_numpy().astype(int)
    columns = choice.columns
    fitted = fit_logistic(design_matrix(scenarios, columns), y, choice.c, columns)
    table = scenario_contrasts(fitted, np.zeros((len(columns), len(columns))), REFERENCE_SCENARIO)
    empty = (table.input == "road") & ~table.level.isin(set(scenarios.road))
    table = table[~empty.to_numpy()]
    return table[["input", "level", "probability", "base_probability", "ratio"]].assign(
        crashes=len(y), fatal=int(y.sum())
    )


# --------------------------------------------------------------------------- other coding

# What :func:`condition_coding` counts, as the ``check`` column of ``sev_condition_coding`` says.
RAIN_CODED_DRY = "in rain on interurban roads: surface coded as dry"
NIGHT_CODED_DAY = "from 01:00 to 04:59: lighting coded as daylight"
CITY_CODED_POOR = "at night on Barcelona city's lit streets: lighting coded as poor"


def condition_coding() -> pd.DataFrame:
    """How the file codes the road surface and the lighting, by year, over all its crashes.

    Three groups of crashes, and those of each that are coded in a way that the rest of the record
    contradicts or that changes from one year to another: crashes in rain on interurban roads,
    coded as on a dry surface; crashes from 01:00 to 04:59, when it is dark all year
    (``features.DARK_HOURS``), coded as in daylight; and night crashes on Barcelona city's lit
    streets, coded as poorly lit. Each count is also given for the fatal crashes, for the crashes
    the model is fitted on and for the fatal ones of these, which show whether the coding that the
    model reads follows the outcome."""
    from dgt_stats.features import DARK_HOURS
    from dgt_stats.microdata import catalonia

    frame = catalonia.read()
    road = road_of(frame)
    city = (road == "urban_street") & (frame.municipality == "Barcelona")
    adequate, poor = (
        frame.D_LLUMINOSITAT == f"De nit, il·luminació artificial {level}"
        for level in ("suficient", "insuficient")
    )
    checks = {
        RAIN_CODED_DRY: (
            (frame.D_SUBZONA == "Carretera")
            & frame.D_CLIMATOLOGIA.isin(["Pluja dèbil", "Pluja forta"]),
            frame.D_SUPERFICIE == "Sec i net",
        ),
        NIGHT_CODED_DAY: (
            frame.hour.isin(DARK_HOURS).astype(bool),
            frame.D_LLUMINOSITAT.isin(["De dia, dia clar", "De dia, dia fosc"]),
        ),
        CITY_CODED_POOR: (city & (adequate | poor), poor),
    }
    of_which = {
        "crashes": pd.Series(True, index=frame.index),
        "fatal": frame.fatal == 1,
        "fitted": ~road.isin(EXCLUDED_ROADS),
        "fitted_fatal": ~road.isin(EXCLUDED_ROADS) & (frame.fatal == 1),
    }
    rows = []
    for check, (group, coded) in checks.items():
        for year in sorted(frame.year.unique()):
            row: dict[str, object] = {"check": check, "year": int(year)}
            for name, part in of_which.items():
                counted = group & part & (frame.year == year)
                row[name] = int(counted.sum())
                row[f"{name}_coded_so"] = int((counted & coded).sum())
            rows.append(row)
    return pd.DataFrame(rows)


# The values by which the file says that a field was not specified, or that cannot be right: the
# field, the value and the levels it is read into.
_UNSPECIFIED = {
    "lighting": ("D_LLUMINOSITAT", "Sense especificar", _LIGHT),
    "weather": ("D_CLIMATOLOGIA", "Sense especificar", _WEATHER),
    "surface": ("D_SUPERFICIE", "Sense especificar", _SURFACE),
    "crash_type": ("D_SUBTIPUS_ACCIDENT", "Sense Especificar", _CRASH),
    "speed_limit": ("speed_limit_category", "posted, implausible value", _LIMIT),
}
ANY_UNSPECIFIED = "any of these"


def unspecified_values(rec: Records | None = None) -> pd.DataFrame:
    """The fitted crashes with a field the file gives as not specified, or with a posted limit
    that cannot be right, and the level of the input each is read as; and the crashes with any of
    them, each counted once."""
    rec = rec or records()
    rows, found = [], np.zeros(len(rec.y), dtype=bool)
    for name, (column, value, levels) in _UNSPECIFIED.items():
        given = (rec.frame[column] == value).to_numpy()
        found |= given
        rows.append((name, value, levels[value], int(given.sum()), int(rec.y[given].sum())))
    rows.append((ANY_UNSPECIFIED, "", "", int(found.sum()), int(rec.y[found].sum())))
    return pd.DataFrame(rows, columns=["input", "recorded_as", "read_as", "crashes", "fatal"])


def contrast(
    xa: np.ndarray, xb: np.ndarray, coef: np.ndarray, covariance: np.ndarray
) -> dict[str, float]:
    """The first scenario's predicted fatal share against the second's, as a ratio and as a
    difference in percentage points, each with a 95% interval from the delta method on the
    coefficient covariance. An association between two modelled scenarios, not the effect of
    changing one circumstance."""
    pa, pb = expit(xa @ coef), expit(xb @ coef)
    z = 1.959964
    gradient_ratio = (1 - pa) * xa - (1 - pb) * xb  # of log(pa / pb)
    se_ratio = float(np.sqrt(gradient_ratio @ covariance @ gradient_ratio))
    log_ratio = float(np.log(pa / pb))
    gradient_difference = pa * (1 - pa) * xa - pb * (1 - pb) * xb
    se_difference = float(np.sqrt(gradient_difference @ covariance @ gradient_difference))
    return {
        "ratio": float(pa / pb),
        "ratio_low": float(np.exp(log_ratio - z * se_ratio)),
        "ratio_high": float(np.exp(log_ratio + z * se_ratio)),
        "difference": float(pa - pb),
        "difference_low": float(pa - pb - z * se_difference),
        "difference_high": float(pa - pb + z * se_difference),
    }
