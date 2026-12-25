"""Transparent rates behind the models: severity shares and frequencies, each with its N.

Three questions are kept apart, as the data allow:

* **frequency**: how many recorded crashes or people (counts, by month, hour, place, year);
* **severity**: among recorded crashes or people, how often the outcome was fatal or serious
  (shares with Wilson 95% intervals);
* **risk** (an outcome per unit of exposure) is not computed here: neither regional source has an
  exposure denominator. The only population-based rate is in :mod:`crosssource`, at the
  province-year level where INE residents correspond to the numerator's geography.

Every row carries ``n`` and the event count. Levels with fewer than :data:`MIN_N` rows are kept and
flagged ``small_n``; the site does not quote them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dgt_stats.microdata import barcelona, catalonia
from dgt_stats.microdata.common import wilson
from dgt_stats.paths import TABLES_DIR

MIN_N = 30

# Every Catalan breakdown but road type is over all the file's years. Road type is over the years
# in which the file codes motorways and dual carriageways as such (``catalonia.road_type_years``);
# in the others it codes the same roads as conventional roads.
CAT_DIMENSIONS = {
    "zone": "D_SUBZONA",
    "speed limit": "speed_limit_category",
    "lighting": "D_LLUMINOSITAT",
    "crash type": "tipAcc",
    "crash subtype": "D_SUBTIPUS_ACCIDENT",
    "intersection": "D_INTER_SECCIO",
    "weather": "D_CLIMATOLOGIA",
    "surface": "D_SUPERFICIE",
    "hour": "hour_band",
    "weekday": "weekday",
    "demarcation": "demarcation",
    "year": "year",
    "units involved": "single_unit_label",
}
CAT_ROAD_TYPE = {"road type": "D_TIPUS_VIA"}
# English labels for the Catalan code values shown on the site; the published value is kept in
# ``level`` beside it. Definitions only: no value is re-coded.
CATALAN_LABELS = {
    "Zona urbana": "urban street",
    "Carretera": "interurban road",
    "Travessera": "through-town road",
    "Via urbana( inclou carrer i carrer residencial)": "urban street",
    "Carretera convencional": "conventional road",
    "Autovia": "dual carriageway",
    "Autopista": "motorway",
    "Camí rural/pista forestal": "rural track",
    "Altres": "other",
    "De dia, dia clar": "daylight, clear",
    "De dia, dia fosc": "daylight, overcast",
    "Alba o capvespre": "dawn or dusk",
    "De nit, il·luminació artificial suficient": "night, adequate street lighting",
    "De nit, il·luminació artificial insuficient": "night, inadequate street lighting",
    "De nit, sense llum artificial": "night, no street lighting",
    "Sense especificar": "not specified",
    "Sense Especificar": "not specified",
    "Col.lisió de vehicles en marxa": "collision between moving vehicles",
    "Atropellament": "pedestrian struck",
    "Sortida de la calcada sense especificar": "run-off-road",
    "Bolcada a la calcada": "fall or overturn on the road",
    "Col.lisió d'un vehicle contra un obstacle de la calcada": "collision with an obstacle",
    "Envestida (frontal lateral)": "front-side collision",
    "Resta sortides de via": "other run-off-road",
    "Caiguda en la via": "fall on the road",
    "Fregament o col·lisió lateral": "side collision",
    "Col·lisió frontal": "head-on collision",
    "Encalç": "rear-end collision",
    "Xoc contra objecte/obstacle sense sortida prèvia de via": "hit an object without leaving the road",
    "Sortida de via amb xoc o col·lisió": "run-off-road with collision",
    "Sortida de via amb bolcada": "run-off-road with overturn",
    "Xoc amb animal a la calçada": "hit an animal",
    "Sortida de via amb atropellament": "run-off-road striking a pedestrian",
    "En secció": "road section",
    "Dintre intersecció": "inside a junction",
    "Arribant o eixint intersecció fins 50m": "within 50 m of a junction",
    "Bon temps": "fine",
    "Pluja dèbil": "light rain",
    "Pluja forta": "heavy rain",
    "Calamarsa": "hail",
    "Nevant": "snow",
    "Sec i net": "dry and clean",
    "Mullat": "wet",
    "Relliscós": "slippery",
    "Inundat": "flooded",
    "Gelat": "icy",
    "Nevat": "snow-covered",
}

CAT_UNIT_FLAGS = {
    flag: flag.replace("involves_", "").replace("_", " ") for flag in catalonia.UNIT_FLAGS.values()
}

# The Guàrdia Urbana codes a rear-end collision with its own two terms, "Abast" and, for several
# vehicles, "Abast multiple", but some crashes carry "Encalç", the Servei Català de Trànsit's term
# for one. In the 2025 records that term marks mostly serious crashes and the force's own two
# codes almost none, with much the same mix of vehicles, so it may record the outcome rather than
# a kind of crash. It was used for collisions of two vehicles and of several alike, so a split by
# the force's two codes would depend on the outcome too: the descriptive tables count all three
# as one rear-end group. The codes as recorded stay visible (dimensions "crash-type code as
# recorded" and "rear-end code by vehicles involved").
BCN_REAR_END_TYPES = {
    "rear collision while catching up": "rear-end collision",
    "multiple rear-end collision": "rear-end collision",
}
# The three rear-end codes as recorded, and the vehicle bands their crashes are shown in; a blank
# or zero count of vehicles joins neither band.
BCN_REAR_END_CODES = ("Abast", "Abast multiple", "Encalç")
BCN_REAR_END_BANDS = {1: "1 or 2 vehicles", 2: "1 or 2 vehicles"}
BCN_SEVERAL_VEHICLES = "3 or more vehicles"
BCN_VEHICLES_NOT_RECORDED = "vehicles not recorded"
# The breakdown by the code as recorded, and the level of the crashes that carry none.
BCN_CODE_DIMENSION = "crash-type code as recorded"
BCN_NO_CODE = "blank"


def rear_end_band(n_vehicles: pd.Series) -> pd.Series:
    """The vehicle band a rear-end crash is shown in: up to two vehicles, three or more, or not
    recorded."""
    return (
        n_vehicles.map(BCN_REAR_END_BANDS)
        .mask(n_vehicles.ge(3).fillna(False).astype(bool), BCN_SEVERAL_VEHICLES)
        .fillna(BCN_VEHICLES_NOT_RECORDED)
    )


def _bcn_crash_type(accident_type: pd.Series) -> pd.Series:
    """The crash type of the descriptive tables: as recorded, the three rear-end codes merged."""
    return accident_type.astype("string").replace(BCN_REAR_END_TYPES)


BCN_PERSON_DIMENSIONS = {
    "road user": "road_user",
    "age band": "age_band",
    "role": "person_role",
    "associated vehicle": "associated_vehicle_group",
    "sex": "sex",
    "crash type": "accident_type",
    "shift": "shift",
    "district": "district",
}
BCN_CRASH_DIMENSIONS = {
    "crash type": "accident_type",
    # The code as the Guàrdia Urbana recorded it, so that a term read into another group (the
    # outcome-dependent "Encalç", read as a rear-end collision) can still be counted.
    BCN_CODE_DIMENSION: "Descripcio_tipus_accident",
    "district": "district",
    "shift": "shift",
    "weekday": "weekday",
    "vehicles involved": "n_vehicles_band",
    "mediate causes recorded": "mediate_cause_status",
    "driver causes recorded": "driver_cause_status",
    "pedestrian cause": "pedestrian_cause",
}


def shares(
    frame: pd.DataFrame,
    target: str,
    dimensions: dict[str, str],
    dataset: str,
    outcome: str,
    unit: str,
) -> pd.DataFrame:
    rows = []
    for dimension, column in dimensions.items():
        grouped = frame.groupby(column, dropna=False)[target].agg(["size", "sum"])
        for level, (n, events) in grouped.iterrows():
            rows.append(
                {
                    "dataset": dataset,
                    "unit": unit,
                    "outcome": outcome,
                    "dimension": dimension,
                    "level": str(level),
                    "n": int(n),
                    "events": int(events),
                }
            )
    return _finish(pd.DataFrame(rows))


def flag_shares(
    frame: pd.DataFrame,
    target: str,
    flags: dict[str, str],
    dataset: str,
    outcome: str,
    unit: str,
    dimension: str,
) -> pd.DataFrame:
    """Shares among the rows where each (overlapping) flag is true, and among all rows."""
    rows = [
        {
            "dataset": dataset,
            "unit": unit,
            "outcome": outcome,
            "dimension": dimension,
            "level": "all",
            "n": len(frame),
            "events": int(frame[target].sum()),
        }
    ]
    for column, label in flags.items():
        mask = frame[column].fillna(False).astype(bool)
        rows.append(
            {
                "dataset": dataset,
                "unit": unit,
                "outcome": outcome,
                "dimension": dimension,
                "level": label,
                "n": int(mask.sum()),
                "events": int(frame.loc[mask, target].sum()),
            }
        )
    return _finish(pd.DataFrame(rows))


def _finish(out: pd.DataFrame) -> pd.DataFrame:
    """The rows with each level's label in English words, its share and the share's interval."""
    out["label"] = out.level.map(CATALAN_LABELS).fillna(out.level.str.replace("_", " "))
    out["share"] = out.events / out.n
    low, high = wilson(out.events, out.n)
    out["ci_low"], out["ci_high"] = low, high
    out["small_n"] = out.n < MIN_N
    return out


def _catalonia_label(crashes: pd.DataFrame) -> str:
    return f"Catalonia {int(crashes.year.min())}-{int(crashes.year.max())}"


def _barcelona_label(frame: pd.DataFrame) -> str:
    years = sorted(int(y) for y in frame["year"].dropna().unique())
    return f"Barcelona {years[0]}" if len(years) == 1 else f"Barcelona {years[0]}-{years[-1]}"


CAT_UNIT = "crash with a death or serious injury"
# Crashes involving a pedestrian, against the others, within each zone: most such crashes are on
# urban streets, where few crashes are fatal, so the share over all zones ranks them below average
# although on interurban roads and on urban streets, each taken alone, they are fatal more often than
# the other crashes. On roads through towns the difference is within chance.
PEDESTRIAN_BY_ZONE = "pedestrian involved, by zone"
PEDESTRIAN_LEVELS = {True: "pedestrian involved", False: "no pedestrian involved"}


# The most often fatal type of crash and the least often fatal lighting, within each zone too: most
# head-on collisions are on interurban roads, where every type is more often fatal, and most crashes
# under adequate street lighting on urban streets, where few are. On urban streets alone a head-on
# collision is less often fatal than the other crashes, and a crash under adequate lighting more
# often than one in clear daylight.
HEAD_ON_BY_ZONE = "head-on collision, by zone"
HEAD_ON_LEVELS = {True: "head-on collision", False: "other type of crash"}
LIGHTING_BY_ZONE = "lighting, by zone"


def _by_zone(crashes: pd.DataFrame, group: pd.Series, dimension: str) -> pd.DataFrame:
    """The fatal share of each group of crashes (``group``, a name per crash) within each zone."""
    out = shares(
        crashes.assign(by_zone=crashes.D_SUBZONA.astype(str) + " / " + group.astype(str)),
        "fatal",
        {dimension: "by_zone"},
        _catalonia_label(crashes),
        "fatal",
        CAT_UNIT,
    )
    zone, name = out.level.str.split(" / ", expand=True).T.to_numpy()
    out["label"] = [f"{CATALAN_LABELS[z]}, {g}" for z, g in zip(zone, name)]
    return out


def _rankings_by_zone(crashes: pd.DataFrame) -> list[pd.DataFrame]:
    walked = crashes.involves_pedestrian.fillna(False).astype(bool)
    head_on = crashes.D_SUBTIPUS_ACCIDENT.map(CATALAN_LABELS).eq(HEAD_ON_LEVELS[True])
    lighting = crashes.D_LLUMINOSITAT.map(CATALAN_LABELS).fillna(crashes.D_LLUMINOSITAT)
    return [
        _by_zone(crashes, walked.map(PEDESTRIAN_LEVELS), PEDESTRIAN_BY_ZONE),
        _by_zone(crashes, head_on.map(HEAD_ON_LEVELS), HEAD_ON_BY_ZONE),
        _by_zone(crashes, lighting, LIGHTING_BY_ZONE),
    ]


# Each posted limit on its own, beside the bands of the "speed limit" dimension. The bands pair
# limits 10 km/h apart, and the 60-70 km/h band pairs a lower share at 60 km/h with the share of
# the limits from 70 km/h up.
POSTED_LIMIT = "posted speed limit"


def _posted_limits(crashes: pd.DataFrame, dataset: str) -> pd.DataFrame:
    posted = crashes[crashes.speed_limit_kmh.notna()]
    kmh = posted.speed_limit_kmh.astype(int)
    out = shares(
        posted.assign(posted_limit="posted " + kmh.astype(str) + " km/h"),
        "fatal",
        {POSTED_LIMIT: "posted_limit"},
        dataset,
        "fatal",
        CAT_UNIT,
    )
    order = out.level.str.extract(r"(\d+)", expand=False).astype(int)
    return out.iloc[order.argsort(kind="stable")]


def catalonia_severity() -> pd.DataFrame:
    crashes = catalonia.read().copy()
    crashes["single_unit_label"] = np.where(crashes.single_unit, "one unit", "two or more units")
    label = _catalonia_label(crashes)
    out = shares(crashes, "fatal", CAT_DIMENSIONS, label, "fatal", CAT_UNIT)
    # Road type only in the years that code motorways and dual carriageways as such, labelled
    # with those years.
    coded = crashes[crashes.year.isin(catalonia.road_type_years(crashes))]
    roads = shares(coded, "fatal", CAT_ROAD_TYPE, _catalonia_label(coded), "fatal", CAT_UNIT)
    flags = flag_shares(
        crashes, "fatal", CAT_UNIT_FLAGS, label, "fatal", CAT_UNIT, "unit type involved"
    )
    return pd.concat(
        [out, roads, flags, *_rankings_by_zone(crashes), _posted_limits(crashes, label)],
        ignore_index=True,
    )


# A road counts as coded a motorway or dual carriageway along its length when the file codes at
# least this share of its crashes in the years that code road types (``road_type_years``) as one
# or the other. Roads with motorway or dual-carriageway sections only fall below it.
WHOLE_ROAD_SHARE = 0.9
ROAD_TYPE_COUNTS = {
    "motorway": "Autopista",
    "dual_carriageway": "Autovia",
    "conventional": catalonia.CONVENTIONAL_ROAD,
}


def road_type_by_road() -> pd.DataFrame:
    """The roads the file codes as motorways or dual carriageways along their length in the years
    that code road types, with their crashes in those years and in the other years by recorded
    road type: the check that the other years code the same roads as conventional roads."""
    crashes = catalonia.read()
    years = catalonia.road_type_years(crashes)
    named = crashes[crashes.road.notna()].copy()
    # The file writes some roads' names both ways ("C-58c" and "C-58C").
    named["road"] = named.road.str.strip().str.upper()
    named["coded_years"] = named.year.isin(years)
    high = named.D_TIPUS_VIA.isin(catalonia.HIGH_CAPACITY_ROADS)
    share = high[named.coded_years].groupby(named.road[named.coded_years]).mean()
    kept = named[named.road.isin(share.index[share >= WHOLE_ROAD_SHARE])]
    rows = []
    for road, part in kept.groupby("road"):
        row = {"road": road, "years_coding_road_types": f"{years[0]}-{years[-1]}"}
        inside = part[part.coded_years]
        recorded = inside.D_TIPUS_VIA[inside.D_TIPUS_VIA.isin(catalonia.HIGH_CAPACITY_ROADS)]
        row["coded_as"] = CATALAN_LABELS[recorded.value_counts().index[0]]
        for period, frame in (("coded_years", inside), ("other_years", part[~part.coded_years])):
            row[f"crashes_{period}"] = len(frame)
            for name, value in ROAD_TYPE_COUNTS.items():
                row[f"{name}_{period}"] = int((frame.D_TIPUS_VIA == value).sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["crashes_other_years", "road"], ascending=[False, True]).reset_index(
        drop=True
    )


def road_user(people: pd.DataFrame) -> pd.Series:
    """Role and the vehicle type on the record: 'motorcycle driver', 'car passenger', 'pedestrian'."""
    group = people.associated_vehicle_group.str.replace("_", " ")
    label = group + " " + people.person_role
    return label.where(people.person_role.ne("pedestrian"), "pedestrian").astype("string")


def barcelona_person_severity() -> pd.DataFrame:
    """Shares of people seriously or fatally injured, among the people whose outcome was recorded.

    Two more columns count in the people whose outcome was not recorded, as not seriously hurt:
    ``n_incl_unrecorded`` and ``share_incl_unrecorded``. The crash table's deaths and serious
    injuries match the people recorded with those outcomes in every crash
    (``mq_bcn_count_semantics``), so none of them is among the people without a recorded outcome.
    A death the police recorded as natural stays out of both.
    """
    people = barcelona.read_people()
    crashes = barcelona.read_crashes()[[barcelona.KEY, "accident_type", "shift", "district"]]
    crashes = crashes.assign(accident_type=_bcn_crash_type(crashes.accident_type))
    everyone = (
        people[people.injury_severity.ne("excluded_natural_death")]
        .drop(columns=["shift", "district"], errors="ignore")
        .merge(crashes, on=barcelona.KEY, how="left", validate="many_to_one")
    )
    everyone["road_user"] = road_user(everyone)
    labelled = everyone[everyone.serious_or_fatal.notna()].copy()
    labelled["serious_or_fatal"] = labelled.serious_or_fatal.astype(int)
    everyone["serious_or_fatal"] = everyone.serious_or_fatal.fillna(0).astype(int)
    args = (
        BCN_PERSON_DIMENSIONS,
        _barcelona_label(people),
        "serious or fatal injury",
        "person record with a recorded victimisation",
    )
    out = shares(labelled, "serious_or_fatal", *args)
    counted_in = shares(everyone, "serious_or_fatal", *args)[["dimension", "level", "n", "events"]]
    out = out.merge(
        counted_in, on=["dimension", "level"], how="left", suffixes=("", "_all"), validate="1:1"
    )
    if not (out.events_all == out.events).all():
        raise ValueError("a person without a recorded outcome was counted as seriously hurt")
    out["n_incl_unrecorded"] = out.pop("n_all").astype(int)
    out["share_incl_unrecorded"] = out.pop("events_all") / out.n_incl_unrecorded
    return out


def _recorded_causes(crashes: pd.DataFrame) -> dict[str, str]:
    """The crash table's flags of recorded causes, each with the cause's label and the list it
    comes from. The crash table keeps a cause outside the code lists under its own name; the
    shares would leave it out or print it untranslated, so it stops them."""
    flags = {
        f"mediate_{code}_recorded": f"{label} (mediate)"
        for code, label in barcelona.MEDIATE_CAUSES.values()
    } | {
        f"driver_cause_{code}_recorded": f"{label} (driver)"
        for code, label in barcelona.DRIVER_CAUSES.values()
    }
    held = crashes.columns[crashes.columns.str.fullmatch(r"(mediate|driver_cause)_.+_recorded")]
    unlisted = sorted(set(held) - set(flags))
    unlisted += sorted(set(crashes.pedestrian_cause) - set(barcelona.PEDESTRIAN_CAUSES.values()))
    if unlisted:
        raise ValueError(f"recorded causes outside the code lists: {unlisted}")
    return flags


def barcelona_crash_severity() -> pd.DataFrame:
    crashes = barcelona.read_crashes().copy()
    crashes["accident_type"] = _bcn_crash_type(crashes.accident_type)
    crashes["n_vehicles_band"] = pd.cut(
        crashes.n_vehicles, [0, 1, 2, 3, 100], labels=["1", "2", "3", "4 or more"]
    ).astype(str)
    out = shares(
        crashes,
        "serious_or_fatal_crash",
        BCN_CRASH_DIMENSIONS,
        _barcelona_label(crashes),
        "serious or fatal injury",
        "crash",
    )
    # The codes keep the file's terms as their levels, with this study's English reading beside
    # them; crashes without a code have a level of their own name, since an empty key would be read
    # as a missing one.
    codes = out.dimension == BCN_CODE_DIMENSION
    terms = out.level[codes].str.strip()
    out.loc[codes, "level"] = terms.mask(terms == "", BCN_NO_CODE)
    out.loc[codes, "label"] = [barcelona.ACCIDENT_TYPES[term] for term in terms]
    # Each rear-end code as recorded, for collisions of up to two vehicles and of more.
    rear_end = crashes[crashes.Descripcio_tipus_accident.isin(BCN_REAR_END_CODES)].copy()
    vehicles = rear_end_band(rear_end.n_vehicles)
    rear_end["code_by_vehicles"] = rear_end.Descripcio_tipus_accident + ", " + vehicles
    by_vehicles = shares(
        rear_end,
        "serious_or_fatal_crash",
        {"rear-end code by vehicles involved": "code_by_vehicles"},
        _barcelona_label(crashes),
        "serious or fatal injury",
        "crash",
    )
    code, vehicle_band = by_vehicles.level.str.split(", ", n=1, expand=True).T.to_numpy()
    by_vehicles["label"] = [
        f"{barcelona.ACCIDENT_TYPES[c]}, {v}" for c, v in zip(code, vehicle_band)
    ]
    parts = [
        out,
        by_vehicles,
        flag_shares(
            crashes,
            "serious_or_fatal_crash",
            _recorded_causes(crashes),
            _barcelona_label(crashes),
            "serious or fatal injury",
            "crash",
            "cause recorded",
        ),
    ]
    return pd.concat(parts, ignore_index=True)


def barcelona_people_by_severity() -> pd.DataFrame:
    """Counts of person records by role and injury severity: frequency, not risk."""
    people = barcelona.read_people()
    severity = people.groupby(["person_role", "injury_severity"]).size().rename("person_records")
    return severity.reset_index()


def catalonia_frequency() -> pd.DataFrame:
    crashes = catalonia.read()
    return (
        crashes.groupby(["year", "demarcation", "zone"])
        .agg(
            crashes=("fatal", "size"),
            fatal_crashes=("fatal", "sum"),
            deaths=("n_deaths", "sum"),
            serious_injuries=("n_serious_injuries", "sum"),
        )
        .reset_index()
    )


# The crash types the cause profiles list for each group: its most frequent ones, with any tied
# for the last place.
PROFILE_CRASH_TYPES = 5


def cause_profiles() -> pd.DataFrame:
    """How crashes with a recorded cause differ from the rest: shares of time and type, with N.

    A secondary analysis of two mediate causes, alcohol and speed. It describes recorded
    crashes; it does not say the cause made them happen at night or be of a given type.
    """
    crashes = barcelona.read_crashes().copy()
    crashes["accident_type"] = _bcn_crash_type(crashes.accident_type)
    crashes["weekend"] = crashes.weekday.isin(["Saturday", "Sunday"])
    crashes["night_shift"] = crashes["shift"].eq("night")
    crashes["single_vehicle"] = crashes.n_vehicles.eq(1)
    rows = []
    for code in ("alcohol", "speed"):
        flag = crashes[f"mediate_{code}_recorded"].fillna(False).astype(bool)
        for group, mask in ((f"{code} recorded", flag), (f"{code} not recorded", ~flag)):
            part = crashes[mask]
            for measure in ("night_shift", "weekend", "single_vehicle", "serious_or_fatal_crash"):
                events = int(part[measure].sum())
                rows.append(
                    {
                        "cause": code,
                        "group": group,
                        "measure": measure,
                        "n": len(part),
                        "events": events,
                    }
                )
            types = part.accident_type.value_counts().sort_index()
            for crash_type, count in types.nlargest(PROFILE_CRASH_TYPES, keep="all").items():
                rows.append(
                    {
                        "cause": code,
                        "group": group,
                        "measure": f"crash type: {crash_type}",
                        "n": len(part),
                        "events": int(count),
                    }
                )
    out = pd.DataFrame(rows)
    out["share"] = out.events / out.n
    out["ci_low"], out["ci_high"] = wilson(out.events, out.n)
    out["small_n"] = out.n < MIN_N
    return out


def write() -> dict[str, pd.DataFrame]:
    tables = {
        "cat_fatal_share": catalonia_severity(),
        "cat_road_type_by_road": road_type_by_road(),
        "cat_frequency": catalonia_frequency(),
        "bcn_person_severity_share": barcelona_person_severity(),
        "bcn_crash_severity_share": barcelona_crash_severity(),
        "bcn_people_by_severity": barcelona_people_by_severity(),
        "bcn_cause_profiles": cause_profiles(),
    }
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(TABLES_DIR / f"{name}.csv", index=False, float_format="%.6g")
    return tables
