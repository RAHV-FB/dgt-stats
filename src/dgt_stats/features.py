"""Model frame for the crash-severity models: grouped, labelled predictors with reference levels.

Every predictor is an ordered categorical whose first level is the reference (the most common level,
so odds ratios read "relative to the typical crash"). The missing states (not specified, not
applicable, and a field's explicit unknown code) are levels of their own and no row is dropped,
because missingness is year-dependent. They are *nuisance* levels (``is_nuisance``): they record
how a police force fills in the form, which differs by jurisdiction and year, so their odds ratios
are kept in the tables, flagged, and never read as an effect.

A nuisance level must not stand in for the outcome. It does where a force fills a field in
according to the outcome, and the DGT records of the four Catalan provinces do so for three fields
(:func:`outcome_recording_table`): road alignment is filled in almost only for crashes in which
someone died or was admitted to hospital within 24 hours, and those crashes are coded on a dry
surface in rain, and in daylight at night, far more often than the others. Read there, "alignment
unknown" marks the crashes without such an outcome and the crashes with a recorded alignment are a
selection of the severe ones, which inflates the location terms. So the frame does not read these
fields in those records (``NOT_READ_FIELDS``), nor the weather, which records the same wet
conditions as the surface: every Catalan crash takes the level "not read" in all four. The level is
the same for every Catalan crash, so it carries no information about which of them had the
outcome; it is the rule of the Catalan severity model (``microdata.ml.recording``: a field whose
recording depends on the outcome is left out) applied where the dependence is, the records of one
force.

Levels with fewer than ``MIN_LEVEL_CRASHES`` crashes are merged into the reference on the counts of
the frame passed in, all years together; the counts are of predictors only, never of outcomes.
``models.holdout_check`` repeats the merge on the training years alone, so the held-out years
decide nothing about the model scored on them.

Three predictors correct DGT's coding rather than reading it. In the province-years whose
junction flag is the wrong way round (:func:`inverted_junction_rows`, the DGT microdata audit's
rule: the four Catalan provinces from 2023), the flag is read the other way round
(:func:`junction_codes`); the other treatments are fitted as a sensitivity
(``models.junction_sensitivity``). In the province-years that code their urban streets as road
type 14, "other" (:func:`streets_coded_other`: the four Catalan provinces in 2024), those crashes
are read as urban streets (:func:`road_codes`). The crashes on Barcelona's rondes, inside the city
and outside it, that the records code as on urban crossings or urban motorways (2025,
:func:`dgt_coding.rondes_coded_urban`) are read as on an interurban road, their zone in every
other year (:func:`zone_codes`). The processed layer keeps the fields as DGT publishes them, so
the audits can still find the breaks.
"""

from __future__ import annotations

import pandas as pd

from dgt_stats import codes, dgt_coding
from dgt_stats.paths import DGT_PROCESSED_CRASHES, MICRODATA_YEARS

PROCESSED_CRASHES = DGT_PROCESSED_CRASHES

OUTCOMES = ("fatal", "serious")
NOT_SPECIFIED = "not specified"
NOT_APPLICABLE = "not applicable"
# The label a field's explicit unknown code takes (weather 7, surface 9, alignment 4).
UNKNOWN = "unknown"
# The level of a field the model does not read in a force's records (``NOT_READ_FIELDS``).
NOT_READ = "not read"
# The missing states together: levels that record what the form says, not what happened.
MISSING_LEVELS = frozenset({NOT_SPECIFIED, NOT_APPLICABLE, UNKNOWN, NOT_READ})
# Cataluña's four provinces (Barcelona, Girona, Lleida, Tarragona; INE codes). Their records fill
# lighting, road surface and road alignment in according to the outcome
# (:func:`outcome_recording_table`), so the model does not read those fields there, and is
# refitted without them as a check.
CATALAN_PROVINCES = ("8", "17", "25", "43")
# The fields the Catalan provinces' records fill in according to the outcome
# (:func:`outcome_recording_table`), and those the model does not read there, in predictor order:
# the same three and the weather, which records the same wet conditions as the surface (read alone
# there it would take the surface's share of the association in those records only). Every Catalan
# crash takes ``NOT_READ`` in each, so the four levels hold the same crashes and the fit estimates
# one coefficient for them (``models.fit_severity`` drops the repeated columns as aliased).
OUTCOME_FILLED_FIELDS = ("lighting", "surface", "alignment")
NOT_READ_FIELDS = ("lighting", "weather", "surface", "alignment")
# The 24-hour counts the police know when they fill in the form: a crash with a death or a hospital
# admission within 24 hours is "severe at recording" in :func:`outcome_recording_table`.
RECORDING_OUTCOME = ("TOTAL_MU24H", "TOTAL_HG24H")
# The hour of the crash (0-23), and the hours that are dark all year everywhere in Spain, 01:00 to
# 04:59 (the earliest civil dawn, in the north-east in June, is after 05:30): a crash in them coded
# in daylight is coded wrongly, so the share so coded shows how a force fills the lighting in.
HOUR = "HORA"
DARK_HOURS = (1, 2, 3, 4)
# A level with fewer crashes than this is merged into the reference level: it cannot be estimated
# (several such levels have no events at all) and would only add noise to the table.
MIN_LEVEL_CRASHES = 500
# The year whose odds the year terms are relative to: the last year before the pandemic.
REFERENCE_YEAR = 2019

# Each predictor: source column, ordered levels (reference first) and a code -> level map.
# Codes not listed fall to ``fallback`` (the missing markers 999/998 are handled first).
PREDICTORS: dict[str, dict[str, object]] = {
    "zone": {
        "source": "ZONA",
        "levels": [
            "street",
            "interurban road",
            "urban crossing",
            "urban motorway or dual carriageway",
        ],
        "map": {
            3: "street",
            1: "interurban road",
            2: "urban crossing",
            4: "urban motorway or dual carriageway",
        },
        "fallback": NOT_SPECIFIED,
        # Code 4 is 0.6-0.7 % of crashes in 2016-2018 and under 0.1 % from 2019 (0.4 % in 2021),
        # so its level is mostly an early-period estimate; the severity page says so.
    },
    "road": {
        # From the road-type code itself, not ``road_group``: code 5, a conventional road with a
        # dual carriageway, is a conventional road, and from 2021 most of its crashes are coded 6
        # (code 5 falls from about 7,600 crashes a year to about 1,600). Grouping 5 with 6 keeps
        # that recoding inside one level instead of moving crashes between two.
        "source": "TIPO_VIA",
        "levels": ["urban street", "conventional", "autovía", "motorway", "other road"],
        "map": {
            1: "motorway",
            2: "motorway",
            3: "autovía",
            4: "conventional",
            5: "conventional",
            6: "conventional",
            9: "urban street",
            7: "other road",
            8: "other road",
            10: "other road",
            11: "other road",
            12: "other road",
            13: "other road",
            14: "other road",
        },
        "fallback": NOT_SPECIFIED,
    },
    "crash_type": {
        "source": "TIPO_ACCIDENTE",
        # DGT code 2 is a front-side collision ("fronto-lateral") and code 3 a side collision
        # ("lateral"); the reference level holds both, so its label names both.
        "levels": [
            "side or front-side collision",
            "rear-end or chain collision",
            "pedestrian struck",
            "run-off or overturn",
            "head-on collision",
            "fall",
            "object or animal struck",
            "other crash type",
        ],
        "map": {
            1: "head-on collision",
            2: "side or front-side collision",
            3: "side or front-side collision",
            4: "rear-end or chain collision",
            5: "rear-end or chain collision",
            6: "object or animal struck",
            7: "pedestrian struck",
            8: "object or animal struck",
            9: "run-off or overturn",
            10: "fall",
            11: "run-off or overturn",
            12: "run-off or overturn",
            13: "run-off or overturn",
            14: "run-off or overturn",
            15: "run-off or overturn",
            16: "run-off or overturn",
            17: "run-off or overturn",
            18: "run-off or overturn",
            19: "run-off or overturn",
            20: "other crash type",
        },
        "fallback": NOT_SPECIFIED,
    },
    "junction": {
        # The yes/no field, read the other way round in the province-years whose flag is
        # inverted (:func:`junction_codes`); the junction type (NUDO_INFO) only decides which
        # province-years those are. ``models.period_refits`` fits the years before 2023 and those
        # from it apart as a check that the corrected flag means the same in both.
        "source": "NUDO",
        "levels": ["not at a junction", "at a junction"],
        "map": {2: "not at a junction", 1: "at a junction"},
        "fallback": NOT_SPECIFIED,
    },
    "lighting": {
        "source": "CONDICION_ILUMINACION",
        "levels": ["daylight", "dusk or dawn", "dark, street lighting", "dark, no lighting"],
        "map": {
            1: "daylight",
            2: "dusk or dawn",
            3: "dusk or dawn",
            4: "dark, street lighting",
            5: "dark, no lighting",
            6: "dark, no lighting",
        },
        "fallback": NOT_SPECIFIED,
    },
    "weather": {
        "source": "CONDICION_METEO",
        "levels": ["clear", "cloudy", "rain", "hail or snow", "unknown"],
        "map": {
            1: "clear",
            2: "cloudy",
            3: "rain",
            4: "rain",
            5: "hail or snow",
            6: "hail or snow",
            7: "unknown",
        },
        "fallback": NOT_SPECIFIED,
    },
    "surface": {
        "source": "CONDICION_FIRME",
        "levels": ["dry", "wet", "other surface", "unknown"],
        "map": {
            1: "dry",
            3: "wet",
            2: "other surface",
            4: "other surface",
            5: "other surface",
            6: "other surface",
            7: "other surface",
            8: "other surface",
            9: "unknown",
        },
        "fallback": NOT_SPECIFIED,
    },
    "alignment": {
        "source": "TRAZADO_PLANTA",
        "levels": ["straight", "curve", "unknown"],
        "map": {1: "straight", 2: "curve", 3: "curve", 4: "unknown"},
        "fallback": NOT_SPECIFIED,
        # 998 (not applicable) is exactly the street zone, so it cannot be its own level next to
        # zone; alignment is only recorded outside streets and streets take the reference.
        "fold": {NOT_APPLICABLE: "straight"},
    },
    "hour_band": {
        "source": "hour_band",
        "levels": ["10-13", "00-06", "07-09", "14-16", "17-19", "20-23"],
        "map": {key: key for key in ("00-06", "07-09", "10-13", "14-16", "17-19", "20-23")},
        "fallback": NOT_SPECIFIED,
    },
    "weekend": {
        "source": "weekend",
        "levels": ["weekday", "weekend"],
        "map": {False: "weekday", True: "weekend"},
        "fallback": NOT_SPECIFIED,
    },
    "vehicles": {
        "source": "TOTAL_VEHICULOS",
        "levels": ["2 vehicles", "1 vehicle", "3 or more vehicles"],
        "map": {0: "1 vehicle", 1: "1 vehicle", 2: "2 vehicles"},
        "fallback": "3 or more vehicles",
    },
    "year": {
        # One level per year of the microdata, the reference first.
        "source": "ANYO",
        "levels": [
            str(year)
            for year in sorted(MICRODATA_YEARS, key=lambda year: (year != REFERENCE_YEAR, year))
        ],
        "map": {year: str(year) for year in MICRODATA_YEARS},
        "fallback": NOT_SPECIFIED,
    },
}

PREDICTOR_LABELS = {
    "zone": "Zone",
    "road": "Road type",
    "crash_type": "Crash type",
    "junction": "Junction",
    "lighting": "Lighting",
    "weather": "Weather",
    "surface": "Road surface",
    "alignment": "Alignment",
    "hour_band": "Time of day",
    "weekend": "Weekend",
    "vehicles": "Vehicles involved",
    "year": "Year",
}


def labels_in_text(predictors: tuple[str, ...]) -> str:
    """The predictors' labels as a list in running text: "lighting, road surface and alignment"."""
    names = [PREDICTOR_LABELS[name].lower() for name in predictors]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# The junction type: DGT records it for a crash at a junction and leaves it empty otherwise, so it
# shows where the junction flag is the wrong way round (:func:`inverted_junction_rows`).
JUNCTION_TYPE = "NUDO_INFO"
# The municipality and road name, which find the crashes on Barcelona's rondes (:func:`zone_codes`).
PLACE_COLUMNS = ["COD_MUNICIPIO", "CARRETERA"]
MODEL_COLUMNS = list(
    dict.fromkeys(
        ["ANYO", "COD_PROVINCIA", "fatal", "serious"]
        + [str(spec["source"]) for spec in PREDICTORS.values()]
        + [JUNCTION_TYPE, *PLACE_COLUMNS]
    )
)
# With the right-of-way flags, which describe how priority was regulated at the junction: the
# columns :func:`junction_coding_table` reads.
JUNCTION_COLUMNS = [*MODEL_COLUMNS, *codes.PRIORI_COLUMNS]
# With the 24-hour counts, the 30-day deaths and the hour: the columns ``scripts/model.py`` reads,
# :func:`outcome_recording_table` and the placeholder records (:func:`model_crashes`) included.
RECORDING_COLUMNS = [*JUNCTION_COLUMNS, *RECORDING_OUTCOME, "TOTAL_MU30DF", HOUR]

# Road type 14, "other", is DGT's code for a road of no other type. A province-year in which more
# than this share of the street-zone crashes carry it codes its urban streets that way (the four
# Catalan provinces in 2024, which coded the same streets 9, "urban street", the year before), and
# the model reads code 14 in the street zone of those province-years as an urban street
# (:func:`road_codes`). Elsewhere the code holds at most 38% of a province-year's street crashes.
OTHER_ROAD_CODE = 14
STREETS_CODED_OTHER_SHARE = 0.5

AT_JUNCTION = "at a junction"
NOT_AT_JUNCTION = "not at a junction"
# A province-year in which more than this share of the crashes flagged away from a junction carry
# a junction type has the flag the wrong way round. It is the DGT microdata audit's rule and share
# (``dgt_coding.junction_coding``, column ``junction_flag_inverted``), and a test holds the two to
# the same province-years.
INVERTED_TYPE_SHARE = 0.5
# How the model reads the junction flag of the inverted province-years, and the alternative
# ``models.junction_sensitivity`` fits beside it. The flag read the other way round is the one
# the rest of each record supports crash by crash (``q3_junction_coding``): the crashes it places
# away from a junction carry neither a junction type nor a right-of-way flag, and those it places
# at one carry a junction type or, lacking one, right-of-way flags, as junction crashes do in the
# earlier years.
JUNCTION_TREATMENT = "flip"
JUNCTION_TREATMENTS = {
    "flip": "flag read the other way round",
    "as published": "flag as DGT publishes it",
}


def read_crashes(columns: list[str] | None = None) -> pd.DataFrame:
    """The processed crash table, with the columns the model frame and the junction checks read."""
    return pd.read_parquet(PROCESSED_CRASHES, columns=columns or JUNCTION_COLUMNS)


def model_crashes(crashes: pd.DataFrame) -> pd.DataFrame:
    """The crashes the association analysis reads: all but the Catalan deaths recorded with
    placeholders for the crash's circumstances (:func:`dgt_coding.placeholder_records`), whose
    hour, road and conditions describe no crash. ``attrs["placeholder_records"]`` counts them."""
    placeholders = dgt_coding.placeholder_records(crashes)
    out = crashes[~placeholders].copy()
    out.attrs["placeholder_records"] = int(placeholders.sum())
    return out


def _codes(predictor: str, level: str) -> list[int]:
    """DGT's codes for a predictor's level, from the predictor's own map."""
    mapping: dict = PREDICTORS[predictor]["map"]  # type: ignore[assignment]
    return [int(code) for code, name in mapping.items() if name == level]


def _junction_code(level: str) -> int:
    """NUDO's code for a junction level, from the junction predictor's own map."""
    return _codes("junction", level)[0]


def streets_coded_other(crashes: pd.DataFrame) -> pd.Series:
    """The street-zone crashes coded as road type 14, "other", in the province-years whose
    street-zone crashes carry that code more than ``STREETS_CODED_OTHER_SHARE`` of the time:
    urban streets coded as another kind of road."""
    zone = pd.to_numeric(crashes["ZONA"], errors="coerce")
    road = pd.to_numeric(crashes["TIPO_VIA"], errors="coerce")
    street = zone.isin(_codes("zone", "street"))
    other = street & road.eq(OTHER_ROAD_CODE).fillna(False).astype(bool)
    keys = [crashes["COD_PROVINCIA"].astype("Int16").astype(str), crashes["ANYO"].astype(int)]
    counts = pd.DataFrame({"street": street, "other": other}).groupby(keys)
    share = counts.other.transform("sum") / counts.street.transform("sum")
    return (other & share.gt(STREETS_CODED_OTHER_SHARE)).rename("street_coded_other")


def zone_codes(crashes: pd.DataFrame) -> pd.Series:
    """DGT's zone as the model reads it: as published, except that the crashes on Barcelona's
    rondes that the records code as on urban crossings or urban motorways
    (:func:`dgt_coding.rondes_coded_urban`) are read as on an interurban road. A frame without the
    place columns is read as published."""
    out = pd.to_numeric(crashes["ZONA"], errors="coerce").astype("Int64")
    if not all(column in crashes for column in PLACE_COLUMNS):
        return out
    rondes = dgt_coding.rondes_coded_urban(crashes)
    return out.mask(rondes, _codes("zone", "interurban road")[0])


def road_codes(crashes: pd.DataFrame) -> pd.Series:
    """DGT's road type as the model reads it: as published, except that code 14 on the streets of
    the province-years that code their urban streets that way (:func:`streets_coded_other`) is
    read as an urban street."""
    out = pd.to_numeric(crashes["TIPO_VIA"], errors="coerce").astype("Int64")
    return out.mask(streets_coded_other(crashes), _codes("road", "urban street")[0])


def road_coding_table(crashes: pd.DataFrame) -> pd.DataFrame:
    """The road type of street-zone crashes by year, in Cataluña and in the rest of Spain: how many
    carry the urban-street code and code 14, "other", and how many the model reads as urban
    streets instead (``recoded``, :func:`streets_coded_other`), with the province-years they are
    in."""
    zone = pd.to_numeric(crashes["ZONA"], errors="coerce")
    road = pd.to_numeric(crashes["TIPO_VIA"], errors="coerce")
    street = zone.isin(_codes("zone", "street"))
    recoded = streets_coded_other(crashes)
    province = crashes["COD_PROVINCIA"].astype("Int16").astype(str)
    year = crashes["ANYO"].astype(int)
    catalan = province.isin(CATALAN_PROVINCES)
    parts = pd.DataFrame(
        {
            "region": catalan.map({True: "Catalonia", False: "rest of Spain"}),
            "year": year,
            "street_crashes": street,
            "street_coded_urban_street": street & road.isin(_codes("road", "urban street")),
            "street_coded_other": street & road.eq(OTHER_ROAD_CODE).fillna(False).astype(bool),
            "recoded": recoded,
        }
    )
    out = parts.groupby(["region", "year"]).sum().astype(int).reset_index()
    pairs = pd.DataFrame({"province": province[recoded], "year": year[recoded]}).drop_duplicates()
    regions = pairs.province.isin(CATALAN_PROVINCES).map(
        {True: "Catalonia", False: "rest of Spain"}
    )
    counts = pairs.groupby([regions, pairs.year]).size()
    out["recoded_province_years"] = [
        int(counts.get((region, year), 0)) for region, year in zip(out.region, out.year)
    ]
    return out


def outcome_recording_table(crashes: pd.DataFrame) -> pd.DataFrame:
    """How each province's records fill in alignment, road surface, weather and lighting, among the
    crashes with a death or a hospital admission within 24 hours ("severe") and the others.

    The model leaves these fields unread in the Catalan provinces' records (``NOT_READ_FIELDS``),
    and the table holds the evidence, as counts, so that any region can be summed from it. For
    each province and group: ``crashes``; ``off_street``, the crashes alignment applies to (all
    but its "not applicable" code, which every street crash carries) and
    ``off_street_alignment_unknown``, those with alignment "unknown"; ``wet``, crashes on a wet
    surface; ``rain``, crashes in rain, and ``rain_wet`` and ``rain_dry``, those in rain on a wet
    and on a dry surface; ``dark_hours``, crashes between 01:00 and 04:59 (``DARK_HOURS``, dark all
    year), and ``dark_hours_daylight``, those coded in daylight. A force that fills a field in
    according to the outcome shows a share far apart between the two groups, where other forces'
    records show it close.
    """
    severe = sum(pd.to_numeric(crashes[c], errors="coerce").fillna(0) for c in RECORDING_OUTCOME)
    alignment = pd.to_numeric(crashes["TRAZADO_PLANTA"], errors="coerce")
    surface = pd.to_numeric(crashes["CONDICION_FIRME"], errors="coerce")
    weather = pd.to_numeric(crashes["CONDICION_METEO"], errors="coerce")
    lighting = pd.to_numeric(crashes["CONDICION_ILUMINACION"], errors="coerce")
    hour = pd.to_numeric(crashes[HOUR], errors="coerce")
    off_street = alignment.notna() & alignment.ne(codes.NOT_APPLICABLE_CODE)
    wet = surface.isin(_codes("surface", "wet"))
    dry = surface.isin(_codes("surface", "dry"))
    rain = weather.isin(_codes("weather", "rain"))
    dark_hours = hour.isin(DARK_HOURS)
    parts = pd.DataFrame(
        {
            "province": crashes["COD_PROVINCIA"].astype(int),
            "group": severe.gt(0).map({True: "severe", False: "other"}),
            "crashes": True,
            "off_street": off_street,
            "off_street_alignment_unknown": off_street
            & alignment.isin(_codes("alignment", UNKNOWN)),
            "wet": wet,
            "rain": rain,
            "rain_wet": rain & wet,
            "rain_dry": rain & dry,
            "dark_hours": dark_hours,
            "dark_hours_daylight": dark_hours & lighting.isin(_codes("lighting", "daylight")),
        }
    )
    counts = parts.groupby(["province", "group"]).sum().astype(int).unstack("group", fill_value=0)
    counts.columns = [f"{group}_{column}" for column, group in counts.columns]
    names = codes.labels_for("COD_PROVINCIA")
    counts.insert(0, "province_name", [names.get(str(p), str(p)) for p in counts.index])
    counts.insert(1, "catalan", counts.index.astype(str).isin(CATALAN_PROVINCES))
    order = ["province_name", "catalan"] + [
        f"{group}_{column}" for group in ("severe", "other") for column in parts.columns[2:]
    ]
    return counts[order].reset_index()


def junction_flags(crashes: pd.DataFrame) -> pd.DataFrame:
    """Per crash: its province and year, whether DGT flags it at or away from a junction, and
    whether its record carries a junction type and (when the columns are there) a right-of-way
    flag. A field counts as carried when it holds a dictionary value, not 999 or a blank."""
    nudo = pd.to_numeric(crashes["NUDO"], errors="coerce")
    at = nudo.eq(_junction_code(AT_JUNCTION)).fillna(False).astype(bool)
    out = pd.DataFrame(
        {
            "province": crashes["COD_PROVINCIA"].astype("Int16").astype(str).to_numpy(),
            "year": pd.to_numeric(crashes["ANYO"]).astype(int).to_numpy(),
            "flagged_at": at.to_numpy(),
            "flagged_away": (nudo.notna() & ~at).astype(bool).to_numpy(),
            "junction_type": codes.status(JUNCTION_TYPE, crashes[JUNCTION_TYPE])
            .eq("observed")
            .to_numpy(),
        },
        index=crashes.index,
    )
    if all(column in crashes for column in codes.PRIORI_COLUMNS):
        carried = [codes.status(c, crashes[c]).eq("observed") for c in codes.PRIORI_COLUMNS]
        out["right_of_way"] = pd.concat(carried, axis=1).any(axis=1).to_numpy()
    return out


def inverted_junction_rows(crashes: pd.DataFrame, flags: pd.DataFrame | None = None) -> pd.Series:
    """The crashes of the province-years whose junction flag is the wrong way round: more than
    ``INVERTED_TYPE_SHARE`` of their crashes flagged away from a junction carry a junction type."""
    flags = junction_flags(crashes) if flags is None else flags
    counts = (
        flags.assign(typed_away=flags.flagged_away & flags.junction_type)
        .groupby(["province", "year"])[["flagged_away", "typed_away"]]
        .transform("sum")
    )
    return (counts.typed_away > INVERTED_TYPE_SHARE * counts.flagged_away).rename("inverted")


def junction_codes(
    crashes: pd.DataFrame, treatment: str = JUNCTION_TREATMENT, flags: pd.DataFrame | None = None
) -> pd.Series:
    """DGT's junction flag as the model reads it: as published outside the inverted
    province-years, and inside them as ``treatment`` says (``JUNCTION_TREATMENTS``)."""
    if treatment not in JUNCTION_TREATMENTS:
        raise ValueError(f"unknown junction treatment {treatment!r}")
    flags = junction_flags(crashes) if flags is None else flags
    inverted = inverted_junction_rows(crashes, flags)
    at_code, away_code = _junction_code(AT_JUNCTION), _junction_code(NOT_AT_JUNCTION)
    out = pd.to_numeric(crashes["NUDO"], errors="coerce").astype("Int64")
    if treatment == "flip":
        out = out.mask(inverted & flags.flagged_at, away_code)
        out = out.mask(inverted & flags.flagged_away, at_code)
    return out


def junction_coding_table(crashes: pd.DataFrame) -> pd.DataFrame:
    """The junction flag by year in Cataluña and in the rest of Spain, as published and as the
    model reads it, with what the rest of each record says about it.

    ``*_with_junction_type`` and ``*_with_right_of_way`` count the crashes whose record carries a
    junction type, or a right-of-way flag; ``*_with_junction_fields`` either. Read crash by crash,
    they show whether the corrected flag agrees with the rest of the record: as published, the
    inverted province-years' crashes flagged at a junction carry neither, like crashes away from a
    junction elsewhere. ``recoded`` counts the crashes whose flag the model reads the other way
    round; ``near_junction_fields`` the Catalan crashes flagged away from a junction outside those
    province-years whose record carries a junction type or right-of-way flag.
    """
    flags = junction_flags(crashes)
    inverted = inverted_junction_rows(crashes, flags)
    corrected = junction_codes(crashes, JUNCTION_TREATMENT, flags)
    at_code = _junction_code(AT_JUNCTION)
    published = pd.to_numeric(crashes["NUDO"], errors="coerce").astype("Int64")
    fields = flags.junction_type | flags.right_of_way
    catalan = flags.province.isin(CATALAN_PROVINCES)
    corrected_at = corrected.eq(at_code).fillna(False).astype(bool)
    corrected_away = corrected.notna() & ~corrected_at
    parts = pd.DataFrame(
        {
            "region": catalan.map({True: "Catalonia", False: "rest of Spain"}),
            "year": flags.year,
            "crashes": True,
            "inverted": inverted,
            "flagged_at": flags.flagged_at,
            "flagged_at_with_junction_type": flags.flagged_at & flags.junction_type,
            "flagged_at_with_right_of_way": flags.flagged_at & flags.right_of_way,
            "flagged_at_with_junction_fields": flags.flagged_at & fields,
            "flagged_away": flags.flagged_away,
            "flagged_away_with_junction_type": flags.flagged_away & flags.junction_type,
            "flagged_away_with_right_of_way": flags.flagged_away & flags.right_of_way,
            "flagged_away_with_junction_fields": flags.flagged_away & fields,
            "at_junction": corrected_at,
            "at_junction_with_junction_fields": corrected_at & fields,
            "away_from_junction": corrected_away,
            "away_with_junction_fields": corrected_away & fields,
            "recoded": corrected.ne(published).fillna(False).astype(bool),
            "near_junction_fields": catalan & ~inverted & flags.flagged_away & fields,
        }
    )
    out = parts.groupby(["region", "year"]).sum().astype(int).reset_index()
    out = out.rename(columns={"inverted": "crashes_in_inverted_province_years"})
    pairs = flags.loc[inverted, ["province", "year"]].drop_duplicates()
    regions = pairs.province.isin(CATALAN_PROVINCES).map(
        {True: "Catalonia", False: "rest of Spain"}
    )
    counts = pairs.groupby([regions, pairs.year]).size()
    out.insert(
        3,
        "inverted_province_years",
        [int(counts.get((region, year), 0)) for region, year in zip(out.region, out.year)],
    )
    out["share_flagged_at"] = out.flagged_at / out.crashes
    out["share_at_junction"] = out.at_junction / out.crashes
    return out


def _level_series(values: pd.Series, spec: dict[str, object]) -> pd.Series:
    """Map raw values to level labels: missing markers first, then the map, then the fallback."""
    mapping: dict = spec["map"]  # type: ignore[assignment]
    fallback = str(spec["fallback"])
    out = pd.Series(fallback, index=values.index, dtype="object")
    numeric = pd.to_numeric(values, errors="coerce") if values.dtype != bool else values
    if values.dtype != bool and numeric.notna().any():
        out[numeric == codes.NOT_APPLICABLE_CODE] = NOT_APPLICABLE
        out[numeric == codes.NOT_SPECIFIED_CODE] = NOT_SPECIFIED
        matched = numeric.map(mapping)
        out[matched.notna()] = matched[matched.notna()]
    else:
        matched = values.map(mapping)
        out[matched.notna()] = matched[matched.notna()]
    if values.dtype != bool:
        out[values.isna()] = NOT_SPECIFIED
    return out


def is_nuisance(level: object) -> bool:
    """A missing-state level: what the form says rather than what happened, never an effect."""
    return str(level) in MISSING_LEVELS


def levels(predictor: str) -> list[str]:
    """Ordered levels of a predictor including the missing states it can take."""
    spec = PREDICTORS[predictor]
    base = list(spec["levels"])  # type: ignore[arg-type]
    extra = [str(spec["fallback"]), NOT_SPECIFIED, NOT_APPLICABLE]
    if predictor in NOT_READ_FIELDS:
        extra.append(NOT_READ)
    return base + [level for level in dict.fromkeys(extra) if level not in base]


def model_frame(
    crashes: pd.DataFrame | None = None,
    junction: str = JUNCTION_TREATMENT,
    not_read: tuple[str, ...] = NOT_READ_FIELDS,
) -> pd.DataFrame:
    """One row per crash: outcomes, province, numeric ``crash_year`` and every predictor as an ordered
    categorical (``year`` is the categorical predictor).

    The junction predictor reads DGT's flag through :func:`junction_codes` with ``junction`` as
    the treatment of the province-years whose flag is inverted, and the road type through
    :func:`road_codes`. Every crash in the Catalan provinces' records takes ``NOT_READ`` in the
    fields of ``not_read``; ``models.location_sensitivity`` passes an empty tuple to read them
    as recorded, for comparison only."""
    if crashes is None:
        crashes = pd.read_parquet(PROCESSED_CRASHES, columns=MODEL_COLUMNS)
    unknown_fields = set(not_read) - set(NOT_READ_FIELDS)
    if unknown_fields:
        raise ValueError(f"fields the model always reads: {sorted(unknown_fields)}")
    out = pd.DataFrame(index=crashes.index)
    out["crash_year"] = crashes["ANYO"].astype("int16")
    out["province"] = crashes["COD_PROVINCIA"].astype("Int16").astype(str)
    for outcome in OUTCOMES:
        out[outcome] = crashes[outcome].astype(bool)
    catalan = out.province.isin(CATALAN_PROVINCES)
    flags = junction_flags(crashes)
    inverted = inverted_junction_rows(crashes, flags)
    streets = streets_coded_other(crashes)
    merged: dict[str, dict[str, int]] = {}
    for name, spec in PREDICTORS.items():
        raw = crashes[str(spec["source"])]
        if name == "junction":
            # The levels come from the flag as the model reads it.
            raw = junction_codes(crashes, junction, flags)
        elif name == "road":
            raw = road_codes(crashes)
        elif name == "zone":
            raw = zone_codes(crashes)
        mapped = _level_series(raw, spec)
        reference = str(list(spec["levels"])[0])  # type: ignore[index]
        for source_level, target in dict(spec.get("fold", {})).items():  # type: ignore[union-attr]
            mapped[mapped == source_level] = target
        if name in not_read:
            mapped[catalan] = NOT_READ
        counts = mapped.value_counts()
        small = {
            str(level): int(count)
            for level, count in counts.items()
            if count < MIN_LEVEL_CRASHES and level != reference
        }
        if small and len(crashes) >= MIN_LEVEL_CRASHES:
            mapped[mapped.isin(list(small))] = reference
            merged[name] = small
        used = [level for level in levels(name) if (mapped == level).any()]
        out[name] = pd.Categorical(mapped, categories=used, ordered=True)
    # Which levels were merged into their reference, and how many crashes each had.
    out.attrs["merged_levels"] = merged
    # The province-years whose junction flag is inverted and how the model reads it there.
    pairs = flags.loc[inverted, ["province", "year"]].drop_duplicates()
    out.attrs["junction_inverted"] = sorted(
        (int(province), int(year)) for province, year in zip(pairs.province, pairs.year)
    )
    out.attrs["junction_treatment"] = junction
    # The province-years whose urban streets are coded as another road, read as urban streets.
    pairs = flags.loc[streets, ["province", "year"]].drop_duplicates()
    out.attrs["streets_recoded"] = sorted(
        (int(province), int(year)) for province, year in zip(pairs.province, pairs.year)
    )
    out.attrs["streets_recoded_crashes"] = int(streets.sum())
    # The crashes on Barcelona's rondes coded as on urban roads, read as on an interurban road.
    published_zone = pd.to_numeric(crashes["ZONA"], errors="coerce").astype("Int64")
    out.attrs["rondes_recoded_crashes"] = int(zone_codes(crashes).ne(published_zone).sum())
    out.attrs["not_read"] = tuple(not_read)
    return out


def province_years(pairs: list[tuple[int, int]]) -> str:
    """Province-years in words, provinces that share their years together: "Barcelona, Girona,
    Lleida and Tarragona in 2023–2024"."""
    names = codes.labels_for("COD_PROVINCIA")
    by_province: dict[int, list[int]] = {}
    for province, year in sorted(pairs):
        by_province.setdefault(province, []).append(year)
    by_years: dict[tuple[int, ...], list[str]] = {}
    for province, years in by_province.items():
        by_years.setdefault(tuple(years), []).append(names.get(str(province), str(province)))

    def join(items: list[str]) -> str:
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    def span(years: tuple[int, ...]) -> str:
        if len(years) > 1 and list(years) == list(range(years[0], years[-1] + 1)):
            return f"{years[0]}–{years[-1]}"
        return join([str(year) for year in years])

    return "; ".join(f"{join(provinces)} in {span(years)}" for years, provinces in by_years.items())
