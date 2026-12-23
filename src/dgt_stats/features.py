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
force. The same rule leaves crash type unread in Barcelona city's records (``CITY_NOT_READ_FIELDS``,
:func:`crash_type_recording_table`): they give "other crash type" almost only to crashes in which
nobody died or was admitted to hospital within 24 hours, and a rear-end or chain collision to
twice as large a share of the crashes in which someone did as of the others, where every other
place gives it to a smaller share, so there the crash type records the outcome. Every Barcelona
city crash takes "not read" in crash type, a level of its own. Outside the Catalan provinces the
same rule is applied to the crashes of each municipality, year and zone, which one police force
mostly records, for the same four fields and the junction (``CITY_YEAR_FIELDS``,
:func:`city_year_recording_table`): where it finds a field filled in according to
the outcome, on enough crashes to matter and by a gap too large to be chance once the number of
cells tested is allowed for, every crash of that municipality, year and zone takes "not read
(city-year)" in the field, a level of its own
(:func:`city_year_rows`). The rule reads every year's records, the held-out years' included, as the
Catalan one does: a recording practice that carries the outcome is not read in any year.

Levels with fewer than ``MIN_LEVEL_CRASHES`` crashes are merged into the reference on the counts of
the frame passed in, all years together; the counts are of predictors only, never of outcomes. A
level that marks a field not read is never merged, since that would read its crashes as recorded
at the reference. ``models.holdout_check`` repeats the merge on the training years alone, so the
held-out years decide nothing about the model scored on them.

Four predictors correct DGT's coding rather than reading it. In the province-years whose junction
flag is the wrong way round (:func:`inverted_junction_rows`, the DGT microdata audit's rule: the
four Catalan provinces from 2023), the flag is read the other way round (:func:`junction_codes`);
the other treatments are fitted as a sensitivity (``models.junction_sensitivity``). In the
province-years that code their urban streets as road type 14, "other" (:func:`streets_coded_other`:
the four Catalan provinces in 2024), those crashes are read as urban streets (:func:`road_codes`).
The crashes on Barcelona's rondes, inside the city and outside it, that the records code as on
urban crossings or urban motorways (2025, :func:`dgt_coding.rondes_coded_urban`) are read as on an
interurban road, their zone in every other year (:func:`zone_codes`). In the Catalan provinces'
records, which never use the fall code, crash type 9 ("overturn on the carriageway") holds the
falls: their crashes with a death or a hospital admission within 24 hours that carry it are,
province by province and year by year, the Servei Català de Trànsit's "fall on the road"
(``dgt_coding.fall_coding``). Code 9 is read as a fall there (:func:`crash_type_codes`). The
processed layer keeps the fields as DGT publishes them, so the audits can still find the breaks.

One count cannot be corrected and is left unread instead. In some province-years the records count
the pedestrians struck among the vehicles (:func:`pedestrians_among_vehicles`: the four Catalan
provinces in 2021). The files do not say how many pedestrians a crash struck, so the vehicles alone
cannot be recovered, and those crashes take "not read" in the vehicle count.

Two more changes are found and left as recorded, with the regressions refitted without the crashes
concerned (``models.CITY_REGIMES``): the junction flag of single cities, whose share of crashes at a
junction jumps from one year to the next, and hour 0, which some cities' records give in some years
to crashes with no hour recorded (:func:`city_coding_table`). The frame marks both sets of crashes
(``LOW_JUNCTION`` and ``HOUR_FILLED``); no predictor reads the marks.
"""

from __future__ import annotations

import pandas as pd

# ``dgt_coding`` reads this module's places and regimes when it is imported, so the functions here
# that read its rules import it when they are called.
from dgt_stats import codes
from dgt_stats.microdata.ml import recording as catalan_recording
from dgt_stats.paths import DGT_PROCESSED_CRASHES, MICRODATA_YEARS

PROCESSED_CRASHES = DGT_PROCESSED_CRASHES

OUTCOMES = ("fatal", "serious")
# What each outcome is, for the result tables: "serious" counts the deaths too (``derive.py``: at
# least one death or one person hospitalised within 30 days), not serious injuries alone.
OUTCOME_LABELS = {
    "fatal": "death within 30 days",
    "serious": "death or hospitalisation within 30 days",
}


def outcome_column(outcome: str) -> str:
    """A result column for one outcome, named by what it is: "death within 30 days" becomes
    ``death_within_30_days`` (``models.profiles``)."""
    return OUTCOME_LABELS[outcome].replace(" ", "_")


NOT_SPECIFIED = "not specified"
NOT_APPLICABLE = "not applicable"
# The label a field's explicit unknown code takes (weather 7, surface 9, alignment 4).
UNKNOWN = "unknown"
# The level of a field the model does not read in a force's records (``NOT_READ_FIELDS``).
NOT_READ = "not read"
# The level of a field the model does not read in the crashes of one municipality, year and zone
# whose records fill it in according to the outcome (:func:`city_year_rows`), apart from the Catalan
# provinces' "not read" so that each keeps its own coefficient.
NOT_READ_CITY_YEAR = "not read (city-year)"
NOT_READ_LEVELS = (NOT_READ, NOT_READ_CITY_YEAR)
# The missing states together: levels that record what the form says, not what happened.
MISSING_LEVELS = frozenset({NOT_SPECIFIED, NOT_APPLICABLE, UNKNOWN, *NOT_READ_LEVELS})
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
# The fields :func:`city_year_recording_table` examines in each municipality, year and zone outside
# the Catalan provinces, in predictor order: the same four and the junction, which the model reads
# in the Catalan records and everywhere else but the cells the rule finds.
CITY_YEAR_FIELDS = ("junction", *NOT_READ_FIELDS)
# The field the model does not read in the crashes of :func:`pedestrians_among_vehicles`: every such
# crash takes ``NOT_READ`` in it, a level that holds those crashes only.
PEDESTRIAN_NOT_READ_FIELDS = ("vehicles",)
# A crash in which a pedestrian was struck has one vehicle more than nine times in ten (in 70% of
# them in the province-year with the lowest share but the ones found). A province-year in which
# fewer than this share of such crashes have one vehicle counts the pedestrians as vehicles.
PEDESTRIAN_ONE_VEHICLE_SHARE = 0.5
# The municipality code (INE, five digits) and Barcelona city's. Barcelona city's records give the
# crash type according to the outcome (:func:`crash_type_recording_table`), so the model does not
# read crash type there: every crash of the city's takes ``NOT_READ`` in it. The level holds the
# city's crashes only, so it is not aliased with the Catalan provinces' "not read" levels.
MUNICIPALITY = "COD_MUNICIPIO"
BARCELONA_CITY = "08019"
CITY_NOT_READ_FIELDS = ("crash_type",)
# Other records that code fields their own way (data.html's coding breaks); the model reads them,
# and ``models.REGIMES`` refits it without each to show what they do to the odds ratios.
BASQUE_PROVINCES = ("1", "20", "48")
MADRID_CITY = "28079"
ANDALUSIAN_PROVINCES = ("4", "11", "14", "18", "21", "23", "29", "41")
# The last year of Madrid city's and Andalusia's own coding of some fields (``models.REGIMES``).
EARLY_REGIME_LAST_YEAR = 2018
# How the text names the records of each regime ``models.REGIMES`` refits the model without.
REGIME_RECORDS = {
    "catalonia": "the four Catalan provinces' records",
    "basque_country": "the Basque Country's records",
    "madrid_city_2016_2018": "Madrid city's records of 2016–2018",
    "andalusia_2016_2018": "Andalusia's records of 2016–2018",
}
# DGT's crash-type code 9, "overturn on the carriageway". The Catalan provinces' records use it for
# the falls and never use the fall code (10): their crashes with a death or a hospital admission
# within 24 hours coded 9 are the Servei Català de Trànsit's "fall on the road" ("Caiguda en la
# via"), province by province and year by year (``dgt_coding.fall_coding``). The model reads code 9
# as a fall in those records (:func:`crash_type_codes`).
CATALAN_FALL_CODE = 9
# A city with at least this many crashes is a unit of its own in
# :func:`crash_type_recording_table`, apart from the rest of its province.
CITY_UNIT_CRASHES = 15_000
# The 24-hour counts the police know when they fill in the form: a crash with a death or a hospital
# admission within 24 hours is "severe at recording" in :func:`outcome_recording_table`.
RECORDING_OUTCOME = ("TOTAL_MU24H", "TOTAL_HG24H")
# Outside the Catalan provinces the Catalan severity model's rule (``microdata.ml.recording``) is
# applied to the crashes of each municipality, year and zone (:func:`city_year_recording_table`): a
# field is filled in according to the outcome there when at least ``MIN_RATE`` of the crashes
# without a death or a hospital admission within 24 hours leave it unrecorded and the share among
# those with one is apart from that by a factor of ``RATIO_LIMIT`` or more. The rule is read only
# where it can be: at least ``MIN_CELL_SEVERE`` crashes with such an outcome, as fewer give shares
# too unstable for a factor; and the model leaves the field unread only where at least
# ``MIN_CELL_UNRECORDED`` crashes leave it unrecorded, enough to move a missing-value level of the
# regressions (the smallest they keep holds ``MIN_LEVEL_CRASHES``), and where the gap is too large
# to be chance: a Fisher exact test of the two shares (two-sided, :func:`cell_p_values`) gives a
# p-value below ``CELL_ALPHA`` once corrected by Holm's method for every field of every cell with
# those two minimums (:func:`cell_p_holm`). A cell of a few dozen crashes with the outcome can pass
# the factor by sampling alone; the test keeps the rule from naming such a cell, and the correction
# keeps the chance of naming any cell by sampling alone below ``CELL_ALPHA`` however many cells are
# tested, as the Catalan severity model's own scan of levels does (``microdata.ml.recording``
# divides its level by the number of levels scanned). The cells corrected for are all those the
# rule could name: the two minimums count the cell's crashes and its unrecorded ones, which the
# test holds fixed, while the factor is read from the same gap as the test, so selecting cells on
# it first would understate how many were tried.
CELL_RATIO_LIMIT = catalan_recording.RATIO_LIMIT
CELL_MIN_SHARE = catalan_recording.MIN_RATE
MIN_CELL_SEVERE = 30
MIN_CELL_UNRECORDED = 150
CELL_ALPHA = 0.01
# The municipalities the pages name, by their INE code: the cities whose records code a field their
# own way (Barcelona and Madrid) or fill one in according to the outcome in some years.
CITY_NAMES = {
    "01059": "Vitoria-Gasteiz",
    "08019": "Barcelona",
    "08279": "Terrassa",
    "11027": "El Puerto de Santa María",
    "20069": "Donostia/San Sebastián",
    "28079": "Madrid",
    "29067": "Málaga",
    "38038": "Santa Cruz de Tenerife",
    "41091": "Sevilla",
    "48020": "Bilbao",
    "48044": "Getxo",
    "51001": "Ceuta",
}
# The hour of the crash (0-23), and the hours that are dark all year everywhere in Spain, 01:00 to
# 04:59 (the earliest civil dawn, in the north-east in June, is after 05:30): a crash in them coded
# in daylight is coded wrongly, so the share so coded shows how a force fills the lighting in.
HOUR = "HORA"
DARK_HOURS = (1, 2, 3, 4)
# Two fields that single cities' records code their own way in some years, found by rules read on
# every municipality with at least ``CITY_YEAR_CRASHES`` crashes in the year
# (:func:`city_coding_table`). The model reads both as recorded and is refitted without the crashes
# concerned, which its frame marks (``LOW_JUNCTION``, ``HOUR_FILLED``; ``models.CITY_REGIMES``).
CITY_YEAR_CRASHES = 100
# The junction flag jumps in a city when the share of its crashes at a junction changes by at least
# ``JUNCTION_JUMP`` from one year to the next, with at least ``JUNCTION_JUMP_CRASHES`` crashes in
# both years and at least ``JUNCTION_JUMP_MOVED`` moved (the change times the smaller year's
# crashes). The records do not say which side of a jump is right. The refit leaves out the years of
# such a city whose share lies ``JUNCTION_JUMP`` or more below its highest, whose crashes coded away
# from a junction may be at one.
JUNCTION_JUMP = 0.15
JUNCTION_JUMP_CRASHES = 300
JUNCTION_JUMP_MOVED = 100
# Hour 0 is the hour from midnight, dark all year. A city's records give it to crashes with no hour
# recorded in a year when at least this many of its crashes, and at least this share of them, are
# coded both at hour 0 and in daylight. The refit leaves out that year's crashes at hour 0.
HOUR_FILLED_CRASHES = 5
HOUR_FILLED_SHARE = 0.03
# The two marks in the model frame: columns of True and False that no predictor reads.
LOW_JUNCTION = "low_junction_year"
HOUR_FILLED = "hour_filled"
# A level with fewer crashes than this is merged into the reference level: it cannot be estimated
# (several such levels have no events at all) and would only add noise to the table.
MIN_LEVEL_CRASHES = 500
# The year whose odds the year terms are relative to: the last year before the pandemic.
REFERENCE_YEAR = 2019

# Each predictor: source column, ordered levels (reference first) and a code -> level map.
# The missing markers 999/998 are handled first. A code the map does not list takes ``fallback``
# where that is a level of its own, and raises where it is "not specified" (``_level_series``).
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
        # Code 4 is mostly Madrid city's: its records give it to 1,798 crashes in 2016-2018 and
        # to eight from 2019, 62% of the code's crashes in 2016-2025. The severity page gives
        # the level and its location contrast beside the refit without those records
        # (``models.REGIMES``, ``q3_regime_sensitivity`` and ``q3_regime_locations``).
    },
    "road": {
        # From the road-type code itself, not ``road_group``: code 5, a conventional road with a
        # dual carriageway, is a conventional road, and from 2021 most of its crashes are coded 6
        # (code 5 falls from about 7,600 crashes a year to about 1,600). Grouping 5 with 6 keeps
        # that recoding inside one level instead of moving crashes between two. Code 4, a road for
        # motor vehicles ("vía para automóviles"), has about 100 crashes a year and is grouped with
        # them.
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
# The 24-hour counts are read too: :func:`city_year_rows` decides from them which municipality-years
# leave a field unread.
MODEL_COLUMNS = list(
    dict.fromkeys(
        ["ANYO", "COD_PROVINCIA", MUNICIPALITY, HOUR, "fatal", "serious"]
        + [str(spec["source"]) for spec in PREDICTORS.values()]
        + [JUNCTION_TYPE, *PLACE_COLUMNS, *RECORDING_OUTCOME]
    )
)
# With the right-of-way flags, which describe how priority was regulated at the junction: the
# columns :func:`junction_coding_table` reads.
JUNCTION_COLUMNS = [*MODEL_COLUMNS, *codes.PRIORI_COLUMNS]
# With the 30-day deaths: the columns ``scripts/model.py`` reads, :func:`outcome_recording_table`
# and the placeholder records (:func:`model_crashes`) included.
RECORDING_COLUMNS = list(dict.fromkeys([*JUNCTION_COLUMNS, "TOTAL_MU30DF"]))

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
    lighting, weather and road surface are not specified, most with the hour 0 and no road named.
    ``attrs["placeholder_records"]`` counts them."""
    from dgt_stats import dgt_coding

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


def pedestrian_struck(crashes: pd.DataFrame) -> pd.Series:
    """The crashes in which a pedestrian was struck."""
    kind = pd.to_numeric(crashes[str(PREDICTORS["crash_type"]["source"])], errors="coerce")
    return kind.isin(_codes("crash_type", "pedestrian struck"))


def pedestrians_among_vehicles(crashes: pd.DataFrame) -> pd.Series:
    """The crashes with a pedestrian struck in the province-years whose records count the
    pedestrians among the vehicles: those in which fewer than ``PEDESTRIAN_ONE_VEHICLE_SHARE`` of
    such crashes have one vehicle. DGT's own table of the vehicles involved holds the same units as
    vehicles of unknown type, so the total alone does not show them."""
    struck = pedestrian_struck(crashes)
    vehicles = pd.to_numeric(crashes[str(PREDICTORS["vehicles"]["source"])], errors="coerce")
    one = struck & vehicles.eq(1).fillna(False).astype(bool)
    keys = [crashes["COD_PROVINCIA"].astype("Int16").astype(str), crashes["ANYO"].astype(int)]
    counts = pd.DataFrame({"struck": struck, "one": one}).groupby(keys)
    share = counts.one.transform("sum") / counts.struck.transform("sum")
    return (struck & share.lt(PEDESTRIAN_ONE_VEHICLE_SHARE)).rename("pedestrian_among_vehicles")


def zone_codes(crashes: pd.DataFrame) -> pd.Series:
    """DGT's zone as the model reads it: as published, except that the crashes on Barcelona's
    rondes that the records code as on urban crossings or urban motorways
    (:func:`dgt_coding.rondes_coded_urban`) are read as on an interurban road. A frame without the
    place columns is read as published."""
    out = pd.to_numeric(crashes["ZONA"], errors="coerce").astype("Int64")
    if not all(column in crashes for column in PLACE_COLUMNS):
        return out
    from dgt_stats import dgt_coding

    rondes = dgt_coding.rondes_coded_urban(crashes)
    return out.mask(rondes, _codes("zone", "interurban road")[0])


def road_codes(crashes: pd.DataFrame) -> pd.Series:
    """DGT's road type as the model reads it: as published, except that code 14 on the streets of
    the province-years that code their urban streets that way (:func:`streets_coded_other`) is
    read as an urban street."""
    out = pd.to_numeric(crashes["TIPO_VIA"], errors="coerce").astype("Int64")
    return out.mask(streets_coded_other(crashes), _codes("road", "urban street")[0])


def _catalan(crashes: pd.DataFrame) -> pd.Series:
    return crashes["COD_PROVINCIA"].astype("Int16").astype(str).isin(CATALAN_PROVINCES)


def crash_type_codes(crashes: pd.DataFrame) -> pd.Series:
    """DGT's crash type as the model reads it: as published, except that code 9 in the Catalan
    provinces' records, where it holds the falls (``CATALAN_FALL_CODE``), is read as a fall."""
    out = pd.to_numeric(crashes["TIPO_ACCIDENTE"], errors="coerce").astype("Int64")
    falls = _catalan(crashes) & out.eq(CATALAN_FALL_CODE).fillna(False).astype(bool)
    return out.mask(falls, _codes("crash_type", "fall")[0])


def city_rows(crashes: pd.DataFrame, city: str = BARCELONA_CITY) -> pd.Series:
    """The crashes recorded in a municipality (``MUNICIPALITY``), by default Barcelona city."""
    return crashes[MUNICIPALITY].astype("string").eq(city).fillna(False).astype(bool)


def crash_type_recording_table(crashes: pd.DataFrame) -> pd.DataFrame:
    """How each place's records give the crash type, among the crashes with a death or a hospital
    admission within 24 hours ("severe") and the others.

    A place is a municipality with at least ``CITY_UNIT_CRASHES`` crashes (a city), or a province
    without its cities (DGT's placeholder municipality codes, ending in 000, are never a city). One
    row per place and crash-type level, the levels as the model reads the codes
    (:func:`crash_type_codes`, before any is left unread): ``severe`` and ``other`` count the
    place's crashes at the level in each group, and ``severe_crashes`` and ``other_crashes`` all
    the place's crashes in each group, so that any region can be summed from the table. A level
    that a force gives according to the outcome has its share of the severe crashes far apart from
    its share of the others, beyond what the other places show: Barcelona city's records give
    "other crash type" and the rear-end or chain collision so (``CITY_NOT_READ_FIELDS``).
    """
    severe = sum(pd.to_numeric(crashes[c], errors="coerce").fillna(0) for c in RECORDING_OUTCOME)
    municipality = crashes[MUNICIPALITY].astype("string")
    real = municipality.str.fullmatch(r"\d{5}").fillna(False) & ~municipality.str.endswith(
        "000"
    ).fillna(True)
    sizes = municipality[real].value_counts()
    cities = set(sizes.index[sizes >= CITY_UNIT_CRASHES])
    province = crashes["COD_PROVINCIA"].astype(int)
    parts = pd.DataFrame(
        {
            "province": province,
            "municipality": municipality.where(municipality.isin(cities), "").fillna(""),
            "crash_type": _level_series(crash_type_codes(crashes), PREDICTORS["crash_type"]),
            "group": severe.gt(0).map({True: "severe", False: "other"}),
        }
    )
    keys = ["province", "municipality"]
    counts = (
        parts.groupby([*keys, "crash_type", "group"]).size().unstack("group", fill_value=0)
    ).reindex(columns=["severe", "other"], fill_value=0)
    totals = parts.groupby([*keys, "group"]).size().unstack("group", fill_value=0)
    totals = totals.reindex(columns=["severe", "other"], fill_value=0).add_suffix("_crashes")
    out = counts.reset_index().merge(totals.reset_index(), on=keys, validate="many_to_one")
    names = codes.labels_for("COD_PROVINCIA")
    split = {int(code[:2]) for code in cities}

    def place(province: int, city: str) -> str:
        name = names.get(str(province), str(province))
        if city:
            return f"{name}, municipality {city}"
        return f"{name}, rest of province" if province in split else name

    out.insert(2, "place", [place(p, c) for p, c in zip(out.province, out.municipality)])
    out.insert(3, "city", out.municipality.ne(""))
    out.insert(4, "catalan", out.province.astype(str).isin(CATALAN_PROVINCES))
    order = {level: i for i, level in enumerate(levels("crash_type"))}
    out = out.assign(_order=out.crash_type.map(order)).sort_values(
        ["province", "municipality", "_order"]
    )
    counts = ("severe", "other", "severe_crashes", "other_crashes")
    return out.drop(columns="_order").astype(dict.fromkeys(counts, int)).reset_index(drop=True)


def _severe_at_recording(crashes: pd.DataFrame) -> pd.Series:
    """A death or a hospital admission within 24 hours (``RECORDING_OUTCOME``)."""
    missing = [column for column in RECORDING_OUTCOME if column not in crashes]
    if missing:
        raise KeyError(f"the city-year rule needs the 24-hour counts: {missing}")
    counts = sum(pd.to_numeric(crashes[c], errors="coerce").fillna(0) for c in RECORDING_OUTCOME)
    return counts.gt(0)


def _unrecorded(crashes: pd.DataFrame, field: str) -> pd.Series:
    """A field left unrecorded: its "unknown" or "not specified" level, as the model reads the
    codes; never the structural "not applicable" (alignment on an urban street)."""
    spec = PREDICTORS[field]
    return _level_series(crashes[str(spec["source"])], spec).isin([UNKNOWN, NOT_SPECIFIED])


def cell_p_values(table: pd.DataFrame) -> pd.Series:
    """For each row of a table with :func:`city_year_recording_table`'s counts, the p-value of a
    Fisher exact test (two-sided) of the share of the severe crashes that leave the field
    unrecorded against the share of the others: how often sampling alone would set the two
    shares as far apart in a cell of that size if the field were recorded alike for both."""
    from scipy import stats

    counts = table[["severe_unrecorded", "severe_crashes", "other_unrecorded", "other_crashes"]]
    values = [
        float(
            stats.fisher_exact(
                [
                    [severe_unrecorded, severe - severe_unrecorded],
                    [other_unrecorded, other - other_unrecorded],
                ]
            ).pvalue
        )
        for severe_unrecorded, severe, other_unrecorded, other in counts.astype(int).itertuples(
            index=False, name=None
        )
    ]
    return pd.Series(values, index=table.index, name="p_value", dtype=float)


def cell_tested(table: pd.DataFrame) -> pd.Series:
    """The rows of a table with :func:`city_year_recording_table`'s counts that the rule could
    name: at least ``MIN_CELL_SEVERE`` severe crashes and ``MIN_CELL_UNRECORDED`` unrecorded. The
    test's correction counts them all (:func:`cell_p_holm`)."""
    return (table.severe_crashes >= MIN_CELL_SEVERE) & (table.unrecorded >= MIN_CELL_UNRECORDED)


def cell_p_holm(table: pd.DataFrame, p_values: pd.Series | None = None) -> pd.Series:
    """The p-values of :func:`cell_p_values` corrected by Holm's step-down method for every row the
    rule could name (:func:`cell_tested`), each field of each cell counting once; empty for the
    other rows. A row's corrected p-value is below ``CELL_ALPHA`` when Holm's method finds its gap
    beyond chance with the chance of naming any row by sampling alone held at ``CELL_ALPHA``."""
    from statsmodels.stats.multitest import multipletests

    p_values = cell_p_values(table) if p_values is None else p_values
    tested = cell_tested(table)
    out = pd.Series(float("nan"), index=table.index, name="p_holm", dtype=float)
    if tested.any():
        out[tested] = multipletests(p_values[tested].to_numpy(), method="holm")[1]
    return out


def city_year_recording_table(crashes: pd.DataFrame) -> pd.DataFrame:
    """How the records of each municipality, year and zone outside the Catalan provinces fill in
    the fields ``CITY_YEAR_FIELDS``, among the crashes with a death or a hospital admission within
    24 hours ("severe") and the others.

    A cell is the crashes of one municipality as DGT codes it (its placeholder codes for small towns
    included), one year and one zone; one police force mostly records each. One row per cell with
    at least ``MIN_CELL_SEVERE`` severe crashes, and per field: the cell's crashes in each group,
    those that leave the field unrecorded (:func:`_unrecorded`), their shares and the ratio of the
    first share to the second. ``outcome_dependent`` applies the Catalan severity model's rule
    (``CELL_MIN_SHARE``, ``CELL_RATIO_LIMIT``), ``p_value`` tests the gap (:func:`cell_p_values`)
    and ``p_holm`` corrects the test for every row with at least ``MIN_CELL_UNRECORDED`` crashes
    unrecorded (:func:`cell_p_holm`); ``not_read`` marks the outcome-dependent rows with at least
    ``MIN_CELL_UNRECORDED`` crashes unrecorded and a corrected p-value below ``CELL_ALPHA``, whose
    field the model does not read in that cell (:func:`city_year_rows`). The Catalan provinces'
    records are left out: of these fields the model reads the junction alone there, and the Servei
    Català de Trànsit's file says of the same crashes where they were."""
    severe = _severe_at_recording(crashes)
    province = crashes["COD_PROVINCIA"].astype(int)
    outside = ~crashes["COD_PROVINCIA"].astype("Int16").astype(str).isin(CATALAN_PROVINCES)
    parts = pd.DataFrame(
        {
            "province": province,
            "municipality": crashes[MUNICIPALITY].astype("string").fillna("").astype(str),
            "year": crashes["ANYO"].astype(int),
            "zone": _level_series(crashes["ZONA"], PREDICTORS["zone"]),
            "severe": severe,
            **{field: _unrecorded(crashes, field) for field in CITY_YEAR_FIELDS},
        }
    )[outside.to_numpy()]
    keys = ["province", "municipality", "year", "zone"]
    grouped = parts.groupby([*keys, "severe"])
    counts = (
        grouped.size().unstack("severe", fill_value=0).reindex(columns=[True, False], fill_value=0)
    )
    counts.columns = ["severe_crashes", "other_crashes"]
    counts = counts[counts.severe_crashes >= MIN_CELL_SEVERE]
    unrecorded = (
        grouped[list(CITY_YEAR_FIELDS)]
        .sum()
        .unstack("severe", fill_value=0)
        .reindex(
            columns=pd.MultiIndex.from_product([CITY_YEAR_FIELDS, [True, False]]), fill_value=0
        )
    )
    names = codes.labels_for("COD_PROVINCIA")
    rows = []
    for field in CITY_YEAR_FIELDS:
        part = counts.copy()
        part["severe_unrecorded"] = unrecorded[(field, True)].reindex(part.index, fill_value=0)
        part["other_unrecorded"] = unrecorded[(field, False)].reindex(part.index, fill_value=0)
        part.insert(0, "field", field)
        rows.append(part.reset_index())
    out = pd.concat(rows, ignore_index=True)
    out["unrecorded"] = out.severe_unrecorded + out.other_unrecorded
    out["unrecorded_share_severe"] = out.severe_unrecorded / out.severe_crashes
    out["unrecorded_share_other"] = out.other_unrecorded / out.other_crashes.where(
        out.other_crashes > 0
    )
    out["ratio_severe_to_other"] = out.unrecorded_share_severe / out.unrecorded_share_other.where(
        out.unrecorded_share_other > 0
    )
    ratio = out.ratio_severe_to_other
    out["outcome_dependent"] = (out.unrecorded_share_other >= CELL_MIN_SHARE) & (
        (ratio <= 1 / CELL_RATIO_LIMIT) | (ratio >= CELL_RATIO_LIMIT)
    )
    out["p_value"] = cell_p_values(out)
    out["p_holm"] = cell_p_holm(out, out.p_value)
    # A row the correction does not count has no corrected p-value, and is never left unread.
    out["not_read"] = (
        out.outcome_dependent & (out.unrecorded >= MIN_CELL_UNRECORDED) & (out.p_holm < CELL_ALPHA)
    )
    out["province_name"] = [names.get(str(p), str(p)) for p in out.province]
    out["city"] = out.municipality.map(CITY_NAMES).fillna("")
    out["field_label"] = out.field.map(PREDICTOR_LABELS)
    order = {field: i for i, field in enumerate(CITY_YEAR_FIELDS)}
    out = out.assign(_order=out.field.map(order)).sort_values(
        ["province", "municipality", "year", "zone", "_order"]
    )
    counts_columns = [
        "severe_crashes",
        "other_crashes",
        "severe_unrecorded",
        "other_unrecorded",
        "unrecorded",
    ]
    columns = [
        "province",
        "province_name",
        "municipality",
        "city",
        "year",
        "zone",
        "field",
        "field_label",
        *counts_columns,
        "unrecorded_share_severe",
        "unrecorded_share_other",
        "ratio_severe_to_other",
        "outcome_dependent",
        "p_value",
        "p_holm",
        "not_read",
    ]
    out = out[columns].astype(dict.fromkeys(counts_columns, int))
    return out.reset_index(drop=True)


def city_years_not_read(table: pd.DataFrame) -> pd.DataFrame:
    """The cells of :func:`city_year_recording_table` (as written or read back from its CSV) whose
    fields the model leaves unread: one row per cell, with its city's name, its fields in predictor
    order (``fields``) and the crashes that leave them unrecorded (``unrecorded``, the most of any
    of its fields), largest city first."""
    rows = table[table.not_read.astype(bool)].copy()
    rows["city"] = rows.city.fillna("").astype(str)
    order = {field: i for i, field in enumerate(CITY_YEAR_FIELDS)}
    rows["_order"] = rows.field.map(order)
    keys = ["city", "province", "year", "zone"]
    cells = (
        rows.sort_values([*keys, "_order"])
        .groupby(keys, sort=False)
        .agg(
            fields=("field", tuple),
            unrecorded=("unrecorded", "max"),
            crashes=("severe_crashes", "first"),
            other_crashes=("other_crashes", "first"),
        )
        .reset_index()
    )
    cells["crashes"] = cells.crashes + cells.other_crashes
    size = cells.groupby("city").unrecorded.transform("sum")
    cells = cells.assign(_size=size).sort_values(
        ["_size", "city", "year"], ascending=[False, True, True]
    )
    return cells.drop(columns=["_size", "other_crashes"]).reset_index(drop=True)


def city_years_in_text(table: pd.DataFrame, with_fields: bool = True) -> str:
    """The cells the model leaves unread, in words: "Donostia/San Sebastián's records of 2023
    (weather and road surface) and 2024 (lighting, ...), Málaga's of 2018 (...)", or without the
    fields "Donostia/San Sebastián's records of 2023 and 2024, ..."."""
    cells = city_years_not_read(table)
    parts = []
    for i, (city, rows) in enumerate(cells.groupby("city", sort=False)):
        years = _join_words(
            [
                f"{int(row.year)} ({labels_in_text(tuple(row.fields))})"
                if with_fields
                else str(int(row.year))
                for row in rows.itertuples()
            ]
        )
        parts.append(f"{city}'s {'records ' if i == 0 else ''}of {years}")
    return _join_words(parts)


def _join_words(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def city_year_rows(
    crashes: pd.DataFrame, table: pd.DataFrame | None = None
) -> dict[str, pd.Series]:
    """For each field of ``CITY_YEAR_FIELDS``, the crashes of the municipality-year-zone cells whose
    records fill it in according to the outcome (``not_read`` in
    :func:`city_year_recording_table`): every crash of such a cell, with the outcome or without,
    so that the level they take in the field carries nothing about which of them had it."""
    table = city_year_recording_table(crashes) if table is None else table
    keys = pd.MultiIndex.from_arrays(
        [
            crashes["COD_PROVINCIA"].astype(int),
            crashes[MUNICIPALITY].astype("string").fillna("").astype(str),
            crashes["ANYO"].astype(int),
            _level_series(crashes["ZONA"], PREDICTORS["zone"]),
        ]
    )
    out = {}
    for field in CITY_YEAR_FIELDS:
        cells = table[table.field.eq(field) & table.not_read.astype(bool)]
        index = pd.MultiIndex.from_frame(
            cells[["province", "municipality", "year", "zone"]].astype(
                {"province": int, "municipality": str, "year": int, "zone": str}
            )
        )
        out[field] = pd.Series(keys.isin(index), index=crashes.index, name=field)
    return out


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


def _hour_zero(crashes: pd.DataFrame) -> pd.Series:
    """The crashes recorded at hour 0, from midnight to 00:59."""
    return pd.to_numeric(crashes[HOUR], errors="coerce").eq(0).fillna(False).astype(bool)


def _in_city_years(crashes: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    """The crashes of the municipality-years in ``rows`` of :func:`city_coding_table`."""
    keys = pd.MultiIndex.from_arrays(
        [
            crashes[MUNICIPALITY].astype("string").fillna("").astype(str),
            crashes["ANYO"].astype(int),
        ]
    )
    wanted = pd.MultiIndex.from_arrays([rows.municipality.astype(str), rows.year.astype(int)])
    return pd.Series(keys.isin(wanted), index=crashes.index)


def city_coding_table(crashes: pd.DataFrame, flags: pd.DataFrame | None = None) -> pd.DataFrame:
    """The junction flag and hour 0 in each municipality's records by year, with the two rules that
    find the years in which a city's records code either their own way.

    One row per municipality (DGT's codes for small towns, ending in 000, aside) and year with at
    least ``CITY_YEAR_CRASHES`` crashes. ``at_junction`` counts the crashes at a junction as the
    model reads the flag (:func:`junction_codes`), so that the Catalan provinces' inverted years are
    not a change; ``junction_change`` is the share's change from the year before, empty where that
    year has no row, and ``junction_jump`` marks a change the rule finds (``JUNCTION_JUMP``,
    ``JUNCTION_JUMP_CRASHES``, ``JUNCTION_JUMP_MOVED``). ``junction_low`` marks, in a municipality
    with such a change, the years with at least ``JUNCTION_JUMP_CRASHES`` crashes whose share lies
    ``JUNCTION_JUMP`` or more below the highest of them. ``hour_zero`` counts the crashes at hour 0
    and ``hour_zero_daylight`` those of them coded in daylight, which no crash at that hour is;
    ``hour_filled`` marks the years that give hour 0 to crashes with no hour recorded
    (``HOUR_FILLED_CRASHES``, ``HOUR_FILLED_SHARE``).
    """
    municipality = crashes[MUNICIPALITY].astype("string")
    named = municipality.str.fullmatch(r"\d{5}").fillna(False) & ~municipality.str.endswith(
        "000"
    ).fillna(True)
    at = junction_codes(crashes, JUNCTION_TREATMENT, flags).eq(_junction_code(AT_JUNCTION))
    zero = _hour_zero(crashes)
    lighting = pd.to_numeric(crashes[str(PREDICTORS["lighting"]["source"])], errors="coerce")
    parts = pd.DataFrame(
        {
            "province": crashes["COD_PROVINCIA"].astype(int),
            "municipality": municipality.fillna("").astype(str),
            "year": crashes["ANYO"].astype(int),
            "crashes": True,
            "at_junction": at.fillna(False).astype(bool),
            "hour_zero": zero,
            "hour_zero_daylight": zero & lighting.isin(_codes("lighting", "daylight")),
        }
    )[named.to_numpy(dtype=bool)]
    out = parts.groupby(["province", "municipality", "year"]).sum().astype(int).reset_index()
    out = out[out.crashes >= CITY_YEAR_CRASHES].reset_index(drop=True)
    city = out.municipality
    out["share_at_junction"] = out.at_junction / out.crashes
    before = out.groupby(city)[["year", "crashes", "share_at_junction"]].shift()
    follows = (out.year - before.year).eq(1)
    out["junction_change"] = (out.share_at_junction - before.share_at_junction).where(follows)
    smaller = out.crashes.where(out.crashes <= before.crashes, before.crashes)
    out["junction_jump"] = (
        (out.junction_change.abs() >= JUNCTION_JUMP)
        & (smaller >= JUNCTION_JUMP_CRASHES)
        & (out.junction_change.abs() * smaller >= JUNCTION_JUMP_MOVED)
    )
    large = out.share_at_junction.where(out.crashes >= JUNCTION_JUMP_CRASHES)
    out["junction_low"] = out.junction_jump.groupby(city).transform("any") & (
        large <= large.groupby(city).transform("max") - JUNCTION_JUMP
    )
    out["hour_filled"] = (out.hour_zero_daylight >= HOUR_FILLED_CRASHES) & (
        out.hour_zero_daylight >= HOUR_FILLED_SHARE * out.crashes
    )
    names = codes.labels_for("COD_PROVINCIA")
    out.insert(1, "province_name", [names.get(str(p), str(p)) for p in out.province])
    out.insert(3, "city", out.municipality.map(CITY_NAMES).fillna(""))
    columns = [
        "province",
        "province_name",
        "municipality",
        "city",
        "year",
        "crashes",
        "at_junction",
        "share_at_junction",
        "junction_change",
        "junction_jump",
        "junction_low",
        "hour_zero",
        "hour_zero_daylight",
        "hour_filled",
    ]
    return out[columns]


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
    """Map raw values to level labels: missing markers first, then the map, then the fallback.

    A value neither in the map nor a missing marker raises where the fallback is "not specified",
    which it is not; a predictor whose fallback is a level of its own (three or more vehicles) gives
    it that level."""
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
    if fallback == NOT_SPECIFIED:
        marker = numeric.isin((codes.NOT_APPLICABLE_CODE, codes.NOT_SPECIFIED_CODE))
        stray = values.notna() & matched.isna() & ~marker
        if stray.any():
            raise ValueError(
                f"{spec['source']} values with no level: {sorted(set(values[stray]), key=str)}"
            )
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
    if predictor in (*NOT_READ_FIELDS, *CITY_NOT_READ_FIELDS, *PEDESTRIAN_NOT_READ_FIELDS):
        extra.append(NOT_READ)
    if predictor in CITY_YEAR_FIELDS:
        extra.append(NOT_READ_CITY_YEAR)
    return base + [level for level in dict.fromkeys(extra) if level not in base]


def model_frame(
    crashes: pd.DataFrame | None = None,
    junction: str = JUNCTION_TREATMENT,
    not_read: tuple[str, ...] = NOT_READ_FIELDS,
    city_not_read: tuple[str, ...] = CITY_NOT_READ_FIELDS,
    city_years: bool = True,
) -> pd.DataFrame:
    """One row per crash: outcomes, province, municipality, numeric ``crash_year`` and every
    predictor as an ordered categorical (``year`` is the categorical predictor).

    The junction predictor reads DGT's flag through :func:`junction_codes` with ``junction`` as
    the treatment of the province-years whose flag is inverted, the road type through
    :func:`road_codes` and the crash type through :func:`crash_type_codes`. Every crash in the
    Catalan provinces' records takes ``NOT_READ`` in the fields of ``not_read``, and every crash in
    Barcelona city's in those of ``city_not_read``; ``models.location_sensitivity`` passes an empty
    ``not_read`` to read the Catalan fields as recorded, for comparison only. With ``city_years``,
    every crash of a municipality-year-zone cell whose records fill a field in according to the
    outcome takes ``NOT_READ_CITY_YEAR`` in that field (:func:`city_year_rows`); ``False`` reads
    those fields as recorded, for comparison only (``models.city_year_sensitivity``). A crash whose
    pedestrians the records count as vehicles (:func:`pedestrians_among_vehicles`) takes
    ``NOT_READ`` in the vehicle count.

    Two more columns mark the crashes that ``models.CITY_REGIMES`` refits the model without:
    ``LOW_JUNCTION`` those of the city-years whose junction flag has fallen, and ``HOUR_FILLED``
    those at hour 0 in the city-years that give it to crashes with no hour
    (:func:`city_coding_table`)."""
    if crashes is None:
        crashes = pd.read_parquet(PROCESSED_CRASHES, columns=MODEL_COLUMNS)
    unknown_fields = (set(not_read) - set(NOT_READ_FIELDS)) | (
        set(city_not_read) - set(CITY_NOT_READ_FIELDS)
    )
    if unknown_fields:
        raise ValueError(f"fields the model always reads: {sorted(unknown_fields)}")
    cells = city_year_recording_table(crashes) if city_years else None
    unread_cells = city_year_rows(crashes, cells) if cells is not None else {}
    out = pd.DataFrame(index=crashes.index)
    out["crash_year"] = crashes["ANYO"].astype("int16")
    out["province"] = crashes["COD_PROVINCIA"].astype("Int16").astype(str)
    out["municipality"] = crashes[MUNICIPALITY].astype("string").fillna("").astype(str)
    for outcome in OUTCOMES:
        out[outcome] = crashes[outcome].astype(bool)
    catalan = out.province.isin(CATALAN_PROVINCES)
    city = city_rows(crashes)
    flags = junction_flags(crashes)
    inverted = inverted_junction_rows(crashes, flags)
    streets = streets_coded_other(crashes)
    counted = pedestrians_among_vehicles(crashes)
    cities = city_coding_table(crashes, flags)
    out[LOW_JUNCTION] = _in_city_years(crashes, cities[cities.junction_low])
    out[HOUR_FILLED] = _in_city_years(crashes, cities[cities.hour_filled]) & _hour_zero(crashes)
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
        elif name == "crash_type":
            raw = crash_type_codes(crashes)
        mapped = _level_series(raw, spec)
        reference = str(list(spec["levels"])[0])  # type: ignore[index]
        for source_level, target in dict(spec.get("fold", {})).items():  # type: ignore[union-attr]
            mapped[mapped == source_level] = target
        if name in not_read:
            mapped[catalan] = NOT_READ
        if name in city_not_read:
            mapped[city] = NOT_READ
        if name in PEDESTRIAN_NOT_READ_FIELDS:
            mapped[counted] = NOT_READ
        if name in unread_cells:
            mapped[unread_cells[name].to_numpy()] = NOT_READ_CITY_YEAR
        counts = mapped.value_counts()
        # A level that marks a field not read is never merged: its crashes would be read as
        # recorded at the reference.
        small = {
            str(level): int(count)
            for level, count in counts.items()
            if count < MIN_LEVEL_CRASHES and level != reference and level not in NOT_READ_LEVELS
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
    out.attrs["city_not_read"] = tuple(city_not_read)
    out.attrs["city_not_read_crashes"] = int(city.sum()) if city_not_read else 0
    # The province-years whose records count the pedestrians struck among the vehicles, and the
    # crashes whose vehicle count is left unread for it.
    pairs = flags.loc[counted, ["province", "year"]].drop_duplicates()
    out.attrs["vehicles_not_read"] = sorted(
        (int(province), int(year)) for province, year in zip(pairs.province, pairs.year)
    )
    out.attrs["vehicles_not_read_crashes"] = int(counted.sum())
    # The crashes of the municipality-year-zone cells left unread, field by field.
    out.attrs["city_years_not_read"] = {
        name: int(rows.sum()) for name, rows in unread_cells.items() if rows.any()
    }
    # The Catalan crashes coded 9 that the model reads as falls (Barcelona city's included only
    # when its crash type is read).
    falls = crash_type_codes(crashes).ne(
        pd.to_numeric(crashes["TIPO_ACCIDENTE"], errors="coerce").astype("Int64")
    )
    falls = falls.fillna(False).astype(bool)
    if "crash_type" in city_not_read:
        falls &= ~city
    out.attrs["falls_recoded_crashes"] = int(falls.sum())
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
