"""How each source came to exist: a data-generating-process comparison, computed where it can be.

For every source the project reads, the same questions: who records it, what one row is, what
gets a row (the inclusion rule), how severity is defined, which places and years it covers, when
each kind of variable becomes known, what is observed directly and what is coded afterwards, how
missing and "not specified" values behave, which identifiers exist, and which recording artefacts
are known. Each answer carries its basis:

* ``measured``: computed from the file by this module;
* ``reconciled``: measured against another source on the cases both hold;
* ``file``: read off the file's own columns or codes (a label, a coding);
* ``documentation``: the publisher's dictionary, catalogue record or download page (in the
  manifest), used for definitions only, never for observations.

Writes ``reports/tables/source_comparison.csv`` (one row per source and question).
"""

from __future__ import annotations

import pandas as pd

from dgt_stats import dgt_coding, features, io_population
from dgt_stats.microdata import sources
from dgt_stats.paths import DGT_PROCESSED_CRASHES, PROCESSED_DATA_DIR, TABLES_DIR

TABLE = TABLES_DIR / "source_comparison.csv"
QUESTIONS = (
    "who records",
    "unit of observation",
    "inclusion rule",
    "severity definition",
    "geography",
    "time coverage",
    "when variables are known",
    "observed or coded afterwards",
    "missing and not specified",
    "identifiers",
    "known recording artefacts",
    "used for",
    "never used for",
)


def _table(name: str) -> pd.DataFrame | None:
    path = TABLES_DIR / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


# Counts under ten are written as words.
NUMBER_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def _count(value: int) -> str:
    return NUMBER_WORDS[value] if 0 <= value < len(NUMBER_WORDS) else f"{value:,}"


def _years(values: pd.Series) -> str:
    years = pd.to_numeric(values, errors="coerce").dropna().astype(int)
    return f"{years.min()}-{years.max()}" if years.min() != years.max() else str(years.min())


# ----------------------------------------------------------------------------- DGT
def dgt_microdata() -> list[tuple[str, str, str]]:
    frame = pd.read_parquet(
        DGT_PROCESSED_CRASHES,
        columns=[
            "ANYO",
            "ID_ACCIDENTE",
            "COD_PROVINCIA",
            "TOTAL_MU24H",
            "TOTAL_MU30DF",
            "TOTAL_HG24H",
        ],
    )
    d24 = pd.to_numeric(frame.TOTAL_MU24H, errors="coerce").fillna(0)
    d30 = pd.to_numeric(frame.TOTAL_MU30DF, errors="coerce").fillna(0)
    later = (d30.sum() - d24.sum()) / d30.sum()
    duplicates = int(frame.duplicated(["ANYO", "ID_ACCIDENTE"]).sum())
    regional = _table("dgt_audit_regional")
    if regional is not None:
        missing = (
            f"median share unrecorded (not specified, unknown or blank, among the crashes each "
            f"field applies to) over {len(regional)} circumstance fields "
            f"{regional.unrecorded_share.median():.1%}, "
            f"highest {regional.unrecorded_share.max():.0%} "
            f"({regional.loc[regional.unrecorded_share.idxmax(), 'field']}); "
            f"{int((~regional.comparable_across_provinces).sum())} fields vary by more than 10 "
            "points between provinces"
        )
    else:
        missing = "run `scripts/microdata.py analyse` for the measured shares"
    artefacts = _dgt_artefacts()
    return [
        (
            "who records",
            "compiled and published by the Dirección General de Tráfico (catalogue "
            "record); the recording police force is not a column of the file",
            "documentation",
        ),
        (
            "unit of observation",
            f"one crash with victims; {len(frame):,} rows, {duplicates} "
            "duplicate keys (year, ID_ACCIDENTE)",
            "measured",
        ),
        (
            "inclusion rule",
            "every crash with at least one victim on a public road, urban or "
            "interurban; rows reproduce the yearbook's annual crash totals",
            "reconciled",
        ),
        (
            "severity definition",
            "deaths within 24 hours and within 30 days, hospitalised over "
            f"24 hours, slight injuries, as separate counts; {later:.1%} of 30-day deaths occur "
            "after the first 24 hours",
            "measured",
        ),
        (
            "geography",
            f"{frame.COD_PROVINCIA.nunique()} provinces and municipality codes; urban "
            "or interurban zone",
            "measured",
        ),
        ("time coverage", _years(frame.ANYO), "measured"),
        (
            "when variables are known",
            "time, place, road and conditions at the scene; 30-day "
            "deaths after a follow-up of a month",
            "file",
        ),
        (
            "observed or coded afterwards",
            "circumstance codes describe the scene; no cause or "
            "contributory-factor field in the crash file",
            "file",
        ),
        ("missing and not specified", missing, "measured"),
        (
            "identifiers",
            "ID_ACCIDENTE unique within a year; no person or vehicle file in the "
            "repository; no key shared with the regional files",
            "measured",
        ),
        ("known recording artefacts", artefacts, "measured"),
        (
            "used for",
            "national trends, province and year comparisons, shares by zone and road",
            "documentation",
        ),
        (
            "never used for",
            "linking records to the Catalan or Barcelona files; denominators for "
            "individual crashes",
            "documentation",
        ),
    ]


def _join_words(items: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# The fewest crashes with a death or a hospital admission within 24 hours that a city or province
# needs to be set beside Barcelona city in its crash types, as on the association page.
MIN_PLACE_SEVERE = 300


def _outcome_filled(recording: pd.DataFrame, crash_types: pd.DataFrame) -> dict[str, bool]:
    """The evidence that the Catalan provinces' records fill lighting, road surface and alignment
    in according to the outcome, and Barcelona city's records the crash type, from the model's
    recording tables (``features.outcome_recording_table`` and
    ``features.crash_type_recording_table``): shares of the crashes with a death or a hospital
    admission within 24 hours ("severe") and of the others. A claim that stops holding stops the
    source comparison."""
    catalan = recording[recording.catalan.astype(bool)].sum(numeric_only=True)

    def share(group: str, part: str, whole: str) -> float:
        return float(catalan[f"{group}_{part}"]) / float(catalan[f"{group}_{whole}"])

    limit = features.CELL_RATIO_LIMIT
    types = crash_types.assign(
        ratio=(crash_types.severe / crash_types.severe_crashes)
        / (crash_types.other / crash_types.other_crashes)
    )
    city = pd.to_numeric(types.municipality, errors="coerce").eq(int(features.BARCELONA_CITY))
    other_type = types.crash_type.eq("other crash type")
    places = types[~city & other_type & (types.severe_crashes >= MIN_PLACE_SEVERE)].ratio
    city_ratio = types[city & other_type].ratio
    return {
        "the Catalan records leave the alignment off urban streets unknown for most crashes "
        "without the outcome and for a minority of those with it": share(
            "other", "off_street_alignment_unknown", "off_street"
        )
        > 0.5
        and share("severe", "off_street_alignment_unknown", "off_street") < 0.5,
        "in rain they code the road surface dry for most crashes with the outcome and wet for "
        "most others": share("severe", "rain_dry", "rain") > 0.5
        and share("other", "rain_wet", "rain") > 0.5,
        "between 01:00 and 04:59 they code the crashes with the outcome in daylight at least the "
        "rule's factor as often as the others": share("severe", "dark_hours_daylight", "dark_hours")
        >= limit * share("other", "dark_hours_daylight", "dark_hours"),
        "Barcelona city's records give 'other crash type' to the crashes with the outcome at a "
        "fraction of its share of the others, far below every other place's": len(city_ratio) == 1
        and float(city_ratio.iloc[0]) <= 1 / limit
        and not places.empty
        and float(places.min()) > 3 * float(city_ratio.iloc[0]),
    }


def _dgt_artefacts() -> str:
    """The DGT file's known recording artefacts, with the outcome-recording count and the coding
    breaks of the crash type, zone and missing values measured from the audit tables."""
    text = (
        "unrecorded shares differ between provinces; from 2023 the Catalan provinces give "
        "the junction flag inverted; fog and wind are recorded only when present, and some "
        "province-years code them the other way (see `dgt_audit_junction_coding` and "
        "`dgt_audit_presence_coding`)"
    )
    outcome = _table("dgt_audit_outcome_recording")
    if outcome is None:
        text += "; run `scripts/microdata.py analyse` for the outcome-recording check"
    else:
        text += (
            f"; {_count(len(dgt_coding.outcome_dependent_fields(outcome)))} fields have an "
            "unrecorded share that differs by a factor of "
            f"{dgt_coding.OUTCOME_RATIO_LIMIT:.1f} or more between the crashes with a death "
            "within 30 days and the others, in the Catalan provinces or the rest of Spain "
            "(`dgt_audit_outcome_recording`)"
        )
    places, falls = _table("dgt_audit_place_coding"), _table("dgt_audit_fall_coding")
    if places is None or falls is None:
        return text + "; run `scripts/microdata.py analyse` for the crash-type coding breaks"
    failed = [
        claim
        for claim, holds in dgt_coding.regional_break_checks(places, falls).items()
        if not holds
    ]
    if failed:
        raise ValueError(f"source comparison: coding breaks no longer hold: {failed}")
    first, last = int(places.year.min()), int(places.year.max())
    catalan = places[places.place.isin(["Barcelona city", "Catalonia outside Barcelona city"])]
    animal = catalan.groupby("year")[f"code_{dgt_coding.ANIMAL_CODE}"].sum()
    early = dgt_coding.EARLY_LAST_YEAR
    other_year = dgt_coding.BASQUE_OTHER_YEAR
    text += (
        "; the Catalan provinces code falls as overturns, have no chain-collision code and code "
        f"animal strikes only from {int(animal.index[animal > 0].min())}; Barcelona city's crash "
        f"type changes between {first} and {dgt_coding.BARCELONA_SETTLED}; Madrid city's zone, "
        "weather, run-offs and head-on and side collisions, and Andalusia's weather and surface, "
        f"change after {early}; the Basque Country's records code no falls and more chain "
        f"collisions in {first}, collisions with an obstacle where their other years code "
        f"run-offs in {first + 1}-{other_year - 1}, several times the rest of Spain's share of "
        f"crashes as other crash types until {other_year} (most in {other_year}) and as "
        f"overturns until {dgt_coding.BASQUE_OVERTURN_UNTIL}, more crashes as falls from "
        f"{dgt_coding.BASQUE_FALL_FROM}, and more missing values in {first} and {last} "
        "(`dgt_audit_place_coding` and `dgt_audit_fall_coding`)"
    )
    recording, crash_types = _table("q3_outcome_recording"), _table("q3_crash_type_recording")
    city_years = _table("q3_city_year_recording")
    if recording is None or crash_types is None or city_years is None:
        return text + "; run `scripts/model.py` for the fields recorded by the outcome"
    failed = [
        claim for claim, holds in _outcome_filled(recording, crash_types).items() if not holds
    ]
    if failed:
        raise ValueError(f"source comparison: outcome-filled fields no longer hold: {failed}")
    catalan_fields = _join_words(
        [features.PREDICTOR_LABELS[name].lower() for name in features.OUTCOME_FILLED_FIELDS]
    )
    city_fields = _join_words(
        [features.PREDICTOR_LABELS[name].lower() for name in features.CITY_NOT_READ_FIELDS]
    )
    text += (
        f"; the Catalan provinces' records fill the {catalan_fields} in according to the "
        f"outcome, and Barcelona city's records the {city_fields}, so the association analysis "
        "leaves those fields unread there (`q3_outcome_recording` and "
        "`q3_crash_type_recording`)"
    )
    cells = features.city_years_not_read(city_years)
    flagged = set(city_years.field[city_years.not_read.astype(bool)])
    fields = [features.PREDICTOR_LABELS[name].lower() for name in features.PREDICTORS]
    fields = [label for name, label in zip(features.PREDICTORS, fields) if name in flagged]
    named = fields[0] if len(fields) == 1 else ", ".join(fields[:-1]) + " or " + fields[-1]
    return text + (
        f"; on their urban streets, {features.city_years_in_text(city_years, with_fields=False)} "
        f"fill the {named} in according to the outcome, {_count(len(cells))} city-years outside "
        "Catalonia whose fields it leaves unread as well (`q3_city_year_recording`)"
    )


def dgt_aggregates() -> list[tuple[str, str, str]]:
    tables = [
        row
        for row in sources.read_manifest()
        if row["path"].startswith(("dgt/tables", "dgt/census", "dgt/km"))
    ]
    population = io_population.read_population()
    return [
        (
            "who records",
            "DGT (yearbook series, statistical tables, driver census, kilometre "
            "estimates from vehicle inspections); INE (resident population)",
            "documentation",
        ),
        (
            "unit of observation",
            "published aggregates: a count for a year (and province, age, "
            f"sex or vehicle type); {len(tables)} DGT files; INE residents by province, age and sex "
            f"({len(population):,} rows)",
            "measured",
        ),
        (
            "inclusion rule",
            "as published; the crash series reconcile with the crash microdata year by year",
            "reconciled",
        ),
        (
            "severity definition",
            "deaths within 30 days (the monthly series is also published with deaths within 24 "
            "hours); hospitalised injuries",
            "documentation",
        ),
        (
            "geography",
            f"Spain and its {population.loc[population.province_code.str.isdigit(), 'province_code'].nunique()} provinces",
            "measured",
        ),
        (
            "time coverage",
            f"yearbook series from 1993; residents {_years(population.year)}",
            "measured",
        ),
        ("when variables are known", "after the year closes", "documentation"),
        (
            "observed or coded afterwards",
            "aggregated from records; kilometres are model "
            "estimates from inspection odometer readings, by owner age not driver age",
            "documentation",
        ),
        (
            "missing and not specified",
            "a published table has no missing cells; categories such "
            "as 'unknown age' are reported as their own rows",
            "file",
        ),
        ("identifiers", "none below the published cell", "file"),
        (
            "known recording artefacts",
            "category changes between yearbook editions (for example "
            "personal mobility vehicles get their own column from 2020)",
            "file",
        ),
        (
            "used for",
            "trends, exposure and denominators at the level they are published "
            "(Spain or province, year)",
            "documentation",
        ),
        (
            "never used for",
            "rates for individual crashes; per-km rates by driver age (the "
            "kilometres are by owner age)",
            "documentation",
        ),
    ]


# ----------------------------------------------------------------------------- Catalonia
def catalonia_file() -> list[tuple[str, str, str]]:
    frame = pd.read_parquet(
        PROCESSED_DATA_DIR / "catalonia_severe_crashes.parquet",
        columns=["Any", "nomMun", "nomDem", "D_GRAVETAT"],
    )
    comparison = _table("cat_vs_dgt_province_year")
    artefacts = _table("ml_recording_artefacts")
    if comparison is not None:
        equal = int((comparison.ratio_fatal_24h == 1).sum())
        severe = (
            comparison.cat_crashes_fatal_or_serious / comparison.dgt_crashes_fatal_or_serious_24h
        )
        reconciliation = (
            f"fatal crashes equal DGT's crashes with a death within 24 hours in {equal} of "
            f"{len(comparison)} province-years; all crashes within "
            f"{(severe - 1).abs().max():.1%} of DGT's crashes with a death or serious injury "
            "within 24 hours"
        )
    else:
        reconciliation = "run `scripts/microdata.py analyse` for the reconciliation"
    if artefacts is not None:
        dependent = artefacts[artefacts.verdict.eq("outcome-dependent recording")]
        artefact_text = (
            f"{len(dependent)} placeholder levels ('Sense especificar' or an unexplained NA) are "
            "much rarer among fatal crashes (outcome-dependent recording): "
            + ", ".join(sorted(dependent.column.unique()))
            + "; these fields are not used in the severity model"
        )
    else:
        artefact_text = "run `scripts/microdata.py features` for the recording check"
    fatal = frame.D_GRAVETAT.astype(str).str.contains("mortal", case=False).sum()
    return [
        (
            "who records",
            "published by the Servei Català de Trànsit; the recording body is not a "
            "column of the file",
            "documentation",
        ),
        (
            "unit of observation",
            f"one crash; {len(frame):,} rows; no identifier in the source "
            "(a surrogate cat_crash_id is assigned)",
            "measured",
        ),
        (
            "inclusion rule",
            "crashes with at least one death or serious injury; " + reconciliation,
            "reconciled",
        ),
        (
            "severity definition",
            f"D_GRAVETAT 'Accident mortal' ({fatal:,} crashes) or 'Accident "
            "greu'; the death count matches DGT's 24-hour definition (see the inclusion rule)",
            "reconciled",
        ),
        (
            "geography",
            f"{frame.nomDem.nunique()} demarcations, {frame.nomMun.nunique()} "
            "municipalities, road and kilometre point",
            "measured",
        ),
        ("time coverage", _years(frame.Any), "measured"),
        (
            "when variables are known",
            "place, road, conditions and units involved at the scene; "
            "the D_INFLUIT_* 'influence' fields and several road descriptors after the report is "
            "completed",
            "file",
        ),
        (
            "observed or coded afterwards",
            "the D_INFLUIT_* fields record whether a condition "
            "'influenced' the crash: a judgement coded afterwards, not an observation",
            "file",
        ),
        (
            "missing and not specified",
            "'Sense especificar' and NA placeholders; NA is structural "
            "for some fields (no road owner on urban streets)",
            "measured",
        ),
        ("identifiers", "none; no person or vehicle rows", "file"),
        ("known recording artefacts", artefact_text, "measured"),
        (
            "used for",
            "the model of whether a severe crash was fatal and its tests on held-out years "
            "and places",
            "documentation",
        ),
        (
            "never used for",
            "crash frequency (no slight-injury crashes); driving speed (the speed "
            "field is the road's limit); linking records to DGT or Barcelona",
            "documentation",
        ),
    ]


# ----------------------------------------------------------------------------- Barcelona
def barcelona_files() -> list[tuple[str, str, str]]:
    crashes = pd.read_parquet(PROCESSED_DATA_DIR / "barcelona_accidents.parquet")
    people = pd.read_parquet(PROCESSED_DATA_DIR / "barcelona_people.parquet")
    structure = _table("mq_bcn_structure")
    victim = people.victimisation.astype(str).value_counts()
    vehicle_rows = int(structure.set_index("table").loc["bcn_vehicles", "rows"])
    vehicle_text = (
        f"; {vehicle_rows:,} vehicle rows against {int(crashes.n_vehicles.sum()):,} vehicles the "
        "crash table reports, so vehicle rows are not unique vehicles"
    )
    tables_text = (
        ", ".join(f"{r.table} {r.rows:,}" for r in structure.itertuples())
        if structure is not None
        else ""
    )
    return [
        (
            "who records",
            "the Guàrdia Urbana (municipal police); published by the Ajuntament de Barcelona",
            "documentation",
        ),
        ("unit of observation", f"six tables keyed by Numero_expedient: {tables_text}", "measured"),
        (
            "inclusion rule",
            "crashes the Guàrdia Urbana handled in the city, with or without "
            f"injury: {int(crashes.n_victims.eq(0).sum()):,} of {len(crashes):,} crashes have no "
            "victim",
            "measured",
        ),
        (
            "severity definition",
            "per person: died within 24 hours "
            f"({victim.get('died_within_24h', 0)}), died after 24 hours "
            f"({victim.get('died_after_24h', 0)}), hospitalised over 24 hours "
            f"({victim.get('serious_hospital_over_24h', 0)}), slight injuries in three kinds, "
            f"uninjured; not recorded for {victim.get('not_recorded', 0):,} person records",
            "measured",
        ),
        (
            "geography",
            f"{crashes.district.nunique()} districts, "
            f"{crashes.neighbourhood.nunique()} neighbourhoods and street",
            "measured",
        ),
        (
            "time coverage",
            f"{_years(crashes.year)}, months {crashes.month.min()}-{crashes.month.max()}",
            "measured",
        ),
        (
            "when variables are known",
            "time, place, people, vehicles at the scene; causes "
            "(mediate, driver, pedestrian) after the police report",
            "file",
        ),
        (
            "observed or coded afterwards",
            f"causes are the police's coding: a mediate cause is "
            f"recorded for {crashes.mediate_cause_status.eq('recorded').mean():.1%} of crashes, a "
            f"pedestrian cause for {crashes.pedestrian_cause_recorded.mean():.1%}",
            "measured",
        ),
        (
            "missing and not specified",
            "blank count cells mean zero (no explicit zero appears "
            "and the counts add up in every crash); blank cause rows mean none recorded",
            "measured",
        ),
        (
            "identifiers",
            "Numero_expedient links the six tables one crash to many rows; no "
            "person or vehicle key" + vehicle_text,
            "measured",
        ),
        (
            "known recording artefacts",
            "driver causes have no key to the driver concerned; the rear-end code "
            "'Encalc' is far more often serious and may record the outcome",
            "measured",
        ),
        (
            "used for",
            "person and crash severity shares, road users, recorded causes",
            "documentation",
        ),
        (
            "never used for",
            "trends (one year); unique-vehicle analysis; linking to Catalan or DGT records",
            "documentation",
        ),
    ]


SOURCES = (
    ("DGT crash microdata", dgt_microdata),
    ("DGT and INE published aggregates", dgt_aggregates),
    ("Catalonia, Servei Català de Trànsit", catalonia_file),
    ("Barcelona, Guàrdia Urbana", barcelona_files),
)


def build() -> pd.DataFrame:
    rows = []
    for name, facts in SOURCES:
        for question, answer, basis in facts():
            rows.append({"source": name, "question": question, "answer": answer, "basis": basis})
    frame = pd.DataFrame(rows)
    unknown = set(frame.question) - set(QUESTIONS)
    if unknown:
        raise ValueError(f"questions outside the declared list: {unknown}")
    return frame


def write() -> pd.DataFrame:
    frame = build()
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLE, index=False)
    return frame
