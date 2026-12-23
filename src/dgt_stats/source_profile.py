"""How each source came to exist: a data-generating-process comparison, computed where it can be.

For every source the project reads, the same questions: who records it, what one row is, what
gets a row (the inclusion rule), how severity is defined, which places and years it covers, when
each kind of variable becomes known, what is observed directly and what is coded afterwards, how
missing and "not specified" values behave, which identifiers exist, and which recording artefacts
are known. Each answer carries its basis:

* ``measured``: computed from the file by this module;
* ``reconciled``: measured against another source on the cases both hold;
* ``file``: read off the file's own columns or codes (a label, a coding);
* ``documentation``: the publisher's dictionary or download page (whose URL the manifest gives) or
  a catalogue record cited in ``docs/data_sources.md``, used for definitions only, never for
  observations.

Writes ``reports/tables/source_comparison.csv`` (one row per source and question).
"""

from __future__ import annotations

import calendar

import numpy as np
import pandas as pd

from dgt_stats import dgt_coding, dgt_places, features, io_population, regions, severity_model
from dgt_stats.microdata import catalonia, sources
from dgt_stats.microdata.descriptive import WHOLE_ROAD_SHARE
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
        # The right-of-way flags answer one question in several columns, unrecorded together, so
        # they count as one field, as on the pages (``site.sources``, ``site.data``).
        priority = regional.field.str.startswith("PRIORI_")
        if float(np.ptp(regional[priority].unrecorded_share)) >= 0.01 or bool(
            regional[priority].comparable_across_provinces.astype(bool).nunique() != 1
        ):
            raise ValueError("the right-of-way flags are no longer recorded together")
        fields = pd.concat(
            [
                regional[~priority],
                regional[priority].nlargest(1, "unrecorded_share").assign(field="right of way"),
            ]
        ).set_index("field")
        uneven = int((~fields.comparable_across_provinces.astype(bool)).sum())
        missing = (
            f"median share unrecorded (not specified, unknown or blank, among the crashes each "
            f"field applies to) over {len(fields)} circumstance fields (the "
            f"{int(priority.sum())} right-of-way flags counted as one) "
            f"{fields.unrecorded_share.median():.1%}, "
            f"highest {fields.unrecorded_share.max():.0%} "
            f"({fields.unrecorded_share.idxmax()}); "
            f"{uneven} fields vary by more than 10 points between provinces"
        )
    else:
        missing = "run `scripts/microdata.py analyse` for the measured shares"
    artefacts = _dgt_artefacts()
    return [
        (
            "who records",
            "compiled and published by the Dirección General de Tráfico on DGT en Cifras and "
            "catalogued on datos.gob.es; the recording police force is not a column of the file",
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


def _region(name: str) -> str:
    """A community's name in running text, with the article where it takes one: "the Basque
    Country", "Madrid"."""
    return f"the {name}" if name in regions.WITH_ARTICLE else name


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


def _in_years(years: pd.Series) -> str:
    return _join_words([str(year) for year in sorted({int(year) for year in years})])


def _place_artefacts() -> str:
    """What the records hold of single towns and cities, from the tables of :mod:`dgt_places`: the
    regions whose crashes in towns move through the towns covered, and the cities whose people
    admitted to hospital per crash step down."""
    coverage, admissions = _table("dgt_audit_town_coverage"), _table("dgt_audit_town_admissions")
    if coverage is None or admissions is None:
        return "run `scripts/microdata.py analyse` for the towns the records cover"
    moves, steps = dgt_places.region_moves(coverage), dgt_places.admission_steps(admissions)
    clauses = []
    if not moves.empty:
        clauses.append(
            "the towns whose crashes the records cover change from year to year, enough to move a "
            f"region's crashes in towns by {100 * dgt_places.REGION_MOVE:.0f}% or more in "
            + _join_words(
                [
                    f"{_region(name)} ({_in_years(rows.year)})"
                    for name, rows in moves.groupby("community", sort=True)
                ]
            )
            + " (`dgt_audit_town_coverage`)"
        )
    if not steps.empty:
        clauses.append(
            "the people admitted to hospital per crash fall by more than a third from one year to "
            "the next, while the crashes hold, in the records of the cities of "
            + _join_words(
                [
                    f"{name} ({_in_years(rows.year)})"
                    for name, rows in steps.groupby("name", sort=True)
                ]
            )
            + " (`dgt_audit_town_admissions`)"
        )
    return "; ".join(clauses)


def _dgt_artefacts() -> str:
    """The DGT file's known recording artefacts, with the outcome-recording count and the coding
    breaks of the crash type, zone and missing values measured from the audit tables."""
    text = "; ".join(
        filter(
            None,
            [
                _place_artefacts(),
                "unrecorded shares differ between provinces; from 2023 the Catalan provinces give "
                "the junction flag inverted; fog and wind are recorded only when present, and some "
                "province-years code them the other way",
            ],
        )
    )
    recodings = _table("dgt_audit_recodings")
    detectors = _table("dgt_audit_detectors")
    coverage = _table("dgt_audit_town_coverage")
    if recodings is None or detectors is None:
        text += (
            " (see `dgt_audit_junction_coding` and `dgt_audit_presence_coding`); run "
            "`scripts/microdata.py analyse` for the latest year's changes"
        )
    else:
        latest = int(recodings.year.max())
        by_year = recodings.set_index("year")
        held = int(by_year.loc[latest, "placeholder_records"])
        drops = dgt_coding.basque_town_falls(recodings)
        # Whether the records show that part of each Basque fall is in their recording
        # (``dgt_places.fall_recording``).
        less_recorded = coverage is not None and all(
            dgt_places.recording_evidence(coverage, list(drop["capitals"]), drop["year"])
            for drop in drops
        )
        # The province-years that give the visibility DGT's code for other restrictions where the
        # others give the unknown one (``codes.UNKNOWN_BY_OTHER_CODE``).
        restricted = detectors[detectors.visibility_other_unknown.astype(bool)]
        if set(restricted.province) != set(dgt_coding.CATALAN_PROVINCES):
            raise ValueError(
                "source comparison: the records that give an unknown visibility another code are "
                "no longer the Catalan provinces'"
            )
        recodes = dgt_coding.owner_recodes(detectors)
        crossings = dgt_coding.urban_crossing_falls(recodings).set_index("year")
        unnamed = by_year.catalan_interurban_unnamed / by_year.catalan_interurban_crashes
        text += (
            f"; in {_in_years(restricted.year)} the Catalan provinces give a visibility they do "
            "not know as not specified or as limited by other restrictions, and none as unknown"
            f"; in {latest} the Catalan provinces code State roads as another owner's and "
            "Barcelona's ring roads as urban crossings, "
            + (
                "code far fewer crashes on numbered roads as on urban crossings than in "
                f"{_in_years(pd.Series(crossings.loc[latest, 'reference']))}, "
                if bool(crossings.loc[latest, "flagged"])
                else ""
            )
            + (
                "name no road for more of their interurban crashes, "
                if float(unnamed.loc[latest]) > float(unnamed.loc[: latest - 1].max())
                else ""
            )
            + f"and hold {_count(held)} records whose one victim died after the first day, with "
            "placeholders for the crash's circumstances, which count as deaths but not as "
            "crashes, and a quarter of "
            "mainland crashes carry an undocumented island code"
            + (
                f"; the Basque records hold far fewer crashes in towns in "
                f"{_in_years(pd.Series([drop['year'] for drop in drops]))}, "
                + ("part of the fall in their recording, " if less_recorded else "")
                + "which is not read as a change in safety"
                if drops
                else ""
            )
            + (
                f"; in {_in_years(recodes.year)} the records of "
                f"{_join_words([_region(name) for name in sorted(set(recodes.community))])} code "
                "more crashes on numbered roads as on another owner's"
                if not recodes.empty
                else ""
            )
            + " (see `dgt_audit_junction_coding`, `dgt_audit_presence_coding`, "
            "`dgt_audit_recodings` and `dgt_audit_detectors`)"
        )
    moves = _table("dgt_audit_road_breaks")
    if moves is not None:
        others = moves[moves.community.ne("Catalonia")]
        named = [
            f"{_region(name)} ({_in_years(rows.year)})"
            for name, rows in others.groupby("community", sort=True)
        ]
        if named:
            text += (
                "; besides the Catalan provinces' records, those of "
                + _join_words(named)
                + " move crashes from one road group to another within a zone "
                "(`dgt_audit_road_breaks`)"
            )
    if _table("dgt_audit_code_jumps") is not None:
        text += (
            "; other codes jump in single provinces and municipalities (`dgt_audit_code_jumps` "
            f"lists the changes of at least {100 * dgt_places.JUMP_SHARE:.0f} points and "
            f"{dgt_places.JUMP_CRASHES} crashes from one year to the next)"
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
    city = _table("dgt_audit_city_coding")
    if places is None or falls is None or city is None:
        return text + "; run `scripts/microdata.py analyse` for the crash-type coding breaks"
    failed = [
        claim
        for claim, holds in {
            **dgt_coding.regional_break_checks(places, falls),
            **dgt_coding.city_checks(city),
        }.items()
        if not holds
    ]
    if failed:
        raise ValueError(f"source comparison: coding breaks no longer hold: {failed}")
    first = int(places.year.min())
    catalan = places[places.place.isin(["Barcelona city", "Catalonia outside Barcelona city"])]
    animal = catalan.groupby("year")[f"code_{dgt_coding.ANIMAL_CODE}"].sum()
    early = dgt_coding.EARLY_LAST_YEAR
    other_year = dgt_coding.BASQUE_OTHER_YEAR
    # The year in which Barcelona city's records give the overturn code mostly to the falls with a
    # death or a hospital admission within 24 hours and code most other falls as other run-offs to
    # the right (``dgt_coding.city_checks``).
    by_outcome = dgt_coding.crash_type_codings(places, falls)["barcelona_city"]["falls_by_outcome"]
    relit_year, relit_month = dgt_coding.city_lighting_change(city)
    text += (
        "; the Catalan provinces code falls as overturns (Barcelona city's records of "
        f"{_join_words([str(year) for year in by_outcome])} code most of those without a death "
        "or a hospital admission within 24 hours as other run-offs), have no chain-collision code "
        f"and code animal strikes only from {int(animal.index[animal > 0].min())}; Barcelona "
        f"city's crash type changes between {first} and {dgt_coding.BARCELONA_SETTLED}, and from "
        f"{calendar.month_name[relit_month]} {relit_year} its records give lit streets at night the "
        "code for unlit ones; Madrid city's zone, "
        "weather, run-offs and head-on and side collisions, and Andalusia's weather and surface, "
        f"change after {early}; the Basque Country's records code no falls and more chain "
        f"collisions in {first}, collisions with an obstacle where their other years code "
        f"run-offs in {first + 1}-{other_year - 1}, several times the rest of Spain's share of "
        f"crashes as other crash types until {other_year} (most in {other_year}) and as "
        f"overturns until {dgt_coding.BASQUE_OVERTURN_UNTIL}, more crashes as falls from "
        f"{dgt_coding.BASQUE_FALL_FROM}, and more missing values in {first} and "
        f"{dgt_coding.basque_not_specified_year(places)} "
        "(`dgt_audit_place_coding`, `dgt_audit_fall_coding` and `dgt_audit_city_coding`)"
    )
    recording, crash_types = _table("q3_outcome_recording"), _table("q3_crash_type_recording")
    city_years, cities = _table("q3_city_year_recording"), _table("q3_city_junction_hour")
    if recording is None or crash_types is None or city_years is None or cities is None:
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
    text += (
        f"; on their urban streets, {features.city_years_in_text(city_years, with_fields=False)} "
        f"fill the {named} in according to the outcome, {_count(len(cells))} city-years outside "
        "Catalonia whose fields it leaves unread as well (`q3_city_year_recording`)"
    )
    if detectors is None:
        return text
    counted = detectors[detectors.pedestrians_among_vehicles.astype(bool)]
    jumps, filled = (cities[cities[rule].astype(bool)] for rule in ("junction_jump", "hour_filled"))
    if set(counted.province) != set(dgt_coding.CATALAN_PROVINCES) or jumps.empty or filled.empty:
        raise ValueError(
            "source comparison: the codings of the vehicle count, the junction and the hour no "
            "longer hold"
        )
    return text + (
        "; the Catalan provinces' records of "
        f"{_join_words(sorted(set(counted.year.astype(str))))} count the pedestrians struck among "
        "the vehicles, so it leaves the vehicle count of those crashes unread "
        "(`dgt_audit_detectors`); the share of crashes at a junction jumps from one year to the "
        f"next in the records of {_count(jumps.city.nunique())} cities, and those of "
        f"{_count(filled.city.nunique())} cities give hour 0 to crashes coded in daylight "
        "(`q3_city_junction_hour`)"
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
            "some published cells hold no number: for example, DGT's historical series put "
            "'.' for personal mobility vehicles before 2020, its census tables of women drivers put "
            "'.' where none is of unknown age (2014, 2015 and 2017-2020), its 2024 table of "
            "urban victims by age leaves the cyclists' columns blank, and INE gives no "
            "residents by single year of age from 100 before July 2012; categories such as "
            "'unknown age' are reported as their own rows",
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
            "rates for individual crashes; the age split of DGT's kilometres, which is by "
            "owner age (only the car-kilometre total is used for the rates per km by driver age)",
            "documentation",
        ),
    ]


# ----------------------------------------------------------------------------- Catalonia
# The file codes motorways and dual carriageways as such "almost only" in the years that code road
# types when more than this share of each one's crashes are from those years.
ALMOST_ONLY = 0.8


def _road_type_break(frame: pd.DataFrame) -> str:
    """The road-type coding break, measured on the file: the years in which it codes motorways
    and dual carriageways as such (``catalonia.road_type_years``), how many of those crashes fall
    in them, and how the other years code the same roads (``cat_road_type_by_road``)."""
    years = catalonia.road_type_years(frame)
    span = f"{years[0]}-{years[-1]}"
    in_years = frame.year.isin(years)
    coded = {code: frame.D_TIPUS_VIA.eq(code) for code in catalonia.HIGH_CAPACITY_ROADS}
    if not all((rows & in_years).sum() > ALMOST_ONLY * rows.sum() for rows in coded.values()):
        raise ValueError("the Catalan road-type coding break no longer holds: review its text")
    text = (
        f"D_TIPUS_VIA codes motorways and dual carriageways as such almost only in {span}: "
        + " and ".join(
            f"{int((rows & in_years).sum()):,} of the {int(rows.sum()):,} '{code}' crashes"
            for code, rows in coded.items()
        )
        + " are from those years; in the other years crashes on the same roads are coded "
        f"'{catalonia.CONVENTIONAL_ROAD}'"
    )
    by_road = _table("cat_road_type_by_road")
    if by_road is None:
        return text + " (run `scripts/microdata.py analyse` for the check by road)"
    return text + (
        f" ({int(by_road.conventional_other_years.sum()):,} of the "
        f"{int(by_road.crashes_other_years.sum()):,} crashes of the other years on the "
        f"{len(by_road)} roads coded as one or the other in at least {WHOLE_ROAD_SHARE:.0%} of "
        f"their crashes of {span}), so road types are compared only within {span} (see "
        "`cat_road_type_by_year` and `cat_road_type_by_road`)"
    )


def _condition_break() -> str:
    """The road surface and the lighting, which the file codes in ways that change from one year to
    another or that the rest of the record contradicts, counted on the file
    (``severity_model.condition_coding``)."""
    coding = severity_model.condition_coding().set_index(["check", "year"])
    rain, night, city = (
        coding.loc[check]
        for check in (
            severity_model.RAIN_CODED_DRY,
            severity_model.NIGHT_CODED_DAY,
            severity_model.CITY_CODED_POOR,
        )
    )
    dry_from = int((rain.crashes_coded_so > 0.5 * rain.crashes).idxmax())
    poor_from = int((city.crashes_coded_so > 0).idxmax())
    wet, dry = rain.loc[: dry_from - 1].sum(), rain.loc[dry_from:].sum()
    lit, poor = city.loc[: poor_from - 1].sum(), city.loc[poor_from:].sum()
    if not (
        0 < wet.crashes
        and wet.crashes_coded_so < 0.05 * wet.crashes
        and dry.crashes_coded_so > 0.8 * dry.crashes
        and 0 < lit.crashes
        and poor.crashes_coded_so > 0.8 * poor.crashes
        and night.crashes_coded_so.sum() > 0
    ):
        raise ValueError("the Catalan file codes surfaces or lighting otherwise: review its text")
    first, last = int(coding.index.get_level_values("year").min()), int(rain.index.max())
    return (
        "D_SUPERFICIE codes as dry "
        f"{wet.crashes_coded_so} of the {wet.crashes:,} interurban crashes in rain of "
        f"{first}-{dry_from - 1} and {dry.crashes_coded_so:,} of the {dry.crashes:,} of "
        f"{dry_from}-{last}; D_LLUMINOSITAT codes as daylight "
        f"{night.crashes_coded_so.sum():,} of the {night.crashes.sum():,} crashes from 01:00 to "
        f"04:59, and as poorly lit none of the {lit.crashes:,} night crashes on Barcelona city's "
        f"lit streets of {first}-{poor_from - 1} and {poor.crashes_coded_so:,} of the "
        f"{poor.crashes:,} of {poor_from}-{last} (see `sev_condition_coding`)"
    )


def catalonia_file() -> list[tuple[str, str, str]]:
    frame = pd.read_parquet(
        PROCESSED_DATA_DIR / "catalonia_severe_crashes.parquet",
        columns=["Any", "nomMun", "nomDem", "D_GRAVETAT", "year", "zone", "D_TIPUS_VIA"],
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
            f"{frame.nomDem.nunique()} demarcations, {frame.nomMun.nunique()} municipality "
            "names (a municipality renamed in the period counts under each name), road and "
            "kilometre point",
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
        (
            "known recording artefacts",
            f"{artefact_text}; {_road_type_break(frame)}; {_condition_break()}",
            "measured",
        ),
        (
            "used for",
            "the fatal shares by circumstance, and the crashes with a death or serious injury "
            "by year and per resident by province (Catalonia page); the model of whether a "
            "severe crash was fatal and its tests on held-out years and places",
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
    semantics = _table("mq_bcn_count_semantics")
    shares = _table("bcn_crash_severity_share")
    victim = people.victimisation.astype(str).value_counts()
    if structure is not None:
        tables_text = ", ".join(f"{r.table} {r.rows:,}" for r in structure.itertuples())
        vehicle_rows = int(structure.set_index("table").loc["bcn_vehicles", "rows"])
        vehicle_text = (
            f"; {vehicle_rows:,} vehicle rows against {int(crashes.n_vehicles.sum()):,} vehicles "
            "the crash table reports, so vehicle rows are not unique vehicles"
        )
    else:
        tables_text = "run `scripts/microdata.py quality` for the row counts"
        vehicle_text = ""
    artefacts = ["driver causes have no key to the driver concerned"]
    if shares is not None:
        codes = shares[shares.dimension == "crash-type code as recorded"].set_index("level")
        term, own = codes.loc["Encalç"], codes.loc[["Abast", "Abast multiple"]]
        artefacts.append(
            f"the Catalan rear-end term 'Encalç' marks {int(term.n)} crashes, "
            f"{int(term.events)} of them serious or fatal, against {int(own.events.sum())} of the "
            f"{int(own.n.sum()):,} under the force's own two rear-end codes, so it may record the "
            "outcome"
        )
    else:
        artefacts.append("run `scripts/microdata.py analyse` for the rear-end codes")
    if semantics is not None:
        checks = semantics.set_index("check").value
        missing = int(checks["minor injuries in the crash table (Numero_lesionats_lleus)"]) - int(
            checks["persons with a minor injury"]
        )
        short = int(
            checks["crashes with more minor injuries in the crash table than minor-injury persons"]
        )
        matched = min(
            int(checks["crashes where persons died within 24 h = Numero_morts"]),
            int(
                checks[
                    "crashes where serious-injury persons + persons died after 24 h = "
                    "Numero_lesionats_greus"
                ]
            ),
        )
        artefacts.append(
            f"the crash table counts {missing} more slightly injured people than the person "
            f"table holds, in {short} crashes; deaths and serious injuries match in "
            + ("every crash" if matched == int(checks["crashes"]) else f"{matched:,} crashes")
        )
    else:
        artefacts.append("run `scripts/microdata.py quality` for the crash-person reconciliation")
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
        ("known recording artefacts", "; ".join(artefacts), "measured"),
        (
            "used for",
            "person and crash severity shares, road users, recorded causes; monthly totals "
            "beside DGT's records of the city",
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
