"""The crash statistics explorer: Spain's police-recorded injury crashes, fatal crashes and deaths
within 30 days, by year, region, road type and crash type.

It reads ``reports/tables/explore_dgt_crashes.csv`` (:mod:`dgt_stats.crash_cells`), whose rows
are the non-empty cells of year x autonomous community x road type x crash type, and publishes it
compactly as ``tools/crash-explorer.json``: one label list per dimension and each row as the
positions of its labels followed by its counts. The page script (``assets/crash-explorer.js``)
adds up the rows the reader selects; the interval of a fatal share is the Wilson interval of
``Tools.wilson`` with the normal quantile published here. It names how the records code the crashes
of a selection, in the years selected, and does so too where no crash is counted, since a coding can
be what empties the selection. The changes in the towns whose crashes the records cover come from the
table that counts their crashes (``dgt_audit_town_coverage``), the moves between road types from the
one that lists them (``dgt_audit_road_breaks``), both as the coding breaks on the methodology page
give them, the other changes of the latest records from the table of those changes
(``dgt_audit_recodings``), the records with
placeholders for the crash's circumstances from the explorer's own column of their deaths, and the
records that code the crash type their own way, with their years and what they do in them, from the
claims of ``dgt_coding`` (``crash_type_codings``, on ``dgt_audit_place_coding`` and
``dgt_audit_fall_coding``, and ``city_checks``, on ``dgt_audit_city_coding``).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from scipy import stats

from dgt_stats import crash_cells, derive, dgt_coding, dgt_places, features, regions
from dgt_stats.site.components import (
    ALL_PAGES,
    DOCS_URL,
    DOWNLOADS_MARKER,
    _fmt_int,
    _fmt_pct,
    _join,
    definition_link,
    esc,
    read_table,
)
from dgt_stats.site.tool_frame import tool_page

TITLES = dict(ALL_PAGES)
DATA_FILE = "crash-explorer.json"
TABLE = f"{crash_cells.NAME}.csv"
# A cell with fewer injury crashes than this is flagged as resting on little data.
MIN_SUPPORT = 20
# The outcomes the reader can choose: key, label in the menu.
OUTCOMES = (
    ("crashes", "Injury crashes"),
    ("fatal", "Fatal crashes"),
    ("deaths", "Deaths within 30 days"),
    ("fatal_share", "Fatal per 100 injury crashes"),
    ("deaths_rate", "Deaths per 100 injury crashes"),
    ("user", "Deaths of one road-user group"),
)
# The names the crash-type menu shows, where the full name is wider than the closed list on some
# screens. The result, its table and its chart give every type's full name.
MENU_NAMES = {"Collision with obstacle or road element": "Obstacle or road element"}
BREAKDOWNS = (
    ("year", "Year"),
    ("region", "Region"),
    ("road", "Road type"),
    ("type", "Crash type"),
)
# How the explorer names each set of records that codes the crash type its own way
# (``dgt_coding.CRASH_TYPE_RECORDS``), as an owner in running text.
RECORD_NAMES = {
    "catalan_provinces": "the four Catalan provinces'",
    "barcelona_city": "Barcelona city's",
    "madrid_city": "Madrid city's",
    "basque_country": "the Basque Country's",
}


def _require(checks: dict[str, bool]) -> None:
    """Stop the build when a claim the explorer makes no longer holds in the tables."""
    failed = [claim for claim, holds in checks.items() if not holds]
    if failed:
        raise ValueError(f"crash explorer: the tables no longer support: {', '.join(failed)}")


def _table():
    return read_table(crash_cells.NAME)


def _years(table) -> tuple[int, int]:
    return int(table.year.min()), int(table.year.max())


def _levels(values, order) -> list[str]:
    present = set(values)
    return [level for level in order if level in present]


def _basque_falls(recodings) -> list[dict[str, object]]:
    """The years whose Basque records hold far fewer crashes in towns than the year before while
    their interurban crashes hold steady (``dgt_coding.basque_town_falls``, the detector the data
    page and the source register read): the year, the fall in whole per cent, where it is, in
    the three capitals' towns or not (``where``), and what the records show of it being in their
    recording (``dgt_places.recording_evidence``), empty where they show nothing (``recording``)."""
    coverage = read_table("dgt_audit_town_coverage")
    out = []
    for fall in dgt_coding.basque_town_falls(recodings):
        capitals = fall["capitals_total"][0] - fall["capitals_total"][1]
        total = fall["urban"][0] - fall["urban"][1]
        names = _join(list(fall["capitals"]))
        where = (
            f"all of it in {names}"
            if capitals >= total
            else f"most of it in {names}"
            if capitals > total / 2
            else ""
        )
        evidence = dgt_places.recording_evidence(coverage, list(fall["capitals"]), fall["year"])
        out.append(
            {
                "year": fall["year"],
                "fall": fall["fall"],
                "where": where,
                "recording": ", and ".join(evidence),
            }
        )
    return out


def _town_moves(dimensions: dict[str, list]) -> list[dict[str, object]]:
    """The years in which the towns whose crashes a region's records cover change, and through them
    its crashes in towns by at least a tenth, as the data page's coding breaks list them
    (``dgt_places.region_moves``).

    One entry per region and year: the region's position and its name as an owner, the year, and
    through which towns its crashes in towns rise or fall, and by how much (``text``).
    """
    moves = dgt_places.region_moves(read_table("dgt_audit_town_coverage"))
    return [
        {
            "region": dimensions["regions"].index(move.community),
            "name": regions.possessive(move.community),
            "year": int(move.year),
            "text": f"through {_join(list(move.towns))}, crashes in towns "
            f"{'rise' if move.moved > 0 else 'fall'} by {_fmt_int(abs(move.moved))} in "
            f"{move.year}, {_fmt_pct(abs(move.share), 0)} of those of {move.year - 1}",
        }
        for move in moves.itertuples(index=False)
    ]


def _coding_breaks(table, dimensions: dict[str, list]) -> list[dict[str, object]]:
    """The years in which a region's records move crashes from one road type to another, as the
    data page's coding breaks list them (``dgt_coding.road_group_breaks``).

    One entry per region and year: the region's position and its name as an owner ("the Basque
    Country's"), the year, the road types between which crashes move (positions in the road
    list), and those of them on which the region's records hold no crash that year though they
    did the year before, with the years for which they hold none from then on (``empty``).
    """
    moves = read_table("dgt_audit_road_breaks")
    years = sorted(int(year) for year in table.year.unique())
    label = crash_cells.ROAD_TYPES
    counts = table.groupby(["community", "road_type", "year"]).injury_crashes.sum()
    out = []
    for (community, year), part in moves.groupby(["community", "year"], sort=True):
        roads = sorted(
            dimensions["roads"].index(label[group]) for group in {*part.road_group, *part.partner}
        )
        none = [
            road
            for road in roads
            if counts.get((community, dimensions["roads"][road], int(year)), 0) == 0
            and counts.get((community, dimensions["roads"][road], int(year) - 1), 0) > 0
        ]
        empty: list[int] = []
        for later in years[years.index(int(year)) :] if none else []:
            if any(
                counts.get((community, dimensions["roads"][road], later), 0) > 0 for road in none
            ):
                break
            empty.append(later)
        out.append(
            {
                "region": dimensions["regions"].index(community),
                "name": regions.possessive(community),
                "year": int(year),
                "roads": roads,
                "none": none,
                "empty": empty,
            }
        )
    return out


def _capital(text: str) -> str:
    """Text with its first letter in capitals, to open a sentence."""
    return text[:1].upper() + text[1:]


def _when(years: list[int], every: list[int]) -> str:
    """The years of a set of records in running text, against all the years of the records: in
    every year; from a year to the last; in a run of years, first and last joined by a dash; or
    in each year named."""
    if years == every:
        return "in every year"
    run = years == list(range(years[0], years[-1] + 1))
    if run and years[-1] == every[-1]:
        return f"from {years[0]}"
    if run and len(years) > 1:
        return f"in {years[0]}–{years[-1]}"
    return "in " + _join([str(year) for year in years])


def _lead(years: list[int], every: list[int]) -> str:
    """The years that open the sentence of one way of coding: none when it holds in every year of
    the records, otherwise those years in running text (:func:`_when`)."""
    return "" if years == every else _when(years, every)


def _spans(*shares: pd.Series | float, decimals: int | None = None) -> list[str]:
    """Shares as ranges in running text, "9%–10%", or one share where the range rounds to one: in
    whole percentages, or to a tenth of one when a share is below 1% or ``decimals`` says so."""
    series = [pd.Series(values, dtype=float) for values in shares]
    if decimals is None:
        decimals = 1 if min(float(values.min()) for values in series) < 0.01 else 0
    out = []
    for values in series:
        low = _fmt_pct(float(values.min()), decimals)
        high = _fmt_pct(float(values.max()), decimals)
        out.append(low if low == high else f"{low}–{high}")
    return out


def _type_regimes(table: pd.DataFrame, region_list: list[str]) -> list[dict[str, object]]:
    """The records that code the crash type their own way, and in which years, as the data page's
    coding breaks list them (``dgt_coding.crash_type_codings``, which stops the build if one of
    their claims no longer holds), with what each set of records does in those years.

    One entry per set of records: its key, the position of its region in ``region_list``, its name
    as an owner, its years and those years in running text (``when``), and its ``parts``: one per
    way in which its records code the crash type, with that way's years, the years that open its
    sentence (``lead``, none when it holds in every year) and what the records do (``text``). A
    part or a reading can carry ``exceptions``, clauses added to its text when a selection includes
    their years, and a ``tail`` that closes it after them. The four Catalan provinces' entry also
    says how the explorer reads their overturn code (``reading``), except in Barcelona city's
    records of the year in which they give that code mostly to the falls with a death or a hospital
    admission within 24 hours and most other falls the code for other run-offs to the right
    (``dgt_coding.city_checks``, on ``dgt_audit_city_coding``); those
    records' own entry says so too, and that they give the crash type according to the outcome.
    The explorer's table is checked against the DGT microdata audit's place table: its Catalan
    falls are the crashes that the four Catalan provinces' records code as an overturn or a fall,
    and the other regions' falls and overturns are DGT's codes as published.
    """
    places = read_table("dgt_audit_place_coding")
    falls = read_table("dgt_audit_fall_coding")
    city_table = read_table("dgt_audit_city_coding")
    codings = dgt_coding.crash_type_codings(places, falls)
    regimes = dgt_coding.crash_type_regimes(places, falls)
    every = sorted(int(year) for year in places.year.unique())
    first = every[0]
    t = places.set_index(["place", "year"]).sort_index()
    catalan_places = ["Barcelona city", "Catalonia outside Barcelona city"]
    in_catalan = places.place.isin(catalan_places)
    catalan = places[in_catalan].groupby("year").sum(numeric_only=True)
    elsewhere = places[~in_catalan].groupby("year").sum(numeric_only=True)
    fall_code, overturn_code = f"code_{dgt_coding.FALL_CODE}", f"code_{dgt_coding.OVERTURN_CODE}"
    fall = crash_cells.CRASH_TYPE_BY_CODE[dgt_coding.FALL_CODE]
    overturn = crash_cells.CRASH_TYPE_BY_CODE[dgt_coding.OVERTURN_CODE]

    def explored(rows: pd.DataFrame, kind: str) -> list[int]:
        counts = rows[rows.crash_type.eq(kind)].groupby("year").injury_crashes.sum()
        return [int(count) for count in counts.reindex(every, fill_value=0)]

    def published(counts: pd.DataFrame, *columns: str) -> list[int]:
        return [int(count) for count in counts[list(columns)].sum(axis=1).reindex(every)]

    def share(place: str, *codes: int) -> pd.Series:
        return (
            t.loc[place, [f"code_{code}" for code in codes]].sum(axis=1) / t.loc[place, "crashes"]
        )

    in_catalonia = table.community.eq("Catalonia")
    community = {
        key: set(regions.community(pd.Series(provinces)))
        for key, (provinces, _) in dgt_coding.CRASH_TYPE_RECORDS.items()
    }
    animal_from = int(catalan.index[catalan[f"code_{dgt_coding.ANIMAL_CODE}"] > 0].min())
    city = t.loc["Barcelona city"]
    by_outcome = codings["barcelona_city"]["falls_by_outcome"]
    moved = codings["barcelona_city"]["rear_ends_as_other"]
    rear_end = city[f"code_{dgt_coding.REAR_END_CODE}"]
    run_off = city[f"code_{dgt_coding.RUN_OFF_RIGHT_OTHER_CODE}"]
    severe_other, others_other = dgt_coding.city_shares(city_table, dgt_coding.OTHER_TYPE_CODE)
    madrid_years = codings["madrid_city"]["few_collisions"]
    madrid_run_off = dgt_coding.run_off_share(places, "Madrid city")
    basque = codings["basque_country"]
    no_falls, middle = basque["no_falls"], basque["obstacles_for_run_offs"]
    other_years, overturn_years = basque["other_type"], basque["overturns"]
    more_falls = basque["more_falls"]
    rest = dgt_coding.REST
    basque_run_off = dgt_coding.run_off_share(places, "Basque Country")
    rest_run_off = dgt_coding.run_off_share(places, rest)
    outer = [year for year in every if year not in middle]
    _require(
        {
            "the explorer counts as falls the crashes the four Catalan provinces' records code as "
            "an overturn or a fall, and counts no Catalan overturn": explored(
                table[in_catalonia], fall
            )
            == published(catalan, overturn_code, fall_code)
            and sum(explored(table[in_catalonia], overturn)) == 0,
            "elsewhere the explorer's falls and overturns are DGT's codes as published": explored(
                table[~in_catalonia], fall
            )
            == published(elsewhere, fall_code)
            and explored(table[~in_catalonia], overturn) == published(elsewhere, overturn_code),
            "the explorer reads the Catalan overturn code as a fall, as the association "
            "analysis does": features.CATALAN_FALL_CODE == dgt_coding.OVERTURN_CODE
            and {int(code) for code in features.CATALAN_PROVINCES}
            == {int(code) for code in dgt_coding.CATALAN_PROVINCES},
            "each set of records lies in one region": all(
                len(names) == 1 and next(iter(names)) in region_list for names in community.values()
            ),
            "the city table holds Barcelona city's crashes of the place table": city_table.set_index(
                "year"
            )[["crashes", overturn_code, f"code_{dgt_coding.RUN_OFF_RIGHT_OTHER_CODE}"]]
            .astype(int)
            .equals(
                city[["crashes", overturn_code, f"code_{dgt_coding.RUN_OFF_RIGHT_OTHER_CODE}"]]
                .astype(int)
                .rename_axis("year")
            ),
            **dgt_coding.city_checks(city_table),
            "Barcelona city's records give the crash type according to the outcome in every year: "
            "the falls in the first, 'other crash type' in each later one": by_outcome == [first]
            and moved == every[1:]
            and dgt_coding.city_other_years(city_table) == moved,
            "Barcelona city's records move most of their rear-end collisions and other run-offs "
            "to the right in the first year of their own 'other crash type', and from then on give "
            "more crashes the overturn code than the code for other run-offs to the right": float(
                rear_end.loc[moved[0]]
            )
            < float(rear_end.loc[first]) / 2
            and float(run_off.loc[moved[0]]) < float(run_off.loc[first]) / 2
            and bool((city[overturn_code].loc[moved] > run_off.loc[moved]).all()),
            "the Basque Country's own codings start in the first year or the next and run without "
            "a gap": no_falls == [first]
            and middle == list(range(first + 1, middle[-1] + 1))
            and other_years == list(range(first, other_years[-1] + 1))
            and overturn_years == list(range(first, overturn_years[-1] + 1))
            and more_falls == list(range(more_falls[0], every[-1] + 1)),
        }
    )
    # How the four Catalan provinces' records code the falls, with the exception of Barcelona
    # city's records of the year in which they give that code mostly to the falls with a death or a
    # hospital admission within 24 hours (as many as the Catalan file's falls in the city), and how
    # the explorer reads the code.
    falls_rule = "give falls the code for an overturn on the carriageway"
    city_exception = (
        f"except Barcelona city's records of {_join([str(year) for year in by_outcome])}, which "
        f"give it {_city_overturns(city_table, by_outcome)}"
    )
    read_as_fall = "; the code for an overturn counts as a fall here"
    # Barcelona city's records give the crash type according to the outcome in every year; for
    # Catalonia alone the line says which figures hold their crashes.
    by_outcome_rule = "give the crash type according to the outcome"
    chain = share("Basque Country", dgt_coding.CHAIN_CODE)
    chain_first, chain_later = _spans(chain.loc[no_falls], chain.loc[no_falls[-1] + 1 :].max())
    obstacle = share("Basque Country", dgt_coding.OBSTACLE_CODE)
    rest_obstacle = share(rest, dgt_coding.OBSTACLE_CODE)
    middle_spans = _spans(
        obstacle.loc[middle],
        basque_run_off.loc[middle],
        obstacle.loc[outer],
        basque_run_off.loc[outer],
        rest_obstacle,
        rest_run_off,
    )
    other_share = share("Basque Country", dgt_coding.OTHER_TYPE_CODE)
    rest_other = share(rest, dgt_coding.OTHER_TYPE_CODE)
    after_other = [year for year in every if year > other_years[-1]]
    # The Basque "other crash type" of each year up to its peak year, and of the peak year itself,
    # which gives it to more than twice either neighbouring year's share (``regional_break_checks``).
    peak_other = dgt_coding.BASQUE_OTHER_YEAR
    before_peak = [year for year in other_years if year < peak_other]
    _require(
        {
            "the Basque Country's own 'other crash type' ends in its peak year, after earlier "
            "years of their own": bool(before_peak)
            and other_years[-1] == peak_other
            and float(other_share.loc[peak_other]) > float(other_share.loc[before_peak].max())
        }
    )
    other_spans = _spans(
        other_share.loc[before_peak],
        other_share.loc[[peak_other]],
        rest_other.loc[other_years],
        other_share.loc[after_other],
    )
    struck_share = share("Basque Country", dgt_coding.PEDESTRIAN_CODE)
    struck_spans = _spans(struck_share.loc[[peak_other]], struck_share.drop(peak_other))
    overturn_share = share("Basque Country", dgt_coding.OVERTURN_CODE)
    rest_overturn = share(rest, dgt_coding.OVERTURN_CODE)
    after_overturn = [year for year in every if year > overturn_years[-1]]
    overturn_spans = _spans(
        overturn_share.loc[overturn_years],
        rest_overturn.loc[overturn_years],
        overturn_share.loc[after_overturn],
    )
    falls_share = share("Basque Country", dgt_coding.FALL_CODE)
    rest_falls = share(rest, dgt_coding.FALL_CODE)
    before_falls = [year for year in every if year < more_falls[0]]
    # The Basque falls against the rest of Spain's in the same years, to a tenth of a per cent: in
    # whole per cents the gap, which narrows in the later years, would read wider than it is.
    falls_spans = _spans(
        falls_share.loc[more_falls],
        falls_share.loc[before_falls].max(),
        rest_falls.loc[more_falls],
        decimals=1,
    )
    severe_span, others_span = (
        _fmt_pct(float(severe_other.loc[moved].max()), 1),
        _spans(others_other.loc[moved])[0],
    )
    madrid_spans = _spans(
        madrid_run_off.loc[madrid_years],
        madrid_run_off.loc[[year for year in every if year not in madrid_years]],
    )

    def part(years: list[int], text: str, **extra: object) -> dict[str, Any]:
        return {"years": years, "lead": _lead(years, every), "text": text, **extra}

    parts: dict[str, list[dict[str, Any]]] = {
        "catalan_provinces": [
            part(
                codings["catalan_provinces"]["falls_as_overturns"],
                "never use DGT's codes for a fall or a chain collision, use the code for an animal "
                f"struck only from {animal_from}, and {falls_rule}",
                exceptions=[{"years": by_outcome, "text": city_exception}],
                tail=read_as_fall,
            )
        ],
        "barcelona_city": [
            part(
                regimes["barcelona_city"],
                f"{by_outcome_rule}, and Catalonia's fatal shares by crash type include their "
                "crashes",
            ),
            part(
                by_outcome,
                "give the code for an overturn on the carriageway, which counts as a fall here, "
                f"{_city_overturns(city_table, by_outcome)}, and the code for other run-offs to "
                "the right, which counts as a run-off here, to most other falls",
            ),
            part(
                moved,
                "give most falls the code for an overturn, and move most rear-end collisions to "
                f"“other crash type”, which they give to at most {severe_span} of their crashes "
                "with a death or a hospital admission within 24 hours a year and to "
                f"{others_span} of the others",
            ),
        ],
        "madrid_city": [
            part(
                madrid_years,
                "code almost no head-on or side collision, and give the run-off codes to "
                f"{madrid_spans[0]} of their crashes a year, against {madrid_spans[1]} after",
            )
        ],
        "basque_country": [
            part(
                no_falls,
                "give no crash the fall code, and give the chain-collision code to "
                f"{chain_first} of their crashes, against at most {chain_later} later",
            ),
            part(
                middle,
                "give the code for a collision with an obstacle to "
                f"{middle_spans[0]} of their crashes a year and the run-off codes to "
                f"{middle_spans[1]}, against {middle_spans[2]} and {middle_spans[3]} in their "
                f"other years and {middle_spans[4]} and {middle_spans[5]} in the rest of Spain's "
                "records",
            ),
            part(
                other_years,
                f"give “other crash type” to {other_spans[0]} of their crashes a year until "
                f"{before_peak[-1]} and to {other_spans[1]} in {peak_other}, against "
                f"{other_spans[2]} in the rest of Spain's records and {other_spans[3]} in their own "
                f"from {after_other[0]}; in {peak_other} they give the code for a pedestrian struck "
                f"to {struck_spans[0]}, against {struck_spans[1]} in their other years",
            ),
            part(
                overturn_years,
                f"give the code for an overturn to {overturn_spans[0]} of their crashes a year, "
                f"against {overturn_spans[1]} in the rest of Spain's records and "
                f"{overturn_spans[2]} in their own from {after_overturn[0]}",
            ),
            part(
                more_falls,
                f"give the fall code to {falls_spans[0]} of their crashes a year, against at most "
                f"{falls_spans[1]} in their earlier years and {falls_spans[2]} in the rest of "
                f"Spain's records (outside {dgt_coding.REST_LEAVES_OUT}) in the same years",
            ),
        ],
    }
    readings = {
        "catalan_provinces": {
            "text": f"{_capital(RECORD_NAMES['catalan_provinces'])} records {falls_rule}",
            "exceptions": [
                {
                    "years": by_outcome,
                    "text": f"{city_exception}, and most other falls the code for other "
                    "run-offs to the right, counted as a run-off here",
                }
            ],
            "tail": read_as_fall,
        },
        "barcelona_city": {
            "text": f"{_capital(RECORD_NAMES['barcelona_city'])} records {by_outcome_rule}"
        },
    }
    out = []
    for key, years in regimes.items():
        covered = sorted({year for item in parts[key] for year in item["years"]})
        _require({f"what {RECORD_NAMES[key]} records do covers their years": covered == years})
        entry: dict[str, object] = {
            "key": key,
            "region": region_list.index(next(iter(community[key]))),
            "name": RECORD_NAMES[key],
            "years": years,
            "when": _when(years, every),
            "parts": parts[key],
        }
        if key in readings:
            entry["reading"] = readings[key]
        out.append(entry)
    return out


def _check_city_years() -> None:
    """Stop the build if the explorer ever counts crashes by a field that some city-years' records
    fill in according to the outcome on their streets (the junction, the lighting, the weather or
    the road surface), which the analysis of crash circumstances leaves unread there
    (``features.city_years_not_read``). While it counts by none of them, those records need no note
    beside its counts; the pages on crash circumstances and on methodology name them."""
    cells = features.city_years_not_read(read_table("q3_city_year_recording"))
    unread = {field for fields in cells.fields for field in fields}
    fields = [name for name in features.PREDICTORS if name in unread]
    read = {*crash_cells.COLUMNS, *crash_cells.DIMENSIONS}
    _require(
        {
            "some city-years outside Catalonia fill a field in according to the outcome on their "
            "streets, which the analysis leaves unread": not cells.empty
            and bool(fields)
            and bool((cells.zone == "street").all())
            and not set(cells.province.astype(str)) & set(features.CATALAN_PROVINCES),
            "the explorer's table counts crashes by none of those fields": not read
            & {str(features.PREDICTORS[name]["source"]) for name in fields}
            and not read & set(fields),
            "it reads the lighting, the weather and the road surface only to find the placeholder "
            "records, which are Catalan, and none of those city-years is": set(
                crash_cells.PLACEHOLDER_COLUMNS
            )
            - read
            == set(crash_cells.PLACEHOLDER_COLUMNS)
            and set(dgt_coding.PLACEHOLDER_FIELDS) < set(crash_cells.PLACEHOLDER_COLUMNS),
        }
    )


def _city_overturns(city: pd.DataFrame, years: list[int]) -> str:
    """What Barcelona city's records of the year in which they give the falls by the outcome
    (``dgt_coding.city_checks``) give the overturn code to, from ``dgt_audit_city_coding``: its
    crashes so coded, how many of them had a death or a hospital admission within 24 hours, and
    that those are as many as the Servei Català de Trànsit's file counts falls in the city. The
    rest had no such outcome, so the code did not go only to those falls."""
    rows = city.set_index("year").loc[years]
    _require(
        {
            "in each year in which Barcelona city's records give the falls by the outcome, the "
            "crashes they code as overturns with a death or a hospital admission within 24 hours "
            "are as many as the Catalan file's falls in the city, and most but not all of those "
            "they code so": bool((rows.severe_code_9 == rows.cat_file_falls).all())
            and bool((rows.severe_code_9 > rows.code_9 / 2).all())
            and bool((rows.severe_code_9 < rows.code_9).all())
        }
    )
    counts = _join(
        [
            f"{int(row.severe_code_9)} of the {int(row.code_9)} crashes they code so"
            for row in rows.itertuples()
        ]
    )
    return (
        "mostly to the falls with a death or a hospital admission within 24 hours, as many as "
        f"the Servei Català de Trànsit's file counts in the city ({counts})"
    )


def _placeholder_crashes(table: pd.DataFrame) -> str:
    """The clause that says which records the explorer's crashes leave out of DGT's published
    yearly totals: the placeholder records (``dgt_coding.placeholder_records``), each with one
    victim, who died after the first day, and placeholders for the crash's circumstances, which
    DGT counts as crashes and the explorer as deaths only. The build stops unless its yearly
    crashes are DGT's less those records and its deaths DGT's."""
    published = read_table("risk_annual_panel").set_index("year")
    held = read_table("dgt_audit_recodings").set_index("year").placeholder_records
    yearly = table.groupby("year")[["injury_crashes", "deaths_30d"]].sum()
    years = [int(year) for year in held.index[held > 0]]
    _require(
        {
            "the explorer's crashes each year are DGT's published crashes less the placeholder "
            "records, and its deaths DGT's published deaths": bool(years)
            and all(
                int(row.injury_crashes)
                == int(published.loc[year, "crashes"]) - int(held.get(year, 0))
                and int(row.deaths_30d) == int(published.loc[year, "deaths_30d"])
                for year, row in yearly.iterrows()
            )
        }
    )
    counted = _join([f"{_fmt_int(held.loc[year])} in {year}" for year in years])
    return (
        "except for the Catalan records whose one victim died after the first day and whose "
        "circumstances are placeholders, which DGT's totals count as crashes and the explorer "
        f"counts as deaths only ({counted}; "
        f'<a href="data.html#coding-{years[-1]}">changes of {years[-1]}</a>).'
    )


def _codes(group: str) -> str:
    """DGT's road-type codes of one road group, as runs: "code 9", "codes 7, 8 and 10–14"."""
    numbers = sorted(code for code, name in derive.ROAD_GROUP_BY_TYPE.items() if name == group)
    runs: list[list[int]] = []
    for number in numbers:
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    items = [item for r in runs for item in ([f"{r[0]}–{r[-1]}"] if len(r) > 2 else map(str, r))]
    return f"code{'s' if len(numbers) > 1 else ''} {_join(items)}"


def _recodings(table: pd.DataFrame) -> dict[str, object]:
    """The changes of DGT's latest records that the data page lists apart from the moves between
    road groups (``data._recodings``) and that touch the explorer's counts: the years whose records
    code Barcelona's rondes as urban roads, the crashes on them inside the city with the road type
    of an urban street; the years whose Basque records hold far fewer crashes in towns while
    their interurban crashes hold steady; and the records with placeholders for the crash's
    circumstances (``dgt_coding.placeholder_records``), whose region's they are, as an owner, and
    their years. The explorer's table must hold as many of those records' deaths each year as the
    data page's table of changes, one a record, so that the deaths of a selection say how many of
    the records it holds. A note links to the changes of its last selected year, and the data page
    sets out those of the records' latest year alone, so none of the lists may hold another year."""
    recodings = read_table("dgt_audit_recodings")
    rondes = sorted(int(year) for year in recodings[recodings.rondes_read_interurban > 0].year)
    basque = _basque_falls(recodings)
    held = recodings.set_index("year")
    records, deaths = held.placeholder_records, held.placeholder_deaths
    cells = table[table[crash_cells.PLACEHOLDER_DEATHS] > 0]
    years = sorted(int(year) for year in cells.year.unique())
    yearly = table.groupby("year")[crash_cells.PLACEHOLDER_DEATHS].sum()
    _require(
        {
            "each record with placeholders for the crash's circumstances holds one death": bool(
                (records > 0).any()
            )
            and bool((records == deaths).all()),
            "the explorer's table holds those deaths, each year, in one region's cells": bool(
                yearly.reindex(deaths.index, fill_value=0).eq(deaths).all()
            )
            and cells.community.nunique() == 1,
            "the data page sets out the changes of every year the notes link to": {
                *rondes,
                *(fall["year"] for fall in basque),
                *years,
            }
            <= {int(recodings.year.max())},
        }
    )
    return {
        "rondes": rondes,
        "basque": basque,
        "placeholders": {
            "name": regions.possessive(str(cells.community.iloc[0])),
            "years": years,
        },
    }


def data_files() -> dict[str, object]:
    table = _table()
    dimensions = {
        "years": sorted(int(year) for year in table.year.unique()),
        "regions": _levels(table.community, regions.COMMUNITIES),
        "roads": _levels(
            table.road_type, [*crash_cells.ROAD_TYPES.values(), crash_cells.NOT_RECORDED]
        ),
        "types": _levels(table.crash_type, [*crash_cells.CRASH_TYPES, crash_cells.NOT_RECORDED]),
    }
    position = {
        "year": {year: i for i, year in enumerate(dimensions["years"])},
        "community": {name: i for i, name in enumerate(dimensions["regions"])},
        "road_type": {name: i for i, name in enumerate(dimensions["roads"])},
        "crash_type": {name: i for i, name in enumerate(dimensions["types"])},
    }
    rows = [
        [position[column][value] for column, value in zip(crash_cells.DIMENSIONS, row[:4])]
        + [int(count) for count in row[4:]]
        for row in table[[*crash_cells.DIMENSIONS, *crash_cells.COUNTS]].itertuples(
            index=False, name=None
        )
    ]
    return {
        DATA_FILE: {
            **dimensions,
            "typeMenu": [MENU_NAMES.get(name, name) for name in dimensions["types"]],
            "users": [label for label, _ in crash_cells.ROAD_USERS.values()],
            "notRecorded": crash_cells.NOT_RECORDED,
            "catalonia": dimensions["regions"].index("Catalonia"),
            "basque": dimensions["regions"].index("Basque Country"),
            "streets": dimensions["roads"].index(crash_cells.ROAD_TYPES["urban_street"]),
            "towns": _town_moves(dimensions),
            "breaks": _coding_breaks(table, dimensions),
            "recodings": _recodings(table),
            "typeRegimes": _type_regimes(table, dimensions["regions"]),
            "minSupport": MIN_SUPPORT,
            "z": float(stats.norm.ppf(0.975)),
            "rows": rows,
        }
    }


def _select(name: str, label: str, options: tuple[tuple[str, str], ...] = ()) -> str:
    items = "".join(f'<option value="{esc(v)}">{esc(t)}</option>' for v, t in options)
    return (
        f'<div class="tool-field" data-field="{name}"><label for="ce-{name}">{esc(label)}</label>'
        f'<select id="ce-{name}" name="{name}">{items}</select></div>'
    )


def _tool() -> str:
    """The controls, filled with the table's labels by the page script, and the result."""
    crashes = (
        _select("from", "From")
        + _select("to", "To")
        + _select("region", "Region")
        + _select("road", "Road type")
        + _select("type", "Crash type")
    )
    result = (
        _select("outcome", "Show", OUTCOMES)
        + _select("user", "Road user")
        + _select("by", "Break down by", BREAKDOWNS)
    )
    return (
        f'<div class="tool" data-tool="crash-explorer" data-src="tools/{DATA_FILE}" hidden>'
        '<div class="tool-layout">'
        '<form class="tool-controls" aria-label="Choose the crashes and the result">'
        f'<fieldset><legend>Crashes</legend><div class="tool-fields">{crashes}</div></fieldset>'
        f'<fieldset><legend>Result</legend><div class="tool-fields">{result}</div></fieldset>'
        "</form>"
        '<div class="tool-result">'
        '<p class="tool-headline" data-headline></p>'
        '<p class="tool-meaning" data-scope></p>'
        '<div class="tool-chart" data-chart></div>'
        '<div class="tool-table table-wrap" data-table tabindex="0" role="region" '
        'aria-label="The figures behind the chart"></div>'
        '<ul class="tool-caveats" data-caveats></ul>'
        "</div></div>"
        '<p class="visually-hidden" role="status" aria-live="polite" data-status></p>'
        "</div>"
    )


def page_crash_explorer(captions: dict[str, str]) -> str:
    del captions
    table = _table()
    first, last = _years(table)
    # The year of the latest records' changes the data page lists apart from the moves.
    changed = int(read_table("dgt_audit_recodings").year.max())
    # The claims behind the note on the Catalan overturn code and the crash-type notes the page
    # script shows (the build stops if one no longer holds), and the year in which Barcelona city's
    # records give that code mostly to the falls with a death or a hospital admission within 24
    # hours.
    _type_regimes(table, _levels(table.community, regions.COMMUNITIES))
    codings = dgt_coding.crash_type_codings(
        read_table("dgt_audit_place_coding"), read_table("dgt_audit_fall_coding")
    )
    by_outcome_years = codings["barcelona_city"]["falls_by_outcome"]
    by_outcome = _join([str(year) for year in by_outcome_years])
    city_overturns = _city_overturns(read_table("dgt_audit_city_coding"), by_outcome_years)
    _check_city_years()
    severity = f'<a href="severity.html">{esc(TITLES["severity"])}</a>'
    notes = (
        f"<p>The counts are the injury crashes the police recorded in {first}–{last}, from the "
        "crash records of DGT, Spain's traffic authority: crashes in which at least one person was "
        "killed or injured. DGT's "
        "definition counts an injured person who was not in hospital for more than 24 hours only "
        "if the health services attended them "
        '(<a href="data.html#definitions">definitions</a>). A fatal crash is one with at least '
        "one death within 30 days. Shares are among recorded injury crashes, not rates per "
        'person, vehicle or kilometre driven; the <a href="long-run.html">long-run trends</a> '
        "set deaths against residents, road fuel sold and, on interurban roads, the kilometres "
        "measured.</p>"
        f"<p>The {definition_link('95% interval')} of a fatal share allows "
        "for chance only, taking each crash as independent; it does not cover ordinary "
        "differences between years or changes in how crashes are recorded.</p>"
        "<p>Region is the autonomous community of the province where the crash happened. The "
        "towns whose crashes its records cover can change from one year to the next.</p>"
        f"<p>Road types group DGT's road codes: urban streets are {_codes('urban_street')}, "
        f"conventional roads {_codes('conventional')} (roads for motor vehicles, "
        '<span lang="es">vías para automóviles</span>, and conventional roads with one '
        'carriageway or two), dual carriageways (<span lang="es">autovías</span>) '
        f"{_codes('dual_carriageway')}, "
        f"motorways {_codes('motorway')}, and other roads {_codes('other')} (service roads, "
        "slip roads, local tracks, enclosed areas, cycle paths and roads DGT records only as "
        "“other”). Some regions' records move crashes from one road type to another from one "
        "year to the next.</p>"
        "<p>DGT's run-off-road crash types (by side and outcome) count as one. The four Catalan "
        "provinces' records never use DGT's code for a fall and give falls the code for an "
        f"overturn on the carriageway, except Barcelona city's records of {by_outcome}, which give "
        f"it {city_overturns}, and most other falls the code for other run-offs to the right, "
        "counted as a run-off. The overturn "
        "code counts as a fall in the Catalan records, as the analysis of crash circumstances "
        f"reads it ({severity}).</p>"
        "<p>Some records also code the crash type their own way in some "
        "years, and Barcelona city's give it according to the outcome. The methodology lists "
        'under <a href="data.html#coding-breaks">coding breaks</a> the changes in the towns '
        "covered, the moves between road types and the records with a crash-type coding of their "
        "own; notes under the result name those that a selection includes, in the years "
        "selected, and the "
        f'<a href="data.html#coding-{changed}">changes in the records of {changed}</a> that touch '
        "its counts. The notes stay where no crash is counted, since a coding can leave a "
        "selection empty.</p>"
        "<p>Deaths of riders of personal mobility vehicles count under others and not "
        "specified.</p>"
        f'<p>The <a href="tables/{TABLE}">full table (CSV)</a> has one row per year, region, '
        "road type and crash type with at least one recorded crash. Its deaths of each year add "
        "up to DGT's published yearly totals, which the records are checked against "
        f'(<a href="{DOCS_URL}/methodology.md#reconciliation-with-dgts-published-totals">methods '
        f"document</a>), and so do its crashes, {_placeholder_crashes(table)}</p>"
        f'<p>The <a href="{DOWNLOADS_MARKER}">downloads page</a> says what each of the table\'s '
        "columns holds and on what terms it and the explorer's data may be reused.</p>"
    )
    return tool_page(
        "crash-explorer",
        "Crash statistics explorer",
        "Spain's recorded injury crashes, fatal crashes and deaths, for the years, region, road "
        "type and crash type you choose.",
        _tool(),
        notes,
        ("tools/crash-explorer.js",),
    )
