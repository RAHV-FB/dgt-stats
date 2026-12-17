"""The crash statistics explorer: Spain's police-recorded injury crashes, fatal crashes and deaths
within 30 days, by year, region, road type and crash type.

It reads ``reports/tables/explore_dgt_crashes.csv`` (:mod:`dgt_stats.crash_cells`), whose rows
are the non-empty cells of year x autonomous community x road type x crash type, and publishes it
compactly as ``tools/crash-explorer.json``: one label list per dimension and each row as the
positions of its labels followed by its counts. The page script (``assets/crash-explorer.js``)
adds up the rows the reader selects; the interval of a fatal share is the Wilson interval of
``Tools.wilson`` with the normal quantile published here. The moves between road types it names
come from the table that lists them under coding breaks on the methodology page
(``dgt_audit_road_breaks``), and the records that code the crash type their own way, with their
years, from the claims that list them there (``dgt_coding.crash_type_regimes``, on
``dgt_audit_place_coding`` and ``dgt_audit_fall_coding``).
"""

from __future__ import annotations

import pandas as pd
from scipy import stats

from dgt_stats import crash_cells, derive, dgt_coding, features, regions
from dgt_stats.site.components import ALL_PAGES, DOCS_URL, _fmt_pct, _join, esc, read_table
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
    ("fatal_share", "Fatal crashes per 100 crashes"),
    ("deaths_rate", "Deaths per 100 crashes"),
    ("user", "Deaths of one road-user group"),
)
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


def _coding_breaks(table, dimensions: dict[str, list]) -> list[dict[str, object]]:
    """The years in which a region's records move crashes from one road type to another, as the
    data page's coding breaks list them (``dgt_coding.road_group_breaks``).

    One entry per region and year: the region's position and its name as an owner ("the Basque
    Country's"), the year, the road types between which crashes move (positions in the road
    list), and those of them on which the region's records hold no crash that year though they
    did the year before.
    """
    moves = read_table("dgt_audit_road_breaks")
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
        out.append(
            {
                "region": dimensions["regions"].index(community),
                "name": regions.possessive(community),
                "year": int(year),
                "roads": roads,
                "none": none,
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


def _type_regimes(table: pd.DataFrame, region_list: list[str]) -> list[dict[str, object]]:
    """The records that code the crash type their own way, and in which years, as the data page's
    coding breaks list them (``dgt_coding.crash_type_regimes``, which stops the build if one of
    their claims no longer holds).

    One entry per set of records: its key, the position of its region in ``region_list``, its name
    as an owner, its years, those years in running text (``when``) and what its records do
    (``detail``); the four Catalan provinces' entry also says, in a sentence of its own, how the
    explorer reads their overturn code (``reading``). The explorer's table is checked against the
    DGT microdata audit's place table: its Catalan falls are the crashes that the four Catalan
    provinces' records code as an overturn or a fall, and the other regions' falls and overturns
    are DGT's codes as published.
    """
    places = read_table("dgt_audit_place_coding")
    falls = read_table("dgt_audit_fall_coding")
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

    in_catalonia = table.community.eq("Catalonia")
    community = {
        key: set(regions.community(pd.Series(provinces)))
        for key, (provinces, _) in dgt_coding.CRASH_TYPE_RECORDS.items()
    }
    animal_from = int(catalan.index[catalan[f"code_{dgt_coding.ANIMAL_CODE}"] > 0].min())
    city = t.loc["Barcelona city"]
    city_from = regimes["barcelona_city"][0]
    rear_end = city[f"code_{dgt_coding.REAR_END_CODE}"]
    run_off = city[f"code_{dgt_coding.RUN_OFF_RIGHT_OTHER_CODE}"]
    basque = t.loc["Basque Country"]
    other_share = basque[f"code_{dgt_coding.OTHER_TYPE_CODE}"] / basque.crashes
    fall_year, other_year = regimes["basque_country"]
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
            "Barcelona city's records move most of their rear-end collisions and other run-offs "
            "to the right in the first year of their own coding": float(rear_end.loc[city_from])
            < float(rear_end.loc[first]) / 2
            and float(run_off.loc[city_from]) < float(run_off.loc[first]) / 2,
            "the Basque Country's years are the first, with no fall code, and the year of "
            "'other crash type'": fall_year == first and other_year > first,
        }
    )
    details = {
        "catalan_provinces": (
            "never use DGT's codes for a fall or a chain collision, use the code for an animal "
            f"struck only from {animal_from}, and give falls the code for an overturn on the "
            "carriageway, which counts as a fall here"
        ),
        "barcelona_city": (
            f"move most rear-end collisions to “other crash type” from {city_from}, and the "
            "other run-offs to the right to the code for an overturn, which counts as a fall here"
        ),
        "madrid_city": "code almost no head-on or side collision "
        + _when(regimes["madrid_city"], every),
        "basque_country": (
            f"give no crash the fall code in {fall_year}, and give “other crash type” to "
            f"{_fmt_pct(other_share.loc[other_year], 0)} of their crashes in {other_year}, against "
            f"{_fmt_pct(other_share.loc[other_year - 1], 0)} in {other_year - 1} and "
            f"{_fmt_pct(other_share.loc[other_year + 1], 0)} in {other_year + 1}"
        ),
    }
    readings = {
        "catalan_provinces": f"{_capital(RECORD_NAMES['catalan_provinces'])} records give falls "
        "the code for an overturn on the carriageway, which counts as a fall here."
    }
    out = []
    for key, years in regimes.items():
        entry: dict[str, object] = {
            "key": key,
            "region": region_list.index(next(iter(community[key]))),
            "name": RECORD_NAMES[key],
            "years": years,
            "when": _when(years, every),
            "detail": details[key],
        }
        if key in readings:
            entry["reading"] = readings[key]
        out.append(entry)
    return out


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
            "users": [label for label, _ in crash_cells.ROAD_USERS.values()],
            "notRecorded": crash_cells.NOT_RECORDED,
            "breaks": _coding_breaks(table, dimensions),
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
    # The claims behind the note on the Catalan overturn code and the crash-type notes the page
    # script shows (the build stops if one no longer holds).
    _type_regimes(table, _levels(table.community, regions.COMMUNITIES))
    severity = f'<a href="severity.html">{esc(TITLES["severity"])}</a>'
    notes = (
        "<p>The counts are the injury crashes the police recorded in DGT's crash records, "
        f"{first}–{last}: crashes in which at least one person was killed or injured "
        '(<a href="data.html#definitions">definitions</a>). A fatal crash is one with at least '
        "one death within 30 days. Shares are among recorded injury crashes, not rates per "
        'person, vehicle or kilometre driven; the <a href="long-run.html">long-run trends</a> '
        "set deaths against vehicles and distance driven.</p>"
        "<p>Region is the autonomous community of the province where the crash happened. Road "
        f"types group DGT's road codes: urban streets are {_codes('urban_street')}, "
        f"conventional roads {_codes('conventional')}, whether they have one carriageway or "
        f'two, dual carriageways (<span lang="es">autovías</span>) {_codes("dual_carriageway")}, '
        f"motorways {_codes('motorway')}, and other roads {_codes('other')} (service roads, "
        "slip roads, local tracks, enclosed areas, cycle paths and roads DGT records only as "
        "“other”). Some regions' records move crashes from one road type to another from one "
        "year to the next.</p>"
        "<p>DGT's run-off-road crash types (by side and outcome) count as one. The four Catalan "
        "provinces' records never use DGT's code for a fall and give falls the code for an "
        "overturn on the carriageway, so that code counts as a fall there, as the analysis of "
        f"crash circumstances reads it ({severity}). Some records also code the crash type their "
        "own way in some years. A note under the result names the moves between road types and "
        "the records with a crash-type coding of their own that a selection includes, and the "
        'methodology lists them under <a href="data.html#coding-breaks">coding breaks</a>. '
        "Deaths of riders of personal mobility vehicles count under others and not "
        "specified.</p>"
        f'<p>The <a href="tables/{TABLE}">full table (CSV)</a> has one row per year, region, '
        "road type and crash type with at least one recorded crash. Its crashes and deaths of "
        "each year add up to DGT's published yearly totals, which the records are checked "
        f'against (<a href="{DOCS_URL}/methodology.md#reconciliation-with-dgts-published-totals">'
        "methods document</a>).</p>"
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
