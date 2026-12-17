"""The crash statistics explorer: Spain's police-recorded injury crashes, fatal crashes and deaths
within 30 days, by year, region, road type and crash type.

It reads ``reports/tables/explore_dgt_crashes.csv`` (:mod:`dgt_stats.crash_cells`), whose rows
are the non-empty cells of year x autonomous community x road type x crash type, and publishes it
compactly as ``tools/crash-explorer.json``: one label list per dimension and each row as the
positions of its labels followed by its counts. The page script (``assets/crash-explorer.js``)
adds up the rows the reader selects; the interval of a fatal share is the Wilson interval of
``Tools.wilson`` with the normal quantile published here. The moves between road types it names
come from the table that lists them under coding breaks on the methodology page
(``dgt_audit_road_breaks``), and the other changes of the latest records it names from the table
of those changes (``dgt_audit_recodings``).
"""

from __future__ import annotations

from scipy import stats

from dgt_stats import crash_cells, derive, regions
from dgt_stats.site.components import DOCS_URL, DOWNLOADS_MARKER, _join, esc, read_table
from dgt_stats.site.tool_frame import tool_page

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


def _table():
    return read_table(crash_cells.NAME)


def _years(table) -> tuple[int, int]:
    return int(table.year.min()), int(table.year.max())


def _levels(values, order) -> list[str]:
    present = set(values)
    return [level for level in order if level in present]


# A year whose Basque records hold this much fewer crashes in towns than the year before, while
# their interurban crashes change by less than ``BASQUE_STEADY``, is one the data page does not read
# as a change in safety (``data._recodings``).
BASQUE_URBAN_FALL = 1 / 6
BASQUE_STEADY = 0.05


def _basque_falls(recodings) -> list[dict[str, int]]:
    """The years whose Basque records hold far fewer crashes in towns than the year before while
    their interurban crashes hold steady, with the fall in whole per cent."""
    table = recodings.set_index("year").sort_index()
    urban = table.basque_urban_crashes / table.basque_urban_crashes.shift() - 1
    interurban = table.basque_interurban_crashes / table.basque_interurban_crashes.shift() - 1
    years = urban.index[(urban < -BASQUE_URBAN_FALL) & (interurban.abs() < BASQUE_STEADY)]
    return [{"year": int(year), "fall": round(-float(urban.loc[year]) * 100)} for year in years]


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


def _recodings() -> dict[str, object]:
    """The changes of DGT's latest records that the data page lists apart from the moves between
    road groups (``data._recodings``) and that touch the explorer's counts: the years whose records
    code Barcelona's rondes as urban roads, the crashes on them inside the city with the road type
    of an urban street, and the years whose Basque records hold far fewer crashes in towns while
    their interurban crashes hold steady."""
    recodings = read_table("dgt_audit_recodings")
    rondes = sorted(int(year) for year in recodings[recodings.rondes_read_interurban > 0].year)
    return {"rondes": rondes, "basque": _basque_falls(recodings)}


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
            "catalonia": dimensions["regions"].index("Catalonia"),
            "basque": dimensions["regions"].index("Basque Country"),
            "breaks": _coding_breaks(table, dimensions),
            "recodings": _recodings(),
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
    first, last = _years(_table())
    # The year of the latest records' changes the data page lists apart from the moves.
    changed = int(read_table("dgt_audit_recodings").year.max())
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
        "“other”). DGT's run-off-road crash types (by side and outcome) count as one. Deaths "
        "of riders of personal mobility vehicles count under others and not specified. Some "
        "regions' records move crashes from one road type to another from one year to the "
        "next. The methodology lists the moves found by a rule under "
        '<a href="data.html#coding-breaks">coding breaks</a> and says what the rule can miss; a '
        "note under the result names the listed moves that a selection includes, and the "
        f'<a href="data.html#coding-{changed}">changes in the records of {changed}</a> that touch '
        "its counts.</p>"
        f'<p>The <a href="tables/{TABLE}">full table (CSV)</a> has one row per year, region, '
        "road type and crash type with at least one recorded crash. Its crashes and deaths of "
        "each year add up to DGT's published yearly totals, which the records are checked "
        f'against (<a href="{DOCS_URL}/methodology.md#reconciliation-with-dgts-published-totals">'
        f'methods document</a>). The <a href="{DOWNLOADS_MARKER}">downloads page</a> says what '
        "each of its columns holds and on what terms it and the explorer's data may be "
        "reused.</p>"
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
