"""The furniture every page shares: navigation, number formats, tables, figures, the page frame."""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from dgt_stats import dictionary, io_traffic, labels
from dgt_stats.paths import FIGURES_DIR, NARROW_FIGURES_DIR, TABLES_DIR
from dgt_stats.policy import INTERVENTIONS
from dgt_stats.site.script import CONTENT_SECURITY_POLICY, JS_FLAG
from dgt_stats.site.style import FIGURE_SWITCH_REMS

REPO_URL = "https://github.com/RAHV-FB/dgt-stats"


# Where the site is published (GitHub Pages).
SITE_URL = "https://rahv-fb.github.io/dgt-stats"


PROFILE_URL = "https://github.com/RAHV-FB"


DOCS_URL = f"{REPO_URL}/blob/main/docs"


# The navigation follows the questions a reader brings: how deaths have changed over time, which
# drivers, vehicles and recorded circumstances go with crashes and deaths, how deadly a crash is
# once it has happened (in Spain's records, in Catalonia's and Barcelona's, and in the model built
# on Catalonia's), the two interactive tools, and where the data and methods come from. The home
# page lists the same groups.
OVERVIEW = "Overview"
OVER_TIME = "Over time"
WHO = "Drivers and vehicles"
SEVERITY = "Crash severity"
TOOLS_GROUP = "Tools"
METHODS = "Data and methods"
NAV_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (OVERVIEW, (("index", "Overview"),)),
    (
        OVER_TIME,
        (
            ("long-run", "Long-run trends"),
            ("seasons", "Seasons"),
            ("policy", f"The {INTERVENTIONS['points_licence'].date.year} points licence"),
        ),
    ),
    (
        WHO,
        (
            ("drivers", "Drivers"),
            ("vehicles", "Vehicles"),
            ("factors", "Speed and other recorded factors"),
        ),
    ),
    (
        SEVERITY,
        (
            ("severity", "Crash circumstances in Spain"),
            ("catalonia", "Catalonia"),
            ("barcelona", "Barcelona"),
            ("severity-models", "Catalan severity model"),
        ),
    ),
    (
        TOOLS_GROUP,
        (
            ("driver-risk", "Driver risk comparison"),
            ("crash-explorer", "Crash statistics explorer"),
        ),
    ),
    (
        METHODS,
        (
            ("sources", "Data sources and scope"),
            ("data", "Methodology"),
            ("downloads", "Downloads"),
        ),
    ),
)
# The line above a page's title: the group it belongs to.
EYEBROWS = {group: group for group, _ in NAV_GROUPS}
# The interactive tools, each on a page of its own.
TOOL_SLUGS = ("driver-risk", "crash-explorer")
# The two analyses that support the national argument rather than answer one of its questions.
SUPPORTING_SLUGS = ("severity", "policy")
PAGES: tuple[tuple[str, str], ...] = tuple(
    page for _, pages in NAV_GROUPS for page in pages if page[0] not in SUPPORTING_SLUGS
)
SUPPORTING_PAGES: tuple[tuple[str, str], ...] = tuple(
    page for _, pages in NAV_GROUPS for page in pages if page[0] in SUPPORTING_SLUGS
)
SPAIN_PAGES: tuple[tuple[str, str], ...] = tuple(
    page
    for group, pages in NAV_GROUPS
    if group in (OVER_TIME, WHO)
    for page in pages
    if page[0] not in SUPPORTING_SLUGS
)


ALL_PAGES = PAGES + SUPPORTING_PAGES
# Every page in reading order, as the navigation lists them; the pager follows it.
READING_ORDER: tuple[str, ...] = tuple(slug for _, pages in NAV_GROUPS for slug, _ in pages)


# House style for numbers: a typographic minus rather than a hyphen, so a negative figure in a
# table or in a sentence is not mistaken for a range or a dash.
MINUS = "\u2212"


def _minus(text: str) -> str:
    return text.replace("-", MINUS)


def _fmt_int(value: object) -> str:
    return "" if pd.isna(value) else _minus(f"{float(value):,.0f}")


def _fmt_pct(value: object, decimals: int = 1) -> str:
    # Adding 0.0 turns a value that rounds to -0 into 0, so no zero carries a minus sign.
    return (
        ""
        if pd.isna(value)
        else _minus(f"{round(float(value) * 100, decimals) + 0.0:.{decimals}f}%")
    )


def _pct_at_most(value: float, decimals: int = 1) -> str:
    """A share as a percentage rounded up, for a sentence that gives the most a share reaches."""
    scale = 10 ** (2 + decimals)
    return _fmt_pct(math.ceil(round(float(value) * scale, 6)) / scale, decimals)


def _fmt_dec(value: object, decimals: int = 1) -> str:
    return "" if pd.isna(value) else _minus(f"{round(float(value), decimals) + 0.0:,.{decimals}f}")


def _signed_pct(value: float, decimals: int = 0) -> str:
    """A signed percentage, so a fall reads as −7% and a rise as +7%; zero carries no sign."""
    if round(value * 100, decimals) == 0:
        return f"{0:.{decimals}f}%"
    return _minus(f"{value * 100:+.{decimals}f}%")


def _join(items: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    if len(items) < 2:
        return items[0] if items else ""
    return ", ".join(items[:-1]) + " and " + items[-1]


def esc(text: object) -> str:
    return html.escape(str(text))


# The records :func:`recording` has open; :func:`read_table` adds the tables it reads to each.
_RECORDS: list[set[str]] = []


def read_table(name: str) -> pd.DataFrame:
    """A committed result table. Every page and tool that takes a number from ``reports/tables``
    reads it here, so that the build knows which tables the number can come from
    (:func:`recording`)."""
    for record in _RECORDS:
        record.add(name)
    return pd.read_csv(TABLES_DIR / f"{name}.csv")


@contextmanager
def recording() -> Iterator[set[str]]:
    """The names of the result tables :func:`read_table` reads inside the block. The build records
    what each page and tool reads, and stops if one of them reads a table that no page links or
    that :mod:`dgt_stats.dictionary` does not describe (``downloads.check``)."""
    record: set[str] = set()
    _RECORDS.append(record)
    try:
        yield record
    finally:
        _RECORDS.pop()


def read_captions() -> dict[str, str]:
    with (FIGURES_DIR / "captions.json").open(encoding="utf-8") as handle:
        return json.load(handle)


_TITLES: dict[str, str] = {}


def read_titles() -> dict[str, str]:
    """The title printed above each figure (``reports/figures/titles.json``)."""
    if not _TITLES:
        path = FIGURES_DIR / "titles.json"
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                _TITLES.update(json.load(handle))
    return _TITLES


_SVG_SIZE = re.compile(r'<svg[^>]*?\swidth="([\d.]+)pt"[^>]*?\sheight="([\d.]+)pt"')


_SVG_VIEWBOX = re.compile(r'<svg[^>]*?\sviewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"')
# The characters of an SVG file read to find its size: its opening tag stands well within them.
SVG_HEAD_CHARACTERS = 2000


def _svg_size(name: str, directory: Path = FIGURES_DIR) -> tuple[float, float] | None:
    """A chart's own width and height, in points, from its SVG in ``directory``."""
    path = directory / f"{name}.svg"
    if not path.exists():
        return None
    head = path.read_text(encoding="utf-8")[:SVG_HEAD_CHARACTERS]
    match = _SVG_SIZE.search(head) or _SVG_VIEWBOX.search(head)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


# The Spanish and Catalan titles, notices and terms the pages quote inside English sentences. The
# names of organisations, places, roads (Barcelona's rondes) and laws are proper names, which
# WCAG 2.1 SC 3.1.2 exempts, so they are not listed here.
SPANISH_RUNS: tuple[str, ...] = (
    io_traffic.CORES_NOTICE,
    labels.SERIES_TITLE,
    labels.MICRODATA_NAME,
    labels.TABLES_TITLE,
    labels.KM_FIRST_RELEASE_NAME,
    *labels.KM_RELEASE_TITLES,
    "Estimación de la distancia recorrida anualmente por el parque móvil para el año",
    labels.ROAD_TRAFFIC_TITLE,
    labels.ROAD_TRAFFIC_TABLE,
    "tráfico en autopistas estatales de peaje",
    "consumo de productos petrolíferos",
    "Estadística Continua de Población",
    labels.CENSUS_NAME,
    labels.SPEED_REPORT_NAME,
    "Encuesta Domiciliaria de Movilidad",
    "Elaboración propia con datos extraídos del sitio web del INE: www.ine.es",
    "Origen de los datos: Ministerio de Transportes y Movilidad Sostenible",
    "datos explotados",
    "parque circulante",
    "autopistas",
    "autovías",
    "vías para automóviles",
    "No inventariada",
)
CATALAN_RUNS: tuple[str, ...] = (
    "Enquesta de mobilitat en dia feiner",
    # The authors as the EMEF survey's dictionaries ask that they be cited.
    "ATM, Idescat i Institut Metròpoli",
    "Llicència oberta d'ús d'informació - Catalunya",
    "Llicència oberta",
    "Caiguda en la via",
    "comarca",
)
# Every run and its language.
FOREIGN_RUNS: dict[str, str] = dict.fromkeys(SPANISH_RUNS, "es") | dict.fromkeys(CATALAN_RUNS, "ca")
# The runs as whole words, longest first, with the years that follow a title. Escaped or not, an
# apostrophe is the same letter.
_APOSTROPHE = "(?:'|’|&#x27;|&#39;)"
_RUN = re.compile(
    r"(?<!\w)("
    + "|".join(
        re.escape(run).replace("\\ ", r"\s+").replace("'", _APOSTROPHE)
        for run in sorted(FOREIGN_RUNS, key=len, reverse=True)
    )
    + r")(?:\s+\d{4}(?:–\d{4})?)?(?!\w)"
)
# What stands between the texts of a page: a comment, a script or another element whose text cannot
# hold a mark, whole, or a tag with its attributes.
_BETWEEN = re.compile(
    r"""<!--.*?-->
    |<(?P<whole>script|style|title|textarea|option|svg)\b.*?</(?P=whole)\s*>
    |<(?P<end>/?)(?P<name>[a-z][^\s/>]*)(?:"[^"]*"|'[^']*'|[^'">])*>""",
    re.S | re.I | re.X,
)
_LANGUAGE = re.compile(r"""\slang\s*=\s*["']?([a-z]+)""", re.I)


def _marked(match: re.Match[str]) -> str:
    run = " ".join(html.unescape(match[1]).replace("’", "'").split())
    return f'<span lang="{FOREIGN_RUNS[run]}">{match[0]}</span>'


def mark_languages(markup: str) -> str:
    """English HTML with every run of ``FOREIGN_RUNS`` in its text marked with its language.

    Only text is marked: no attribute, comment, script or title element, and nothing inside an
    element already marked with another language, so marking twice changes nothing.
    :func:`render_page` marks every page whole, its captions and tables included."""
    out: list[str] = []
    end = 0
    foreign, depth = "", 0  # the element in another language being passed over, if any
    for match in _BETWEEN.finditer(markup):
        text = markup[end : match.start()]
        out += [text if foreign else _RUN.sub(_marked, text), match[0]]
        end = match.end()
        name = (match["name"] or "").lower()
        if foreign:
            if name == foreign:
                depth += -1 if match["end"] else 1
                foreign = foreign if depth else ""
        elif name and not match["end"]:
            language = _LANGUAGE.search(match[0])
            if language and language[1].lower() != "en":
                foreign, depth = name, 1
    return "".join(out) + (markup[end:] if foreign else _RUN.sub(_marked, markup[end:]))


# Charts are shown at one fixed multiple of their own size, so that their text is the same size on
# every chart, and never wider than the column. Each is drawn twice, wide and for a phone's column
# (``figures/narrow/``). The wide drawing shrinks with the column, but only while its smallest
# text stays at ``MIN_TEXT_PX`` or more; where the column is narrower than that, at any viewport,
# zoom or layout, the figure shows the narrow drawing, whose text reaches that size in a 288 px
# column. The switch is a container query on the figure, in whole rems (``FIGURE_SWITCH_REMS``,
# the stylesheet's rules), so nothing scrolls sideways and no chart text falls below 11 px.
FIGURE_SCALE = 1.45
SMALL_SCALE = 1.2
MIN_TEXT_PX = 11.0
# The dark theme's chart frame on wide screens takes this much of the column (both sides).
FRAME_PX = 24
_SVG_FONT = re.compile(r"font-size: ([\d.]+)px")


def figure_switch_rem(name: str) -> int | None:
    """The column width, in whole rems, below which the figure shows its narrow drawing: the
    width at which the wide drawing's smallest text would fall below ``MIN_TEXT_PX`` (or the
    drawing would stop shrinking), plus the dark frame. None when there is no narrow drawing."""
    size = _svg_size(name)
    if size is None or _svg_size(name, NARROW_FIGURES_DIR) is None:
        return None
    text = (FIGURES_DIR / f"{name}.svg").read_text(encoding="utf-8")
    smallest = min(float(value) for value in _SVG_FONT.findall(text))
    needed = size[0] * max(MIN_TEXT_PX / smallest, SMALL_SCALE) + FRAME_PX
    rem = math.ceil(needed / 16)
    if rem not in FIGURE_SWITCH_REMS:
        raise ValueError(f"figure {name}: switch width {rem}rem outside the stylesheet's rules")
    return rem


def _split_source(caption: str) -> tuple[str, str]:
    """A caption's description and its 'Source: …' line."""
    marker = " Source: "
    if marker in caption:
        shown, source = caption.split(marker, 1)
        return shown, "Source: " + source
    return caption, ""


def figure(name: str, alt: str, captions: dict[str, str], title: str | None = None) -> str:
    """A figure in three parts: a title stating what is shown, the chart, and a caption giving
    the denominator, period, interval and source. The chart links to its SVG at full size; where
    the column is too narrow for its text (``figure_switch_rem``), the figure shows the same
    chart drawn for a phone's column instead. Only the drawing shown is loaded."""
    heading = title or read_titles().get(name, "")
    shown, source = _split_source(captions.get(name, ""))
    size = _svg_size(name)
    narrow = _svg_size(name, NARROW_FIGURES_DIR)
    switch = figure_switch_rem(name)
    dims = narrow_img = figure_attrs = ""
    if size:
        width, height = size
        sizes = f"--w: {width * FIGURE_SCALE:.0f}px; --w-small: {width * SMALL_SCALE:.0f}px"
        if narrow:
            sizes += f"; --w-narrow: {narrow[0] * FIGURE_SCALE:.0f}px"
        dims = f' width="{width:.0f}" height="{height:.0f}"'
        figure_attrs = f' style="{sizes}"'
    if narrow and switch:
        figure_attrs = f' class="figure-switch-{switch}"' + figure_attrs
        narrow_img = (
            f'<img class="figure-narrow" src="figures/narrow/{name}.svg" alt="{esc(alt)}"'
            f' width="{narrow[0]:.0f}" height="{narrow[1]:.0f}" loading="lazy" decoding="async">'
        )
    title_html = f'<p class="figure-title" id="figure-{name}">{esc(heading)}</p>' if heading else ""
    labelled = f' aria-labelledby="figure-{name}"' if heading else ""
    source_html = f'<p class="figure-source">{esc(source)}</p>' if source else ""
    return (
        f"<figure{figure_attrs}{labelled}>{title_html}"
        '<p class="figure-tools">Scroll sideways to see the whole chart, or '
        f'<a href="figures/{name}.svg">open it at full size</a>.</p>'
        f'<div class="figure-media" role="region" tabindex="0" aria-label="Chart: {esc(heading or alt)}">'
        f'<a href="figures/{name}.svg">'
        f'<img class="figure-wide" src="figures/{name}.svg" alt="{esc(alt)}"{dims}'
        f' loading="lazy" decoding="async">{narrow_img}</a></div>'
        f"<figcaption><p>{esc(shown)}</p>{source_html}</figcaption></figure>"
    )


# A text column whose longest cell is longer than this wraps instead of widening the table.
WRAP_COLUMN_CHARS = 24

# A cell that reads as a number: a value, a range or a value with its interval in brackets, with
# an optional sign, percentage or multiplication sign ("1,234", "−7%", "2.02–6.75×",
# "−6.0% to +10.1%", "0.79 (0.76–0.82)", "1 (reference)").
_NUMBER = re.compile(
    r"[−\-+]?\d[\d.,]*\s?[%×]?(?:\s?(?:[–\-]|to)\s?[−\-+]?\d[\d.,]*\s?[%×]?)?(?:\s*\(.*\))?"
)


def _numeric(values: pd.Series) -> bool:
    cells = [str(v).strip() for v in values if not pd.isna(v) and str(v).strip()]
    return bool(cells) and sum(bool(_NUMBER.fullmatch(c)) for c in cells) >= 0.8 * len(cells)


def _caption_parts(caption: str) -> tuple[str, str]:
    """A table caption's first sentence, shown as the table's title, and the rest as its note."""
    match = re.match(r"(.+?[.:])\s+(?=[A-Z0-9“\"(])(.+)$", caption, re.S)
    if not match:
        return caption, ""
    return match.group(1), match.group(2)


def table(
    frame: pd.DataFrame,
    caption: str,
    formats: dict[str, str] | None = None,
    reference_rows: tuple[str, ...] = (),
    data: tuple[str, str] | None = None,
) -> str:
    """Render a frame as an HTML table.

    ``formats`` maps column -> 'int' | 'pct' | 'pct0' | 'pct2' | 'dec' | 'dec2' | 'dec4' | 'year'.
    Numeric columns are right-aligned and the others left-aligned. A row whose first cell is in
    ``reference_rows``, or with a cell marked '(reference)', is lightly shaded as the row the
    others are compared with. The caption's first sentence is set as the table's title.
    ``data`` is ``(result table, label)``: the CSV the table is drawn from, linked under it.
    """
    formats = formats or {}
    assert not frame.columns.duplicated().any(), list(frame.columns)
    # A format keyed by a column the table does not have would leave that column unformatted.
    unknown = sorted(set(formats) - set(frame.columns))
    if unknown:
        raise ValueError(f"table formats name columns the table does not have: {unknown}")
    formatters = {
        "year": lambda v: "" if pd.isna(v) else str(int(v)),
        "int": _fmt_int,
        "pct": _fmt_pct,
        "pct0": lambda v: _fmt_pct(v, 0),
        "pct2": lambda v: _fmt_pct(v, 2),
        "dec": _fmt_dec,
        "dec0": lambda v: _fmt_dec(v, 0),
        "dec2": lambda v: _fmt_dec(v, 2),
        "dec4": lambda v: _fmt_dec(v, 4),
    }
    texts = pd.DataFrame(
        {
            column: [
                formatters[formats[column]](v)
                if formats.get(column)
                else ("" if pd.isna(v) else str(v))
                for v in frame[column]
            ]
            for column in frame.columns
        }
    )
    wrap = {
        column
        for column in frame.columns
        if not formats.get(column) and texts[column].map(len).max() > WRAP_COLUMN_CHARS
    }
    numeric = {
        column
        for position, column in enumerate(frame.columns)
        if position > 0 and (formats.get(column) or _numeric(texts[column]))
    }

    def classes(column: str) -> str:
        names = [n for n, on in (("num", column in numeric), ("wrap", column in wrap)) if on]
        return f' class="{" ".join(names)}"' if names else ""

    # A table of prose alone is set as a list of records on a small screen, each cell under its
    # column's name, rather than scrolling sideways.
    stacked = not numeric and len(frame.columns) >= 3
    rows = []
    for index in range(len(texts)):
        cells = []
        values = texts.iloc[index]
        reference = str(values.iloc[0]) in reference_rows or any(
            "(reference)" in str(v) for v in values
        )
        for position, column in enumerate(frame.columns):
            content = esc(values[column])
            if position == 0:
                # A row shaded as the reference says so in words too, for screen readers.
                if reference and not any("(reference)" in str(v) for v in values):
                    content += '<span class="visually-hidden"> (reference)</span>'
                cells.append(f'<th scope="row"{classes(column)}>{content}</th>')
            else:
                label = f' data-label="{esc(column)}"' if stacked else ""
                cells.append(f"<td{classes(column)}{label}>{content}</td>")
        row_class = ' class="is-reference"' if reference else ""
        rows.append(f"<tr{row_class}>" + "".join(cells) + "</tr>")
    head = "".join(
        f'<th scope="col"{classes(column)}>{esc(column)}</th>' for column in frame.columns
    )
    # The title and note are set above the table, outside the box that scrolls sideways, so they
    # are never cut off on a small screen; the caption carries the same words for screen readers.
    title, note = _caption_parts(caption)
    title = title.rstrip(".:")
    shown = f'<p class="table-title" aria-hidden="true">{esc(title)}</p>'
    if note:
        shown += f'<p class="table-note" aria-hidden="true">{esc(note)}</p>'
    spoken = esc(title) + (f". {esc(note)}" if note else "")
    table_class = ' class="stack"' if stacked else ""
    source = (
        f'<p class="table-data">Data: <a href="tables/{data[0]}.csv">{esc(data[1])} (CSV)</a>.</p>'
        if data
        else ""
    )
    return (
        f'<div class="table-block">{shown}'
        '<p class="table-tools" hidden>Scroll sideways to see the whole table.</p>'
        f'<div class="table-wrap" role="region" tabindex="0" aria-label="{esc(title)}">'
        f'<table{table_class}><caption class="visually-hidden">{spoken}</caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        f"{source}</div>"
    )


SOURCE_REGISTER = f"{DOCS_URL}/data_sources.md"
# Where a page's data block sends a reader for the columns of its tables: the page's section of
# the downloads page, whose slug ``render_page`` puts in place of the marker.
DOWNLOADS_MARKER = "downloads.html#tables-on-this-page"


def downloads(items: list[tuple[str, str]], method: tuple[str, str] | None = None) -> str:
    """The page's closing 'Data and method' block: its result tables as CSV files, where their
    columns and terms of reuse are described, where its method is set out, and where its sources
    are documented.

    ``method`` is ``(href, label)``, for example ``("data.html#rates", "how rates are built")``.
    """
    links = "".join(
        f'<li><a href="tables/{name}.csv">{esc(label[:1].upper() + label[1:])}</a></li>'
        for name, label in items
    )
    many = ' class="many"' if len(items) > 5 else ""
    rows = f"<dt>Result tables (CSV)</dt><dd><ul{many}>{links}</ul></dd>"
    rows += (
        f'<dt>Columns and reuse</dt><dd><a href="{DOWNLOADS_MARKER}">What each column holds, '
        "and the terms of reuse</a></dd>"
    )
    if method:
        label = method[1][:1].upper() + method[1][1:]
        rows += f'<dt>Method</dt><dd><a href="{method[0]}">{esc(label)}</a></dd>'
    rows += (
        '<dt>Source documentation</dt><dd><a href="sources.html">Data sources and scope</a>'
        f' · <a href="{SOURCE_REGISTER}">Source register</a></dd>'
    )
    return (
        '<section class="data-method" aria-labelledby="data-and-method">'
        '<h2 id="data-and-method">Data and method</h2>'
        f"<dl>{rows}</dl></section>"
    )


def summary(text: str) -> str:
    """The opening paragraph of a page: its principal result, stated plainly."""
    return f'<p class="summary">{text}</p>'


# A link to a published result table.
TABLE_LINK = re.compile(r'href="tables/([^"/]+)\.csv"')


def cores_source() -> str:
    """The line that closes a page whose results, or whose linked tables, use CORES's fuel
    statistics: the source notice CORES's terms require at the end of anything written with its
    data, in its own words and in the type of the page's text, with the date of last update the
    file states."""
    return (
        '<p class="cores-source">Some of the results on this page or in the tables it links are '
        "computed from CORES's road-fuel statistics. "
        f"{esc(io_traffic.cores_notice())}.</p>"
    )


def _links_cores_table(body: str) -> bool:
    """Whether a page links a result table computed from CORES's data."""
    entries = (dictionary.TABLES.get(name) for name in TABLE_LINK.findall(body))
    return any("cores" in entry.sources for entry in entries if entry)


# Terms of the methodology page's definitions that other pages link to at their first use, and
# their anchors there. An anchor outlives a change of its term: the range across the assumptions
# tried was called a sensitivity range, and links to that address still lead to it.
DEFINITION_IDS = {
    "95% interval": "interval-95",
    "Motorway": "motorway",
    "Dual carriageway": "dual-carriageway",
    "Conventional road": "conventional-road",
    "Odds ratio": "odds-ratio",
    "Sampling interval": "sampling-interval",
    "Range under other assumptions": "sensitivity-range",
    "Conditional estimate": "conditional-estimate",
}


def definition_link(term: str, text: str | None = None) -> str:
    """A link to ``term`` in the methodology page's definitions, reading ``text`` (by default the
    term in lower case). Where the text is itself a term with an entry, the link leads to that
    entry: one that reads “95% interval” says what an interval is, whatever kind the page means."""
    entries = {name.lower(): anchor for name, anchor in DEFINITION_IDS.items()}
    shown = text or term.lower()
    anchor = entries.get(shown.lower()) or entries[term.lower()]
    return f'<a href="data.html#{anchor}">{shown}</a>'


def facts(rows: list[tuple[str, str]], label: str, anchors: dict[str, str] | None = None) -> str:
    """A short definition list: terms and what they mean. ``anchors`` gives some terms an id,
    so that other pages can link to their definition."""
    anchors = anchors or {}

    def term_tag(term: str) -> str:
        return f'<dt id="{anchors[term]}">' if term in anchors else "<dt>"

    items = "".join(
        f"<div>{term_tag(term)}{esc(term)}</dt><dd>{value}</dd></div>" for term, value in rows
    )
    return f'<dl class="facts" aria-label="{esc(label)}">{items}</dl>'


def evidence_note(text: str) -> str:
    """A note at the head of a section whose evidence is weaker than the page's main result."""
    return f'<div class="evidence-note"><p>{text}</p></div>'


def limitation(*paragraphs: str) -> str:
    """A short methodological limitation, kept next to the results it qualifies, in as many
    paragraphs as it has points."""
    text = "</p><p>".join(paragraphs)
    return (
        '<aside class="limit" aria-label="Limitations">'
        f'<p><span class="limit-label">Limitations.</span> {text}</p></aside>'
    )


def _slug(text: str) -> str:
    plain = re.sub(r"<[^>]+>", "", text)
    plain = html.unescape(plain).lower()
    plain = re.sub(r"[^a-z0-9]+", "-", plain).strip("-")
    return plain[:60].rstrip("-") or "section"


# A page gets a contents list when it has at least this many sections and this much text.
TOC_MIN_SECTIONS = 3
TOC_MIN_CHARS = 6000


def _sections(body: str) -> list[tuple[str, str]]:
    """List a page's section headings, with their anchors, for its contents.

    Every heading names its own anchor, so that a link to a section outlives a change of the
    heading's words or numbers: one that names none, or another heading's, stops the build. The
    closing 'Data and method' block is not a section of the argument and is left out.
    """
    seen: set[str] = set()
    entries: list[tuple[str, str]] = []
    for attributes, text in re.findall(r"<h2([^>]*)>(.*?)</h2>", body, re.S):
        found = re.search(r'\sid="([^"]+)"', attributes)
        if not found:
            raise ValueError(f"the section heading {text.strip()!r} names no anchor")
        anchor = found.group(1)
        if anchor in seen:
            raise ValueError(f"two section headings name the anchor {anchor!r}")
        seen.add(anchor)
        if anchor != "data-and-method":
            entries.append((anchor, text.strip()))
    return entries


# The switch between the light and dark themes: a half-filled circle, named for screen readers
# and pressed while the dark theme is on. Hidden until the script can work it.
THEME_TOGGLE = (
    '<button class="theme-toggle" type="button" aria-pressed="false" title="Dark mode" hidden>'
    '<span class="visually-hidden">Dark mode</span>'
    '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false">'
    '<circle cx="8" cy="8" r="6.25" fill="none" stroke="currentColor" stroke-width="1.5"/>'
    '<path d="M8 1.75a6.25 6.25 0 0 1 0 12.5z" fill="currentColor"/></svg></button>'
)


# A reference in a page's prose to one of its figures, replaced by the figure's number when the
# page is numbered (``_number``), so that no figure number is typed.
FIGURE_REF = re.compile(r"\[\[figure:([a-z0-9_]+)\]\]")


def figure_ref(name: str) -> str:
    """The number of figure ``name`` of the same page, as it will be numbered."""
    return f"[[figure:{name}]]"


def _number(body: str) -> str:
    """Number a page's figures and tables in reading order, as a printed paper does.

    The number goes before each title; a table's hidden caption, which is what a screen reader
    announces for it, carries the same number. References to figures in the prose
    (:func:`figure_ref`) get the same numbers.
    """
    counts = {"figure": 0, "table": 0}
    numbers: dict[str, int] = {}

    def figure_title(match: re.Match[str]) -> str:
        counts["figure"] += 1
        found = re.search(r'id="figure-([^"]+)"', match.group(0))
        if found:
            numbers[found.group(1)] = counts["figure"]
        return f'{match.group(0)}<span class="figure-label">Figure {counts["figure"]}.</span> '

    def table_block(match: re.Match[str]) -> str:
        counts["table"] += 1
        label = f"Table {counts['table']}."
        block = match.group(0).replace(
            '<p class="table-title" aria-hidden="true">',
            f'<p class="table-title" aria-hidden="true"><span class="table-label">{label}</span> ',
            1,
        )
        return block.replace(
            '<caption class="visually-hidden">', f'<caption class="visually-hidden">{label} ', 1
        )

    # A table block ends with its table, or with the link to the CSV it is drawn from.
    pattern = re.compile(
        r'<p class="figure-title" id="[^"]+">|<div class="table-block">.*?</table></div>'
        r'(?:<p class="table-data">.*?</p>)?</div>',
        re.S,
    )
    body = pattern.sub(
        lambda m: figure_title(m) if m.group(0).startswith("<p") else table_block(m), body
    )

    def reference(match: re.Match[str]) -> str:
        if match.group(1) not in numbers:
            raise ValueError(f"the prose refers to figure {match.group(1)}, not on the page")
        return str(numbers[match.group(1)])

    return FIGURE_REF.sub(reference, body)


def _toc_lists(entries: list[tuple[str, str]]) -> tuple[str, str]:
    items = "".join(f'<li><a href="#{anchor}">{text}</a></li>' for anchor, text in entries)
    rail = (
        '<aside class="toc-rail"><nav class="toc" aria-label="On this page">'
        f'<p class="toc-title">On this page</p><ol>{items}</ol></nav></aside>'
    )
    inline = (
        f'<details class="toc-inline"><summary>On this page</summary><ol>{items}</ol></details>'
    )
    return rail, inline


def _nav(slug: str) -> str:
    """The site navigation: each section a menu of its pages, the current one marked.

    On a wide screen each section is a button opening its list; on a small screen the whole list
    is shown under a 'Menu' button, sections as labels. Without scripting every list is reachable
    from the keyboard and the small-screen list is shown open.
    """
    groups = []
    for label, pages in NAV_GROUPS:
        if label == OVERVIEW:
            current = ' aria-current="page"' if slug == "index" else ""
            groups.append(
                f'<li class="nav-group"><a class="nav-top" href="index.html"{current}>'
                f"{esc(pages[0][1])}</a></li>"
            )
            continue
        key = _slug(label)
        is_current = slug in dict(pages)
        links = "".join(
            f'<li><a href="{s}.html"{" aria-current=" + chr(34) + "page" + chr(34) if s == slug else ""}>'
            f"{esc(name)}</a></li>"
            for s, name in pages
        )
        marker = '<span class="visually-hidden"> (current section)</span>' if is_current else ""
        groups.append(
            f'<li class="nav-group{" is-current" if is_current else ""}">'
            f'<button class="nav-trigger" type="button" aria-expanded="false" '
            f'aria-controls="menu-{key}">{esc(label)}{marker}</button>'
            f'<span class="nav-label" id="label-{key}">{esc(label)}</span>'
            f'<ul class="nav-menu" id="menu-{key}" aria-labelledby="label-{key}">{links}</ul></li>'
        )
    return f'<nav aria-label="Sections"><ul class="nav-groups">{"".join(groups)}</ul></nav>'


def _place(slug: str) -> tuple[str, str]:
    """Where a page sits: its section above the title, and the pages either side in reading order.

    Every page of the navigation, the home page and the tools included, is in the reading order.
    The home page shows neither, and nor does a page outside the navigation (an old address, the
    not-found page)."""
    titles = dict(ALL_PAGES)
    group = next((label for label, pages in NAV_GROUPS if slug in dict(pages)), None)
    if group is None or slug == "index":
        return "", ""
    eyebrow = f'<p class="eyebrow">{esc(EYEBROWS[group])}</p>'
    position = READING_ORDER.index(slug)
    links = []
    if position > 0:
        before = READING_ORDER[position - 1]
        links.append(
            f'<a href="{before}.html" rel="prev"><span class="pager-label">Previous</span>'
            f'<span class="pager-title">{esc(titles[before])}</span></a>'
        )
    if position < len(READING_ORDER) - 1:
        after = READING_ORDER[position + 1]
        links.append(
            f'<a href="{after}.html" rel="next"><span class="pager-label">Next</span>'
            f'<span class="pager-title">{esc(titles[after])}</span></a>'
        )
    return eyebrow, f'<nav class="pager" aria-label="Reading order">{"".join(links)}</nav>'


SITE_TITLE = "Road safety in Spain"


def render_page(slug: str, title: str, lead: str, body: str, head: str = "") -> str:
    """A whole page: the site header and navigation, the page's opening (section and title), its
    argument with a contents list when it is long, the reading-order links and the footer. A page
    that links a table computed from CORES's data closes with :func:`cores_source`; on the
    downloads page the description of each such table does.

    ``lead`` is one sentence on what the page covers. It is the page's search description, and it
    is shown under the title only where no summary follows to state the result: on the home page,
    which it introduces, and on the tool pages, where it says what the tool computes. The
    page's Spanish and Catalan words are marked as such (:func:`mark_languages`)."""
    eyebrow, pager = _place(slug)
    page_title = SITE_TITLE if slug == "index" else esc(title) + " · " + SITE_TITLE
    notice = cores_source() if slug != "downloads" and _links_cores_table(body) else ""
    body = body.replace(DOWNLOADS_MARKER, f"downloads.html#tables-on-{slug}")
    body = _number(body)
    entries = _sections(body)
    visible = len(re.sub(r"<[^>]+>", "", body))
    rail = ""
    if len(entries) >= TOC_MIN_SECTIONS and visible >= TOC_MIN_CHARS:
        rail, inline = _toc_lists(entries)
        opening = re.search(r'<p class="summary">.*?</p>', body, re.S)
        cut = opening.end() if opening else 0
        body = body[:cut] + inline + body[cut:]
    shown_lead = (
        f'\n<p class="lead">{esc(lead)}</p>'
        if slug == "index" or '<p class="summary">' not in body
        else ""
    )
    body_class = ' class="home"' if slug == "index" else ""
    page_class = "page has-toc" if rail else "page"
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta http-equiv="Content-Security-Policy" content="{CONTENT_SECURITY_POLICY}">
<meta name="referrer" content="strict-origin-when-cross-origin">
<title>{page_title}</title>
<meta name="description" content="{esc(lead)}">
<link rel="preload" href="fonts/NunitoSans.woff2" as="font" type="font/woff2" crossorigin>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="style.css">
{JS_FLAG}
<script src="site.js" defer></script>{head}
</head>
<body{body_class}>
<a class="skip-link" href="#content">Skip to content</a>
<header class="site-header">
<div class="site-header-inner">
<a class="site-title" href="index.html">{SITE_TITLE}</a>
<button class="nav-toggle" type="button" aria-expanded="false" aria-controls="site-nav" hidden>Menu</button>
<div class="site-nav" id="site-nav">
{_nav(slug)}
</div>
{THEME_TOGGLE}
</div>
</header>
<div class="{page_class}">
<main>
<header class="page-header" id="content">
{eyebrow}<h1>{esc(title)}</h1>{shown_lead}
</header>
{body}{notice}
{pager}</main>{rail}
</div>
<footer class="site-footer">
<div class="site-footer-inner">
<p>{SITE_TITLE}, an independent analysis by <a href="{PROFILE_URL}">Russell Howard (RAHV-FB)</a>.
Data from the Dirección General de Tráfico (DGT), INE, the Ministerio de Transportes, CORES, the
Servei Català de Trànsit, the Ajuntament de Barcelona, the Autoritat del Transport Metropolità,
Idescat and Institut Metròpoli (EMEF), Idescat (census) and the Consorcio Regional de Transportes de
Madrid (processed data; <a href="https://www.crtm.es">Powered by CRTM</a>).
All results are computed by the repository's code from the published files and the cited
<a href="data.html#reproduce">values it holds</a>.</p>
<p><a href="sources.html">Data sources</a> · <a href="data.html">Methodology</a> ·
<a href="data.html#reuse">Reuse and licences</a> ·
<a href="{REPO_URL}">Repository</a> ·
<a href="{REPO_URL}/commits/main/site">Change history</a></p>
</div>
</footer>
</body>
</html>
"""
    return mark_languages(page)


def _ratio_ci(ratio: float, low: float, high: float) -> str:
    return f"{ratio:.2f} ({low:.2f}–{high:.2f})"


def _change(ratio: float, decimals: int = 1) -> str:
    """A ratio to a base as a signed percentage change: 1.035 reads +3.5%."""
    return _signed_pct(float(ratio) - 1, decimals)


def _ordinal(value: int) -> str:
    """'first' to 'sixth' in words, then '7th', '11th', '21st', '22nd', '23rd'."""
    words = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}
    if value in words:
        return words[value]
    teen = value % 100 in (11, 12, 13)
    return f"{value}{'th' if teen else {1: 'st', 2: 'nd', 3: 'rd'}.get(value % 10, 'th')}"
