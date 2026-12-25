"""The downloads page: every result table the site offers as a CSV file, what each of its
columns holds, and on what terms it may be reused.

It is built after the other pages, from the tables they link, the figures they show and the tables
the build saw each page and tool read (:func:`page_downloads`), and the descriptions come from
:mod:`dgt_stats.dictionary`. The build stops if a page or a tool reads a table that no page links,
if a linked table, or a column of one, has no description, if a description names a column the
table no longer has, or if a page shows a figure without linking the tables it is drawn from. Each
table is described once, under the first page in reading order that links it.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping

import pandas as pd

from dgt_stats import dictionary, io_traffic
from dgt_stats.paths import RAW_DATA_DIR, TABLES_DIR
from dgt_stats.site.components import (
    ALL_PAGES,
    DOCS_URL,
    READING_ORDER,
    REPO_URL,
    TABLE_LINK,
    _fmt_pct,
    _join,
    esc,
    render_page,
    summary,
)

SLUG = "downloads"
# A page's data block links its section here; ``render_page`` puts the page's slug in place of
# the marker.
SECTION_PREFIX = "tables-on-"
# Any image of a figure, wide or narrow, whatever its class.
FIGURE_LINK = re.compile(r'<img\b[^>]*\bsrc="figures/(?:narrow/)?([^"/]+)\.svg"')
# The encoding of the published copies (site.publish_tables) and how a script reads them.
ENCODING = "UTF-8 with a byte-order mark"


def linked_tables(pages: Mapping[str, str]) -> dict[str, list[str]]:
    """The tables each page links, in the order it first links them."""
    return {slug: list(dict.fromkeys(TABLE_LINK.findall(text))) for slug, text in pages.items()}


def shown_figures(pages: Mapping[str, str]) -> dict[str, list[str]]:
    """The figures each page shows."""
    return {slug: list(dict.fromkeys(FIGURE_LINK.findall(text))) for slug, text in pages.items()}


def table_columns(name: str) -> list[str]:
    """The columns of a committed result table, in file order."""
    return list(pd.read_csv(TABLES_DIR / f"{name}.csv", nrows=0).columns)


def check(pages: Mapping[str, str], read: Mapping[str, Collection[str]] | None = None) -> None:
    """Stop the build where the dictionary and the pages disagree: a page or a tool's data file
    that reads a table no page links (``read``, the tables each reads by its address on the site),
    a linked table or column without a description, a description of a table or column that is not
    published, or a figure shown on a page that does not link the tables it is drawn from."""
    linked = linked_tables(pages)
    every = {name for names in linked.values() for name in names}
    found = dictionary.problems({name: table_columns(name) for name in sorted(every)})
    for address, names in (read or {}).items():
        for name in sorted(set(names) - every):
            found.append(f"{address}: takes its numbers from {name}, which no page links")
    for slug, figures in shown_figures(pages).items():
        for figure in figures:
            if figure not in dictionary.FIGURE_TABLES:
                found.append(f"{slug}: figure {figure} names no tables (dictionary.FIGURE_TABLES)")
                continue
            for name in dictionary.FIGURE_TABLES[figure]:
                if name not in linked[slug]:
                    found.append(f"{slug}: figure {figure} is drawn from {name}, not linked there")
    if found:
        raise ValueError("downloads page: " + "; ".join(found))


def _unlicensed() -> str:
    """The sentence that names the data with no licence of their own, from the sources' entries,
    and the build check that the other sources are still the larger number."""
    parts = [source.unlicensed for source in dictionary.SOURCES.values() if source.unlicensed]
    if not parts or 2 * len(parts) >= len(dictionary.SOURCES):
        raise ValueError(
            "downloads page: the terms say that most sources' published terms allow reuse and "
            f"name the data that carry no licence; {len(parts)} of {len(dictionary.SOURCES)} "
            "sources now have such data, and the sentence no longer holds"
        )
    # The commas set each part off, as a part can itself end in a qualification ("other than").
    named = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1] + ","
    return (
        f"{named[0].upper()}{named[1:]} carry no licence: they are reused as public-sector "
        f"information under {dictionary.REUSE_LAW}, and this study applies to them the "
        "conditions of the datos.gob.es legal notice."
    )


# The documents on the EMEF kept under data/raw, by where they were published (``source_url`` in the
# manifest): the AMB's executive summary, on its repository, under CC BY-NC-ND 4.0; and, on
# omc.cat, the other executive summaries, the methodology report and the technical document. Those
# carry no notice and name no rights holder. If Institut Metròpoli, which carries out the survey,
# kept the rights, the site's legal notice does not extend them to others ("La seva publicació per
# part de l'ATM no legitima l'ús per part de 3ers"), so its open-data clause does not settle
# whether they may be reused, and no permission has been obtained.
EMEF_SUMMARY = re.compile(r"emef/(\d{4})/emef_\d{4}_executive_summary\.pdf")
EMEF_METHODOLOGY = re.compile(r"emef/docs/emef_methodology_(\d{4})_(\d{4})\.pdf")
EMEF_TECHNICAL_DOCUMENT = "emef/docs/emef_technical_document_2025.pdf"


def _emef_documents() -> str:
    """What the EMEF documents kept only to check the survey are used for, and on what terms,
    with each document's years read from the manifest: the AMB's summary checks the processing,
    the universes and the distances; the summaries on omc.cat, the methodology report and the
    technical document check the processing, the universes and the samples, and the summary of the
    year of the kilometre coverage gives its fieldwork dates
    (:data:`dgt_stats.exposure_risk.coverage.FIELDWORK`). Whether the documents on omc.cat may be
    reused is an open question, and the text says so. The build stops if a document was published
    elsewhere or the fieldwork dates come from a summary not on omc.cat."""
    from dgt_stats.exposure_risk import coverage

    manifest = pd.read_csv(RAW_DATA_DIR / "manifest.csv").set_index("path")
    years: dict[str, list[int]] = {"amb": [], "omc": []}
    reports = []
    for path, url in manifest.source_url.items():
        methodology = EMEF_METHODOLOGY.fullmatch(str(path))
        if methodology and "omc.cat" in str(url):
            reports.append(f"{methodology.group(1)}–{methodology.group(2)}")
        found = EMEF_SUMMARY.fullmatch(str(path))
        if found is None:
            continue
        host = "amb" if "recam.amb.cat" in str(url) else "omc" if "omc.cat" in str(url) else None
        if host is None:
            raise ValueError(f"downloads page: the EMEF summary {path} is from neither host")
        years[host].append(int(found.group(1)))
    fieldwork = sorted(coverage.FIELDWORK)
    if (
        len(years["amb"]) != 1
        or not years["omc"]
        or not set(fieldwork) <= set(years["omc"])
        or len(reports) != 1
        or "omc.cat" not in str(manifest.source_url[EMEF_TECHNICAL_DOCUMENT])
    ):
        raise ValueError(
            "downloads page: the EMEF summaries are no longer one from the AMB and the others, "
            "with the fieldwork dates', one methodology report and the technical document, from "
            "omc.cat"
        )
    omc = _join_years(sorted(years["omc"]))
    plural = "summaries" if len(years["omc"]) > 1 else "summary"
    return (
        f"The EMEF survey's {years['amb'][0]} executive summary, published by the Àrea "
        "Metropolitana de Barcelona under Creative Commons "
        "Attribution-NonCommercial-NoDerivatives 4.0, is used only to check the survey's "
        f"processing, its universes and its distances. The survey's methodology report of "
        f"{reports[0]}, its technical document and its {omc} executive {plural} are used only to "
        f"check the processing, the universes and the samples, and the {_join_years(fieldwork)} "
        "summary for the dates of its fieldwork. The Observatori de la Mobilitat de Catalunya "
        "publishes these with no notice of their own and no rights holder named. If Institut "
        "Metròpoli, which carries out the survey, kept the rights, the legal notice of that "
        "website does not extend them to others. Whether they may be reused is therefore an open "
        "question, and this study has obtained no permission for them. No file here reproduces "
        "any of these documents."
    )


def _join_years(years: list[int]) -> str:
    return " and ".join(str(year) for year in years)


def _tool_data(read: Mapping[str, Collection[str]]) -> str:
    """The data file of each tool, with the tables it is computed from, as the build saw it read
    them, and the sources whose terms it therefore carries."""
    items = []
    for address, names in read.items():
        if not address.startswith("tools/"):
            continue
        keys = [
            key
            for key in dictionary.SOURCES
            if any(key in dictionary.TABLES[name].sources for name in names)
        ]
        tables = _join([f'<a href="#{name}">{esc(name)}</a>' for name in sorted(names)])
        sources = _join(
            [f'<a href="#terms-{key}">{esc(dictionary.SOURCES[key].name)}</a>' for key in keys]
        )
        items.append(f"<li><code>{esc(address)}</code>: from {tables}. Sources: {sources}.</li>")
    return f"<ul>{''.join(items)}</ul>" if items else ""


def _terms(read: Mapping[str, Collection[str]] | None = None) -> str:
    rows = "".join(
        f'<div><dt id="terms-{key}">{esc(source.name)}</dt><dd>{esc(source.terms)} '
        f'<a href="{esc(source.link)}">Terms as published</a>.</dd></div>'
        for key, source in dictionary.SOURCES.items()
    )
    return (
        '<h2 id="reuse">Terms of reuse</h2>'
        f'<p>The code that computes these files is under the <a href="{REPO_URL}/blob/main/'
        'LICENSE">MIT licence</a>. That licence covers the code only. It does not cover the '
        "result tables, the figures, the data files of the two tools or the source data the "
        "tables are computed from.</p>"
        "<p>The tables are this study's own calculations from published data. They are not "
        "official statistics, and no body whose data they use has endorsed them. Each table may "
        "be reused on the terms of the sources it is computed from, which are named under the "
        "table below. The published terms of most of those sources allow their data to be "
        "transformed and the results to be published and reused, commercially or not, on "
        f"conditions. {esc(_unlicensed())} Whoever reuses a table must meet the conditions of "
        "each of its sources:</p>"
        f'<dl class="facts terms" aria-label="Conditions of reuse by source">{rows}</dl>'
        "<p>Each figure is drawn from tables its page links and carries the terms of those "
        "tables' sources. The data file of each tool carries the terms of the sources of the "
        "tables it is computed from:</p>"
        f"{_tool_data(read or {})}"
        f"<p>{_emef_documents()} The dates "
        'of last update the conditions require are on the <a href="data.html#reuse">methodology '
        f'page</a> and, file by file, in the <a href="{DOCS_URL}/data_sources.md">source '
        "register</a>.</p>"
    )


def _format(fuller: Collection[str] = ()) -> str:
    """How the files are written and read, and which of them (``fuller``) no page or tool takes a
    number from."""
    from dgt_stats.emef import publication

    behind = _join([f'<a href="#{name}">{esc(name)}</a>' for name in fuller])
    return (
        '<h2 id="format">Format</h2>'
        "<p>Each file is a comma-separated table in "
        f"{ENCODING}, so that a spreadsheet opened with a double click reads accented letters "
        "correctly. In Python, open it with the encoding <code>utf-8-sig</code>; pandas does so "
        "by itself. The first row names the columns. Numbers use a point for the decimal. Most "
        "are written to six or ten significant figures, more than the pages show, and the "
        "pages round them; a column that this study rounds further says so in its definition. "
        "<code>True</code> and <code>False</code> mark yes-or-no columns. The copies of the "
        "files in the repository's <code>reports/tables</code> folder hold the same data "
        "without the byte-order mark.</p>"
        + (
            "<p>No page or tool takes a number from these files, which hold fuller results: "
            f"{behind}.</p>"
            if fuller
            else ""
        )
        + "<p>An empty cell holds a value that does not apply to the row or cannot be computed, "
        "such as a ratio whose reference count is zero. In the tables built from the EMEF "
        "travel survey it can also be an estimate the survey's rule withholds: the survey's "
        f"dictionaries allow an estimate to be published only if it rests on at least "
        f"{publication.MIN_SAMPLE_OBSERVATIONS} sample observations, and a table only if at "
        f"least {_fmt_pct(publication.MIN_VALID_CELL_SHARE, 0)} of its cells do, and they "
        "require a cell that may not be published to be marked “..”. These files depart from "
        "that last rule: they leave such a cell empty, so that the column stays numeric, and give "
        "beside it the count of sample observations it would rest on.</p>"
        "<p>A column named <code>low</code> or <code>high</code>, or whose name ends in "
        "<code>_low</code> or <code>_high</code>, is one end of an interval or of a range, and "
        "the definitions say of which kind in each file: the same name is a sampling interval in "
        "one file and a prediction interval read against a trend in another. The columns with "
        "<code>mc_se</code> in their names are the exception: they give the Monte Carlo standard "
        "error of such an end, how far it would move with other random draws. Unless a "
        "definition says otherwise, an interval is a 95% interval that allows "
        "for chance alone, not for the year-to-year variation the counts show or for the "
        "assumptions behind an estimate. The word range is used two ways. In "
        "<code>risk_national_ranges</code> (<code>range_min</code>, <code>range_max</code>) and "
        "<code>risk_sex_per_km_by_age</code> (<code>range_low</code>, <code>range_high</code> "
        "and, at equal age, <code>age_adjusted_range_low</code>, "
        "<code>age_adjusted_range_high</code>) a range is the lowest and highest value under the "
        "alternative assumptions tried: not a confidence interval and not a bound. In the files "
        "whose names begin with <code>longrun_</code>, in <code>risk_trend_reading</code> and in "
        "<code>risk_trend_reading_backtest</code>, <code>range_low</code> and "
        "<code>range_high</code> are where a year on the trend would fall: the trend's "
        "prediction interval divided by the expected count.</p>"
        "<p>Deaths in the records and tables of DGT, Spain's traffic authority, are counted within "
        "30 days of the crash unless a "
        "column says within 24 hours. The Catalan file's fatal crashes correspond to deaths "
        "within 24 hours. Barcelona's person table records deaths within 24 hours and later ones; "
        "its crash table counts the first as deaths and the later ones among the serious injuries "
        "(<code>mq_bcn_count_semantics</code>).</p>"
    )


def _sources(name: str) -> str:
    keys = dictionary.TABLES[name].sources
    names = ", ".join(
        f'<a href="#terms-{key}">{esc(dictionary.SOURCES[key].name)}</a>' for key in keys
    )
    return f"Computed from: {names}"


def _table(name: str, pages: list[str], titles: dict[str, str]) -> str:
    entry = dictionary.TABLES[name]
    columns = table_columns(name)
    rows = "".join(
        f"<div><dt>{esc(column)}</dt><dd>{esc(entry.columns[column])}</dd></div>"
        for column in columns
    )
    where = ", ".join(f'<a href="{slug}.html">{esc(titles[slug])}</a>' for slug in pages)
    # CORES's terms: its notice ends the description of every table computed from its data.
    closing = (
        f'<p class="cores-source">{esc(io_traffic.cores_notice())}.</p>'
        if "cores" in entry.sources
        else ""
    )
    return (
        f'<h3 class="file-name" id="{name}">{esc(name)}.csv</h3>'
        f"<p>{esc(entry.about)}</p>"
        f'<p class="table-meta"><a href="tables/{name}.csv">Download {esc(name)}.csv</a> · '
        f"{_sources(name)} · Linked from: {where}</p>"
        f'<dl class="facts columns" aria-label="Columns of {esc(name)}.csv">{rows}</dl>{closing}'
    )


def fuller_tables(pages: Mapping[str, str], read: Mapping[str, Collection[str]]) -> list[str]:
    """The linked tables no page or tool takes a number from, whether in its text (``read``) or in
    a figure it shows: they hold fuller results than the site prints."""
    linked = linked_tables(pages)
    used = {name for names in read.values() for name in names}
    for figures in shown_figures(pages).values():
        used.update(name for figure in figures for name in dictionary.FIGURE_TABLES[figure])
    return sorted({name for names in linked.values() for name in names} - used)


def page_downloads(
    pages: Mapping[str, str], read: Mapping[str, Collection[str]] | None = None
) -> str:
    """The downloads page, from the other pages' HTML (``{slug: html}``) and the tables each page
    and each tool's data file reads (``{address: tables}``). The build gives both; without
    ``read`` the page names neither the tables behind each tool nor those no page reads."""
    check(pages, read)
    titles = dict(ALL_PAGES)
    linked = linked_tables(pages)
    order = [slug for slug in READING_ORDER if linked.get(slug)]
    order += [slug for slug in linked if linked[slug] and slug not in order]
    where: dict[str, list[str]] = {}
    for slug in order:
        for name in linked[slug]:
            where.setdefault(name, []).append(slug)
    fuller = fuller_tables(pages, read) if read else []
    also = ", and so can the few that hold fuller results than the site prints" if fuller else ""
    body = summary(
        "Every result table that a page or a tool of this site takes its numbers from can be "
        f"downloaded as a CSV file{also}: {len(where)} files in all. This page says what each file "
        "holds, what each of its columns means and on what terms it may be reused. Each file is "
        "described under the first page that links it."
    )
    body += _format(fuller)
    body += _terms(read)
    described: set[str] = set()
    for slug in order:
        parts = []
        earlier = []
        for name in linked[slug]:
            if name in described:
                earlier.append(name)
                continue
            described.add(name)
            parts.append(_table(name, where[name], titles))
        heading = f'<h2 id="{SECTION_PREFIX}{slug}">{esc(titles[slug])}</h2>'
        if earlier:
            listed = ", ".join(f'<a href="#{name}">{esc(name)}.csv</a>' for name in earlier)
            parts.append(f'<p class="table-meta">Also linked from this page: {listed}.</p>')
        body += heading + "".join(parts)
    return render_page(
        SLUG,
        "Downloads",
        "Every result table the site offers as a CSV file: what each column holds and on what "
        "terms it may be reused.",
        body,
    )
