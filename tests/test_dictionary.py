"""Every table the site offers for download is described column by column, with the terms on
which it may be reused, and its copy on the site opens in a spreadsheet with its accents intact."""

import dataclasses
import html
import inspect
import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dgt_stats import (
    dictionary,
    driver_risk,
    factors,
    figures,
    findings,
    io_traffic,
    labels,
    plots,
    site,
    summaries,
    validate,
)
from dgt_stats.emef import exposure, publication
from dgt_stats.exposure_risk import national
from dgt_stats.microdata import charts
from dgt_stats.paths import DGT_PROCESSED_CRASHES, FIGURES_DIR, PROJECT_ROOT, TABLES_DIR
from dgt_stats.site import components, downloads, tool_driver_risk

pytestmark = pytest.mark.skipif(
    not (FIGURES_DIR / "captions.json").exists()
    or not (TABLES_DIR / "risk_annual_panel.csv").exists()
    or not (TABLES_DIR / "sev_tests.csv").exists()
    or not summaries.model_tables_present(),
    reason="run the pipeline first (scripts/model.py, analyse.py all, microdata.py all and "
    "severity_model.py)",
)


@contextmanager
def _tables_opened() -> Iterator[set[str]]:
    """The committed result tables pandas opens inside the block, whoever asks for them."""
    opened: set[str] = set()
    read_csv = pd.read_csv

    def watched(source, *args, **kwargs):
        if isinstance(source, (str, Path)) and Path(source).parent == TABLES_DIR:
            opened.add(Path(source).stem)
        return read_csv(source, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pd, "read_csv", watched)
        yield opened


@dataclasses.dataclass
class Build:
    """A build of the site: its folder, the tables the build recorded for each page and tool,
    and every result table pandas opened while it ran."""

    folder: Path
    read: dict[str, set[str]]
    opened: set[str]


@pytest.fixture(scope="module")
def build(tmp_path_factory: pytest.TempPathFactory) -> Build:
    record: dict[str, set[str]] = {}
    page_downloads = site.page_downloads

    def watched(pages, read):
        record.update(read)
        return page_downloads(pages, read)

    target = tmp_path_factory.mktemp("site")
    with _tables_opened() as opened, pytest.MonkeyPatch.context() as patch:
        patch.setattr(site, "page_downloads", watched)
        site.build(target)
    return Build(target, record, opened)


@pytest.fixture(scope="module")
def built(build: Build) -> Path:
    return build.folder


def _pages(built: Path) -> dict[str, str]:
    return {
        page.stem: page.read_text(encoding="utf-8")
        for page in built.glob("*.html")
        if page.stem != downloads.SLUG
    }


def _section(text: str, anchor: str) -> str:
    start = text.find(f'id="{anchor}"')
    return text[start : text.find("<h2", start + 1)]


def _reuse(text: str) -> str:
    return _section(text, "reuse")


def _flat(text: str) -> str:
    return " ".join(html.unescape(text).split())


# The CRTM licence asks for the same type of licence when the CRTM's own data are shared, and lets
# derived works that add value carry other terms. These are the ways it was stated the other way
# round, written so that this file does not match them.
CRTM_MISSTATEMENTS = (
    re.compile(
        r"derived\s+(?:data|tables|works|files)\b[^.;]{0,40}\bunder\s+the\s+same\s+"
        r"(?:type\s+of\s+)?licen[cs]e",
        re.I,
    ),
    re.compile(
        r"(?:tables|data)\s+derived\s+from\s+(?:them|it|the\s+extracts)\s+are\s+distributed",
        re.I,
    ),
    re.compile(r"licen[cs]e,?\s+as\s+it\s+requires", re.I),
)


def _hand_written_files() -> list[Path]:
    """The project's Python and Markdown files and the manifest: everywhere a statement of a
    source's terms can be written by hand. This file is left out, as it holds the misstatements
    as test cases."""
    files = sorted(PROJECT_ROOT.glob("*.md"))
    files += [PROJECT_ROOT / "data" / "README.md", PROJECT_ROOT / "reports" / "README.md"]
    files.append(PROJECT_ROOT / "data" / "raw" / "manifest.csv")
    for folder in ("src", "scripts", "tests", "docs"):
        files += sorted(
            path
            for path in (PROJECT_ROOT / folder).rglob("*")
            if path.suffix in (".py", ".md") and path.is_file()
        )
    return [path for path in files if path.resolve() != Path(__file__).resolve()]


def _joined(text: str) -> str:
    """Text with Python's implicit concatenation of string literals across lines undone and
    whitespace collapsed, so that a sentence split over several literals reads as one."""
    return " ".join(re.sub(r"[\"']\s*\n\s*[rbfuRBFU]*[\"']", "", text).split())


def test_every_linked_table_and_every_column_is_described(built: Path) -> None:
    linked = {name for names in downloads.linked_tables(_pages(built)).values() for name in names}
    # Exactly the linked tables are described: no table without an entry, no entry for a table
    # no page links.
    assert linked == set(dictionary.TABLES)
    for name in sorted(linked):
        columns = downloads.table_columns(name)
        assert not dictionary.undescribed_columns(name, columns), name
        assert not dictionary.stale_columns(name, columns), name
        assert set(dictionary.TABLES[name].sources) <= set(dictionary.SOURCES), name
        assert dictionary.TABLES[name].sources, name
    assert not dictionary.problems({name: downloads.table_columns(name) for name in linked})


def test_a_column_without_a_description_is_reported() -> None:
    columns = {name: downloads.table_columns(name) for name in dictionary.TABLES}
    columns["risk_index"] = [*columns["risk_index"], "unexplained"]
    columns["sev_comparison"] = [c for c in columns["sev_comparison"] if c != "metric"]
    columns["no_such_table"] = ["value"]
    assert dictionary.problems(columns) == [
        "no_such_table: linked but not described",
        "risk_index.unexplained: no definition",
        "sev_comparison.metric: defined but not in the table",
    ]


def test_every_table_a_page_or_a_tool_reads_is_linked_and_described(build: Build) -> None:
    # The build records the tables behind each page and each tool's data file. Every result table
    # pandas opened while it ran is in those records, but for the linked tables that no page or
    # tool reads, whose columns alone the downloads page looks up: no page takes a number from a
    # table the build does not know of.
    pages = {path.name for path in build.folder.glob("*.html")}
    assert {address for address in build.read if not address.startswith("tools/")} <= pages
    assert {"index.html", "drivers.html", "data.html", "driver-risk.html"} <= set(build.read)
    recorded = {name for names in build.read.values() for name in names}
    fuller = set(downloads.fuller_tables(_pages(build.folder), build.read))
    assert not recorded & fuller
    unread = build.opened - recorded
    assert unread <= set(dictionary.TABLES) and fuller <= unread
    drawn = {name for names in dictionary.FIGURE_TABLES.values() for name in names}
    assert unread - fuller <= drawn
    # Each of them is linked by a page and described; so is every table FINDINGS.md quotes.
    assert recorded <= set(dictionary.TABLES)
    with _tables_opened() as opened:
        findings.render()
    assert {"risk_index", "q3_model_coefficients"} <= opened <= set(dictionary.TABLES)
    # The tables pages print from without having linked them, now offered under those pages.
    linked = downloads.linked_tables(_pages(build.folder))
    for slug, name in (
        ("data", "dgt_audit_recodings"),
        ("data", "gen_coding_by_region"),
        ("data", "dgt_audit_town_coverage"),
        ("data", "dgt_audit_code_jumps"),
        ("long-run", "risk_annual_panel"),
        ("long-run", "dgt_audit_town_admissions"),
        ("long-run", "longrun_km_panel"),
        ("long-run", "risk_km_crosscheck"),
        ("vehicles", "risk_km_crosscheck"),
        ("drivers", "emef_sensitivity"),
        ("barcelona", "mq_bcn_count_semantics"),
        ("severity", "q3_junction_coding"),
        ("severity", "q3_recording_regime"),
        ("sources", "dgt_audit_recodings"),
    ):
        assert name in build.read[f"{slug}.html"], (slug, name)
        assert name in linked[slug], (slug, name)


def test_a_table_read_but_not_linked_stops_the_build() -> None:
    page = "".join(f'<a href="tables/{name}.csv">{name} (CSV)</a>' for name in dictionary.TABLES)
    read = {"long-run.html": {"risk_index"}}
    downloads.check({"long-run": page}, read)
    # A table no page links stops it, whether a page or a tool's data file reads it.
    message = "takes its numbers from no_such_table, which no page links"
    for address in ("long-run.html", "tools/driver-risk.json"):
        with pytest.raises(ValueError, match=f"{re.escape(address)}: {message}"):
            downloads.check({"long-run": page}, {**read, address: {"risk_index", "no_such_table"}})
    # Linking it is not enough: it needs a description too.
    linked = page + '<a href="tables/no_such_table.csv">x (CSV)</a>'
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            downloads,
            "table_columns",
            lambda name: (
                list(dictionary.TABLES[name].columns) if name in dictionary.TABLES else ["value"]
            ),
        )
        with pytest.raises(ValueError, match="no_such_table: linked but not described"):
            downloads.check({"long-run": linked}, {"long-run.html": {"no_such_table"}})


def test_recording_notes_the_tables_read_inside_it() -> None:
    components.read_table("risk_index")
    with components.recording() as outer:
        components.read_table("risk_coverage")
        with components.recording() as inner:
            components.read_table("risk_dispersion")
    components.read_table("q3_profiles")
    assert inner == {"risk_dispersion"}
    assert outer == {"risk_coverage", "risk_dispersion"}
    # An error inside the block closes the record too.
    with pytest.raises(RuntimeError), components.recording() as broken:
        raise RuntimeError
    components.read_table("risk_index")
    assert broken == set()


def test_the_downloads_page_names_the_tables_behind_each_tool(build: Build) -> None:
    terms = _reuse((build.folder / "downloads.html").read_text(encoding="utf-8"))
    entries = dict(re.findall(r"<li><code>(tools/[a-z-]+\.json)</code>: (.*?)</li>", terms, re.S))
    assert set(entries) == {"tools/driver-risk.json", "tools/crash-explorer.json"}
    assert set(entries) == {address for address in build.read if address.startswith("tools/")}
    for address, entry in entries.items():
        assert (build.folder / address).is_file(), address
        tables, sources = entry.split("Sources:")
        assert set(re.findall(r'href="#([a-z0-9_]+)"', tables)) == build.read[address], address
        keys = {key for name in build.read[address] for key in dictionary.TABLES[name].sources}
        assert set(re.findall(r'href="#terms-([a-z]+)"', sources)) == keys, address
    # The driver-risk tool's page links exactly the tables its data file is computed from, and the
    # crash explorer's data file carries the Catalan file's terms for the falls it counts there.
    assert build.read["tools/driver-risk.json"] == {n for n, _ in tool_driver_risk.DATA_TABLES}
    assert dictionary.SOURCES["sct"].name in html.unescape(entries["tools/crash-explorer.json"])


def test_every_figure_names_the_tables_it_is_drawn_from(built: Path) -> None:
    captions = json.loads((FIGURES_DIR / "captions.json").read_text(encoding="utf-8"))
    assert set(captions) == set(dictionary.FIGURE_TABLES)
    for figure, names in dictionary.FIGURE_TABLES.items():
        for name in names:
            assert name in dictionary.TABLES, (figure, name)
    # Each page links the tables of every figure it shows, the policy page's monthly series and
    # the methodology page's kilometre check among them.
    pages = _pages(built)
    linked = downloads.linked_tables(pages)
    for slug, shown in downloads.shown_figures(pages).items():
        for figure in shown:
            assert set(dictionary.FIGURE_TABLES[figure]) <= set(linked[slug]), (slug, figure)
    assert "q8_points_series" in linked["policy"] and "q8_points_fit" in linked["policy"]
    assert {"longrun_km_check", "longrun_km_coverage"} <= set(linked["data"])
    assert "drivers_sex_rates" in linked["drivers"] and "drivers_sex_rates" in linked["driver-risk"]


def _later(value: object) -> object:
    """A text with every year in it one later."""
    if not isinstance(value, str):
        return value
    return re.sub(r"\b(?:19|20)\d\d\b", lambda year: str(int(year[0]) + 1), value)


def _fewer(table: pd.DataFrame) -> pd.DataFrame:
    """The table without its last row; of the city-years, the ones left unread, which a caption
    counts, without a city's."""
    if "not_read" in table:
        return table[~(table.not_read.astype(bool) & table.city.eq("Málaga"))]
    return table.iloc[:-1]


# Ways to change a table that between them move anything a figure takes from one: its estimates, its
# counts, its years in numbers and in words, and how many rows it has.
MOVES: tuple[Callable[[pd.DataFrame], pd.DataFrame], ...] = (
    lambda t: t.assign(**{name: 1.0137 * t[name] for name in t.select_dtypes("float")}),
    lambda t: t.assign(
        **{
            name: t[name] + 1
            for name in t.select_dtypes("int")
            if not re.search("year|month", name)
        }
    ),
    lambda t: t.assign(
        **{name: t[name] + 1 for name in t.select_dtypes("number") if "year" in name}
    ),
    lambda t: t.map(_later),
    _fewer,
)


def _tables_each_figure_follows(monkeypatch: pytest.MonkeyPatch) -> dict[str, set[str]]:
    """For each figure, the committed tables whose change moves its caption or what is drawn. Each
    table is changed in memory, one at a time, and the figures that read it are made again, with
    the drawing itself left out: what the plots are given is what counts."""
    changed: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {}
    opened: set[str] = set()
    given: dict[str, str] = {}
    read_csv = pd.read_csv

    def read(source, *args, **kwargs):
        table, name = read_csv(source, *args, **kwargs), Path(str(source)).stem
        opened.add(name)
        return changed[name](table) if name in changed else table

    def text(value: object) -> str:
        if isinstance(value, (pd.DataFrame, pd.Series)):
            return value.to_csv()
        if isinstance(value, dict):
            value = [part for pair in value.items() for part in pair]
        return "|".join(map(text, value)) if isinstance(value, (list, tuple)) else repr(value)

    def drawing(*args, **kwargs) -> None:
        (path,) = [value for value in args if isinstance(value, Path)]
        given[path.stem] = text([*args, kwargs])

    monkeypatch.setattr(pd, "read_csv", read)
    for name, function in inspect.getmembers(plots, inspect.isfunction):
        if not name.startswith("_") and {"path", "title"} <= set(
            inspect.signature(function).parameters
        ):
            monkeypatch.setattr(plots, name, drawing)

    def summary(name: str) -> pd.DataFrame:
        return read(TABLES_DIR / f"{name}.csv")

    def made(draw: Callable[..., None]) -> dict[str, str]:
        given.clear()
        captions: dict[str, str] = {}
        with_summary = [summary] if len(inspect.signature(draw).parameters) == 3 else []
        draw(FIGURES_DIR, captions, *with_summary)
        return {figure: f"{captions[figure]}|{given[figure]}" for figure in captions}

    follows: dict[str, set[str]] = {}
    for draw in (
        *(function for name, function in vars(figures).items() if name.endswith("_figures")),
        charts.catalonia_figures,
        charts.barcelona_figures,
        charts.severity_test_figure,
    ):
        opened.clear()
        before = made(draw)
        follows |= {figure: set() for figure in before}
        for table in sorted(opened):
            followed = False
            for move in MOVES:
                changed[table] = move
                try:
                    after = made(draw)
                except (LookupError, ValueError):
                    # The figure's own check refuses the changed table before anything is drawn.
                    continue
                finally:
                    changed.clear()
                for figure in before:
                    if after[figure] != before[figure]:
                        follows[figure].add(table)
                        followed = True
            assert followed, (draw.__name__, table)
    return follows


def test_the_tables_named_for_each_figure_are_those_it_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A page must link every table a figure is drawn from or its caption prints from, so the map
    # names all of them and no other.
    follows = _tables_each_figure_follows(monkeypatch)
    named = {figure: set(names) for figure, names in dictionary.FIGURE_TABLES.items()}
    assert follows == named
    # The years in three captions come from a table that gives nothing to the drawing.
    for figure, table in (
        ("f1_speed_severity", "factor_shares"),
        ("bcn4_crash_severity_by_type", "bcn_person_severity_share"),
        ("sev1_predicted_observed", "sev_rolling_scores"),
    ):
        assert table in follows[figure], figure


def test_a_figure_shown_without_its_tables_stops_the_build() -> None:
    page = '<img class="figure-wide" src="figures/l1_trend_projection.svg" alt="">'
    with pytest.raises(ValueError, match="l1_trend_projection is drawn from longrun_series"):
        downloads.check({"long-run": page})
    # A figure is seen whatever the class of its image, in its narrow form too.
    narrow = '<img alt="" class="figure-narrow" src="figures/narrow/m1_season_profile.svg">'
    with pytest.raises(ValueError, match="m1_season_profile is drawn from season_profile"):
        downloads.check({"seasons": narrow})


def test_the_tables_a_page_shows_are_linked_beside_them(built: Path) -> None:
    data = (built / "data.html").read_text(encoding="utf-8")
    # The coverage of DGT's kilometres and the illustrative crash profiles, under their tables.
    for name in ("risk_coverage", "q3_profiles"):
        assert re.search(
            rf'<p class="table-data">Data: <a href="tables/{name}\.csv">[^<]+ \(CSV\)</a>\.</p>',
            data,
        ), name
    drivers = (built / "drivers.html").read_text(encoding="utf-8")
    assert '<a href="tables/risk_national_ranges.csv">the ratios, intervals and ranges' in drivers
    assert "Data: the CSV of" not in data + drivers


def test_the_published_copies_carry_a_byte_order_mark(built: Path) -> None:
    published = sorted((built / "tables").glob("*.csv"))
    assert len(published) == len(dictionary.TABLES)
    for path in published:
        content = path.read_bytes()
        assert content.startswith(site.BYTE_ORDER_MARK), path.name
        # The copy is the committed table, which carries no mark, with the mark in front.
        committed = (TABLES_DIR / path.name).read_bytes()
        assert not committed.startswith(site.BYTE_ORDER_MARK), path.name
        assert content == site.BYTE_ORDER_MARK + committed, path.name
    ratios = built / "tables" / "drivers_sex_ratios.csv"
    assert pd.read_csv(ratios).columns[0] == "scope"
    assert "18–24" in ratios.read_text(encoding="utf-8-sig")


def test_the_downloads_page_describes_each_table_once(built: Path) -> None:
    text = (built / "downloads.html").read_text(encoding="utf-8")
    for name, entry in dictionary.TABLES.items():
        assert text.count(f'<h3 class="file-name" id="{name}">') == 1, name
        assert f'<a href="tables/{name}.csv">Download {name}.csv</a>' in text, name
        for column in downloads.table_columns(name):
            meaning = site.mark_languages(site.esc(entry.columns[column]))
            assert f"<dt>{site.esc(column)}</dt><dd>{meaning}</dd>" in text, (name, column)
    assert f"{len(dictionary.TABLES)} files in all" in text
    assert downloads.ENCODING in text and "utf-8-sig" in text
    # Every page's data block sends the reader to its own section of the downloads page.
    for page in built.glob("*.html"):
        html = page.read_text(encoding="utf-8")
        for slug in re.findall(r'href="downloads\.html#tables-on-([a-z-]+)"', html):
            assert slug == page.stem, page.name
            assert f'<h2 id="tables-on-{slug}">' in text, slug
    assert 'href="downloads.html#tables-on-this-page"' not in "".join(
        page.read_text(encoding="utf-8") for page in built.glob("*.html")
    )


def test_the_definitions_name_the_traps_of_each_file() -> None:
    columns = {name: entry.columns for name, entry in dictionary.TABLES.items()}
    # risk_index: the plainly named pair is the one the pages read; the chance-only pairs say so.
    assert "ordinary year's variation" in columns["risk_index"]["ratio_low_yty"]
    assert "chance in the counts alone" in columns["risk_index"]["ratio_poisson_low"]
    # A prediction interval read as a ratio is not a range across assumptions, and the reverse.
    assert "not a range across assumptions" in columns["longrun_series"]["range_low"]
    assert "not a confidence interval" in columns["risk_sex_per_km_by_age"]["range_low"]
    # The seasonal profile holds indices, with the years they average.
    assert "average month = 100" in columns["season_profile"]["deaths_all"]
    assert "2014–2019 and 2022–2025" in dictionary.TABLES["season_profile"].about
    assert "2017–2019" in columns["season_lockdown"]["deaths_baseline"]
    # Calibration groups have edges, not intervals; observed shares have Wilson intervals.
    assert "not an interval" in columns["sev_calibration"]["predicted_min"]
    assert "Wilson" in columns["sev_calibration"]["observed_low"]
    # Deaths are within 30 days in DGT's tables and the Catalan file's definition is given.
    assert "within 30 days" in columns["risk_index"]["outcome"] or (
        "within 30 days" in dictionary.TABLES["risk_index"].about
    )
    assert "24 hours" in dictionary.TABLES["cat_fatal_share"].about
    # The parts of the kilometres that no measurement sizes are named with their two settings.
    settings = [f"{100 * share:.0f}%" for share in national.NON_WORKING_RATIOS]
    by_car = [f"{100 * share:.0f}%" for share in sorted(exposure.PROFESSIONAL_CAR_SHARES)]
    assert (
        f"a weekend day or holiday is taken to carry {settings[0]} of a working day's driving at "
        f"the first setting and {settings[1]} at the second, and of the work trips that the EMEF "
        f"counts but does not describe, {by_car[0]} and {by_car[1]} are taken to be trips as a car "
        "driver"
    ) in dictionary.TABLES["risk_coverage"].about
    # Of the vehicles left out of one count of people admitted, only the personal mobility vehicles
    # burn no fuel and lack an earlier column.
    assert (
        "personal mobility vehicles, which burn no road fuel and have a column of their own only "
        "from 2020, and those of other vehicles,"
    ) in columns["risk_index"]["outcome"]
    # The years marked as made by the approach of DGT's first kilometre exercise are not one
    # unchanged model: the later exercise refitted the models and changed some of their variables.
    exercise = columns["q6_ratios_by_exercise"]
    method, same = exercise["method"], exercise["same_approach_as_base"]
    assert "the later of them with the models refitted and some variables changed" in method
    assert "refitted the models and changed some of their variables" in same


def test_every_table_that_names_dgt_s_urban_zone_streets_says_what_it_holds() -> None:
    # The pages call DGT's whole urban zone "urban streets", though it also holds the stretches of
    # interurban roads through towns and the urban motorways. The definitions that travel with a
    # download must say so; the crash explorer's table groups crashes by road code, where the same
    # words mean streets alone, and the adverse-conditions refit is of the records' street zone.
    parts = pd.read_csv(TABLES_DIR / "speed_urban_parts.csv").set_index("code")
    assert (parts.crashes > 0).all() and list(parts.index) == [2, 3, 4], parts.part.tolist()
    labelled = {
        name
        for name in dictionary.TABLES
        if (TABLES_DIR / f"{name}.csv").exists()
        and "Urban streets" in (TABLES_DIR / f"{name}.csv").read_text(encoding="utf-8-sig")
    }
    by_code = {"explore_dgt_crashes", "q3_adverse_conditions"}
    assert labelled >= {"factor_shares", "speed_severity"} | by_code
    for name in labelled - by_code:
        columns = dictionary.TABLES[name].columns
        said = columns.get("zone") or columns["road_type"]
        assert (
            "Urban is DGT's whole urban zone: streets, the stretches of interurban roads through "
            "towns, and urban motorways and dual carriageways (speed_urban_parts gives"
        ) in said, name


def test_the_factor_tables_say_what_they_count_and_what_they_leave_out() -> None:
    # Neither table holds a death, and the first leaves out one of the report's five factors.
    shares, trends = (dictionary.TABLES[name] for name in ("factor_shares", "factor_trends"))
    for entry in (shares, trends):
        assert "eaths" not in entry.about
        assert not [column for column in entry.columns if "death" in column]
    assert "The report also gives drugs; that factor is left out" in shares.about
    assert "no break in comparability (segment)" in shares.about
    assert set(pd.read_csv(TABLES_DIR / "factor_shares.csv").factor) == set(
        factors.FACTOR_LABELS.values()
    )
    # The interval's assumption and the statistic that shows where it fails stand side by side.
    assert "takes the years of the run as independent" in trends.columns["trend_low"]
    assert "−2 ÷ n_years if the years are independent" in trends.columns["residual_lag1"]
    assert "does not show that the years are independent" in trends.columns["residual_lag1"]
    assert "variance" in trends.columns["pearson_dispersion"]


def test_every_empty_cell_is_accounted_for() -> None:
    # The page says that an empty cell holds a value that does not apply or cannot be computed. A
    # column with one says which rows, or the table's description does; the definition of an
    # interval's lower end speaks for its upper end.
    silent = set()
    for name, entry in dictionary.TABLES.items():
        frame = pd.read_csv(TABLES_DIR / f"{name}.csv", dtype=str, keep_default_na=False)
        for column in frame.columns[(frame == "").any()]:
            lower = entry.columns.get(column.replace("high", "low"), "")
            said = f"{entry.about} {entry.columns[column]} {lower}"
            if not re.search(r"\b(?:empty|blank)\b", said):
                silent.add((name, column))
    assert not silent


def test_the_ratios_the_definitions_state_hold_on_every_row() -> None:
    # A definition that opens with one column divided by another is recomputed from the file, to
    # the four decimals it is rounded to where it says so.
    ratio = re.compile(r"^(\w+) ÷ (\w+)(?: \(0 to 1[^)]*\))?(?=[ .;,:])(?! [×÷−+(])")
    held = []
    for name, entry in dictionary.TABLES.items():
        frame = pd.read_csv(TABLES_DIR / f"{name}.csv")
        for column, text in entry.columns.items():
            parts = ratio.match(text)
            if parts is None or not set(parts.groups()) <= set(frame.columns):
                continue
            above, below = (frame[part] for part in parts.groups())
            again = above / below.where(below != 0)
            both = again.notna() & frame[column].notna()
            assert both.any(), (name, column)
            rounded = 5.1e-5 if "four decimals" in text else 0
            close = np.allclose(again[both], frame.loc[both, column], rtol=2e-3, atol=rounded)
            assert close, (name, column)
            held.append((name, column))
    assert len(held) >= 70
    assert ("emef_employment_benchmark", "employed_share") in held
    # A ratio between the rows of one column: drivers under 18 are in neither part of it.
    groups = pd.read_csv(TABLES_DIR / "risk_national_numerator.csv").set_index("group")
    adults = groups.involved[["18-29", "30-44", "45-64", "65+", "unknown"]]
    assert np.allclose(groups.unknown_share, adults["unknown"] / adults.sum(), rtol=1e-6)
    text = dictionary.TABLES["risk_national_numerator"].columns["unknown_share"]
    assert "that row and the four age groups from 18-29 up together" in text


def test_no_part_is_larger_than_the_whole_it_is_of() -> None:
    # "Of <column>, …" and "Of the crashes, …" name the whole a column is a part of. "Of them" and
    # "Of those" mean the column before, as a reader takes them, so a second part of the same whole
    # has to name it.
    held = 0
    for name, entry in dictionary.TABLES.items():
        frame = pd.read_csv(TABLES_DIR / f"{name}.csv", low_memory=False)
        before = ""
        for column in frame.columns:
            part = re.match(r"Of (?:(?:them|those)\b|(?:the )?(\w+),)", entry.columns[column])
            whole = (part.group(1) or before) if part else ""
            if whole in frame.columns:
                assert not (frame[column] > frame[whole]).any(), (name, column, whole)
                held += 1
            before = column
    assert held >= 130


def test_the_definitions_name_the_keys_and_the_years_of_each_file() -> None:
    columns = {name: entry.columns for name, entry in dictionary.TABLES.items()}
    about = {name: entry.about for name, entry in dictionary.TABLES.items()}

    def values(name: str, column: str) -> set[str]:
        frame = pd.read_csv(TABLES_DIR / f"{name}.csv", dtype=str, keep_default_na=False)
        return set(frame[column]) - {""}

    # The pooled speed table has an adjusted row fitted by a model, and no row for every road type.
    for column in ("road_type", "totals_source"):
        for name in ("speed_severity", "speed_severity_pooled"):
            named = set(re.findall(r"[a-z_]+", columns[name][column]))
            assert values(name, column) <= named, (name, column)
    assert {"adjusted", "model"} <= values("speed_severity_pooled", "road_type") | values(
        "speed_severity_pooled", "totals_source"
    )
    # All motor-vehicle drivers are named by what is counted, DGT's unclassified vehicles included;
    # the drivers the rates per kilometre leave out have rows of their own.
    for name in ("drivers_sex_ratios", "drivers_sex_rates"):
        scope = columns[name]["scope"]
        assert driver_risk.MOTOR_SCOPE in scope and "vehicles DGT leaves unclassified" in scope
    assert {"under 18", "unknown"} <= values("risk_national_numerator", "group")
    assert "under 18 (who cannot hold a car licence)" in columns["risk_national_numerator"]["group"]
    # The men-to-women ranges name no profile at their ends, and the definition says where it is.
    ranges = pd.read_csv(TABLES_DIR / "risk_national_ranges.csv")
    sexes = ranges[ranges.group == "men to women"]
    assert set(sexes.range_min_from) == set(sexes.range_max_from) == {"other regional profiles"}
    ends = columns["risk_national_ranges"]
    assert "risk_sex_per_km_by_age has the ratio under each profile" in ends["range_min_from"]
    assert "for men to women as for range_min_from" in ends["range_max_from"]
    # Barcelona's outcomes are spelt as the file spells them.
    text = columns["bcn_people_by_severity"]["injury_severity"]
    assert all(
        re.search(rf"\b{key}\b", text)
        for key in values("bcn_people_by_severity", "injury_severity")
    )
    # Breakdowns have a name on every row: the three Barcelona crashes without a crash-type code
    # are "blank", and every label is in English.
    shares = pd.read_csv(TABLES_DIR / "bcn_crash_severity_share.csv", keep_default_na=False)
    assert (shares.level != "").all() and (shares.label != "").all()
    # The definitions give the names the level of an empty field has in each Barcelona file; the
    # Catalan file leaves none of its breakdowns' fields empty.
    empty = {"blank", "not recorded", "none recorded", "none_recorded"}
    assert empty <= values("bcn_crash_severity_share", "level")
    assert values("bcn_person_severity_share", "level") & empty == {"not recorded"}
    assert not values("cat_fatal_share", "level") & empty
    said = "A field the file leaves empty has the level "
    assert (
        f"{said}blank, not recorded, none recorded or none_recorded, "
        in columns["bcn_crash_severity_share"]["level"]
    )
    assert columns["bcn_person_severity_share"]["level"].endswith(f"{said}not recorded.")
    assert "empty" not in columns["cat_fatal_share"]["level"]
    # The fuel measure's segments start later than the others'.
    first = pd.read_csv(TABLES_DIR / "longrun_segments.csv").groupby("measure").start.min()
    assert first["road_fuel"] > first["count"]
    assert f"fuel from {int(first['road_fuel'])}" in about["longrun_segments"]
    # The recording audit reads the Catalan file but for its last year, and keeps the file's own
    # "NA" as text: its rows by demarcation are the crashes of the years before the last.
    for name in ("ml_recording_artefacts", "ml_recording_levels"):
        assert "The file's last year" in about[name] and "is left out" in about[name], name
        assert "NA" in values(name, "level"), name
        assert "keep_default_na=False" in columns[name]["level"], name
    levels = pd.read_csv(TABLES_DIR / "ml_recording_levels.csv").set_index("column").rows
    crashes = pd.read_csv(TABLES_DIR / "cat_per_resident_province_year.csv")
    before = crashes[crashes.year < crashes.year.max()]
    assert levels["demarcation"].sum() == before.crashes_fatal_or_serious.sum()
    # Monte Carlo errors are not interval ends, and rounded whole numbers say so.
    for name, entry in dictionary.TABLES.items():
        for column, text in entry.columns.items():
            if re.search(r"mc_se_(?:low|high)$", column):
                assert text.startswith("Monte Carlo standard error of"), (name, column)
            elif re.search(r"(?:^|_)(?:low|high)$", column):
                assert "Monte Carlo standard error" not in text, (name, column)
    assert "rounded to whole kilometres" in columns["q6_summary_2022"]["km_per_vehicle"]
    # The other kinds of road are the ones the file counts, enclosed areas and cycle paths among
    # them, in both tables' definitions and in the label the file gives them.
    label = " ".join(values("road_class_risk", "road_class_label"))
    for kind in (
        "service and slip roads",
        "local tracks",
        "enclosed areas",
        "cycle paths and tracks",
    ):
        assert kind in about["road_class_other_roads"], kind
        assert kind in columns["road_class_risk"]["road_class"], kind
        assert kind in label, kind


def test_the_tables_of_the_association_model_say_which_records_they_leave_out() -> None:
    # The Catalan records with placeholders for the crash's circumstances count as no crash. The
    # tables behind the association model leave them out and say so, and their sums are DGT's
    # records without them (``dgt_audit_detectors`` counts them apart).
    without = (
        "The Catalan records with placeholders for the crash's circumstances "
        "(dgt_coding.placeholder_records) are left out."
    )
    for name in ("q3_outcome_recording", "q3_crash_type_recording", "q3_road_coding"):
        assert without in dictionary.TABLES[name].about, name
    records = pd.read_csv(TABLES_DIR / "dgt_audit_detectors.csv")
    assert records.placeholder_records.sum() > 0
    crashes = records.groupby("province").crashes.sum()
    outcome = pd.read_csv(TABLES_DIR / "q3_outcome_recording.csv").set_index("province")
    assert (outcome.severe_crashes + outcome.other_crashes).eq(crashes).all()
    places = pd.read_csv(TABLES_DIR / "q3_crash_type_recording.csv")
    places = places.drop_duplicates(["province", "municipality"]).set_index("province")
    totals = (places.severe_crashes + places.other_crashes).groupby("province").sum()
    assert totals.eq(crashes).all()
    streets = pd.read_csv(TABLES_DIR / "q3_road_coding.csv").set_index(["region", "year"])
    region = records.community.eq("Catalonia").map({True: "Catalonia", False: "rest of Spain"})
    by_region = records.groupby([region.rename("region"), "year"]).street_crashes.sum()
    assert streets.street_crashes.eq(by_region).all()


def test_the_city_years_say_where_the_records_give_no_municipality() -> None:
    # The cells with no municipality are not municipalities but the interurban crashes of a whole
    # Basque province in the first year, as the definition says, and no other cell is empty.
    text = dictionary.TABLES["q3_city_year_recording"].columns["municipality"]
    cells = pd.read_csv(TABLES_DIR / "q3_city_year_recording.csv")
    empty = cells[cells.municipality.isna()]
    first = int(cells.year.min())
    assert (
        "empty for the interurban crashes of the three Basque provinces in "
        f"{first}, whose records give no municipality, so each of those cells is a whole province"
        in text
    )
    assert "(00000), pooled by province, included" in text
    assert set(empty.year) == {first} and set(empty.zone) == {"interurban road"}
    assert set(empty.province_name) == {"Araba/Álava", "Bizkaia", "Gipuzkoa"}
    records = pd.read_csv(TABLES_DIR / "dgt_audit_detectors.csv").set_index(["province", "year"])
    held = empty.groupby("province")[["severe_crashes", "other_crashes"]].first().sum(axis=1)
    for province, crashes in held.items():
        row = records.loc[(province, first)]
        assert crashes == row.crashes - row.street_crashes, province


def test_the_explorers_table_says_how_it_reads_the_crash_type_and_the_other_road_users() -> None:
    columns = dictionary.TABLES["explore_dgt_crashes"].columns
    frame = pd.read_csv(TABLES_DIR / "explore_dgt_crashes.csv")
    # The Catalan provinces' code for an overturn is counted as a fall, which moves crashes in no
    # other region, and the run-off codes are one type.
    assert "the run-off-road codes 11 to 19 as one" in columns["crash_type"]
    assert (
        "in the four Catalan provinces, whose records never use the code for a fall (10), the code "
        "for an overturn on the carriageway (9) as a fall" in columns["crash_type"]
    )
    types = frame.groupby(["community", "crash_type"]).injury_crashes.sum()
    overturns = types.xs("Overturn", level="crash_type")
    assert "Catalonia" not in overturns.index and overturns.sum() > 0
    falls = pd.read_csv(TABLES_DIR / "dgt_audit_fall_coding.csv")
    assert falls.code_10.sum() == 0
    assert types.loc[("Catalonia", "Fall (rider or occupant)")] == falls.code_9.sum() > 0
    # Barcelona city's falls of the first year are mostly under another run-off code.
    city = pd.read_csv(TABLES_DIR / "dgt_audit_city_coding.csv").set_index("year")
    first = int(city.index.min())
    assert (
        f"Barcelona city's records of {first} give most falls without a death or a hospital "
        "admission within 24 hours code 19, which counts as a run-off" in columns["crash_type"]
    )
    slight = city.code_19 - city.severe_code_19
    assert slight.loc[first] > 10 * (city.code_9 - city.severe_code_9).loc[first]
    assert slight.loc[first] > 10 * slight.loc[first + 2 :].max()
    # DGT's column for the riders of personal mobility vehicles starts in 2020.
    assert (
        "others and not specified, among them the riders of personal mobility vehicles, whom DGT "
        "counts apart only from 2020" in columns["deaths_other"]
    )


@pytest.mark.skipif(not DGT_PROCESSED_CRASHES.exists(), reason="no processed DGT records")
def test_dgt_counts_the_riders_of_personal_mobility_vehicles_from_2020() -> None:
    riders = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=["ANYO", "TOT_VMP_MU30DF"])
    counted = riders.groupby("ANYO").TOT_VMP_MU30DF.count()
    assert counted.loc[:2019].eq(0).all() and counted.loc[2020:].gt(0).all()
    others = pd.read_csv(TABLES_DIR / "explore_dgt_crashes.csv").groupby("year").deaths_other.sum()
    deaths = riders.groupby("ANYO").TOT_VMP_MU30DF.sum()
    assert deaths.loc[2020:].gt(0).all() and (deaths <= others).all()


def test_every_file_with_a_level_that_groups_codes_says_which_codes_it_holds() -> None:
    # The association model's levels that hold several of DGT's codes, or fewer than their name
    # may suggest: DGT's own code list gives flooded roads and mud a code apart from a wet surface.
    grouped = {
        "other road": "“other road” is DGT's road types 7, 8, 10–14 (service and slip roads, local "
        "tracks, enclosed areas, cycle paths and tracks, and “other”)",
        "wet": "“wet” is road surface 3 alone",
        "other surface": "“other surface” 2, 4–8 (mud or gravel, flooded, ice, snow, oil, “other”)",
        "dark, no lighting": "“dark, no lighting” is lighting 5, 6 (street lighting not lit, or "
        "none)",
        "1 vehicle": "“1 vehicle” takes in the few crashes recorded with no vehicle",
    }
    found = set()
    for path in sorted(TABLES_DIR.glob("q3_*.csv")):
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        for column in table.columns.intersection(["level", "road"]):
            for level in grouped.keys() & set(table[column]):
                text = dictionary.TABLES[path.stem].columns[column]
                # A table on a few circumstances says it of the one it has.
                short = "“wet” is DGT's road surface 3 alone"
                assert grouped[level] in text or (level == "wet" and short in text), path.stem
                found.add((path.stem, level))
    assert {level for _, level in found} == set(grouped)
    assert len({name for name, _ in found}) >= 9


def test_the_renamed_columns_say_what_they_hold() -> None:
    index = pd.read_csv(TABLES_DIR / "risk_index.csv")
    assert {
        "rate_poisson_low",
        "rate_poisson_high",
        "ratio_poisson_low",
        "ratio_poisson_high",
        "ratio_low_yty",
        "ratio_high_yty",
    } <= set(index.columns)
    assert not {"rate_low", "rate_high", "ratio_low", "ratio_high"} & set(index.columns)
    base = f"In the rows of {index.year.min()}, which compare the year with itself, the ratio and"
    assert f"{base} both its intervals are 1." in dictionary.TABLES["risk_index"].about
    calibration = pd.read_csv(TABLES_DIR / "sev_calibration.csv")
    assert {"predicted_min", "predicted_max"} <= set(calibration.columns)
    assert (calibration.predicted_min <= calibration.mean_predicted).all()
    assert (calibration.mean_predicted <= calibration.predicted_max).all()
    # The long-run series states the unit of its rates: per million tonnes for the fuel rows.
    series = pd.read_csv(TABLES_DIR / "longrun_series.csv")
    panel = pd.read_csv(TABLES_DIR / "risk_annual_panel.csv").set_index("year")
    fuel = series[series.measure == "road_fuel"].set_index("year")
    assert set(fuel.rate_unit) == {"deaths per million tonnes of road fuel"}
    per_mt = fuel.observed / panel.road_fuel_tonnes.reindex(fuel.index) * 1e6
    assert (fuel.observed_rate - per_mt).abs().max() < 1e-6 * per_mt.max()
    assert set(series[series.measure == "count"].rate_unit) == {"deaths"}


def test_the_largest_place_is_said_to_hold_most_only_of_a_majority() -> None:
    # The province, or the province and year, with more of the crashes of a level or a location
    # than any other often holds a small part of them, so no entry says that it holds most.
    found = set()
    for name, entry in dictionary.TABLES.items():
        for share in entry.columns:
            place = re.match(r"((?:largest|main)_province)(?:_year)?_share$", share)
            if place:
                assert pd.read_csv(TABLES_DIR / f"{name}.csv")[share].min() < 0.5, name
                assert re.search(r"more of .+ than any other", entry.columns[place.group(1)]), name
                for text in (entry.about, *entry.columns.values()):
                    assert not re.search(r"\bmost of (?:them|the)\b", text), (name, text)
                found.add(name)
    assert found == {"q3_location_contrasts", "q3_location_sensitivity", "q3_recording_regime"}
    regime = dictionary.TABLES["q3_recording_regime"].about
    assert "the province and year that hold more of them than any other." in regime


def test_validation_writes_years_and_counts_as_whole_numbers() -> None:
    text = (TABLES_DIR / "validation.csv").read_text(encoding="utf-8")
    assert not re.search(r",\d+\.0,", text)
    assert re.search(r"^row_count,2016,crashes,\d+,\d+,True,", text, re.M)


def test_the_validation_entry_names_each_group_of_checks() -> None:
    """The groups the pages count: the checks that DGT's files agree with themselves, those of its
    tables of drivers with one another, those of the codes, and those that allow a tolerance."""
    entry = dictionary.TABLES["validation"].columns
    series, *releases = validate.CONSISTENCY_CHECKS
    check = entry["check"]
    assert f"{series} asks whether the yearbook series adds up" in check
    assert f"{' and '.join(releases)} whether the kilometre releases repeat one another" in check
    *first, final = validate.DRIVER_TABLE_CHECKS
    assert f"{', '.join(first)} and {final} compare DGT's tables of drivers with one" in check
    *first, final = validate.TOLERANCE_CHECKS
    assert f"{', '.join(first)} and {final} pass within the tolerance" in entry["passed"]


def test_the_age_mix_of_the_coverage_withholds_what_the_survey_rule_does_not_allow() -> None:
    parts = pd.read_csv(TABLES_DIR / "risk_coverage.csv").set_index("component")
    for share, count in (
        ("mix_share_18_29", "mix_sample_18_29"),
        ("mix_share_65_plus", "mix_sample_65_plus"),
    ):
        rows = parts[parts[count].notna()]
        small = rows[count] < publication.MIN_SAMPLE_OBSERVATIONS
        assert rows.loc[small, share].isna().all() and rows.loc[~small, share].notna().all()
    assert pd.isna(parts.loc["professionals' work driving", "mix_share_65_plus"])


def test_the_refused_care_variant_names_dgts_definition_not_its_records() -> None:
    # DGT's injury-crash rule is a definition: a slight injury counts if the health services
    # attended it. The Guàrdia Urbana's crashes with a casualty, refusals in, number about as many
    # as DGT's injury crashes in the city, and fewer without them, so the variant that leaves the
    # refusals out is not said to come nearer DGT's records.
    numerator = dictionary.TABLES["risk_barcelona_rates"].columns["numerator"]
    assert "(which DGT's definition would not count)" in numerator
    assert "which DGT would not count" not in numerator


def test_the_terms_of_reuse_are_stated_for_every_source_and_file(built: Path) -> None:
    text = (built / "downloads.html").read_text(encoding="utf-8")
    terms = _reuse(text)
    assert "That licence covers the code only." in terms
    for key, source in dictionary.SOURCES.items():
        assert f'<dt id="terms-{key}">{site.esc(source.name)}</dt>' in terms, key
        assert f'href="{site.esc(source.link)}"' in terms, key
    # Each table names its sources and links their terms.
    for name, entry in dictionary.TABLES.items():
        block = text[text.find(f'<h3 class="file-name" id="{name}">') :]
        block = block[: block.find("</dl>")]
        for key in entry.sources:
            assert f'href="#terms-{key}"' in block, (name, key)
    # The Catalan licence forbids sublicensing, and the CRTM's lets derived works carry other
    # terms: neither is stated the other way round in any document, docstring, comment, the
    # manifest or a page.
    assert "does not allow the data to be sublicensed" in dictionary.SOURCES["sct"].terms
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    register = (PROJECT_ROOT / "docs/data_sources.md").read_text(encoding="utf-8")
    data = _reuse((built / "data.html").read_text(encoding="utf-8"))
    for document in (readme, register, data):
        assert "covers the code only" in document
    scanned = [(path.relative_to(PROJECT_ROOT).as_posix(), path) for path in _hand_written_files()]
    scanned += [(f"site/{page.name}", page) for page in sorted(built.glob("*.html"))]
    names = {name for name, _ in scanned}
    assert {"scripts/fetch_edm.py", "src/dgt_stats/edm2018.py", "data/raw/manifest.csv"} <= names
    for name, path in scanned:
        text = _joined(html.unescape(path.read_text(encoding="utf-8")))
        for pattern in CRTM_MISSTATEMENTS:
            assert not pattern.search(text), (name, pattern.search(text).group(0))
    assert "processed data" in data and "27 February 2020" in data
    assert "explotados" in register and "27 February 2020" in register


def test_the_emef_documents_are_used_on_the_terms_they_carry(built: Path) -> None:
    # The EMEF 2024 executive summary, from the AMB's repository under CC BY-NC-ND 4.0, only
    # checks the processing, the universes (2019-2024, p. 10) and the distances. The methodology
    # report, the technical document and the 2025 summary, from omc.cat, carry no notice and name
    # no rights holder, so whether they may be reused is an open question; the 2025 summary gives
    # the fieldwork dates of the kilometre coverage. The page says each.
    from dgt_stats.exposure_risk import coverage

    terms = _flat(_reuse((built / "downloads.html").read_text(encoding="utf-8")))
    assert (
        "The EMEF survey's 2024 executive summary, published by the Àrea Metropolitana de "
        "Barcelona under Creative Commons Attribution-NonCommercial-NoDerivatives 4.0, is used "
        "only to check the survey's processing, its universes and its distances."
    ) in terms
    assert (
        "The survey's methodology report of 2003–2018, its technical document and its 2025 "
        "executive summary are used only to check the processing, the universes and the samples, "
        "and the 2025 summary for the dates of its fieldwork. The Observatori de la Mobilitat de "
        "Catalunya publishes these with no notice of their own and no rights holder named. If "
        "Institut Metròpoli, which carries out the survey, kept the rights, the legal notice of "
        "that website does not extend them to others. Whether they may be reused is therefore an "
        "open question, and this study has obtained no permission for them. No file here "
        "reproduces any of these documents."
    ) in terms
    # The README and the register say the same of the three, and no document says that the
    # open-data clause covers them.
    for name in ("README.md", "docs/data_sources.md"):
        text = " ".join((PROJECT_ROOT / name).read_text(encoding="utf-8").split())
        assert "carry no notice and name no rights holder" in text, name
        assert re.search(r"Whether the(?:y| three) may be redistributed here is therefore", text)
        assert "obtained no permission for them" in text, name
        assert "the repository's owner may ask the ATM" in text, name
        for document in ("methodology report", "technical document", "2025 executive summary"):
            assert document in text, (name, document)
    data = _flat(_reuse((built / "data.html").read_text(encoding="utf-8")))
    assert "documents on the survey kept in the repository is an open question" in re.sub(
        r"<[^>]+>", "", data
    )
    manifest = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "manifest.csv").set_index("path")
    url = manifest.source_url
    assert "recam.amb.cat" in url["emef/2024/emef_2024_executive_summary.pdf"]
    assert "omc.cat" in url["emef/docs/emef_technical_document_2025.pdf"]
    assert "omc.cat" in url["emef/docs/emef_methodology_2003_2018.pdf"]
    # The fieldwork dates come only from summaries published on omc.cat: the 2025 one. The page
    # reads each summary's year and host from the manifest, and stops where they disagree.
    assert list(coverage.FIELDWORK) == [2025]
    for year in coverage.FIELDWORK:
        assert "omc.cat" in url[f"emef/{year}/emef_{year}_executive_summary.pdf"], year
    assert "omc.cat" in url[downloads.EMEF_TECHNICAL_DOCUMENT]


def test_cores_data_carry_the_notice_its_terms_require(built: Path) -> None:
    # CORES's legal notice requires its own words at the end of whatever uses its information, in
    # the type of the text, with the date of last update. They end the description of every table
    # computed from its data and every page that links one, and the home page, whose range at
    # 18-29 rests on one of them; the date is read from the workbook.
    notice = f"{io_traffic.cores_notice()}."
    marked = f'<span lang="es">{io_traffic.CORES_NOTICE}</span>'
    from_cores = {name for name, entry in dictionary.TABLES.items() if "cores" in entry.sources}
    assert {"longrun_series", "season_profile", "risk_index", "risk_national_ranges"} <= from_cores
    text = (built / "downloads.html").read_text(encoding="utf-8")
    entries = re.split(r'<h3 class="file-name" id="', text)[1:]
    assert len(entries) == len(dictionary.TABLES)
    for entry in entries:
        name, block = entry.split('"', 1)
        block = re.split(r"<h2|</main>|<nav", block)[0]
        closes = _flat(re.sub(r"<[^>]+>", "", block)).endswith(notice)
        assert closes == (name in from_cores), name
        assert (marked in block) == (name in from_cores), name
    carrying = set()
    for slug, page in _pages(built).items():
        main = page[page.index("<main") : page.index("</main>")]
        links = from_cores & set(components.TABLE_LINK.findall(main))
        lines = re.findall(r'<p class="cores-source">(.*?)</p>', main)
        assert len(lines) == bool(links or slug == "index"), slug
        if lines:
            carrying.add(slug)
            assert _flat(re.sub(r"<[^>]+>", "", lines[0])).endswith(notice), slug
            # Nothing of the page's own text follows it.
            rest = main[main.index(lines[0]) + len(lines[0]) :]
            assert not re.search(r"<(?:h2|h3|table|figure|ul|dl)\b", rest), slug
    assert carrying == {
        "index",
        "long-run",
        "seasons",
        "drivers",
        "driver-risk",
        "vehicles",
        "data",
    }
    # The documents that print results from the data end with it too, or give it with the terms.
    for name in ("docs/FINDINGS.md", "docs/DRIVER_AGE_EXPOSURE.md", "reports/README.md"):
        document = " ".join((PROJECT_ROOT / name).read_text(encoding="utf-8").split())
        assert document.endswith(notice), name
    for name in ("README.md", "docs/data_sources.md"):
        document = " ".join((PROJECT_ROOT / name).read_text(encoding="utf-8").split())
        assert notice in document, name
    assert _flat(re.sub(r"<[^>]+>", "", _reuse((built / "data.html").read_text("utf-8")))).count(
        notice
    )


def test_the_terms_say_that_the_cores_file_is_copied_without_authorisation(built: Path) -> None:
    # The notice lets CORES's information be used on conditions and prohibits reproducing it
    # without prior written authorisation, which the project does not have for the copy of the
    # workbook under data/raw. The register quotes the prohibition; no text says that the file is
    # reused on the datos.gob.es conditions, or under no terms.
    source = dictionary.SOURCES["cores"]
    assert source.link == "https://www.cores.es/es/aviso-legal"
    for clause in (
        "do not distort its meaning",
        f"with the words “{io_traffic.CORES_NOTICE}”, plainly visible and in the type of the text",
        "give the date of last update where the information refers to a date",
        "do not suggest that CORES supports, confirms or agrees with the conclusions",
        "The notice prohibits reproducing the information without CORES's prior written "
        "authorisation, which this study has not obtained for the copy of the file in its "
        "repository.",
    ):
        assert clause in source.terms, clause
    assert "Ley 37/2007" not in source.terms and "datos.gob.es" not in source.terms
    documents = {
        name: " ".join((PROJECT_ROOT / name).read_text(encoding="utf-8").split())
        for name in ("README.md", "docs/data_sources.md", "data/README.md")
    }
    documents["data.html"] = _flat(_reuse((built / "data.html").read_text(encoding="utf-8")))
    for name, text in documents.items():
        assert "prior written authorisation" in text, name
        assert re.search(r"which this (?:project|study) has not obtained", text), name
    register = documents["docs/data_sources.md"]
    assert (
        '"Queda prohibido reproducir, transmitir, modificar o suprimir la información, contenido u '
        'advertencias de estas Webs sin la previa autorización escrita de CORES."' in register
    )
    assert "the repository's owner may ask CORES for it" in register
    assert source.link in register


def test_the_register_quotes_both_sections_of_the_omc_notice() -> None:
    register = " ".join((PROJECT_ROOT / "docs/data_sources.md").read_text("utf-8").split())
    for quoted in (
        "En queda prohibida la utilització sense permís previ de l'ATM.",
        "Es prohibeix la modificació, còpia, reproducció, descàrrega, transmissió, distribució o "
        "transformació dels continguts sense l'autorització del titular.",
        "La seva publicació per part de l'ATM no legitima l'ús per part de 3ers.",
        "L'Administració permet la reutilització dels continguts i de les dades per a tot el món",
        "i sempre que no es contradigui amb la llicència o avís que pugui tenir una obra i que és "
        "la que preval.",
    ):
        assert quoted in register, quoted
    # The terms on the downloads page name both, and say which one the study relies on.
    terms = dictionary.SOURCES["emef"].terms
    assert "relies on the open-data clause" in terms
    assert "unless a work's own licence or notice says otherwise" in terms
    assert "prohibits using or reproducing the website's contents without permission" in terms


def test_the_catalan_prohibition_on_undoing_the_anonymisation_is_stated(built: Path) -> None:
    # The Llicència oberta requires information supplied anonymised to carry the prohibition.
    texts = {
        "SOURCES": dictionary.SOURCES["sct"].terms,
        "data.html": _flat(_reuse((built / "data.html").read_text(encoding="utf-8"))),
        **{
            name: " ".join((PROJECT_ROOT / name).read_text(encoding="utf-8").split())
            for name in ("README.md", "docs/data_sources.md", "data/README.md")
        },
    }
    manifest = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "manifest.csv").set_index("path")
    texts["manifest.csv"] = manifest.description[
        "catalonia/accidents_morts_ferits_greus_catalunya_2010_2023.csv"
    ]
    for name, text in texts.items():
        assert re.search(
            r"(?:no one may try|no attempt) to reverse the anonymisation by adding data from "
            r"other sources",
            text,
        ), name
    # The source is cited in the licence's own form, from one constant.
    for name in ("SOURCES", "data.html", "docs/data_sources.md", "manifest.csv"):
        assert labels.SCT_CITATION in texts[name], name
    assert dictionary.SOURCES["sct"].link in texts["docs/data_sources.md"]
    assert dictionary.SOURCES["sct"].link in texts["manifest.csv"]


def test_the_crtm_misstatements_are_caught() -> None:
    # The guard above finds each of the ways the licence was misstated, however the sentence is
    # wrapped or split between string literals.
    for old in (
        "and derived data are distributed under the same licence.",
        "asks that derived data be distributed\nunder the same licence",
        'show "Powered by CRTM", distribute derived data under the same licence",',
        '"the tables derived from them are "\n    "distributed under the CRTM\'s licence, as it "\n'
        '    "requires"',
    ):
        assert any(pattern.search(_joined(old)) for pattern in CRTM_MISSTATEMENTS), old
    for current in (
        dictionary.SOURCES["crtm"].terms,
        "The CRTM's own data, such as these extracts, are shared under the same type of licence; "
        "derived works that add value may be offered under other licences.",
    ):
        assert not any(pattern.search(current) for pattern in CRTM_MISSTATEMENTS), current


def test_the_terms_name_the_data_that_carry_no_licence(built: Path) -> None:
    terms = _flat(_reuse((built / "downloads.html").read_text(encoding="utf-8")))
    # Most sources' published terms allow reuse; the page says so, and names the exceptions
    # rather than claiming every source does.
    assert "Every one of those sources" not in terms
    assert "The published terms of most of those sources allow their data" in terms
    unlicensed = {key for key, source in dictionary.SOURCES.items() if source.unlicensed}
    assert unlicensed == {"dgt"}
    for key, source in dictionary.SOURCES.items():
        names_none = re.search(r"names? no licence", source.terms)
        if key in unlicensed:
            assert names_none and "Ley 37/2007" in source.terms, key
            assert source.unlicensed in terms, key
        else:
            assert not names_none, key
    assert (
        "DGT's statistics other than its crash microdata carry no licence: they are reused as "
        "public-sector information under Ley 37/2007" in terms
    )
    # The register says the same, and sets the executive summary of the EMEF 2024 apart: its
    # licence allows neither derived works nor commercial use.
    register = " ".join((PROJECT_ROOT / "docs/data_sources.md").read_text(encoding="utf-8").split())
    assert "Every source below allows" not in register
    assert "The published terms of most sources below allow their data" in register
    assert "DGT's statistics other than the crash microdata carry no licence." in register
    assert "allows neither derived works nor commercial use (CC BY-NC-ND 4.0)" in register


def test_the_terms_stop_the_build_if_most_sources_carry_no_licence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = {
        key: dataclasses.replace(source, unlicensed=source.unlicensed or f"the {key} data")
        for key, source in dictionary.SOURCES.items()
    }
    monkeypatch.setattr(dictionary, "SOURCES", sources)
    with pytest.raises(ValueError, match="most sources"):
        downloads._terms()


def test_the_survey_rule_is_stated_in_full(built: Path) -> None:
    downloads_page = (built / "downloads.html").read_text(encoding="utf-8")
    documents = {
        "README.md": (PROJECT_ROOT / "README.md").read_text(encoding="utf-8"),
        "reports/README.md": (PROJECT_ROOT / "reports/README.md").read_text(encoding="utf-8"),
        "docs/data_sources.md": (PROJECT_ROOT / "docs/data_sources.md").read_text(encoding="utf-8"),
        "data.html": _reuse((built / "data.html").read_text(encoding="utf-8")),
        "downloads.html#format": _section(downloads_page, "format"),
        "the EMEF's terms on downloads.html": dictionary.SOURCES["emef"].terms,
    }
    for name, text in documents.items():
        flat = _flat(text)
        assert f"at least {publication.MIN_SAMPLE_OBSERVATIONS} sample observations" in flat, name
        assert f"{publication.MIN_VALID_CELL_SHARE:.0%} of its cells" in flat, name
        # The dictionaries require whoever publishes to mark a withheld cell ".." ("s'han de
        # marcar"); these files depart from that and leave it empty, and every statement says so.
        assert re.search(
            r"require a cell that may not be published to be marked [\"“]\.\.[\"”]", flat
        ), name
        assert "depart from" in flat and re.search(r"(?:left|leave)[^.]* empty", flat), name
        assert "column stays numeric" in flat, name
        assert "survey's own tables" not in flat, name
    coverage = dictionary.TABLES["risk_coverage"].columns["mix_share_65_plus"]
    assert "dictionaries require such a cell to be marked '..'" in coverage
    assert "leaves it empty, so that the column stays numeric" in coverage
    # The citation the dictionaries give, with the body that publishes the survey, for the
    # latest edition the tables read, in the words of that edition's dictionary (its Sumari
    # sheet).
    from dgt_stats.emef import ingest

    latest = max(exposure.CONTEMPORARY_YEARS)
    citation = f"Enquesta de mobilitat en dia feiner {latest}. Autoritat del Transport Metropolità"
    assert citation in dictionary.SOURCES["emef"].terms
    sumari = pd.read_excel(ingest.raw_path(latest, "dictionary"), sheet_name="Sumari", header=None)
    cells = [" ".join(str(cell).split()) for cell in sumari.to_numpy().ravel()]
    assert any(citation in cell for cell in cells)
    # The rule itself, in the same sheet: a requirement, not a request.
    assert any("no publicables s'han de marcar amb" in cell.replace("’", "'") for cell in cells)


def test_the_format_says_what_a_range_is_in_every_file_that_has_one(built: Path) -> None:
    text = _section((built / "downloads.html").read_text(encoding="utf-8"), "format")
    assert "begin with <code>longrun_</code>" in text
    found = set()
    for name, entry in dictionary.TABLES.items():
        for column in entry.columns:
            if re.search(r"range_(?:low|high|min|max)$", column):
                named = name.startswith("longrun_") or f"<code>{name}</code>" in text
                assert named and f"<code>{column}</code>" in text, (name, column)
                found.add(name)
    assert {"longrun_series", "risk_trend_reading_backtest", "risk_sex_per_km_by_age"} <= found


def test_the_format_says_which_columns_are_rounded(built: Path) -> None:
    text = _flat(_section((built / "downloads.html").read_text(encoding="utf-8"), "format"))
    assert "not rounded" not in text
    assert "says so in its definition" in text
    # A numeric column whose values all carry five significant figures or fewer, across at least
    # five different values, was rounded where it was computed: its definition says so.
    number = re.compile(r"^-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
    rounded = []
    for name, entry in dictionary.TABLES.items():
        frame = pd.read_csv(TABLES_DIR / f"{name}.csv", dtype=str, keep_default_na=False)
        for column in frame.columns:
            values = [value for value in frame[column] if value != ""]
            if not values or not all(number.match(value) for value in values):
                continue
            fractions = {value for value in values if Decimal(value) % 1 != 0}
            if len(fractions) < 5:
                continue
            figures = max(len(Decimal(value).normalize().as_tuple().digits) for value in fractions)
            if figures <= 5:
                rounded.append((name, column))
                assert "decimals" in entry.columns[column], (name, column)
    assert ("missingness_by_year", "share_observed") in rounded
    assert ("q6_vehicle_km_2022", "km_share") in rounded
    mean_km = dictionary.TABLES["q6_km_by_age_2022"].columns["mean_km_year"]
    assert "two decimals as DGT publishes it" in mean_km
