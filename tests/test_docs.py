"""The hand-written documents, checked against the tables, the code and one another.

``docs/FINDINGS.md`` and the pages are generated, and their builders stop when a table no longer
supports a guarded sentence. No step writes the documents in ``DOCUMENTS``, so only a test can
notice when one of them stops agreeing with the rest of the repository. These check:

- the layout (prose wrapped, no line that a reader would see as an item of a list by accident) and
  the links;
- what several documents say in common: the study's questions, rule 1 of the data contract and its
  one exception, the names of the pages, the scripts with their order and steps, and the files and
  tables listed;
- many of the numbers the documents type. ``_quotes`` looks for a phrase with a number at every
  ``{}`` and compares each number with the one a committed table or a constant of the code gives.

Not every typed number is here: some come from the microdata or from a publisher's document, and no
committed table holds them.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Iterable
from functools import lru_cache, partial

import pandas as pd
import pytest

from dgt_stats import (
    codes,
    crash_cells,
    dgt_coding,
    dgt_places,
    dictionary,
    driver_risk,
    edm2018,
    factors,
    features,
    io_tables,
    io_traffic,
    paths,
    policy,
    risk_trends,
    road_class,
    seasonality,
    severity_model,
    validate,
    vehicles,
)
from dgt_stats.dictionary import TABLES
from dgt_stats.emef import distance, exposure, publication
from dgt_stats.exposure_risk import barcelona, coverage, national
from dgt_stats.site import models
from dgt_stats.site.components import ALL_PAGES, SITE_URL, read_captions
from dgt_stats.site.numbers import MC_MARGIN

GENERATED = "docs/FINDINGS.md"
README = "README.md"
CONTRACT = "docs/DATA_CONTRACT.md"
DRIVER_AGE = "docs/DRIVER_AGE_EXPOSURE.md"
SEVERITY = "docs/SEVERITY_MODEL.md"
SOURCES = "docs/data_sources.md"
METHODS = "docs/methodology.md"
DATA = "data/README.md"
REPORTS = "reports/README.md"
SCRIPTS = "scripts/README.md"
DOCUMENTS = (README, CONTRACT, DRIVER_AGE, SEVERITY, SOURCES, METHODS, DATA, REPORTS, SCRIPTS)
WIDTH = 100
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
CATALAN_PROVINCES = ("Barcelona", "Girona", "Lleida", "Tarragona")


# ----------------------------------------------------------------- reading the documents


@lru_cache(maxsize=None)
def _text(name: str) -> str:
    return (paths.PROJECT_ROOT / name).read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _flat(name: str) -> str:
    """The document on one line, so that a phrase is found however it is wrapped."""
    return " ".join(_text(name).split())


@lru_cache(maxsize=None)
def _page(slug: str) -> str:
    return (paths.PROJECT_ROOT / "site" / f"{slug}.html").read_text(encoding="utf-8")


def _plain(markup: str) -> str:
    """The text of a piece of a page, on one line."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", markup)).split())


def _prose(name: str) -> list[tuple[int, str]]:
    """The numbered lines of a document outside its code blocks and tables."""
    lines, fenced = [], False
    for number, line in enumerate(_text(name).splitlines(), start=1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and not line.lstrip().startswith("|"):
            lines.append((number, line))
    return lines


# ------------------------------------------------------------- the numbers they should hold

# A number as the documents print it, not the head or the tail of another.
NUMBER = r"(?<![\d.,])(\d+(?:,\d{3})*(?:\.\d+)?)(?!\d|[.,]\d)"
# How far a fitted number may lie from the table's, as a share of it. CI runs these tests on the
# tables its own machine has just rebuilt, and scripts/compare_reports.py accepts this much there.
REBUILT = 1e-3


def _quotes(
    name: str, phrase: str, *values: float, within: float = 0, text: str | None = None
) -> None:
    """``phrase`` stands in the document with a number at each ``{}``, and wherever it stands each
    of those numbers is the one ``values`` gives for it: a whole number exactly, any other rounded
    to the decimals printed, give or take ``within`` of its size. ``text`` is read in place of the
    document."""
    pattern = NUMBER.join(re.escape(part) for part in phrase.split("{}"))
    found = list(re.finditer(pattern, _flat(name) if text is None else text))
    assert found, f"{name} does not say: {phrase}"
    for match in found:
        for printed, value in zip(match.groups(), values, strict=True):
            number, decimals = float(printed.replace(",", "")), len(printed.partition(".")[2])
            whole = float(value).is_integer()
            apart = 0 if whole else 0.5 * 10**-decimals + within * abs(value)
            assert abs(number - value) <= apart + 1e-9, (
                f"{name}: {match[0]!r}, but the data give {value:.9g} for {printed}"
            )


@lru_cache(maxsize=None)
def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(paths.TABLES_DIR / f"{name}.csv")


def _rows(name: str, **where: object) -> pd.DataFrame:
    """The rows of a committed table that hold these values, at least one."""
    rows = _table(name)
    for column, value in where.items():
        rows = rows[rows[column] == value]
    assert len(rows), (name, where)
    return rows


def _row(name: str, **where: object) -> pd.Series:
    """The one row of a committed table that holds these values."""
    rows = _rows(name, **where)
    assert len(rows) == 1, (name, where)
    return rows.iloc[0]


def _percent(part, whole):
    return 100 * part / whole


def _over(values: pd.Series, first: int, last: int) -> tuple[float, float]:
    """The lowest and the highest value of a run of years, for a series indexed by year."""
    return values.loc[first:last].min(), values.loc[first:last].max()


def _ends(years: Iterable[int]) -> tuple[int, int]:
    """The first and the last of a run of years without a gap."""
    run = sorted({int(year) for year in years})
    assert run == list(range(run[0], run[-1] + 1)), run
    return run[0], run[-1]


def _span(years: Iterable[int]) -> str:
    """Years as the documents print them: "2014-2019 and 2022-2025", "2014-2017, 2024 and 2025"."""
    runs: list[list[int]] = []
    for year in sorted({int(year) for year in years}):
        if runs and year == runs[-1][-1] + 1:
            runs[-1].append(year)
        else:
            runs.append([year])
    parts = []
    for run in runs:
        parts += [f"{run[0]}-{run[-1]}"] if len(run) > 2 else map(str, run)
    return " and ".join(filter(None, (", ".join(parts[:-1]), parts[-1])))


# ------------------------------------------------------------------------------ layout

# A line that holds nothing but a link cannot be wrapped: an address in angle brackets, a link with
# its text (a badge's is an image), or the address that a reference stands for.
ONLY_A_LINK = re.compile(
    r"\s*(?:[-*] )?\(?"
    r"(?:<\S+>|\[(?:[^\[\]]*|!\[[^\]]*\]\(\S+\))\]\(\S+\)|\[[^\]]+\]: \S+)"
    r"[.,;)]*"
)
ITEM = re.compile(r"( *)(\d+)[.)] ")


def test_these_are_all_the_documents() -> None:
    found = {
        path.relative_to(paths.PROJECT_ROOT).as_posix()
        for pattern in ("*.md", "[!.]*/*.md")
        for path in paths.PROJECT_ROOT.glob(pattern)
    }
    assert found == {*DOCUMENTS, GENERATED}


@pytest.mark.parametrize("name", DOCUMENTS)
def test_prose_is_wrapped_and_no_line_ends_in_a_space(name: str) -> None:
    wide = [n for n, line in _prose(name) if len(line) > WIDTH and not ONLY_A_LINK.fullmatch(line)]
    assert not wide, f"{name}: lines over {WIDTH} columns: {wide}"
    trailing = [n for n, line in enumerate(_text(name).split("\n"), 1) if line != line.rstrip()]
    assert not trailing, f"{name}: lines that end in a space: {trailing}"


@pytest.mark.parametrize("name", DOCUMENTS)
def test_no_line_of_prose_reads_as_an_item_of_a_list(name: str) -> None:
    """A wrapped line that starts with "2019. " shows as an item of a list. An item is "1." after a
    blank line, or the next number of the list at the same indentation."""
    following: dict[int, int] = {}
    stray, before = [], ""
    for number, line in _prose(name):
        if item := ITEM.match(line):
            indent, value = len(item[1]), int(item[2])
            if value != following.get(indent) and (value != 1 or before.strip()):
                stray.append(number)
            following[indent] = value + 1
        elif line and not line.startswith(" "):
            following.clear()
        before = line
    assert not stray, f"{name}: lines that start with a number and a full stop: {stray}"


# ------------------------------------------------------------------------------- links

LINK = re.compile(r"\[([^\[\]]+)\]\(([^()\s]+)\)")


def _links(name: str) -> list[tuple[str, str, str]]:
    """The text, the address and the fragment of every link of a document, tables included."""
    prose = re.sub(r"^```.*?^```", "", _text(name), flags=re.M | re.S)
    return [
        (" ".join(text.split()), *target.partition("#")[::2])
        for text, target in LINK.findall(prose)
    ]


def _slug(address: str) -> str | None:
    """The page of the site an address leads to, if it leads to one."""
    if not address.startswith(f"{SITE_URL}/"):
        return None
    return address.removeprefix(f"{SITE_URL}/").removesuffix(".html") or "index"


def _anchors(name: str) -> set[str]:
    """The fragments GitHub gives a document's headings."""
    headings = re.findall(r"^#+ (.+)$", _text(name), re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize("name", DOCUMENTS)
def test_links_lead_to_files_pages_and_sections_that_exist(name: str) -> None:
    folder = (paths.PROJECT_ROOT / name).parent
    for link in _links(name):
        _, address, fragment = link
        if slug := _slug(address):
            page = _page(slug)
            assert not fragment or f'id="{fragment}"' in page, (name, link)
        elif not address.startswith("https://"):
            file = (folder / address).resolve() if address else paths.PROJECT_ROOT / name
            assert file.exists(), (name, link)
            if fragment:
                document = file.relative_to(paths.PROJECT_ROOT).as_posix()
                assert fragment in _anchors(document), (name, link)
    used = set(re.findall(r"\]\[([^\[\]]+)\]", _flat(name)))
    defined = set(re.findall(r"^\[([^\]]+)\]: https://\S+$", _text(name), re.M))
    assert used == defined, (name, used, defined)


def test_a_link_to_a_page_carries_the_page_s_name() -> None:
    """The name is the page's in the navigation, but for the two pages on severity: there it is the
    heading, which says that one covers Spain and the other models Catalonia's crashes."""
    headings = {
        "severity": "Crash circumstances and fatal outcomes in Spain",
        "severity-models": "Catalan crash severity model",
    }
    for slug, heading in headings.items():
        printed = _plain(re.search(r"<h1[^>]*>(.+?)</h1>", _page(slug), re.S)[1])
        assert printed == heading, slug
    names = {slug: name for slug, name in ALL_PAGES} | headings
    linked = set()
    for document in DOCUMENTS:
        for text, address, fragment in _links(document):
            slug = _slug(address)
            if slug and slug != "index" and not fragment:
                assert text.lower().removesuffix(" page") == names[slug].lower(), (document, text)
                linked.add(slug)
    assert linked >= set(headings)
    _quotes(SEVERITY, f'"{headings["severity-models"]}" page (`severity-models.html`)')


# ----------------------------------------------------------- what the documents have in common


def test_the_readme_asks_the_questions_of_the_findings_in_their_order() -> None:
    asked = re.findall(r"^(\d+)\. \*\*(.+?)\*\*", _text(README), re.M | re.S)
    answered = re.findall(r"^## (\d+)\. (.+)$", _text(GENERATED), re.M)
    assert [(number, " ".join(question.split())) for number, question in asked] == answered
    assert len(asked) == 11


def test_rule_1_is_quoted_as_the_data_contract_states_it() -> None:
    rule = re.search(
        r"1\. (\*\*The data define the analysis\.\*\* .+? or a join\.)", _flat(CONTRACT)
    )
    assert rule is not None
    for name in (CONTRACT, README, METHODS):
        assert _flat(name).count(rule[1]) == 1, name


def test_the_distance_report_is_cited_as_the_one_exception_to_rule_1() -> None:
    straight, ratio = distance.REPORT_STRAIGHT_LINE_KM["driving"], distance.ROAD_RATIO["driving"]
    road = straight * ratio
    level = "{} km by road and {} km in a straight line (Taula 1, p. 10), give the ratio of {} that"
    checks = "(Taula 1; Gràfic 2, p. 18; p. 19; Taula 5, p. 26) only check the distance model"
    # Not every kilometre: tests/test_emef.py measures those held to a maximum speed.
    applied = (
        "It is a ratio of 2021 means applied to every edition. It sets the level of nearly every "
        "kilometre taken from the"
    )
    report = f"{distance.REPORT_2021_PRODUCER}, {distance.REPORT_2021_DATE}"
    for name in (README, CONTRACT, METHODS, DRIVER_AGE):
        _quotes(
            name,
            f"*{distance.REPORT_2021_TITLE}*, {report} ([PDF on omc.cat][emef-2021-report], "
            f"SHA-256 `{distance.REPORT_2021_SHA256}`)",
        )
        assert f"\n[emef-2021-report]: {distance.REPORT_2021_URL}\n" in _text(name), name
        _quotes(name, "The report is not archived here because its reuse rights are unresolved")
        _quotes(name, applied)
    for name in (README, CONTRACT, METHODS):
        _quotes(
            name, "**One exception to this rule**, the figures of the EMEF 2021 distance report."
        )
        _quotes(name, level, road, straight, ratio)
        _quotes(name, checks)
    says = partial(_quotes, DRIVER_AGE)
    says("whose figures are the one exception to rule 1 of the [data contract](DATA_CONTRACT.md)")
    says("with one typed input, the ratio of **{}**", ratio)
    says("{} km and {} km for the mean driving trip (Taula 1, p. 10)", straight, road)
    says("Gràfic 2, p. 18, the text of p. 19 and Taula 5, p. 26) only check the model")
    _quotes(
        DATA, "its reuse rights are unresolved, and its figures are the one exception to rule 1"
    )
    _quotes(
        SOURCES, "Its reuse rights are unresolved, so it is not kept here: its figures are the one"
    )

    says = partial(_quotes, "data.html", text=_plain(_page("data")))
    assert distance.REPORT_2021_URL in html.unescape(_page("data"))
    says(
        f"{distance.REPORT_2021_TITLE}, {report} (PDF on omc.cat, "
        f"SHA-256 {distance.REPORT_2021_SHA256})"
    )
    says("One set is an exception to rule 1 of the data contract")
    says("The report is not archived because its reuse rights are unresolved")
    says(applied)
    says(level, road, straight, ratio)
    says(checks)


def test_the_distance_report_s_figures_are_those_of_its_pages() -> None:
    """No file of the repository holds the report, so its figures are typed here once more: a slip
    in ``emef/distance.py`` cannot pass unseen, as two ages that stood in each other's place did.
    Nor does the manifest say that a file of the repository is the report."""
    # Taula 1, p. 10: mean kilometres of a trip in a straight line, and by road over straight line.
    straight = {"walking": 1.0, "cycling": 3.2, "driving": 8.9, "transit": 6.9, "all": 4.7}
    assert distance.REPORT_STRAIGHT_LINE_KM == straight
    ratios = {"walking": 1.32, "cycling": 1.41, "driving": 12.9 / 8.9, "transit": 1.50}
    assert distance.ROAD_RATIO == ratios
    # Gràfic 2, p. 18, the text of p. 19 and Taula 5, p. 26: road kilometres per person and day.
    assert distance.REPORT_DAILY_ROAD_KM == {"16-29": 29.2, "30-64": 29.7, "65+": 14.7, "all": 26.5}
    manifest = paths.MANIFEST.read_text(encoding="utf-8")
    assert distance.REPORT_2021_SHA256 not in manifest
    assert distance.REPORT_2021_URL not in manifest


def test_only_the_values_typed_from_documents_are_said_to_come_from_them() -> None:
    """The code types assumptions and settings too, such as a weekend day's driving against a
    working day's. No document gives them, so the sentences on documents must leave them out."""
    _quotes(CONTRACT, "The values typed from documents are of three kinds:")
    _quotes(
        README, "a few values typed in from cited documents and the assumptions of each analysis"
    )
    _quotes(README, "**Other values typed from documents** come from files archived in `data/raw`;")
    _quotes(
        METHODS, "The other values typed from documents come from files archived in `data/raw`,"
    )
    _quotes(
        "data.html",
        "The code also holds a few values typed from documents. Some are definitions",
        text=_plain(_page("data")),
    )
    for name in (CONTRACT, README, METHODS):
        _quotes(name, "They are choices of this study, not values from a document")
    # tests/test_emef.py reads the survey's two limits in the dictionary of every edition.
    _quotes(
        CONTRACT,
        "the EMEF's limits for publishing an estimate, {} sample observations to a cell and {}% of "
        "a table's cells, from the dictionary of every edition",
        publication.MIN_SAMPLE_OBSERVATIONS,
        100 * publication.MIN_VALID_CELL_SHARE,
    )
    for name in (README, METHODS):
        _quotes(name, "the EMEF's limits for publishing an estimate, from its dictionaries;")


def test_the_register_says_what_the_survey_s_2024_summary_checks() -> None:
    """Its licence allows no derived works, so the register says all it is used for. The checks are
    those of ``tests/test_emef.py``."""
    says = partial(_quotes, SOURCES)
    says(
        "against which the processing of the microdata, the 2019-2024 universes and the 2024 "
        "sample are checked. It gives four of the published distances the distance model is "
        "checked against; the others are the 2021 report's."
    )
    says(
        "It is kept unchanged, no table reproduces it, and this project takes from it only "
        "published figures against which the processing of the survey, its universes, its 2024 "
        "sample and the distance model are checked."
    )
    assert 1 + len(distance.REPORT_2024_DAILY_STRAIGHT_KM) == 4


def test_the_contract_gives_examples_of_the_levels_at_which_sources_meet() -> None:
    """Rule 3's levels are examples, because the tables use more than any list there would keep up
    with. What the microdata allow refers to the rule, not to the list."""
    _quotes(CONTRACT, "meet only at an aggregation level both really have, with the definitions")
    _quotes(CONTRACT, "with the definitions checked. Examples are Spain by month; Spain by year,")
    _quotes(
        CONTRACT, "aggregation to a level that rule 3 allows and comparison with other aggregates"
    )


def test_the_documents_name_the_bodies_whose_figures_the_rates_divide_by() -> None:
    sources = {name: set(entry.sources) for name, entry in TABLES.items()}
    assert sources["risk_index"] >= {"dgt", "ine", "cores"}
    assert sources["road_class_risk"] == {"dgt", "transportes"}
    assert sources["risk_licence_18_29"] == {"dgt", "ine"}
    _quotes(
        CONTRACT,
        "INE's residents, CORES's road fuel and the Ministry's measured traffic (deaths per "
        "resident, per tonne of fuel and per measured kilometre; licence holders per resident)",
    )
    surveys = {"emef", "crtm"}
    assert sources["risk_national_rates"] >= {"dgt", *surveys}
    assert sources["risk_barcelona_rates"] & surveys == {"emef"}
    _quotes(
        "sources.html",
        "for Spain, DGT's car kilometres shared out between the ages by two travel surveys; inside "
        "Barcelona, kilometres estimated from one of them",
        text=_plain(_page("sources")),
    )


def test_the_contract_names_the_comparisons_behind_the_kilometres_outside_working_days() -> None:
    """How much of DGT's car kilometres the survey accounts for, and the age mixes the ranges give
    the rest, meet other sources as aggregates too."""
    says = partial(_quotes, CONTRACT)
    says(
        "the EMEF's working-day kilometres, carried to Spain's residents, and DGT's car kilometres "
        "of the year (how much of that total they account for, `risk_coverage`)"
    )
    evidence = coverage.regional_evidence()
    movilia, *dgt = evidence[evidence.used_as_regional_factor].measure
    assert movilia.startswith("car or motorcycle trips per resident, week")
    assert "Spain over the province of Barcelona (MOVILIA 2006" in movilia
    assert len(dgt) == 2 and all(
        measure.startswith("car km per resident") and "over Catalonia (DGT" in measure
        for measure in dgt
    )
    says(
        "the trips by car or motorcycle per resident of Spain and of the province of Barcelona "
        "(MOVILIA 2006), and the car kilometres per resident of Spain and of Catalonia (DGT's, by "
        "the owner's community)"
    )
    mixes = {*coverage.NON_WORKING_MIXES, *coverage.REMAINDER_MIXES}
    assert {mix for mix in mixes if "MOVILIA" in mix} == {
        national.MOVILIA_WEEKEND,
        coverage.LONG_DISTANCE_MIX,
    }
    says(
        "the EMEF's kilometres by age and MOVILIA's counts by the traveller's age, of the trips by "
        "car or motorcycle on a weekend day against a working day (2006) and of the car journeys "
        "of over 50 km (2007). In the ranges alone, they give other age mixes"
    )


def test_the_scripts_are_listed_in_the_order_they_run() -> None:
    """The README's commands, the methodology page's steps and the list of scripts agree. The check
    that compares a rebuild with the committed copies writes nothing, so only the README and the
    list may name it: it comes after the figures and before the site."""
    reproduce = _text(README).split("\n## Reproduce\n")[1].split("\n## ")[0]
    commands = [
        " ".join(command.split())
        for block in re.findall(r"^```bash\n(.*?)^```", reproduce, re.M | re.S)
        for command in re.findall(r"^python scripts/([^#\n]+)", block, re.M)
    ]
    steps = re.findall(r"<li><code>python scripts/(.+?)</code>", _page("data"))
    assert [c for c in commands if not c.startswith("compare_reports.py")] == steps
    listed = re.findall(r"^- `(\w+\.py)", _text(SCRIPTS), re.M)
    assert sorted(listed) == sorted(p.name for p in (paths.PROJECT_ROOT / "scripts").glob("*.py"))
    *build, site = dict.fromkeys(step.split()[0] for step in steps)
    outside = ["fetch_ine.py", "fetch_edm.py", "build_fonts.py"]
    assert listed == [*build, "compare_reports.py", site, *outside]
    _quotes(SCRIPTS, "`fetch_ine.py`, `fetch_edm.py` and `build_fonts.py` stand outside the build")


def test_the_scripts_are_listed_with_the_steps_they_take() -> None:
    """The steps in a script's line are those its command line accepts, and ``--force`` is in the
    lines of the scripts that take it, which the methods say skip work that is already done."""
    lines = dict(re.findall(r"^- `(\w+\.py)([^`]*)`", _text(SCRIPTS), re.M))
    for name, line in lines.items():
        source = (paths.PROJECT_ROOT / "scripts" / name).read_text(encoding="utf-8")
        choices = re.search(r'"step", choices=\((.+?)\)', source)
        steps = re.search(r"^STEPS = \((.+?)\)", source, re.M)
        taken = choices[1].replace("*STEPS", steps[1] if steps else "") if choices else ""
        given = re.search(r"\{(.+?)\}", line)
        assert re.findall(r"\w+", taken) == (given[1].split(",") if given else []), name
        assert ("--force" in line) == ('"--force"' in source), name
    *first, last = (f"`{name}`" for name, line in lines.items() if "--force" in line)
    _quotes(METHODS, f"{', '.join(first)} and {last} skip work whose output already exists")


def test_the_documents_list_the_same_raw_files_for_the_site_build() -> None:
    # Besides the tables and the figures the build opens a few tracked raw files.
    read = {
        "the manifest",
        "DGT's dictionary",
        "the INE population files",
        "the toll-motorway series",
        "the date in the CORES workbook",
    }
    for name in (METHODS, REPORTS, SCRIPTS):
        listed = re.search(r"tracked raw files[^()]*\((the manifest, [^()]+)\)", _flat(name))
        assert listed, name
        named = listed.group(1).replace("code dictionary", "dictionary")
        assert set(re.split(r", | and ", named)) == read, name


def test_the_table_families_cover_the_committed_tables() -> None:
    """Every committed table has a script in the list of reports/README.md, every name of the list
    stands for a table, and the tables named for the yearly rates are those that
    scripts/exposure_risk.py, which writes the other ``risk_`` tables, does not write."""
    families = {
        re.search(r"`scripts/([\w.]+)", scripts)[1]: re.findall(r"`([a-z]\w*\*?)`", tables)
        for scripts, tables in re.findall(r"^\| (`scripts/[^|]+) \| (.+) \|$", _text(REPORTS), re.M)
    }
    written = {path.stem for path in paths.TABLES_DIR.glob("*.csv")}
    named: set[str] = set()
    for script, names in families.items():
        for name in names:
            pattern = re.compile(name.replace("*", ".*"))
            members = {table for table in written if pattern.fullmatch(table)}
            assert members, (script, name)
            named |= members
    assert named == written
    source = (paths.PROJECT_ROOT / "scripts" / "exposure_risk.py").read_text(encoding="utf-8")
    elsewhere = set(re.findall(r'"(risk_\w+)"', source))
    yearly = {name for name in families["analyse.py"] if name.startswith("risk_")}
    assert yearly == {table for table in written if table.startswith("risk_")} - elsewhere


def test_the_survey_s_publication_rule_is_quoted_with_its_two_limits() -> None:
    for name in (README, CONTRACT, DRIVER_AGE, REPORTS):
        _quotes(name, "{} sample observations", publication.MIN_SAMPLE_OBSERVATIONS)
        _quotes(name, "{}% of its cells", 100 * publication.MIN_VALID_CELL_SHARE)
    # A withheld cell keeps the count it rests on, which is not always of respondents.
    bands = _table("emef_band_validation")
    assert bands.suppressed.any() and bands.sample_trips[bands.suppressed].notna().all()
    for name in (README, REPORTS, SOURCES):
        _quotes(name, "with the count of sample observations it would rest on beside it")


# ------------------------------------------------------------------ files and years of the sources


def _catalan_file() -> pd.DataFrame:
    return _rows("cat_road_type_by_year", source="Servei Català de Trànsit")


def test_the_documents_give_the_years_of_the_files() -> None:
    crashes = _ends(paths.MICRODATA_YEARS)
    series = risk_trends.FIRST_YEAR, paths.SERIES_YEAR
    emef = _ends(paths.EMEF_YEARS)
    catalan = _ends(_catalan_file().year)
    *published, latest = sorted(paths.CENSUS_TABLE_YEARS)
    census = _ends({*paths.CENSUS_TABLE_YEARS, *paths.CENSUS_YEARS})

    says = partial(_quotes, METHODS)
    says("| DGT crash microdata | injury crash | {}-{} |", *crashes)
    says("| DGT yearbook series | year, month or province totals | {}-{} |", *series)
    says("| DGT yearly statistical tables | aggregate cells | {}-{} |", *_ends(paths.TABLE_YEARS))
    says("| licence holders by province, sex and age | {}-{} |", *census)
    says("| crash with a death or serious injury | {}-{} | Catalonia |", *catalan)
    says("| EMEF (Barcelona area) | respondent; trip | {}-{} |", *emef)
    says("| EDM2018 (Madrid region) | respondent; trip | {} |", edm2018.SURVEY_YEAR)

    says = partial(_quotes, README)
    says("crashes with a death or serious injury, {}-{} |", *catalan)
    says("mobility survey of the Barcelona area, {}-{};", *emef)
    says("Madrid household travel survey {};", edm2018.SURVEY_YEAR)

    says = partial(_quotes, CONTRACT)
    says("**DGT crash microdata, {}-{} (`dgt/microdata/`).**", *crashes)
    says("**Catalonia, {}-{} (`catalonia/`).**", *catalan)
    says("(EMEF: a working day in the Barcelona area, {}-{};", *emef)
    says("in the Community of Madrid, {})", edm2018.SURVEY_YEAR)
    says("the releases kept here ({}, {} and {})", *paths.KM_RELEASE_YEARS)
    _quotes(DRIVER_AGE, "**EMEF, {}-{}.**", *emef)

    says = partial(_quotes, DATA)
    says("crash microdata {}–{} (one row per crash with victims)", *crashes)
    says("yearbook historical series {}–{} (the {} edition", *series, paths.SERIES_YEAR)
    says(
        "statistical tables as {}–{} workbooks plus the {}–{} chapters",
        *_ends(paths.TABLE_WORKBOOK_YEARS),
        *_ends(paths.TABLE_CHAPTER_YEARS),
    )
    says("by class and by age (text extracts {}–{})", *_ends(paths.CENSUS_YEARS))
    says("published census tables {}–{} and {}", *_ends(published), latest)
    says("public-use microdata {}–{}: one trip file", *emef)
    says("| one DGT crash with victims, {}–{} |", *crashes)
    says("{}–{} harmonised across the editions", *emef)


def test_the_documents_say_what_the_census_tables_count_by_class_and_year_of_issue() -> None:
    """Up to 2020 a row of those tables is a combination of classes, and the rows add up to the
    drivers; from 2021 it is a class, and a driver stands in the row of each permit held."""
    permits = []
    for year in sorted(paths.CENSUS_TABLE_YEARS):
        table = pd.read_excel(paths.census_tables_raw_path(year), "P_6_1_1_8", header=None)
        counts = pd.to_numeric(table[table.columns[-1]], errors="coerce")
        total = table[0].astype(str).str.strip().str.lower().str.startswith("total")
        rows, drivers = counts[~total].sum(), counts[total].iloc[-1]
        assert rows == drivers or rows > 2 * drivers, year
        if rows > drivers:
            permits.append(year)
    assert permits == [year for year in paths.CENSUS_TABLE_YEARS if year >= permits[0]]
    _quotes(
        CONTRACT,
        "the tables' rows by class and year of issue, which from {} count a driver once for each "
        "permit held, are read in no year",
        permits[0],
    )
    _quotes(
        SOURCES,
        "They count drivers in their totals, by province and by age band, and permits only in the "
        "rows by class and year of issue from {} (`P_6_1_1_8`",
        permits[0],
    )
    # tests/test_exposure.py counts the drivers of the text file's classes against the tables.
    _quotes(CONTRACT, "each driver under one class, which is not the highest held; DGT's")
    _quotes(
        SOURCES, "under one class, so the file sums to the number of drivers. That class is not"
    )
    _quotes(SOURCES, "That class is not the highest the driver holds:")


def test_the_documents_name_the_files_as_the_manifest_does() -> None:
    manifest = pd.read_csv(paths.MANIFEST)
    extracts = WORDS[manifest.path.str.match("ine/|crtm/").sum()]
    for name in (README, CONTRACT, DATA):
        _quotes(name, f"apart from {extracts} extracts written by `scripts/fetch_ine.py`")
    in_barcelona = WORDS[manifest.path.str.match("barcelona/").sum()]
    _quotes(DATA, f"{in_barcelona} crash tables for 2025")

    crashes = manifest[manifest.path.str.match(r"dgt/microdata/accidentes_\d{4}\.xlsx")]
    published: dict[str, list[int]] = {}
    for path, address in zip(crashes.path, crashes.source_url, strict=True):
        year = path[-9:-5]
        name = address.rsplit("/", 1)[-1].replace(year, "<year>").replace(f"_{year[2:]}.", "_<yy>.")
        published.setdefault(name, []).append(int(year))
    *first, last = [
        f"`{name}` ({_span(years)})"
        if len(years) > 1
        else f"`{name.replace('<year>', str(years[0]))}`"
        for name, years in published.items()
    ]
    _quotes(SOURCES, f"Original names {', '.join(first)} and {last}")

    def downloads(kind: str) -> dict[int, str]:
        files = manifest[manifest.path.str.match(rf"emef/\d{{4}}/emef_\d{{4}}_{kind}\.csv")]
        return dict(zip(files.path.str[5:9].astype(int), files.downloaded_as, strict=True))

    def years(files: dict[int, str], mark: str) -> str:
        return _span(year for year, file in files.items() if mark in file)

    trips, persons = downloads("trips"), downloads("persons")
    assert sorted(trips) == sorted(persons) == list(paths.EMEF_YEARS)
    _quotes(
        SOURCES,
        f"(`Microdades_OMC_Despl_EMEF<year>.csv` for {years(trips, 'OMC_Despl')}; "
        f"`Microdades Ús públic_EMEF<year>_Desplaçaments.csv` for {years(trips, 'Desplaçaments')}, "
        f"{years(trips, ' (1)')}'s with ` (1)` before the extension)",
    )
    first = {year: file for year, file in persons.items() if "Opinió" not in file}
    assert all("_Indivi_" in file or "_Individus" in file for file in first.values())
    _quotes(
        SOURCES,
        f"(`..._Indivi_...` or `..._Individus.csv` for {_span(first)}, {years(persons, ' (1)')}'s "
        f"with ` (1)` before the extension; `..._Opinió.csv` for {years(persons, 'Opinió')})",
    )


# ------------------------------------------------------------------------ README.md


def test_the_readme_s_answers_agree_with_the_tables() -> None:
    says = partial(_quotes, README)
    both = _ends(_rows("validation", check="speed_report_scope").year)
    assert "{}-{}".format(*both) == _table("speed_severity_pooled").year.unique()[0]
    says("over {} to {}, the years that both DGT's speed report and its", *both)
    counts = _table("cat_vs_dgt_province_year")
    assert (counts.cat_crashes_fatal == counts.dgt_crashes_fatal_24h).all()
    says("in every province and year from {} to {}, the years both", *_ends(counts.year))
    deaths = _rows("longrun_segments", measure="count").sort_values("start")
    assert deaths.high.iloc[-2] < 0 and deaths.low.iloc[-1] < 0 < deaths.high.iloc[-1]
    # Outside the pandemic years no year since the last turning point has had fewer deaths.
    yearly = _table("risk_annual_panel").set_index("year").deaths_30d
    turn = int(deaths.start.iloc[-1])
    since = yearly.loc[turn + 1 :].drop(list(seasonality.PANDEMIC_YEARS))
    assert since.min() >= yearly[turn] > yearly[list(seasonality.PANDEMIC_YEARS)].max()
    says(
        "They fell steeply until {} and, outside the pandemic years, have not been lower since; a "
        "rise is not statistically clear.",
        turn,
    )
    assert set(_table("q8_points_pretrends").nsmallest(2, "delta_qaic").knot1) == {"2004-01-01"}
    says("the trends that fit it best place a fall of about as much in January 2004")
    checks = _table("validation")
    published = ~checks.check.isin(validate.CONSISTENCY_CHECKS)
    apart = validate.unequal_checks(checks)
    assert checks.passed.all() and len(apart) < 0.05 * published.sum()
    series = _rows("validation", check="series_road_users")
    short = series[series.expected != series.actual]
    assert short.note.str.contains(validate.LEFT_OUT_NOTE).all()
    says(
        "every check against totals and codes DGT publishes passes, nearly all exactly and the "
        "rest to within about {}%, and so does every check that its yearbook series adds up (but "
        "for some cyclists from {}) and its kilometre releases repeat one another",
        round(100 * apart.relative_gap.max()),
        int(short.year.min()),
    )
    says(f"the EMEF's {WORDS[len(exposure.CONTEMPORARY_YEARS)]} latest editions")
    revised, counted = risk_trends.DEATHS_30D_FACTORS_REVISED, risk_trends.DEATHS_30D_COUNTED_FROM
    says(
        "the years in which DGT revised its estimates of the deaths after the first 24 hours ({} "
        "and {}), and the year from which it has counted them ({}).",
        *revised,
        counted,
    )
    _quotes(
        METHODS,
        "the years in which DGT revised its estimates of the deaths after the first 24 hours, {} "
        "and {}, and the year from which it has counted them, {}.",
        *revised,
        counted,
    )
    _quotes(
        CONTRACT,
        "the years in which DGT revised the percentages of the people admitted to hospital by "
        "which it estimated them, {} and {}, from its yearbook of 2001, and the year from which it "
        "has counted them, {}, from annex II of its yearbook of 2014. The study takes the years, "
        "not the percentages.",
        *revised,
        counted,
    )
    for name in (README, METHODS, CONTRACT):
        assert "correction factor" not in (paths.PROJECT_ROOT / name).read_text(encoding="utf-8")


def test_the_readme_s_answers_without_a_number_agree_with_the_tables() -> None:
    """They say which group is highest, so each rests on the order of a table's rows."""
    says = partial(_quotes, README)
    per_km = _table("road_class_risk").pivot(
        index="year", columns="road_class", values="deaths_per_bn_km"
    )
    assert (per_km.conventional > 2 * per_km.motorway).all()
    says("Conventional roads, much more than motorways and dual carriageways (autovías).")
    # Three kinds of road are in neither rate: towns' streets, the networks' stretches through a
    # town, and the interurban roads of municipalities and of other bodies.
    says(
        "so it says nothing of urban streets, roads through towns (DGT's urban crossings) and roads "
        "run by municipalities or other bodies."
    )
    for _, months in _table("season_month_effects").groupby("exposure"):
        assert set(months.nlargest(3, "rate_ratio").month) == {7, 8, 9}
    says("In July, August and September, even per tonne of road fuel sold.")

    drivers = _table("risk_severity_and_licences").set_index("group")
    assert drivers.killed_per_1000_involved.idxmax() == "75+"
    says("Older car drivers are the most likely to die once in an injury crash (counted).")
    ranges = _rows("risk_national_ranges", measure="involved per km").set_index("group")
    assert list(ranges.index[ranges.range_min > 1]) == ["18-29", "30-44", "75+"]
    says("For drivers aged 30-44 and 75 and over that is only suggested")
    men = _row("drivers_sex_ratios", scope="car", band="18+", measure="deaths_per_million_licences")
    assert men.low > 1 and men.age_adjusted_low > 1
    says("Male car drivers die more often than female ones per car-licence holder.")

    fatal = _rows("q6_rates_2022", measure="fatal_involvement").set_index("group")
    assert fatal.per_billion_km.idxmax() == "motorcycle"
    assert fatal.per_billion_km["motorcycle"] > 5 * fatal.per_billion_km["car"]
    assert list(fatal.per_100k_vehicles.nlargest(2).index) == ["bus", "heavy_truck"]
    says("Per kilometre, motorcycles, far more often than cars, on DGT's modelled kilometres.")
    says("Per vehicle on the road, buses and heavy trucks.")

    severe = _table("cat_fatal_share").set_index(["dimension", "label"]).share
    assert severe["zone"].idxmax() == "interurban road"
    assert severe["unit type involved"].idxmax() == "heavy vehicle"
    assert severe["crash subtype"].idxmax() == "head-on collision"
    # On interurban roads only: on urban streets a head-on collision was less often fatal than the
    # other crashes.
    head_on = severe["head-on collision, by zone"]
    for zone, more_often in (("interurban road", True), ("urban street", False)):
        others = head_on[f"{zone}, other type of crash"]
        assert (head_on[f"{zone}, head-on collision"] > others) == more_often, zone
    says(
        "those on interurban roads, those involving a heavy vehicle and, on interurban roads, "
        "head-on collisions."
    )
    hurt = _rows("bcn_person_severity_share", outcome="serious or fatal injury")
    hurt = hurt.set_index(["dimension", "level"]).share
    users = hurt["road user"]
    assert users[["pedestrian", "motorcycle driver"]].min() > 10 * users["car driver"]
    assert hurt["age band"].idxmax() == "75+"
    says("Pedestrians and motorcyclists far more often than car drivers, and people aged 75 and")


# ------------------------------------------------------------------ docs/methodology.md


def test_the_methods_say_what_is_reconciled_with_dgt_s_totals() -> None:
    says = partial(_quotes, METHODS)
    checks = _table("validation")
    exact = checks[
        checks.check.isin(["row_count", "victim_total", "table_1_1_province", "table_3_1_month"])
    ]
    assert (exact.expected == exact.actual).all()
    people = {"deaths_30d", "hospitalised_30d", "non_hospitalised_30d", "victims_30d", "deaths_24h"}
    assert set(exact.unit[exact.check == "victim_total"]) == people
    says(
        "crashes, deaths, hospitalised and non-hospitalised people per year with the yearbook at "
        "30 days, and deaths also at 24 hours, exactly"
    )
    _quotes(SOURCES, "crashes, victims (30 days) and deaths (24 hours and 30 days), by month")
    provinces, months = (
        _ends(exact.year[exact.check == check])
        for check in ("table_1_1_province", "table_3_1_month")
    )
    assert provinces == months
    says("by province and by month with that year's tables, {}-{}, exactly", *provinces)
    # The three checks that pass within a tolerance, with how far apart their figures are.
    apart = validate.unequal_checks(checks)
    furthest = 100 * apart.groupby("check").relative_gap.max()
    vehicles_short = -apart[apart.check == "table_2_3_vehicles"].set_index("year").gap
    assert list(vehicles_short.index) == [2023, 2024]
    says(
        "the vehicles involved to within {}%: the microdata hold {} fewer than table 2.3 in 2023 "
        "and {} fewer in 2024 ({}% at most)",
        100 * validate.VEHICLE_TABLE_TOLERANCE,
        *vehicles_short,
        furthest["table_2_3_vehicles"],
    )
    says(
        "the {} and {} ones by age band with those years' tables, to within {}% of each band as "
        "long as a year's two totals are equal, as they are: the same drivers fall in slightly "
        "different bands, by at most {}% of one",
        *validate.CENSUS_AGE_CHECK_YEARS,
        100 * validate.CENSUS_AGE_TOLERANCE,
        furthest["census_age"],
    )
    says(
        "to within {}%, and {}% once the drivers of a vehicle of unknown type are left out. From "
        "2016 table 6.1 counts up to {}% fewer",
        100 * validate.INFRACTION_TABLE_TOLERANCE,
        100 * validate.INFRACTION_KNOWN_TOLERANCE,
        furthest["table_6_1_drivers"],
    )
    says("the study holds no release of DGT's {} estimates", 2023)
    drivers = apart[apart.check == "table_6_1_drivers"]
    assert drivers.year.min() == 2016 and (drivers.gap < 0).all()
    fewer = -drivers.groupby(drivers.unit.str.split(":").str[0]).gap.agg(["max", "min"])
    _quotes(
        SOURCES,
        "{} to {} fewer a year on interurban roads and {} to {} fewer in towns, at most {}%",
        *fewer.loc["interurban"],
        *fewer.loc["urban"],
        furthest["table_6_1_drivers"],
    )
    census = checks[checks.check == "census_age"].astype({"year": int})
    totals = census.groupby("year")[["expected", "actual"]].sum()
    assert (totals.expected == totals.actual).all()
    first, latest = validate.CENSUS_AGE_CHECK_YEARS
    _quotes(
        SOURCES,
        "In each year the two have the same number of drivers, {} in {} and {} in {}, but",
        totals.actual[first],
        first,
        totals.actual[latest],
        latest,
    )
    oldest = census[census.unit == "drivers:75+"].set_index("year")
    more = oldest.actual - oldest.expected
    assert (more == (census.actual - census.expected).groupby(census.year).max()).all()
    _quotes(
        SOURCES,
        "it has the largest number more at 75 and over, {} in {} ({}%) and {} in {} ({}%)",
        more[first],
        first,
        100 * more[first] / oldest.expected[first],
        more[latest],
        latest,
        100 * more[latest] / oldest.expected[latest],
    )
    tolerance = io_traffic.ROAD_TRAFFIC_SUM_TOLERANCE
    says("to within {} million vehicle-kilometres", tolerance)
    _quotes(SOURCES, "to within {} million vehicle-km", tolerance)


def test_the_methods_give_the_windows_of_the_long_run_and_the_seasons() -> None:
    says = partial(_quotes, METHODS)
    base, last = risk_trends.BASE_YEAR, paths.SERIES_YEAR
    segments = _table("longrun_segments").groupby("measure").start.min()
    assert set(segments.index) == {"count", "road_fuel"}
    says("is fitted to 30-day deaths, {}-{}, in two forms", segments["count"], base)
    says("the count with road fuel as offset (from {})", segments["road_fuel"])
    says("From {} each measure is projected from its last segment", base + 1)
    # One rule for a year beyond the horizon at which the ranges held before the pandemic, the one
    # the long-run page follows (tests/test_site.py).
    assert set(_table("longrun_series").held_horizon.dropna()) == {1}
    says(
        "Before the pandemic the ranges held one year ahead only, so beyond that a year outside its "
        "range is not called unusual, only given its distance from the trend,"
    )
    says("a year inside its range would be inside a wider one too.")
    says("Interurban deaths are fitted the same way from {}", risk_trends.KM_FIRST_YEAR)
    first, end = risk_trends.SCATTER_YEARS
    says("set against their own {}-{} trend continued", first, end)
    says(f"over every earlier stretch of {WORDS[end - first + 1]} years")
    # The deaths on the measured networks' urban crossings, in none of the rates, and what counting
    # them would add to the ratio of the two road types.
    roads = _table("road_class_risk").pivot(index="year", columns="road_class")
    crossings = roads.deaths_urban_crossings.conventional
    ratio = roads.deaths_per_bn_km.conventional / roads.deaths_per_bn_km.motorway
    counted = roads.deaths_per_bn_km_with_crossings
    raised = 100 * (counted.conventional / counted.motorway / ratio - 1)
    says(
        "are in none of the rates per measured kilometre: {} to {} a year on conventional roads in "
        "{}-{}.",
        crossings.min(),
        crossings.max(),
        *_ends(crossings.index),
    )
    says(
        "The Ministry does not say whether its kilometres include those stretches. If they do, "
        "counting the deaths would raise the ratio of conventional roads to motorways and dual "
        "carriageways by {}% to {}%",
        raised.min(),
        raised.max(),
    )
    assert max(seasonality.PROFILE_YEARS) == last
    says(
        "from {} to the last year of the yearbook series except the pandemic years {} and {} (with "
        f"the {{}} edition, {_span(seasonality.PROFILE_YEARS)})",
        seasonality.PROFILE_FIRST_YEAR,
        *seasonality.PANDEMIC_YEARS,
        last,
    )
    # tests/test_seasonality.py checks every row of the tables for it.
    says(
        "Their 95% intervals are for each month alone, and like the p-values use Student's t on "
        "the model's residual degrees of freedom;"
    )
    says("or pooling every year from {},", risk_trends.DEATHS_30D_COUNTED_FROM)
    says("with the same months of {}-{},", *_ends(seasonality.LOCKDOWN_BASELINE))


def test_the_methods_give_the_windows_of_the_points_licence() -> None:
    says = partial(_quotes, METHODS)
    licence = policy.INTERVENTIONS["points_licence"]
    says(f"a level change at {licence.date:%B %Y} and a slope change")
    says(f"fitted to {licence.pre_start:%B %Y} to {licence.post_end:%B %Y} with")
    says(f"fitted under {WORDS[len(policy.PRETREND_FORMS)]} forms of pre-trend")
    # How much wider the fits' intervals would be on Student's t, at the fewest degrees of freedom.
    chosen = _table("q8_points_pretrends").set_index("form")
    fewest = int((chosen.n_months - _table("q8_points_fit").groupby("form").size()).min())
    says(
        "the normal quantile (Student's t would make the intervals at most {}% wider)",
        (risk_trends.t_quantile(fewest) / policy.Z95 - 1) * 100,
    )
    starts = _table("q8_points_window_starts")
    assert tuple(starts.start_year) == policy.WINDOW_STARTS
    assert policy.WINDOW_STARTS[0] == risk_trends.FIRST_YEAR
    says(
        "in each January from {}, where the series begins, to {}, the last",
        *_ends(policy.WINDOW_STARTS),
    )
    (after,) = starts.post_months.unique()
    says("the {} months before a July and the {} after", policy.CALENDAR_PRE_MONTHS, after)
    # The licence's July has the largest step and July 2004 the largest fall over the months after.
    placebos = _rows("q8_points_calendar_placebo", design="weighted").set_index("year")
    assert placebos["rank"].idxmin() == placebos.level_change.idxmin() == licence.date.year
    assert placebos.mean_rank.idxmin() == placebos.mean_change.idxmin() == 2004
    assert licence.date.year - 2004 == 2
    says(
        "Its step is the largest of the Julys tried, but the largest fall over {} months follows "
        "July 2004, two years before the licence.",
        after,
    )


def test_the_methods_give_the_years_of_the_vehicles_and_of_the_factors() -> None:
    says = partial(_quotes, METHODS)
    km_year = vehicles.KM_YEAR
    periods = _table("q6_ratios_by_year").period
    counts = _ends(periods[periods.str.isdigit()].astype(int))
    says("`vehicles.py`). A {} cross-section.", km_year)
    says(f"for {WORDS[len(vehicles.RATE_GROUPS)]} groups: motorcycles, mopeds, cars,")
    says("every year from {} to {} set against the {} fleet and kilometres", *counts, km_year)
    says("across {}-{} on the {} kilometres", *counts, km_year)
    says(f"all motor-vehicle drivers, those of {driver_risk.MOTOR_SCOPE};")
    # Only among car drivers do the pooled years' ratios at 18 and over differ by more than chance
    # both crude and at equal age.
    adults = _rows("drivers_sex_ratios", measure=driver_risk.YEARLY_MEASURE, band="18+")
    p_values = adults.set_index("scope")[["homogeneity_p", "age_adjusted_homogeneity_p"]]
    assert (p_values.max(axis=1) < 0.05).to_dict() == {"motor": False, "car": True}
    says(
        "For car drivers aged {} and over, the ratio of involvement per licence holder differs "
        "between the pooled years by more than that, crude and at equal age, so it is given with "
        "the lowest and the highest year's",
        18,
    )
    # That range is narrower than the interval the vehicles' rule gives, whose ends are typed.
    car = adults.set_index("scope").loc["car"]
    ends = []
    for ratio, high, dispersion, years in (
        ("ratio", "high", "dispersion", "ratio"),
        ("ratio_age_adjusted", "age_adjusted_high", "age_adjusted_dispersion", "age_adjusted"),
    ):
        low, up = driver_risk.widened_interval(*car[[ratio, high, dispersion, "df"]].astype(float))
        assert 1 < low < car[f"{years}_lowest_year"] < car[f"{years}_highest_year"] < up
        ends += [low, up]
    says(
        f"That range describes the {WORDS[len(driver_risk.SEX_POOL_YEARS)]} years and is narrower "
        "than a 95% interval: one widened by their scatter, by the rule of the vehicles' ratios over several years below, runs from "
        "{} to {}, and from {} to {} at equal age.",
        *ends,
    )
    # A year's occupant deaths carry the factor, and no other row of the rates does.
    rates = _table("q6_rates_2022")
    assert (rates.dispersion.notna() == (rates.measure == "occupant_deaths")).all()
    says("(the `dispersion` of `q6_rates_{}.csv`)", km_year)
    says("Rates are per billion vehicle-kilometres, however many people the vehicles carried, with")
    says("exact Poisson intervals, widened for occupant deaths (below)")
    says(
        "The intervals of a year's occupant deaths by vehicle type (see the vehicles paragraph "
        "below) and of the ratio of deaths per kilometre between road types (`deaths_squared_sum` "
        "in `road_class_risk`) also allow for several deaths in one crash."
    )
    roads = _table("road_class_risk").dropna(subset="deaths_per_bn_km")
    assert (roads.deaths_squared_sum > roads.deaths).all()
    # The ranking per kilometre is that of the vehicles' figure, whose caption names its tests.
    says("per kilometre is read from a test of each pair of types, not from whether their")
    says("p-values of that exact test are corrected by Holm's method for every pair")
    says("The tests treat each vehicle as independent too")
    assert (
        "that take each vehicle as independent, corrected by Holm's method for the"
        in (read_captions()["v1_per_vehicle_vs_per_km"])
    )
    _quotes(
        CONTRACT,
        "hold the {} fleet and kilometres fixed for the crashes of every year from {}",
        km_year,
        counts[0],
    )
    speed = _rows("speed_severity_pooled", totals_source="pooled")
    says(f"Each road type's ratio pools {speed.year.unique()[0]};")
    says("Student's t on the dispersion's {} degrees of freedom", *speed.df.unique())
    says(f"roads over {_table('speed_time_of_week').years.unique()[0]}, shows how much")
    # The shortest run given a trend, and the runs whose trend has an interval that is read.
    trends = _table("factor_trends")
    assert trends.n_years.min() == factors.MIN_TREND_YEARS
    says(
        "the direction of each change stated within a run of "
        f"{WORDS[factors.MIN_TREND_YEARS]} years or more is checked against a trend fitted to every "
        "year of the run"
    )
    says("The trend's interval takes the years as independent, so it is read only where")
    says(
        "the correlation between neighbouring years' residuals is at most {} (`residual_lag1` in "
        "`factor_trends`), a limit that independent years exceed less than one time in twenty. So "
        "few years cannot show that they are independent.",
        factors.MAX_RESIDUAL_LAG1,
    )
    assert (trends.residual_lag1 > factors.MAX_RESIDUAL_LAG1).any()


def test_the_documents_say_how_dgt_counts_each_factor() -> None:
    """Officers judge every factor but alcohol, which DGT counts from the tests of crashes whose
    drivers were all tested. The register gives the definitions with their pages, and what DGT
    published after the speed report, as context only."""
    _quotes(
        README,
        "A recorded factor is a police judgement or, for DGT's alcohol counts, a test result, not "
        "a measured cause.",
    )
    _quotes(
        METHODS,
        "A recorded factor is a police judgement or, for alcohol, a positive test in a crash whose "
        "drivers were all tested, and how often factors are recorded varies by year and by "
        "severity, so these are associations open to recording bias.",
    )
    for name in DOCUMENTS:
        assert "recorded factors are judgements" not in _flat(name), name

    says = partial(_quotes, SOURCES)
    shares = _table("factor_shares")
    first, last = _ends(shares.year.unique())
    says(
        "`dgt_factor_velocidad_2023.pdf` covers {}-{} without Catalonia and the Basque Country",
        first,
        last,
    )
    # The regions have one name each in every document: their English one.
    for name in DOCUMENTS:
        assert not re.search("Cataluña|País Vasco|Pais Vasco", _flat(name)), name
    says(f"for {WORDS[shares.factor.nunique()]} of its five factors (`factor_shares.csv`)")
    says("without the fatality-index row of the three tables of totals")
    says("says what counts as an illegal manoeuvre; the report defines none of its other factors")
    says("They are cited for these definitions only: they are not archived and no figure from them")
    for factor in ("Speed", "Distraction", "Alcohol"):
        assert f"\n- **{factor}**: " in _text(SOURCES), factor
    says("**Alcohol**: every driver involved was tested and at least one tested positive.")
    says("The speed series stop in {} with that report.", last)
    says(f"DGT's annual reports for {last + 1} and {last + 2} give consolidated 30-day counts")
    says("so they extend neither the ratios nor the shares by kind of road")
    # Every report named has its address in the list below, and none is among the archived files.
    section = _text(SOURCES).partition("\n## Thematic report")[2].partition("\n## ")[0]
    archived = _text("data/raw/manifest.csv")
    for report in (
        "Las-principales-cifras-de-la-Siniestralidad-Vial-Espana-2018.pdf",
        "INF_TEMA_6_Distracciones_v6_FINAL.pdf",
        f"INF_ANUAL_{last + 1}_v4_FINAL.pdf",
        f"INF_ANUAL_{last + 2}_v2_FINAL.pdf",
        "INF_RAPIDO_2_Convencionales_v10_FINAL.pdf",
    ):
        assert section.count(f"/{report}>") == 1, report
        assert report not in archived, report


def test_the_methods_name_the_shares_that_carry_a_wilson_interval() -> None:
    """Every table with a Wilson interval is among those the bullet names, and the shares it says
    carry none have no interval column."""
    _quotes(
        METHODS,
        "A 95% Wilson interval goes with the fatal share in the crash explorer, the Catalan table "
        "of fatal shares by circumstance, the Barcelona tables of shares by group and by cause, the "
        "observed fatal shares that the Catalan severity model is checked against, and the table "
        "that sets the crashes that model describes beside all the file's (`sev_population`).",
    )
    _quotes(
        METHODS, "how often each factor is recorded, carry no interval; the trend of a factor's"
    )
    assert "population counts and carry no interval" not in _flat(METHODS)
    wilson = {
        name
        for name, entry in dictionary.TABLES.items()
        if any("Wilson" in text for text in entry.columns.values())
    }
    named = {
        "cat_fatal_share",
        "bcn_person_severity_share",
        "bcn_crash_severity_share",
        "bcn_cause_profiles",
        "sev_population",
    }
    # The others hold the shares observed in the crashes the model is scored on.
    assert named <= wilson and all(name.startswith("sev_") for name in wilson - named), wilson
    for name in ("factor_shares", "q9_infraction_shares"):
        assert not [c for c in _table(name).columns if c.endswith(("_low", "_high"))], name


def test_the_methods_give_the_rules_and_the_shares_of_the_kilometre_estimates() -> None:
    years = exposure.CONTEMPORARY_YEARS
    assert list(years) == sorted(paths.EMEF_YEARS)[-len(years) :]
    _quotes(METHODS, "the EMEF survey's (Barcelona area, {}-{}) and the Madrid", *_ends(years))
    _quotes(METHODS, "the Madrid survey's ({}), after splitting", edm2018.SURVEY_YEAR)
    _quotes(METHODS, "({}-{} carried to Spain)", *_ends(years))
    parts = _table("risk_coverage").set_index("component")
    settings = ["share_least_explained", "share_most_explained"]
    left, weekends = parts.loc["remainder (not explained)"], parts.loc["non-working days"]
    assert left[settings].idxmax() == settings[0]
    for name in (METHODS, DRIVER_AGE):
        _quotes(name, "from {} resamples of", national.MC_RESAMPLES)
        _quotes(name, f"at least {WORDS[MC_MARGIN]} such errors from 1")
        _quotes(
            name,
            "its largest share, {}% of DGT's car kilometres, and the weekends and public holidays "
            "{}%, against {}% at the setting that explains most",
            100 * left[settings[0]],
            *(100 * weekends[settings]),
            within=REBUILT,
        )
        _quotes(
            name,
            " weekend day or holiday is taken to carry {}% of a working day's driving at the first "
            "setting and {}% at the second",
            *(100 * ratio for ratio in national.NON_WORKING_RATIOS),
        )
    # The weekends' two shares are that assumption's: a working day's kilometres at the level of
    # driving per resident of each setting, times its ratio and the days.
    working, other = national.working_days()
    for setting, ratio, level in zip(
        settings, national.NON_WORKING_RATIOS, coverage.regional_factors(), strict=True
    ):
        assumed = parts.loc["working days", setting] / working * level * ratio * other
        assert weekends[setting] == pytest.approx(assumed, rel=REBUILT)


# The outcome these passages speak of is a death or a hospital admission within 24 hours.
SUCH = "of the crashes with such an outcome and {}% of the others"


def _by_outcome(part: str, whole: str) -> list[float]:
    """In per cent, how many of the crashes in ``whole`` are in ``part``, among those with the
    outcome and among the others: in the four Catalan provinces, then elsewhere."""
    sums = _table("q3_outcome_recording").groupby("catalan").sum(numeric_only=True)
    return [
        _percent(sums.loc[catalan, f"{crashes}_{part}"], sums.loc[catalan, f"{crashes}_{whole}"])
        for catalan in (True, False)
        for crashes in ("severe", "other")
    ]


def test_the_methods_and_the_sources_give_the_fields_filled_in_by_the_outcome() -> None:
    severe, other, severe_else, other_else = _by_outcome(
        "off_street_alignment_unknown", "off_street"
    )
    _, _, *rain = dry = _by_outcome("rain_dry", "rain")
    daylight = _by_outcome("dark_hours_daylight", "dark_hours")
    for name, is_dry, is_daylight in (
        (METHODS, "is coded dry", "is coded daylight"),
        (SOURCES, "is `1` (dry)", "is `1` (daylight)"),
    ):
        _quotes(
            name,
            "for {}% of the crashes without a death or a hospital admission within 24 hours and for "
            "{}% of those with one ({}% and {}% elsewhere)",
            other,
            severe,
            other_else,
            severe_else,
        )
        _quotes(
            name,
            f"{is_dry} for {{}}% {SUCH} ({{}}-{{}}% of both elsewhere)",
            *dry[:2],
            min(rain),
            max(rain),
        )
        _quotes(name, f"{is_daylight} for {{}}% {SUCH} ({{}}% and {{}}% elsewhere)", *daylight)

    severe, other, severe_else, other_else = _by_outcome("rain", "crashes")
    _quotes(
        METHODS,
        "Rain is {} times as common among those records' crashes with such an outcome as among the "
        "others, against {} in the rest of Spain",
        severe / other,
        severe_else / other_else,
    )
    places = _table("q3_outcome_recording").query("severe_rain >= 10").set_index("province_name")
    ratio = (places.severe_rain / places.severe_crashes) / (
        places.other_rain / places.other_crashes
    )
    catalan, others = ratio[places.catalan], ratio[~places.catalan]
    assert list(catalan.index[~catalan.between(others.min(), others.max())]) == ["Lleida"]
    assert len(catalan) == 4 and catalan.max() < others.median()
    _quotes(METHODS, "three of the four Catalan ones lie within the range of the others and Lleida")

    city = _rows("q3_crash_type_recording", place="Barcelona, municipality 08019")
    city = city.set_index("crash_type")
    unclassed, chain = (
        [_percent(city.loc[kind, n], city.loc[kind, f"{n}_crashes"]) for n in ("severe", "other")]
        for kind in ("other crash type", "rear-end or chain collision")
    )
    whose = "crashes with a death or a hospital admission within 24 hours and {}% of the others"
    _quotes(METHODS, f'("other crash type" is {{}}% of the {whose})', *unclassed)
    _quotes(
        SOURCES,
        f'"other" is {{}}% of their {whose}, and rear-end and chain collisions {{}}% and {{}}%',
        *unclassed,
        *chain,
    )


def test_the_methods_and_the_sources_give_the_city_years_left_unread() -> None:
    methods, sources = partial(_quotes, METHODS), partial(_quotes, SOURCES)
    cells = _table("q3_city_year_recording")
    tested = cells.p_holm.notna().sum()
    methods("({} fields of cells in {}-{},", tested, *_ends(paths.MICRODATA_YEARS))
    sources("for the {} fields of cells with as many crashes", tested)
    unread = cells[cells.not_read].drop_duplicates(["municipality", "year", "zone"])
    assert set(unread.zone) == {"street"}
    assert {field for field in cells.field[cells.not_read]} == set(features.CITY_YEAR_FIELDS) - {
        "alignment"
    }
    methods(
        f"finds {WORDS[len(unread)]} city-years whose records fill the junction, the lighting, the "
        "weather or the road surface in according to the outcome"
    )
    sources(f"in {WORDS[len(unread)]} city-years, each on the city's urban streets")
    crashes = (unread.severe_crashes + unread.other_crashes).sum()
    sources("every crash of the city's streets that year, {} in all,", crashes)

    def cell(city: str, year: int, field: str) -> tuple[pd.Series, float, float]:
        """The cell, and in per cent its unrecorded shares without and with the outcome."""
        row = _row("q3_city_year_recording", city=city, year=year, zone="street", field=field)
        return row, 100 * row.unrecorded_share_other, 100 * row.unrecorded_share_severe

    madrid, others, severe = cell("Madrid", 2019, "weather")
    assert not madrid.not_read
    methods(
        "for {}% of the crashes without such an outcome and {}% of the {} with one; p = {}, {} once "
        "corrected)",
        *(others, severe, madrid.severe_crashes, madrid.p_value, madrid.p_holm),
    )
    sources(
        "({}% of the {} without such an outcome, {}% of the {} with one, p = {}) but not once "
        "corrected ({})",
        *(others, madrid.other_crashes, severe, madrid.severe_crashes),
        *(madrid.p_value, madrid.p_holm),
    )
    malaga, others, severe = cell("Málaga", 2019, "surface")
    assert not malaga.not_read
    methods(
        "unrecorded for {}% and for {}% of the {} with one; p = {})",
        *(others, severe, malaga.severe_crashes, malaga.p_value),
    )
    sources(
        "({}% of the {} crashes without such an outcome unrecorded, {}% of the {} with one)",
        *(others, malaga.other_crashes, severe, malaga.severe_crashes),
    )
    _, others, severe = cell("Donostia/San Sebastián", 2023, "surface")
    sources(
        "is `9` for {}% of the crashes without such an outcome and {}% of those with one",
        *(others, severe),
    )

    fits = _table("q3_city_year_sensitivity")
    assert (fits[~fits.is_nuisance].ratio_as_recorded_to_model - 1).abs().max() < 0.01
    odds = _row(
        "q3_city_year_sensitivity", outcome="fatal", predictor="lighting", level="not specified"
    ).odds_ratio_as_recorded
    methods("has an odds ratio of a death of {};", odds, within=REBUILT)
    sources("whose odds ratio of a death is then {}", odds, within=REBUILT)


def test_the_methods_give_the_refits_without_madrid_city_s_first_years() -> None:
    refits = _rows("q3_regime_sensitivity", regime="madrid_city_2016_2018").set_index(
        ["predictor", "level", "outcome"]
    )
    zone = refits.loc[("zone", "urban motorway or dual carriageway", "fatal")]
    of_madrid = _percent(zone.crashes - zone.crashes_without, zone.crashes)
    _quotes(METHODS, "which hold {}% of all the crashes the regressions give that zone", of_madrid)
    _quotes(SOURCES, "{}% of the {} that the association analysis reads", of_madrid, zone.crashes)
    fatal, serious = (
        refits.loc[("weather", "not specified", outcome)] for outcome in ("fatal", "serious")
    )
    _quotes(
        METHODS,
        "{}% of whose crashes are Madrid city's of 2016-2018, moves",
        _percent(fatal.crashes - fatal.crashes_without, fatal.crashes),
    )
    _quotes(
        METHODS,
        "moves without those records from {} to {} for a death and from {} to {} for a death or a "
        "hospitalisation",
        *(fatal.odds_ratio, fatal.odds_ratio_without),
        *(serious.odds_ratio, serious.odds_ratio_without),
        within=REBUILT,
    )


def _one_vehicle() -> pd.DataFrame:
    """In per cent, the crashes with a pedestrian struck that have one vehicle, by province and
    year, with the detector's flag."""
    table = _table("dgt_audit_detectors")
    return table.assign(share=_percent(table.pedestrian_one_vehicle, table.pedestrian_crashes))


def test_the_documents_give_the_vehicle_counts_that_hold_the_pedestrians_struck() -> None:
    table = _one_vehicle()
    counted = table[table.pedestrians_among_vehicles]
    assert set(counted.province_name) == set(CATALAN_PROVINCES) and set(counted.year) == {2021}
    assert counted.share.max() < 50 < table.share.drop(counted.index).min()
    sums = table.groupby([table.province_name.isin(CATALAN_PROVINCES), "year"])[
        ["pedestrian_one_vehicle", "pedestrian_crashes"]
    ].sum()
    by_year = _percent(sums.pedestrian_one_vehicle, sums.pedestrian_crashes)
    catalan, elsewhere = by_year.loc[True].drop(2021), by_year.loc[False]
    one, struck = counted.pedestrian_one_vehicle.sum(), counted.pedestrian_crashes.sum()
    shares = "have one vehicle, against {}-{}% a year in their other years and {}-{}% in the rest"
    given = (one, struck, catalan.min(), catalan.max(), elsewhere.min(), elsewhere.max())
    _quotes(
        METHODS,
        "In 2021 they count the pedestrians struck among the vehicles: {} of their {} crashes with "
        f"a pedestrian struck {shares} of Spain",
        *given,
    )
    says = partial(_quotes, SOURCES)
    says(
        "provinces' records of 2021: {} of their {} crashes with a pedestrian struck "
        f"(`TIPO_ACCIDENTE = 7`) {shares} of Spain",
        *given,
    )
    others = table.drop(counted.index)
    lowest = others.loc[others.share.idxmin()]
    says(
        f"the next lowest share is {{}}%, {lowest.province_name} province's in {{}},",
        lowest.share,
        lowest.year,
    )
    there = others.province_name == lowest.province_name
    rest = others[~there]
    says(
        "where it is {}-{}% in every year, against {}% in the other provinces together",
        *(others.share[there].min(), others.share[there].max()),
        _percent(rest.pedestrian_one_vehicle.sum(), rest.pedestrian_crashes.sum()),
    )
    says("leaves the vehicle count of those {} crashes unread", struck)
    unread = _row("q3_recording_regime", predictor="vehicles", level="not read")
    assert unread.crashes == struck


@pytest.mark.skipif(
    not io_tables.staging_path("tables_units_by_type").exists(),
    reason="run `python scripts/ingest.py tables` first",
)
def test_the_sources_give_dgt_s_units_of_unknown_type() -> None:
    # DGT's own table 2.3 holds the pedestrians that the Catalan records of 2021 count among the
    # vehicles, so the check of the microdata's vehicles against it cannot see them.
    units = io_tables.read_table("tables_units_by_type")
    unknown = (
        units[
            units.unit_type.eq("Se desconoce") & units.metric.eq("crashes") & units.zone.eq("all")
        ]
        .set_index("year")
        .value
    )
    assert unknown.idxmax() == 2021
    _quotes(
        SOURCES,
        '("Se desconoce": {} in 2020, {} in 2021 and {} in 2022)',
        *unknown.loc[2020:2022],
    )


def test_the_documents_give_the_codings_of_single_cities_and_their_refits() -> None:
    table = _table("q3_city_junction_hour")
    says = partial(_quotes, SOURCES)
    jumps = table[table.junction_jump].set_index(["city", "year"])
    named = [
        *(("Madrid", 2017), ("Sevilla", 2017), ("Sevilla", 2018), ("Bilbao", 2017)),
        *(("Bilbao", 2021), ("Vitoria-Gasteiz", 2021), ("Donostia/San Sebastián", 2023)),
        *(("Terrassa", 2017), ("Terrassa", 2019)),
    ]
    assert set(jumps.index) == set(named)
    says(
        "outside Catalonia, Madrid's in 2017 ({}% to {}%), Sevilla's in 2017 ({}% to {}%) and 2018 "
        "({}% to {}%), Bilbao's in 2017 ({}% to {}%) and 2021 ({}% to {}%), Vitoria-Gasteiz's in "
        "2021 ({}% to {}%) and Donostia/San Sebastián's in 2023 ({}% to {}%); in Catalonia, "
        "Terrassa's in 2017 ({}% to {}%) and 2019 ({}% to {}%)",
        *(
            100 * share
            for key in named
            for share in (
                jumps.loc[key, "share_at_junction"] - jumps.loc[key, "junction_change"],
                jumps.loc[key, "share_at_junction"],
            )
        ),
    )
    says("changes by {} points or more from one year", 100 * features.JUNCTION_JUMP)
    says("at least {} crashes in both years", features.JUNCTION_JUMP_CRASHES)
    says("the change move at least {} crashes", features.JUNCTION_JUMP_MOVED)
    filled = table[table.hour_filled]
    years = {city: _span(rows.year) for city, rows in filled.groupby("city")}
    assert years == {
        "Bilbao": "2021-2024",
        "Getxo": "2021-2023",
        "Ceuta": "2020",
        "El Puerto de Santa María": "2020",
        "Terrassa": "2018",
    }
    says(
        "{} of the {} crashes at hour 0 in Bilbao's records of 2021-2024, Getxo's of 2021-2023, "
        "Ceuta's and El Puerto de Santa María's of 2020 and Terrassa's of 2018 are coded in "
        "daylight",
        *(filled.hour_zero_daylight.sum(), filled.hour_zero.sum()),
    )
    says(
        "at least {} crashes, and finds those that code at least five of them, and at least {}% of "
        "the year's, both at hour 0 and in daylight",
        *(features.CITY_YEAR_CRASHES, 100 * features.HOUR_FILLED_SHARE),
    )
    assert WORDS[features.HOUR_FILLED_CRASHES] == "five"

    def refit(regime: str, level: str) -> pd.DataFrame:
        rows = _rows("q3_regime_sensitivity", regime=regime, level=level).set_index("outcome")
        assert rows.within_full_interval.eq(True).all()
        return rows.loc[["fatal", "serious"], ["odds_ratio", "odds_ratio_without"]]

    regime = _rows("q3_regime_sensitivity", regime="low_junction_years").iloc[0]
    says("refitted without the {} crashes of the years in which", regime.n - regime.n_without)
    junction = refit("low_junction_years", "at a junction")
    night = refit("hour_zero_filled", "00-06")
    for name in (METHODS, SOURCES):
        _quotes(
            name,
            "the junction's odds ratio goes from {} to {} for a death and from {} to {} for a death "
            "or a hospitalisation",
            *junction.to_numpy().ravel(),
            within=REBUILT,
        )
    for column in night:
        _quotes(
            METHODS,
            "that of the hours from midnight to 06:59 stays at {} and at {}",
            *night[column],
            within=REBUILT,
        )
        says(
            "the odds ratio of those hours stays at {} for a death and at {} for a death or a "
            "hospitalisation",
            *night[column],
            within=REBUILT,
        )


def test_the_methods_define_the_levels_that_group_codes() -> None:
    def codes(predictor: str, level: str) -> list[int]:
        return sorted(
            int(code)
            for code, name in features.PREDICTORS[predictor]["map"].items()
            if name == level
        )

    assert codes("road", "other road") == [7, 8, *range(10, 15)]
    assert codes("surface", "wet") == [3]
    assert codes("surface", "other surface") == [2, *range(4, 9)]
    assert codes("lighting", "dark, no lighting") == [5, 6]
    methods = _flat(METHODS)
    assert (
        '"other road" is road types 7, 8 and 10-14 (service and slip roads, local tracks, enclosed '
        'areas, cycle paths and tracks, and "other"), "wet" is road surface 3 alone and "other '
        'surface" 2 and 4-8, "dark, no lighting" is lighting 5 and 6 (street lighting not lit, or '
        "none), and"
    ) in methods


def test_the_methods_give_the_two_rules_for_an_interval() -> None:
    from dgt_stats import models as regressions
    from dgt_stats.site import severity

    limits = [regressions.MIN_EFFECTIVE_DF, severity.FEW_EFFECTIVE_DF]
    _quotes(
        METHODS,
        "from fewer than {} provinces has an odds ratio and no interval",
        regressions.MIN_EVENT_PROVINCES,
    )
    methods = _flat(METHODS)
    assert f"fewer than {WORDS[limits[0]]} effective degrees of freedom" in methods
    # Every table of odds ratios with intervals gives the two figures beside each interval, and the
    # methods name it, or gives neither. The ratios are those of the intervals on fewer degrees of
    # freedom than the page's limit.
    given, others, ratios = set(), set(), []
    for path in sorted(paths.TABLES_DIR.glob("q3_*.csv")):
        table = _table(path.stem)
        for low in table:
            if "low" not in low or low.replace("low", "high") not in table:
                continue
            reading = low.partition("low")[2]
            rests_on, wider = f"effective_df{reading}", f"cr2_width_ratio{reading}"
            (given if rests_on in table else others).add(path.stem)
            assert (rests_on in table) == (wider in table), (path.stem, low)
            if rests_on in table:
                degrees = table[rests_on][table[low].notna()].dropna()
                assert (degrees >= limits[0]).all(), (path.stem, low)
                ratios.append(table[wider][degrees.index[degrees < limits[1]]])
    assert given and others and not given & others
    named = re.search(
        r"(\w+) tables give beside each interval its degrees of freedom \(`effective_df`\) and how "
        r"many times as wide one that allows for them would be \(`cr2_width_ratio`\): ([^.]+)\. The "
        r"other tables of odds ratios with intervals follow the same rules and give neither figure",
        methods,
    )
    assert named[1].lower() == WORDS[len(given)]
    assert sorted(re.findall(r"`(\w+)`", named[2])) == sorted(given)
    # By how much an interval on few degrees of freedom is probably too narrow.
    ratios = pd.concat(ratios)
    assert len(ratios) > 10
    shares = 1 - 1 / ratios
    assert 0.08 < shares.min() < 0.12 and 0.3 < shares.max() < 0.36
    assert (
        f"An interval on fewer than {WORDS[limits[1]]} is probably a tenth to a third too narrow, "
        "and the page and its notes say so beside each such odds ratio that they print."
    ) in methods


def test_the_methods_say_how_far_the_crash_type_settles_the_number_of_vehicles() -> None:
    one = _table("q3_one_vehicle_types")
    one = one[(one.outcome == "fatal") & (one.stratum == "all zones")].set_index("level")
    _quotes(
        METHODS,
        "{}% of the crashes in which a pedestrian was struck and {}% of the run-offs have one "
        "vehicle, against {}% of the side or front-side collisions",
        100 * one.share_one_vehicle["pedestrian struck"],
        100 * one.share_one_vehicle["run-off or overturn"],
        100 * one.share_one_vehicle_against["pedestrian struck"],
    )


# ------------------------------------------------------------ docs/DRIVER_AGE_EXPOSURE.md


def _lies_above_1(row: pd.Series) -> bool:
    """The three-error rule, for an interval's lower end."""
    return row.ratio_low - 1 >= MC_MARGIN * row.mc_se_low


def test_the_driver_age_method_gives_the_survey_s_years_and_limits() -> None:
    says = partial(_quotes, DRIVER_AGE)
    contemporary = exposure.CONTEMPORARY_YEARS
    years, editions = _ends(contemporary), WORDS[len(contemporary)]
    says(f"The estimates for Spain use the {editions} latest editions ({{}}-{{}}),", *years)
    says("on a working day (`emef_exposure_contemporary`, {}-{})", *years)
    says("the few recorded distances over {} km are taken as errors", edm2018.DISTANCE_LIMIT_KM)
    benchmark = _table("emef_employment_benchmark")
    census = benchmark[benchmark.source.str.startswith("census")]
    survey = benchmark[benchmark.source.str.startswith("EMEF")].set_index("year")
    assert survey.employed_share[list(contemporary)].min() > census.employed_share.item()
    says("are in work more often in {}-{} than the census counts for Catalonia", *years)
    bands = _table("emef_band_validation").set_index(["distance_band", "age4"])
    ages = bands.loc["all bands"].drop("16+")
    assert (ages.model_to_measured - 1).abs().max() < 0.05
    says("Each age group's distance is within a few per cent of the measured one")
    far = bands.loc[("over 100 km", "16+")]
    assert far.model_to_measured > 1.25 and 24 <= far.sample_trips <= 60
    says("that band holds a few dozen trips, so over all bands the model is a little high")
    reported = WORDS[len(_rows("emef_sensitivity", variant="distance"))]
    says(f"are tried in the ranges ({reported} of them are reported in `emef_sensitivity`)")


def test_the_driver_age_method_states_its_assumptions() -> None:
    says = partial(_quotes, DRIVER_AGE)
    assert exposure.MULTIMODAL_SHARE == 0.5
    says("Trips that combine driving with another vehicle count for half their distance in the")
    says("cannot be reached in their duration at {} km/h door to door", exposure.BAND_SPEED_LIMIT)
    says("no more than the duration allows at {} km/h door to door", exposure.UNBANDED_MAX_SPEED)
    unbanded = exposure.TRIP_VARIANTS.values()
    says(
        "a bound of {} or of {} km/h, durations capped at "
        f"{WORDS[int(max(v.get('max_minutes', 0) for v in unbanded)) // 60]} hours, no bound, and "
        "leaving the trips out",
        *sorted(v["max_speed"] for v in unbanded if "max_speed" in v),
    )
    assert [v["unbanded"] for v in unbanded if "unbanded" in v] == ["uncapped", "excluded"]
    says("bound road distance by a door-to-door speed, {} or {} km/h", *exposure.BOUNDED_SPEEDS)
    says(
        "Of the work trips that the survey counts but does not describe, {}% at the first setting "
        "and {}% at the second are taken to be trips as a car driver",
        *(100 * share for share in exposure.PROFESSIONAL_CAR_SHARES),
    )
    # MOVILIA's trips whose main mode is a car or motorcycle, in Spain on an average weekend day
    # and on an average working day.
    trips = {}
    for sheet, day in (("T61-1", "I. En día medio laborable"), ("T61-5", "V. En día medio de fin")):
        table = pd.read_excel(national.MOVILIA_PATH, sheet, header=None)
        labels = table[0].astype(str).str.strip()
        assert labels.str.startswith(day).any() and list(table[3][11:13]) == ["Coche", "o moto"]
        trips[sheet] = float(table[3][labels[labels == "Total"].index[0]])
    ratio = trips["T61-5"] / trips["T61-1"]
    says(
        "MOVILIA 2006's {} trips by car or motorcycle, drivers and passengers together, on an "
        "average weekend day for each one on a working day",
        ratio,
    )
    assert national.NON_WORKING_RATIOS[0] < ratio < national.NON_WORKING_RATIOS[1]


def test_the_driver_age_method_describes_the_transfer_to_spain() -> None:
    says = partial(_quotes, DRIVER_AGE)
    ranked = _table("risk_licence_18_29").dropna(subset="rank").sort_values("rank")
    assert set(ranked.name[:2]) == {"Barcelona", "Madrid"} and len(ranked) == 50 + 2
    says("of Spain's 50 provinces and two autonomous cities they have the lowest")
    change = 100 * _table("risk_km_crosscheck").set_index("year").car_mean_change
    says("Its mean per car is about {}% lower in 2024 than in 2023, a step that", -change[2024])
    says("and about {}% lower in 2025 than in 2024", -change[2025])
    fled = _table("risk_fled_drivers").set_index("band")
    young = 100 * fled.loc["0-13":"25-44"].sum(numeric_only=True)
    says(
        "in {}, {}% of them were under 45, against {}% of those involved",
        *fled.year.unique(),
        young.share_of_recorded_fled,
        young.share_of_recorded_involved,
    )
    parts = _table("risk_coverage").set_index("component")
    assert 0.45 < parts.loc["working days", "share_least_explained"] < 0.55
    says("its working days account for about half of DGT's car kilometres")
    months = parts.loc["months outside the fieldwork"]
    assert -0.02 < months.share_least_explained < months.share_most_explained < 0
    says("the months outside the fieldwork take a little off")
    per_holder = _table("risk_older_per_licence_holder").set_index("sex")
    men, women = per_holder.loc["male"], per_holder.loc["female"]
    assert 0.45 < men.ratio_per_dgt_holder < 0.55
    says("Madrid's men aged 75 and over drive about half as far as those aged 65-74")
    assert 90 <= women.drivers_75_plus <= 110 and women.ratio_low < 1 < women.ratio_high
    says("rests on about a hundred drivers aged 75 and over and its 95% interval includes 1")
    older = _table("risk_older_split")
    says(f"{WORDS[older.assumption.nunique() - 1].capitalize()} other splits are tried")
    # Equal kilometres per licence holder move driving from 65-74 to 75 and over, as their total is
    # fixed: the lowest of the splits' ratios at one is the highest at the other.
    for group, end in (("75+", "idxmin"), ("65-74", "idxmax")):
        ratios = older[older.group == group].pivot(
            index="profile", columns="assumption", values="ratio_to_45_64"
        )
        assert set(getattr(ratios, end)(axis=1)) == {national.EQUAL_SPLIT}
    says(
        "equal kilometres per licence holder at both ages give the lowest ratio at 75 and over and "
        "the highest at 65-74"
    )


def test_the_driver_age_method_says_where_the_two_surveys_disagree_most() -> None:
    says = partial(_quotes, DRIVER_AGE)
    shares = _table("risk_national_shares").pivot(
        index="group", columns="method", values="share_of_km"
    )
    barcelona_area, madrid = shares[national.BARCELONA_METHOD], shares[national.MADRID_METHOD]
    # Relative to the size of the share, at 65 and over; in points of share, at 30-44.
    assert (barcelona_area / madrid).map(math.log).abs().idxmax() == "65+"
    assert (barcelona_area - madrid).abs().idxmax() == "30-44"
    says(
        "the two disagree most, relative to the size of the share, at 65 and over ({}% of the "
        "kilometres against {}%), so the central estimate takes the average of the two shares",
        *(100 * float(survey["65+"]) for survey in (barcelona_area, madrid)),
    )


def test_the_driver_age_method_reads_men_against_women_at_every_age() -> None:
    says = partial(_quotes, DRIVER_AGE)
    table = _table("risk_sex_per_km_by_age")
    table = table[(table.measure == "involved per km") & (table.group != national.ADULT)]
    central = table[table.profile == national.CENTRAL_METHOD].set_index("group")
    assert list(central.index) == ["18-29", "30-44", "45-64", "65+"]
    assert central.ratio_low["18-29"] > 1 and (central.ratio_high[["30-44", "45-64"]] < 1).all()
    assert central.ratio_low["65+"] < 1 < central.ratio_high["65+"]
    assert ((central.range_low < 1) & (central.range_high > 1)).all()
    says(
        "By age, the central estimate puts men aged 18-29 above women per kilometre and men aged "
        "30-64 below them, and its interval at 65 and over includes 1. At every one of these ages "
        "the regional profiles lie on both sides of 1"
    )
    below = table[(table.group == "18-29") & (table.ratio_men_to_women < 1)]
    assert list(below.profile) == ["C: EMEF, Barcelona city"]
    says("(at 18-29, only Barcelona city's lies below it)")


def test_the_range_at_75_and_over_rests_on_the_profile_the_document_names() -> None:
    says = partial(_quotes, DRIVER_AGE)
    end = _row("risk_national_ranges", measure="involved per km", group="75+")
    assert end.range_min_from == (
        "Rest of the metropolitan area (AMB) alone; weekends and holidays: MOVILIA weekend trips; "
        "remainder: MOVILIA weekend trips; split at 75: equal km per licence holder"
    )
    says(
        "the profile of one part of the Barcelona area alone (the rest of the metropolitan area), "
        "MOVILIA's weekend trips as the age mix of both the weekends and holidays and the "
        "remainder, and equal kilometres per licence holder at 65-74 and 75 and over"
    )
    own = _row(
        "risk_national_rates", method="C: EMEF, rest of the metropolitan area (AMB)", group="65+"
    )
    assert end.range_min * own.involved_ratio_low / own.involved_ratio < 1 < end.range_min
    says(
        "own 95% sampling interval at 65 and over (`risk_national_rates`), the lower end would fall"
    )


def test_the_driver_age_method_describes_the_comparison_inside_barcelona() -> None:
    says = partial(_quotes, DRIVER_AGE)
    named = {
        0: "none",
        None: "the mean length of a trip inside the city",
        math.inf: "or the whole trip",
    }
    caps = ", ".join(named.get(cap) or f"{cap:g} km" for cap in barcelona.CROSSING_CAPS.values())
    says(f"up to a set number of kilometres: {caps} (`crossing_cap_km`)")

    pooled, alone = _table("risk_barcelona_rates"), _table("risk_barcelona_latest_survey")
    assert pooled.groupby("numerator").motive_not_recorded_share.mean().between(0.45, 0.65).all()
    says("the police record no motive for about half of the drivers")
    young = pooled[pooled.age4 == "18-29"].groupby("denominator").respondents_with_km
    assert (young.min() == young.max()).all()
    fewest, others = young.min()["internal trips only"], young.min().drop("internal trips only")
    assert others.nunique() == 1 and 4 * fewest < others.iloc[0]
    says(
        "at 18-29 the version that counts only trips inside the city rests on few respondents: "
        "{}, against {} in each of the others (`respondents_with_km`)",
        *(fewest, others.iloc[0]),
    )
    withheld = alone[alone.suppressed]
    assert withheld[["denominator", "age4"]].values.tolist() == [["internal trips only", "18-29"]]
    assert set(alone.survey_year) == {max(exposure.CONTEMPORARY_YEARS)}
    assert len(exposure.CONTEMPORARY_YEARS) == 3
    says(
        "with a third of the sample, the version that counts only trips inside the city rests at "
        "18-29 on too few respondents for the survey's rule, and its rate there is left empty"
    )
    older = pooled[pooled.age4 == "65+"]
    above = older[older.apply(_lies_above_1, axis=1)]
    assert above[["numerator", "denominator"]].values.tolist() == [
        ["on-duty drivers also left out", "crossing trips at most 10 km inside the city"]
    ]
    says(
        "except with on-duty drivers left out and at most 10 km of each crossing trip counted, "
        "where it lies above 1"
    )
    alone = alone[alone.age4 == "65+"].set_index("denominator")
    assert list(alone.index[alone.apply(_lies_above_1, axis=1)]) == ["crossing trips in full"]
    says(
        "at 65 and over the version that counts crossing trips in full has an interval above 1, "
        "while the other versions' intervals include 1 or reach it"
    )
    same = older[older.numerator == alone.numerator.iloc[0]].set_index("denominator")
    assert (alone.ratio_to_45_64 > same.ratio_to_45_64[alone.index]).all()
    says("that edition alone gives the older drivers a higher ratio than the three editions pooled")


# ------------------------------------------------------------------ docs/SEVERITY_MODEL.md

ALL = "all crashes in the file"
NAMED = "fitted (named owner network or not a conventional road)"
LEFT_OUT = "excluded: both"
INTERURBAN = "interurban roads"
CELL = "province and zone: "


def _population(
    name: str, zone: str = "all zones", province: str = "all", period: str = "all"
) -> pd.Series:
    return _row("sev_population", population=name, zone=zone, province=province, period=period)


HEAVY, RUN_OFF = ("users", "heavy_vehicle"), ("crash_type", "run_off_road")
HEAD_ON, STRUCK = ("crash_type", "head_on"), ("crash_type", "pedestrian_struck")
STREET, SLIPPERY = ("road", "urban_street"), ("surface", "slippery")
KEPT_BY_NAME = "kept, network read from the road's name"
WITH_RATIO = ["ratio", "ratio_low", "ratio_high"]


def _contrasts(base: str = "interurban") -> pd.DataFrame:
    """The contrasts from the reference crash, or from another base."""
    return _rows("sev_contrasts", base=base).set_index(["input", "level"])


def _under(variant: str, base: str = "interurban") -> pd.DataFrame:
    """The contrasts from the reference crash, or from another base, with one choice made
    otherwise."""
    return _rows("sev_sensitivity", variant=variant, base=base).set_index(["input", "level"])


def _averages() -> pd.Series:
    """The heavy vehicle's ratio averaged over the crashes, by variant."""
    rows = _rows("sev_sensitivity", base=severity_model.AVERAGE_BASE).set_index("variant")
    assert set(rows.level) == {"heavy_vehicle"} and rows.index.is_unique
    return rows.ratio


def test_the_severity_note_gives_its_crashes_and_those_left_out() -> None:
    says = partial(_quotes, SEVERITY)
    crashes, fitted, left_out = (_population(name) for name in (ALL, NAMED, LEFT_OUT))
    says(
        "with a death or serious injury, {}-{} ({} crashes, {} fatal)",
        *(*_ends(_catalan_file().year), crashes.crashes, crashes.fatal),
    )
    _quotes(SOURCES, "({} rows, the same date of last update)", crashes.crashes)
    says("describe {} crashes ({} fatal) on roads with a named", fitted.crashes, fitted.fatal)
    other, blank = (_population(f"excluded: owner {n}") for n in ("recorded as other", "blank"))
    says(
        "({} crashes, {}% fatal) or left blank ({} crashes, {}% fatal) are not used: {} crashes in",
        *(other.crashes, 100 * other.fatal_share),
        *(blank.crashes, 100 * blank.fatal_share),
        left_out.crashes,
    )
    says("The {} crashes with an outcome-dependent road-owner field", left_out.crashes)
    says(
        "With the {} crashes the overall fatal share would be {}% instead of {}%, and the "
        "interurban share {}% instead of {}%",
        left_out.crashes,
        *(
            100 * _population(name, zone).fatal_share
            for zone in ("all zones", INTERURBAN)
            for name in (ALL, NAMED)
        ),
    )
    roads = _table("sev_road_levels").groupby("road")[["crashes", "fatal"]].sum()
    owners = roads.loc[
        [f"conventional_{owner}" for owner in ("local", "provincial", "regional", "state")]
    ]
    shares = _percent(owners.fatal, owners.crashes)
    says(
        "fatal shares of {}-{}% (local {}%, provincial {}%, regional {}%, State {}%;",
        *(shares.min(), shares.max(), *shares),
    )

    early, late = "2010-2015", "2016-2023"
    parts = {
        period: [
            _percent(
                *(_population(name, INTERURBAN, place, period).crashes for name in (LEFT_OUT, ALL))
            )
            for place in CATALAN_PROVINCES
        ]
        for period in (early, late)
    }
    says(
        f"were {{}}-{{}}% of each province's interurban crashes in {early} and {{}}-{{}}% in {late}",
        *(min(parts[early]), max(parts[early]), min(parts[late]), max(parts[late])),
    )
    says(
        "lowers its interurban fatal share from {}% to {}%; elsewhere it raises the share, from "
        "{}% to {}% in Girona, {}% to {}% in Lleida and {}% to {}% in Tarragona",
        *(
            100 * _population(name, INTERURBAN, place, late).fatal_share
            for place in CATALAN_PROVINCES
            for name in (ALL, NAMED)
        ),
    )


def test_the_severity_note_gives_the_deaths_after_the_first_day() -> None:
    says = partial(_quotes, SEVERITY)
    late = _table("cat_dgt_late_deaths").set_index("level")
    late = late.loc[["interurban road", "urban street", "pedestrian struck"]]
    says(
        "{}% of interurban crashes with a death within 30 days had one within 24 hours, against "
        "{}% on urban streets and {}% of crashes in which a pedestrian was struck",
        *(100 * late.share_fatal_within_24h),
    )
    # From the counts: the table's shares are already rounded, and rounding one again can print
    # another digit (1,236 of 5,709 is 21.65003%, 0.2165 in the table).
    severe = late.crashes_fatal_or_serious_24h
    day, month = 100 * late.of_which_fatal_24h / severe, 100 * late.of_which_fatal_30d / severe
    says(
        "is {} times the urban-street share counting deaths within 24 hours and {} times counting",
        *(shares.iloc[0] / shares.iloc[1] for shares in (day, month)),
    )
    says(
        "from {}% to {}% on urban streets and from {}% to {}% for crashes in which a pedestrian was "
        "struck (by about a third), against {}% to {}% on interurban roads (by about a tenth)",
        *(shares.iloc[level] for level in (1, 2, 0) for shares in (day, month)),
    )
    rise = month - day
    says("the rise is {} on urban streets and {} on interurban roads", rise.iloc[1], rise.iloc[0])


def test_the_severity_note_gives_the_other_choices_and_the_road_coding() -> None:
    says = partial(_quotes, SEVERITY, within=REBUILT)
    lorry = _rows("sev_sensitivity", base="interurban", input="users", level="heavy_vehicle")
    lorry = lorry.set_index("variant")
    lorry = lorry.assign(base=100 * lorry.base_probability, share=100 * lorry.probability)
    published = lorry.loc["published"]
    by_name = lorry.loc[KEPT_BY_NAME]
    says(
        "would put the reference crash at {}% instead of {}% and the same crash with a heavy "
        "vehicle at {}% instead of {}%, a ratio of {} instead of {}",
        *(by_name.base, published.base, by_name.share, published.share),
        *(by_name.ratio, published.ratio),
    )
    rest = lorry[lorry.index.str.contains("kept,")].drop(by_name.name)
    assert len(rest) == 3
    says(
        "the reference crash lies between {}% and {}% and the ratio between {} and {}",
        *(rest.base.min(), rest.base.max(), rest.ratio.min(), rest.ratio.max()),
    )
    # The contrasts that leave their intervals, below or above, when those crashes are kept: the
    # same whichever network they are put on, and others with only one of the two groups kept.
    contrasts = _contrasts()
    kept = {way: _under(way).ratio for way in severity_model.LEFT_OUT_HANDLINGS}
    by_road_name, regional, only_blank, only_other = kept
    assert by_road_name == KEPT_BY_NAME
    provinces = {("province", name) for name in CATALAN_PROVINCES[1:]}
    dark = {("lighting", light) for light in severity_model.LIGHTING} - {
        ("lighting", light) for light in ("day", "overcast")
    }
    fast = {("speed_limit", limit) for limit in ("80_90", "100_120")}
    late = {("hour", band) for band in ("18-21", "22-23", "00-05")}
    unlit, girona = ("lighting", "night_unlit"), ("province", "Girona")
    expected = {
        by_road_name: (provinces | {RUN_OFF}, set()),
        regional: (provinces | {RUN_OFF}, set()),
        only_blank: (provinces | dark | fast, late),
        only_other: (set(), {unlit}),
    }

    def leaving(ratios: pd.Series, give: float) -> tuple[set, set]:
        """The rows below their intervals and those above, with the ends drawn in by ``give``."""
        rows = contrasts.loc[ratios.index]
        below = ratios < rows.ratio_low * (1 + give)
        above = ratios > rows.ratio_high * (1 - give)
        return set(ratios.index[below]), set(ratios.index[above])

    for way, ratios in kept.items():
        # One ratio lies at an end of its interval, as close as a rebuilt table may move it.
        sides = zip(leaving(ratios, -REBUILT), expected[way], leaving(ratios, REBUILT))
        assert all(clearly <= named <= nearly for clearly, named, nearly in sides), way
    says(
        "With all of them kept, by either network rule, two sets of contrasts fall below their "
        "intervals: the ratio of a car running off the road, {} ({}-{}) as published, is {} or {}, "
        "and the provinces' ratios to Barcelona fall too",
        *contrasts.loc[RUN_OFF, WITH_RATIO],
        *(kept[way][RUN_OFF] for way in (by_road_name, regional)),
    )
    for way in (by_road_name, regional):
        says(
            "Girona's from {} ({}-{}) to {}.",
            *(*contrasts.loc[girona, WITH_RATIO], kept[way][girona]),
        )
    says(
        "With only the blank owners kept, the provinces' ratios do so as well, with those of dawn "
        "or dusk, of night however lit and of posted limits of 80 km/h or more, while those of the "
        "hours from 18:00 to 05:59 rise above theirs."
    )
    says(
        'With only the owners recorded as "other" kept, the ratio of an unlit night alone leaves '
        "its interval, from {} ({}-{}) to {}.",
        *(*contrasts.loc[unlit, WITH_RATIO], kept[only_other][unlit]),
    )

    averages = _averages()
    together = "with a term for a heavy vehicle together with a vulnerable road user"
    says(
        "the averaged heavy-vehicle ratio would be {} instead of {}, and the reference crash's {} "
        "instead of {}",
        *(averages[together], averages["published"]),
        *(lorry.ratio[together], published.ratio),
    )
    other = "the other specification at its own best penalty"
    common = lorry.loc[other]
    says(
        "puts the reference crash at {}% and the same crash with a heavy vehicle at {}% (ratio {})",
        *(common.base, common.share, common.ratio),
    )
    row = contrasts.loc[HEAVY]
    ends = [
        100 * row[f"{share}_{end}"]
        for share in ("base_probability", "probability")
        for end in ("low", "high")
    ]
    assert common.base < ends[0] and common.share < ends[2]
    says("both shares lie below their intervals, {}-{}% and {}-{}%.", *ends)
    # Under it, two of the worked examples leave their intervals.
    examples = list(severity_model.WORKED_EXAMPLES)
    ratios, rows = _under(other).ratio[examples], contrasts.loc[examples]
    outside = ratios[(ratios < rows.ratio_low) | (ratios > rows.ratio_high)]
    limit = ("speed_limit", "40_50")
    assert set(outside.index) == {STREET, limit}
    says(
        "It puts two worked examples' ratios outside theirs: an urban street at {} times the "
        "reference's share instead of {}, and a posted limit of 40-50 km/h at {} times instead of "
        "{}",
        *(value for row in (STREET, limit) for value in (ratios[row], contrasts.ratio[row])),
    )

    crashes = _table("sev_road_levels").set_index(["road", "year"]).crashes
    roads = [crashes[road] for road in ("motorway", "dual_carriageway")]
    says(
        "{} of the {} at the motorway level and {} of the {} at the dual-carriageway level are from "
        "2013-2015, and the test years 2016-2023 hold only {} and {}",
        *(count for road in roads for count in (road.loc[2013:2015].sum(), road.sum())),
        *(road.loc[2016:2023].sum() for road in roads),
    )
    assert examples == [(name, level) for name, level, _ in models.EXAMPLES]
    recoded = _table("sev_road_coding").set_index(["input", "level"]).loc[examples]
    moves = recoded.ratio - _contrasts().ratio[examples]
    says(
        "ratios move by at most {} and the reference crash's fatal share from {}% to {}%",
        *(moves.abs().max(), published.base, 100 * recoded.base_probability.iloc[0]),
    )


def test_the_severity_note_gives_the_choices_made_on_data() -> None:
    says = partial(_quotes, SEVERITY, within=REBUILT)
    chosen = _row("sev_choices", fit="published model")
    says(f"fitted on {chosen.train_years} and scored on {chosen.validation_years}")
    assert chosen.specification == "by_zone" and chosen.through_town == "average"
    says(
        "a log loss of {} against {} for common ones, and on the {} crashes on roads through towns "
        "the provincial average scored {} against {} for the model",
        *(chosen.validation_log_loss_by_zone, chosen.validation_log_loss_common),
        chosen.through_town_validation_crashes,
        *(chosen.through_town_log_loss_average, chosen.through_town_log_loss_model),
    )
    for choice in ("specification", "through_town"):
        assert chosen[f"{choice}_margin_low"] < 0 < chosen[f"{choice}_margin_high"], choice
    assert chosen.provinces and chosen.provinces_margin_low > 0
    says(
        "Province intercepts ({} against {}) won by more than chance",
        chosen.validation_log_loss_with_provinces,
        chosen.validation_log_loss_without_provinces,
    )
    additive = _table("sev_additivity").set_index(["zone", "vulnerable_user", "units"])
    additive = additive.sort_index()
    riders = additive.loc[("urban", True, "any")]
    collisions = additive.loc[("urban", False, "two or more")]
    withs, withouts = "share_with_heavy_vehicle", "share_without_heavy_vehicle"
    says(
        "{}% of crashes with a truck or bus were fatal against {}% without one, while in crashes "
        "of two or more vehicles with no such road user the shares were {}% ({}-{}%) and {}% "
        "({}-{}%), a difference within chance",
        *(100 * riders[[withs, withouts]]),
        *(
            100 * collisions[f"{share}{end}"]
            for share in (withs, withouts)
            for end in ("", "_low", "_high")
        ),
    )
    assert riders.ratio_low > 1 and collisions.ratio_low < 1 < collisions.ratio_high
    interurban = additive.loc[("interurban", True, "any")]
    assert riders.p_value < 0.001
    says(
        "(likelihood-ratio statistic {} on 1 degree of freedom, p < 0.001) and less clearly on "
        "interurban roads ({}, p = {};",
        riders.likelihood_ratio,
        *interurban[["likelihood_ratio", "p_value"]],
    )


def test_the_severity_note_gives_the_contrasts() -> None:
    says = partial(_quotes, SEVERITY, within=REBUILT)
    says(
        "Intervals come from {} refits on crashes resampled with replacement ({} for each period",
        *(severity_model.N_BOOTSTRAP, severity_model.N_BOOTSTRAP_STABILITY),
    )
    # The heavy vehicle, averaged over the crashes: the headline and its range over the variants and
    # the refits on the two periods.
    average = _contrasts(severity_model.AVERAGE_BASE).loc[HEAVY]
    stability = _table("sev_stability").set_index(["base", "input", "level", "subset"]).sort_index()
    periods = ["2010-2016", "2017-2023"]
    refits = stability.loc[(severity_model.AVERAGE_BASE, *HEAVY)].loc[periods].ratio
    every = pd.concat([_averages(), refits])
    says(
        "the estimated fatal share with one involved is {} times that without one (95% interval "
        "{}-{}), and between {} and {} times in the variants of `sev_sensitivity` and the refits on "
        "2010-2016 and on 2017-2023",
        *(*average[WITH_RATIO], every.min(), every.max()),
    )
    urban, interurban, town = (
        _contrasts(severity_model.AVERAGE_ZONE_BASES[zone]).loc[HEAVY, WITH_RATIO]
        for zone in ("urban", "interurban", "through_town")
    )
    says(
        "By kind of road it is {} ({}-{}) on urban streets, {} ({}-{}) on interurban roads and {} "
        "({}-{}) on roads through towns",
        *(*urban, *interurban, *town),
    )
    assert "largest increase of any" not in _flat(SEVERITY)

    contrasts, urban = _contrasts(), _contrasts("urban")
    examples = contrasts.loc[list(severity_model.WORKED_EXAMPLES)]
    says(
        "with the reference crash's lighting and time of day (on a row that changes one of these, "
        "with the other): at least {} for every worked example on the site",
        examples.crashes_like_scenario.min(),
    )
    # The interval that the penalty keeps narrow, although only a handful of crashes had the level.
    thin = urban.loc[("speed_limit", "100_120")]
    assert thin.crashes_with_level < 30 < examples.crashes_with_level.min()
    says(
        "a posted limit of 100-120 km/h on an urban street, which {} of the fitted crashes had, has "
        "a ratio of {} ({}-{})",
        *(thin.crashes_with_level, *thin[WITH_RATIO]),
    )
    says(
        "the rows for dawn or dusk, for night and for 22:00-05:59 pair conditions that do not occur "
        "together"
    )
    says(
        "finds no clear difference within a junction ({}, {}-{}) or for a head-on collision ({}, "
        "{}-{}), and a higher share at a posted limit of 40-50 km/h than where the generic limit "
        "applied ({}, {}-{})",
        *(
            value
            for row in (("junction", "junction"), HEAD_ON, ("speed_limit", "40_50"))
            for value in urban.loc[row, WITH_RATIO]
        ),
    )
    # Clear of 1 in one period only, and the one contrast clear of 1 on opposite sides.
    by_period = {
        row: [stability.loc[("interurban", *row, period), WITH_RATIO] for period in periods]
        for row in contrasts.index
    }
    sides = {
        row: [1 if low > 1 else -1 if high < 1 else 0 for _, low, high in refits]
        for row, refits in by_period.items()
    }
    assert sides[RUN_OFF] == [0, 1]
    assert [row for row, (first, then) in sides.items() if first * then < 0] == [SLIPPERY]
    says(
        "running off the road among them ({}, {}-{}, then {}, {}-{}), and one, a slippery, "
        "flooded, icy or snowy surface, is clear of 1 on opposite sides: {} ({}-{}), then {} "
        "({}-{}).",
        *(value for row in (RUN_OFF, SLIPPERY) for refit in by_period[row] for value in refit),
    )
    assert "do not keep their direction" not in _flat(SEVERITY)


def test_the_severity_note_sets_the_reference_crash_beside_the_records() -> None:
    from dgt_stats.metrics import share_ratio

    says = partial(_quotes, SEVERITY, within=REBUILT)
    nearest = _table("sev_nearest_crashes").set_index(["input", "level"])
    reference, street = nearest.loc[("reference", "reference")], nearest.loc[STREET]
    share = ["fatal_share", "fatal_share_low", "fatal_share_high", "model_mean"]
    says(
        "of the {} recorded collisions like it (front-side, of two cars or vans, between junctions "
        "on an interurban road, whatever the other circumstances), {}% were fatal ({}-{}%), "
        "against a mean estimate of {}% for the same crashes",
        *(reference.crashes, *(100 * reference[share])),
    )
    # The mean lies outside the recorded interval in those two rows, and in no other.
    low, high = nearest.fatal_share_low, nearest.fatal_share_high
    outside = nearest.index[(nearest.model_mean < low) | (nearest.model_mean > high)]
    assert list(outside) == [("reference", "reference"), STREET]
    # Each worked example's ratio beside that of the recorded shares: above it but in one row.
    contrasts, examples = _contrasts(), list(severity_model.WORKED_EXAMPLES)
    recorded = {
        example: share_ratio(
            *nearest.loc[example, ["fatal", "crashes"]], *reference[["fatal", "crashes"]]
        )
        for example in examples
    }
    above = [example for example in examples if contrasts.ratio[example] > recorded[example][0]]
    assert set(examples) - set(above) == {STREET}
    says(
        f"for {WORDS[len(above)]} of the {WORDS[len(examples)]} worked examples the ratio lies "
        "above that of the recorded shares. The urban street's lies below: the model puts that "
        "crash too low by a larger factor, at {}% on average against {}% of {} recorded ({}-{}%), "
        "and its ratio is {}, against {} ({}-{}) from the recorded shares, a gap within chance.",
        *(100 * street.model_mean, 100 * street.fatal_share, street.crashes),
        *(100 * street[["fatal_share_low", "fatal_share_high"]]),
        *(contrasts.ratio[STREET], *recorded[STREET]),
    )
    assert street.model_mean / street.fatal_share < reference.model_mean / reference.fatal_share
    assert recorded[STREET][1] < contrasts.ratio[STREET]

    raised = [HEAD_ON, RUN_OFF, STRUCK]
    cars, vehicles = (
        _under(variant).ratio
        for variant in (
            severity_model.WITH_FRONT_SIDE_CARS,
            severity_model.WITH_FRONT_SIDE_VEHICLES,
        )
    )
    says(
        "From the reference crash a heavy vehicle's ratio is {} ({}-{})",
        *contrasts.loc[HEAVY, WITH_RATIO],
    )
    without = contrasts.ratio[raised]
    says("a pedestrian struck lie between {} and {}", without.min(), without.max())
    with_terms, averages = pd.concat([cars[raised], vehicles[raised]]), _averages()
    says(
        "five of the seven worked examples' ratios would fall below their intervals: the heavy "
        "vehicle's to {} or {}, those three to between {} and {} and the urban street's to {}. The "
        "averaged heavy-vehicle ratio would be {} or {}",
        *(cars[HEAVY], vehicles[HEAVY], with_terms.min(), with_terms.max(), cars[STREET]),
        *(
            averages[variant]
            for variant in (
                severity_model.WITH_FRONT_SIDE_CARS,
                severity_model.WITH_FRONT_SIDE_VEHICLES,
            )
        ),
    )
    for ratios in (cars, vehicles):
        ends = contrasts.loc[examples]
        assert set(ends.index[ratios[examples] < ends.ratio_low]) == {HEAVY, *raised, STREET}
        assert not (ratios[examples] > ends.ratio_high).any()
    assert f"{cars[STREET]:.2f}" == f"{vehicles[STREET]:.2f}"
    shares = [
        100 * _under(variant).base_probability.iloc[0]
        for variant in (
            severity_model.WITH_FRONT_SIDE_CARS,
            severity_model.WITH_FRONT_SIDE_VEHICLES,
            "published",
        )
    ]
    # What the terms cover: test_the_added_terms_pick_out_the_crashes_they_name reads the code.
    says(
        "one for front-side collisions of two cars or vans; the other for those of two vehicles "
        "with no pedestrian, cyclist, moped or motorcycle, with a further term for a heavy vehicle "
        "among them. With them the reference crash's fatal share would be {}% or {}% instead of "
        "{}%",
        *shares,
    )


def test_the_documents_give_how_the_catalan_file_codes_surfaces_lighting_and_missing_values():
    from scipy import stats

    says = partial(_quotes, SEVERITY, within=REBUILT)
    coding = _table("sev_condition_coding").set_index(["check", "year"])
    rain, night, city = (
        coding.loc[check]
        for check in (
            severity_model.RAIN_CODED_DRY,
            severity_model.NIGHT_CODED_DAY,
            severity_model.CITY_CODED_POOR,
        )
    )
    before, since, dark = rain.loc[:2011].sum(), rain.loc[2012:].sum(), night.sum()
    turned, settled = city.loc[2017], city.loc[2018:].sum()
    assert city.loc[:2016].crashes_coded_so.sum() == 0
    assert settled.crashes - settled.crashes_coded_so == 1
    # The document on the sources gives the same counts beside the file's road types.
    for name in (SEVERITY, SOURCES):
        _quotes(
            name,
            "in rain, {} of {} in 2010-2011 and {} of {} in 2012-2023 are coded as on a dry "
            "surface",
            *(before.crashes_coded_so, before.crashes, since.crashes_coded_so, since.crashes),
        )
        _quotes(
            name,
            "dark all year, {} of {} are coded as in daylight",
            *(dark.crashes_coded_so, dark.crashes),
        )
        _quotes(
            name,
            "none is coded as poorly lit up to 2016, {} of {} in 2017 and all but one since",
            *(turned.crashes_coded_so, turned.crashes),
        )
    for group, phrase in (
        (
            since,
            "in {} of {} fatal interurban crashes and {} of {} others (Fisher's exact test, p = {})",
        ),
        (dark, "in {} of {} fatal crashes and {} of {} others (p = {})"),
    ):
        coded = (group.fitted_fatal_coded_so, group.fitted_coded_so - group.fitted_fatal_coded_so)
        whole = (group.fitted_fatal, group.fitted - group.fitted_fatal)
        table = [[part, all_ - part] for part, all_ in zip(coded, whole)]
        p = float(stats.fisher_exact(table).pvalue)
        assert p > 0.05
        says(phrase, coded[0], whole[0], coded[1], whole[1], p)
    says(
        "Of the {} crashes in those hours left out for their owner field, {} are coded as in daylight",
        *(dark.crashes - dark.fitted, dark.crashes_coded_so - dark.fitted_coded_so),
    )
    published = _under("published")
    without = _under(severity_model.WITHOUT_SURFACE_AND_LIGHTING)
    examples = list(severity_model.WORKED_EXAMPLES)
    says(
        "the reference crash's fatal share goes from {}% to {}% and the worked examples' ratios "
        "move by at most {}",
        *(100 * rows.base_probability.iloc[0] for rows in (published, without)),
        (without.ratio[examples] - published.ratio[examples]).abs().max(),
    )

    unspecified = _table("sev_unspecified").set_index("input").loc[severity_model.ANY_UNSPECIFIED]
    assert unspecified.fatal == 0
    says(
        "{} of the {} crashes have such a value, none of them fatal",
        *(unspecified.crashes, _population(NAMED).crashes),
    )


def _missed(scores: pd.DataFrame) -> set[str]:
    """The cells whose mean estimate lies outside the 95% interval of the observed share, by more
    than two machines can differ."""
    below = scores.mean_predicted < scores.observed_low * (1 - REBUILT)
    above = scores.mean_predicted > scores.observed_high * (1 + REBUILT)
    return {cell.removeprefix(CELL) for cell in scores.index[below | above]}


def test_the_severity_note_gives_the_ranking_on_later_years() -> None:
    says = partial(_quotes, SEVERITY, within=REBUILT)
    scores = _table("sev_rolling_scores").set_index(["estimator", "subset"])
    every, years = "2016-2023", [str(year) for year in range(2016, 2024)]
    auc = scores.roc_auc
    model, table, with_lorries = (
        auc[name] for name in ("model", "road_x_crash_table", "road_x_crash_x_heavy_table")
    )
    margins = _rows("sev_comparison", metric="roc_auc_minus_model")
    margins = margins.set_index(["subset", "estimator"])
    lead = -margins.loc[every][["high", "low"]]
    says(
        "Over the {} crashes of 2016-2023 the ROC-AUC is {}, against {} for the table (difference "
        "{}-{}, 95% interval), ahead in each year",
        *(scores.n["model", every], model[every], table[every]),
        *lead.loc["road_x_crash_table"],
    )
    assert (model[years] > table[years]).all()
    ahead = (model[years] > with_lorries[years]).sum()
    says(
        "({}) the lead is {}-{} and the model is ahead in "
        f"{WORDS[ahead]} of the {WORDS[len(years)]} years",
        with_lorries[every],
        *lead.loc["road_x_crash_x_heavy_table"],
    )
    towns = "zone: through_town"
    says(
        "{} on interurban roads and {} on urban streets. On roads through towns it is {}, against "
        "{} for the table, and the {} crashes there, {} of them fatal, are too few to tell",
        *(model[subset] for subset in ("zone: interurban", "zone: urban", towns)),
        *(table[towns], *scores.loc[("model", towns), ["n", "positives"]]),
    )
    gap = margins.loc[(towns, "road_x_crash_table")]
    assert gap.low < 0 < gap.high
    says("the model's lead lies between -{} and {}.", gap.high, -gap.low)
    interurban, urban, town = (
        margins.loc[(f"zone: {zone}", "road_x_crash_x_heavy_table")]
        for zone in ("interurban", "urban", "through_town")
    )
    assert interurban.high < 0 and min(urban.high, town.high) > 0
    says(
        "Over the table that also splits by heavy vehicle the lead within one kind of road is clear "
        "only on interurban roads ({}-{}); on urban streets it lies between -{} and {} and on roads "
        "through towns between -{} and {}",
        *(-interurban.high, -interurban.low, urban.high, -urban.low, town.high, -town.low),
    )
    assert "not beat the table" not in _flat(SEVERITY)
    says("Gradient-boosted trees reach {},", auc["boosted_trees", every])


def test_the_severity_note_gives_how_often_its_intervals_hold_the_models_own_ratios() -> None:
    coverage = _table("sev_interval_coverage").set_index("level")
    street = coverage.ratio_coverage["urban_street"]
    others = coverage.ratio_coverage.drop(index=["reference", "urban_street"])
    assert street < others.min()
    _quotes(
        SEVERITY,
        "in {} sets of outcomes drawn from the model itself, each refitted, the interval of the "
        "urban street's ratio held the model's own in {}, and those of the other worked examples in "
        "{} to {} (`sev_interval_coverage`).",
        *(
            coverage.simulated_sets.iloc[0] * share
            for share in (1, street, *others.agg(["min", "max"]))
        ),
        within=REBUILT,
    )


def test_the_severity_note_gives_the_calibration_on_later_years() -> None:
    says = partial(_quotes, SEVERITY, within=REBUILT)
    scores = _table("sev_rolling_scores").set_index(["estimator", "subset"])
    model = scores.loc["model"]
    model = model.assign(estimate=100 * model.mean_predicted, observed=100 * model.prevalence)
    pooled = model.loc["2016-2023"]
    says(
        "the mean estimate ({}%) is close to the observed share ({}%) and the calibration slope is "
        "{} ({}-{}).",
        *pooled[["estimate", "observed", "calibration_slope"]],
        *pooled[["calibration_slope_low", "calibration_slope_high"]],
    )
    groups = _table("sev_calibration")
    groups = groups[groups.estimator == "model"].set_index("group")
    margin = (groups.mean_predicted - groups.observed_low).combine(
        groups.observed_high - groups.mean_predicted, min
    )
    assert margin.min() > 0
    assert margin.index[margin < 0.001].tolist() == [9]
    says(
        "that of the ninth only just ({}% against {}-{}%).",
        *(100 * groups.loc[9, ["mean_predicted", "observed_low", "observed_high"]]),
    )
    years = model.loc[[str(year) for year in range(2016, 2024)]]
    assert _missed(years) == {"2016"}
    says(
        "falls outside the observed interval in 2016 only ({}% against {}-{}%)",
        *(100 * years.loc["2016", ["mean_predicted", "observed_low", "observed_high"]]),
    )
    cells = model[model.index.str.startswith(CELL)]
    missed, without = (
        _missed(rows)
        for rows in (cells, scores.loc["model_without_province_option"].loc[cells.index])
    )
    assert missed == {"Barcelona|urban", "Girona|interurban", "Tarragona|interurban"}
    says(
        f"in {WORDS[len(missed)]} of the {WORDS[len(cells)]} cells (urban streets in the province "
        "of Barcelona, interurban roads in Girona and in Tarragona)"
    )
    says(
        f"{WORDS[len(without)]} of the {WORDS[len(cells)]} cells miss instead of "
        f"{WORDS[len(missed)]}"
    )
    barcelona_roads = f"{CELL}Barcelona|interurban"
    share, interval = ["mean_predicted", "prevalence"], ["observed_low", "observed_high"]
    says(
        "on interurban roads in Barcelona it lies inside its interval, at the upper end ({}% "
        "against {}-{}%)",
        *(100 * cells.loc[barcelona_roads, [share[0], *interval]]),
    )
    city = model.loc["Barcelona city, urban streets"]
    outside = model.loc["urban streets in the province of Barcelona outside the city"]
    says(
        "in Barcelona city itself the estimates are close ({}% against {}%), on the province's "
        "other urban streets high ({}% against {}%)",
        *(100 * city[share]),
        *(100 * outside[share]),
    )
    left_out = _rows("sev_left_out_scores", estimator="model").set_index(["network", "subset"])
    by_name, regional = (
        left_out.loc[rule].loc[cells.index]
        for rule in ("read from the road's name", "all on the regional network")
    )
    for rows in (by_name, regional):
        assert not {"Girona|interurban", "Tarragona|interurban"} & _missed(rows)
    assert "Barcelona|interurban" in _missed(by_name)
    says(
        "read from the road's name ({}% against {}%, {}-{}%) and just inside it with all of them on "
        "the regional network ({}%)",
        *(100 * by_name.loc[barcelona_roads, [*share, *interval]]),
        100 * regional.mean_predicted[barcelona_roads],
    )


# --------------------------------------------- docs/data_sources.md, the audits of DGT's coding


def _recodings() -> pd.DataFrame:
    return _table("dgt_audit_recodings").set_index("year")


def _coded(place: str) -> pd.DataFrame:
    """The crashes a place's records give each code, by year."""
    return _rows("dgt_audit_place_coding", place=place).set_index("year")


def test_the_methods_say_which_codes_the_check_allows() -> None:
    # A missing marker passes only in a field whose own list has it (``codes.allowed_codes``).
    assert "999" not in codes.allowed_codes("ZONA") and "999" in codes.allowed_codes("ACERA")
    assert codes.UNDOCUMENTED_CODES.keys() == {"ISLA"}
    text = _flat(METHODS)
    assert "documented missing state" not in text
    assert (
        "every code, the missing markers 999 and 998 included, is one that the dictionary lists for "
        "its field, except the island code 0," in text
    )


@pytest.mark.skipif(
    not paths.DGT_PROCESSED_CRASHES.exists(), reason="run `python scripts/build_tables.py` first"
)
def test_the_sources_give_how_the_rest_of_spain_codes_the_owner_of_a_numbered_road() -> None:
    # No committed table splits these crashes by outcome, so the pair is counted from the records;
    # the two outcomes together are the crashes of the owner rules' table.
    columns = ["ANYO", "COD_PROVINCIA", "ZONA", "CARRETERA", "TITULARIDAD_VIA", "TOTAL_MU30DF"]
    crashes = pd.read_parquet(paths.DGT_PROCESSED_CRASHES, columns=columns)
    crashes = crashes[
        crashes.ZONA.eq(1)
        & crashes.ANYO.le(2024)
        & ~crashes.COD_PROVINCIA.astype(int).isin(dgt_coding.CATALAN_PROVINCES)
        & road_class.numbered_name(crashes.CARRETERA)
    ]
    off = ~crashes.TITULARIDAD_VIA.isin(dgt_coding.NETWORK_OWNERS)
    by_outcome = off.groupby(crashes.TOTAL_MU30DF.gt(0)).agg(["sum", "size"])
    table = _table("dgt_audit_detectors")
    table = table[table.community.ne("Catalonia") & table.year.le(2024)]
    assert [*by_outcome.sum()] == [table.numbered_coded_off.sum(), table.numbered_crashes.sum()]
    _quotes(
        SOURCES,
        "4, 5 or 999), against 19% of the fatal ones ({}% and {}% elsewhere)",
        *_percent(by_outcome["sum"], by_outcome["size"]),
    )


def test_the_sources_give_how_the_catalan_records_code_the_owner() -> None:
    says = partial(_quotes, SOURCES)
    records = _recodings()
    past, now = records.loc[:2024].sum(), records.loc[2025]
    off, fatal_off = past.catalan_numbered_read_in, past.catalan_numbered_fatal_read_in
    numbered, fatal = past.catalan_numbered_crashes, past.catalan_numbered_fatal
    says(
        "code {}% of their non-fatal interurban crashes on numbered roads, Barcelona's rondes "
        "inside the city aside, as on",
        _percent(off - fatal_off, numbered - fatal),
    )
    says("4, 5 or 999), against {}% of the fatal ones", _percent(fatal_off, fatal))
    owners, codes = _rows("road_class_owner_coding", region="Catalonia"), ["municipal", "other"]
    owners = owners.rename(columns=lambda column: column.removeprefix("owner_"))
    by_outcome = owners.groupby("fatal")[["crashes", *codes]].sum()
    says(
        "{}% of all their non-fatal interurban crashes as 4 or 5, against {}% of the fatal ones",
        *_percent(by_outcome[codes].sum(axis=1), by_outcome.crashes),
    )
    rest = _rows("road_class_owner_coding", region="Spain outside Catalonia").groupby("fatal")
    rest = rest[["crashes", "owner_municipal", "owner_other"]].sum()
    (both,) = {round(v) for v in _percent(rest.drop(columns="crashes").sum(axis=1), rest.crashes)}
    says("as 4 or 5, against 27% of the fatal ones ({}% of both elsewhere)", both)
    by_year = owners.groupby("year")[codes].sum()
    says(
        "({} crashes coded 4 and {} coded 5 in 2020; {} and {} in 2021;",
        *(*by_year.loc[2020], *by_year.loc[2021]),
    )

    detectors = _table("dgt_audit_detectors").set_index(["province_name", "year"])
    found = detectors.index[detectors.state_roads_coded_other].to_frame(index=False)
    assert found.groupby("province_name").year.agg(_span).to_dict() == {
        **dict.fromkeys(CATALAN_PROVINCES, "2025"),
        "Gipuzkoa": "2021-2025",
        "Bizkaia": "2022-2025",
    }
    coded_off = _percent(detectors.state_road_coded_off, detectors.state_road_crashes)
    catalan = coded_off[list(CATALAN_PROVINCES)].unstack("year")
    says(
        "provinces in 2025 ({}-{}% of those crashes, against at most {}% in any year before), and "
        "Gipuzkoa in 2021-2025 and Bizkaia in 2022-2025",
        *(catalan[2025].min(), catalan[2025].max(), catalan.drop(columns=2025).max(axis=None)),
    )
    bizkaia, alava = coded_off["Bizkaia", 2021], coded_off["Araba/Álava"].max()
    says("(below; Bizkaia's share in 2021 is {}%)", bizkaia)
    says("not in Bizkaia in 2021 ({}%) or in Álava in any year (at most {}%,", bizkaia, alava)

    crashes, state = records.catalan_state_road_crashes, records.catalan_state_road_coded_state
    severe, severe_state = (
        records[f"catalan_state_road_severe{suffix}"] for suffix in ("", "_coded_state")
    )
    shares = _percent(state, crashes)
    says(
        "{}-{}% a year are coded `TITULARIDAD_VIA = 1` in 2016-2024 and {}% in 2025 ({} of {})",
        *(*_over(shares, 2016, 2024), shares[2025], state[2025], crashes[2025]),
    )
    with_one, without = (
        _percent(severe_state, severe),
        _percent(state - severe_state, crashes - severe),
    )
    says(
        "{} of the {}, or {}% of the crashes with such an outcome and {}% of the others, against "
        "{}-{}% and {}-{}% a year before",
        *(severe_state[2025], state[2025], with_one[2025], without[2025]),
        *(*_over(with_one, 2016, 2024), *_over(without, 2016, 2024)),
    )
    deaths, regional = records.catalan_c_road_deaths, records.catalan_c_road_deaths_regional
    local, shares = records.catalan_c_road_deaths_local_other, _percent(regional, deaths)
    says(
        "{}-{}% a year are coded `TITULARIDAD_VIA = 2` in 2016-2024 and {} of {} ({}%) in 2025, and "
        "those coded municipal or other rise from {}-{} a year to {} in 2025",
        *(*_over(shares, 2016, 2024), regional[2025], deaths[2025], shares[2025]),
        *(*_over(local, 2016, 2024), local[2025]),
    )
    unnamed = _percent(records.catalan_unnamed_other_on_networks, records.catalan_unnamed_other)
    says(
        "even among the fatal ones: {} of the {} fatal crashes of 2016-2024 and {}-{}% of the "
        "others a year",
        *(past.catalan_unnamed_fatal_on_networks, past.catalan_unnamed_fatal),
        *_over(unnamed, 2016, 2024),
    )
    says(
        "code {} of the {} fatal ones to the networks' owners against {}% of those on the named "
        "numbered roads",
        *(now.catalan_unnamed_fatal_on_networks, now.catalan_unnamed_fatal),
        100 - _percent(now.catalan_numbered_fatal_read_in, now.catalan_numbered_fatal),
    )


def test_the_sources_give_how_other_records_code_the_owner() -> None:
    says = partial(_quotes, SOURCES)
    basque = _table("road_class_basque_owner_coding")
    national = basque[basque.road_group == "N"].set_index("year")
    says(
        "({}-{} interurban crashes a year coded 3, then {}-{} coded 5)",
        *_over(national.owner_provincial, 2016, 2020),
        *_over(national.owner_other, 2021, 2025),
    )
    numbered = basque[basque.road_group != "unnumbered"].groupby("year").sum(numeric_only=True)
    municipal = _percent(numbered.owner_municipal, numbered.crashes)
    says(
        "{}-{}% of the interurban crashes on numbered roads are coded 4 (municipal), against at "
        "most {}% in the other years",
        *_over(municipal, 2017, 2020),
        municipal.drop(range(2017, 2021)).max(),
    )

    regions = _table("dgt_audit_detectors").groupby(["community", "year"]).sum(numeric_only=True)
    off, deaths = regions.numbered_coded_off, regions.numbered_deaths_outside
    names = ("Balearic Islands", "Canary Islands", "Navarre")
    says(
        "code {}, {} and {} of their interurban crashes on numbered roads as off the measured",
        *(off[name, 2019] for name in names),
    )
    assert off["Navarre", 2020] == 0
    says(
        "against at most {}, {} and {} a year in 2016-2018 and {}, {} and none in 2020",
        *(off[name].loc[:2018].max() for name in names),
        *(off[name, 2020] for name in names[:2]),
    )
    moved, year = [deaths[name, 2019] for name in names], _row("longrun_km_coverage", year=2019)
    says(f"puts {WORDS[sum(moved)]} deaths of 2019 off the networks ({{}}, {{}} and {{}})", *moved)
    on, outside = year.deaths_counted_network, year.deaths_outside
    says(
        "{}% of that year's interurban deaths would be outside the networks rather than {}%, and "
        "the deaths on them {}% more",
        *(_percent(outside - sum(moved), on + outside), 100 * year.outside_share),
        _percent(sum(moved), on),
    )
    says(
        "code {} of their {} interurban crashes on numbered roads off the networks, against at most "
        "{} a year in 2022-2024",
        *(off["Murcia", 2025], regions.numbered_crashes["Murcia", 2025]),
        off["Murcia"].loc[2022:2024].max(),
    )
    extremadura = off["Extremadura"]
    says(
        "Extremadura's of 2019: {} crashes, against at most {} a year before, with {} death",
        *(extremadura[2019], extremadura.loc[:2018].max(), deaths["Extremadura", 2019]),
    )


def test_the_sources_give_the_moves_between_road_groups() -> None:
    says = partial(_quotes, SOURCES)
    moves = _table("dgt_audit_road_breaks").set_index(["community", "zone", "year", "road_group"])
    moves = moves[["before", "after", "partner_before", "partner_after"]]

    def move(*of: object) -> list[int]:
        """The crashes of a road group before and after, and those of the group they move with."""
        return moves.loc[of].tolist()

    regions = {
        "Balearic Islands",
        "Basque Country",
        "Catalonia",
        "Madrid",
        "Murcia",
        "Valencian Community",
    }
    assert set(moves.index.get_level_values("community")) == regions
    says(
        "by at least {}% of the year before and by at least {} crashes, or by at least {} where it "
        "has none in one of the two years",
        *(100 * dgt_coding.MIN_BREAK_SHARE, dgt_coding.MIN_BREAK_CRASHES),
        dgt_coding.MIN_EMPTIED_CRASHES,
    )
    says(
        f"dgt_audit_road_breaks.csv`: {{}} changes, in the records of {WORDS[len(regions)]} regions)",
        len(moves),
    )
    rows = _table("dgt_audit_road_breaks")
    (balearic,) = (row for _, row in rows[rows.community == "Balearic Islands"].iterrows())
    ((road, on_road, left),) = dgt_coding.recoded_roads(balearic)
    assert (road, left, balearic.year) == ("MA-20", 0, 2022)
    assert (balearic.road_group, balearic.partner) == ("dual_carriageway", "motorway")
    says(
        "The Balearic Islands' records hold {} interurban crashes on autovías in 2021 and none "
        "from 2022, {} of them on the MA-20, which they code as a motorway from then on.",
        *(balearic.before, on_road),
    )
    explored = _table(crash_cells.NAME)
    dual = explored[
        explored.community.eq("Balearic Islands")
        & explored.road_type.eq(crash_cells.ROAD_TYPES["dual_carriageway"])
    ]
    assert dual.year.max() == 2021
    for year in (2017, 2021):
        says(
            f"in {year} (other {{}} to {{}}, conventional {{}} to {{}})",
            *move("Basque Country", "interurban", year, "other"),
        )
    says(
        'the Basque "other" crashes go from {} to {} in 2021 and from {} to {} in 2024, and the '
        "Valencian Community's from {} to {} in 2022",
        *move("Basque Country", "urban", 2021, "other")[:2],
        *move("Basque Country", "urban", 2024, "other")[:2],
        *move("Valencian Community", "urban", 2022, "other")[:2],
    )
    says("in 2017 (other {} to {}, streets {} to {})", *move("Murcia", "urban", 2017, "other"))
    says(
        "{} in 2018, all of them in `ZONA = 4` and most of that code's crashes that year (below), "
        "and {} in 2019, while streets go from {} to {};",
        *move("Madrid", "urban", 2019, "dual_carriageway"),
    )
    fewer, more = (move("Madrid", "interurban", year, "motorway") for year in (2024, 2025))
    says(
        "code the M-40 and the M-45 as autovías in 2024 and as motorways in 2023 and 2025 (crashes "
        "on motorways {}, {} and {} in the three years, on autovías {}, {} and {})",
        *(*fewer[:2], more[1], *fewer[2:], more[3]),
    )
    assert fewer[1::2] == more[::2]
    named = _table("dgt_audit_road_breaks").set_index(["community", "zone", "year", "road_group"])
    roads = {of: dgt_coding.recoded_roads(row) for of, row in named.iterrows()}
    for year in (2024, 2025):
        change = roads["Madrid", "interurban", year, "motorway"]
        assert {road for road, *_ in change} == {"M-40", "M-45"}

    def catalan(year: int, zone: str = "interurban") -> list[int]:
        return move("Catalonia", zone, year, "other")

    streets, none_left, *_ = move("Catalonia", "urban", 2024, "urban_street")
    assert catalan(2020)[0] == catalan(2021)[1] == catalan(2023)[0] == none_left == 0
    says(
        'put {} interurban crashes in "other" in 2020, against none in 2019 and 2021, and {} in '
        "2023, against none in 2022, then {} in 2024 and {} in 2025;",
        *(catalan(year)[1] for year in (2020, 2023, 2024, 2025)),
    )
    into, out = (roads["Catalonia", "interurban", year, "other"] for year in (2023, 2025))
    assert {road for road, *_ in (*into, *out)} == {"B-10", "B-20"}
    says(
        "of these, {} in 2023 and {} in 2024 are on the B-10 and the B-20",
        *(sum(after for *_, after in into), sum(before for _, before, _ in out)),
    )
    before, now, *conventional = catalan(2023, "urban")
    says(
        'On roads through towns they put {} crashes in "other" in 2023, against {} in 2022, while '
        "those on conventional roads fall from {} to {};",
        *(now, before, *conventional),
    )
    _, streets_again, *other = move("Catalonia", "urban", 2025, "urban_street")
    says(
        "in 2024 their streets go from {} crashes to none, and in 2025 back to {}, while their "
        'urban crashes in "other" fall from {} to {}.',
        *(streets, streets_again, *other),
    )
    records = _recodings()
    as_street, as_other = records.catalan_crossing_street, records.catalan_crossing_other
    assert as_street[2023] == as_street[2024] == 0
    says(
        "code {}-{} crashes a year as on urban streets in 2016-2022, none in 2023 and 2024, when "
        'they code {} and {} as "other", and {} in 2025, {} of them on Barcelona\'s rondes inside '
        'the city, against {} as "other"',
        *(*_over(as_street, 2016, 2022), as_other[2023], as_other[2024]),
        *(as_street[2025], records.catalan_crossing_street_rondes[2025], as_other[2025]),
    )


def test_the_sources_give_the_urban_motorways_and_the_junctions() -> None:
    says = partial(_quotes, SOURCES)
    spain = _table("dgt_audit_place_coding").groupby("year").zone_4.sum()
    madrid = _coded("Madrid city").zone_4
    first, later = madrid.loc[:2018], WORDS[madrid.loc[2019:].sum()]
    says("Madrid city's records give it to {}, {} and {} crashes in 2016-2018", *first)
    says(f"crashes in 2016-2018 and to {later} from 2019")
    _quotes(METHODS, f"(the city's records give it to {later} crashes from 2019)")
    says(
        "{}% of all the crashes with that zone in 2016-2025 are Madrid city's of 2016-2018",
        _percent(first.sum(), spain.sum()),
    )
    says("except 0.4% in 2021 ({} crashes, none of them", spain[2021])
    says("Spain's crashes on urban motorways from {} to {}", spain[2024], spain[2025])

    junctions = _table("dgt_audit_junction_coding")
    regions = junctions.groupby(["catalan", "year"])[["at_junction", "crashes"]].sum()
    total = regions.groupby("year").sum()
    shares = _percent(total.at_junction, total.crashes)
    says(
        "rises from {}-{}% of crashes in 2016-2022 to {}-{}% in 2023-2025",
        *(*_over(shares, 2016, 2022), *_over(shares, 2023, 2025)),
    )
    shares = _percent(regions.at_junction, regions.crashes)
    says(
        "(their at-junction share goes from {}-{}% to {}-{}%, elsewhere it stays at {}-{}%, a "
        "total that hides jumps in single cities' records, below;",
        *(*_over(shares[True], 2016, 2022), *_over(shares[True], 2023, 2025)),
        *_over(shares[False], 2016, 2025),
    )


def _types(place: pd.DataFrame, *codes: int) -> pd.Series:
    """In per cent, the crashes a place's records give these crash types, by year."""
    return _percent(place[[f"code_{code}" for code in codes]].sum(axis=1), place.crashes)


def test_the_sources_give_the_crash_types_of_barcelona_and_madrid() -> None:
    says = partial(_quotes, SOURCES)
    barcelona_city, madrid = _coded("Barcelona city"), _coded("Madrid city")
    rear_end, other = barcelona_city.code_4, _types(barcelona_city, 20)
    says(
        "{} rear-end collisions in 2016, {} in 2017 and at most {} a year after, while",
        *(rear_end[2016], rear_end[2017], rear_end.loc[2018:].max()),
    )
    says(
        '"other" goes from {}% of the city\'s crashes to {}% and then at least {}%',
        *(other[2016], other[2017], other.loc[2018:].min()),
    )
    city = _table("dgt_audit_city_coding").set_index("year")
    first, later = city.loc[2016], city.loc[2017:]
    says("Code 9 goes from {} crashes in 2016 to {} in 2017", *city.code_9.loc[:2017])
    says("code 19 (other run-offs to the right) from {} to {}", *city.code_19.loc[:2017])
    assert first.severe_code_9 == first.cat_file_falls
    says(
        "{} of the {} crashes coded 9 had such an outcome, as many as the Servei Català de Trànsit "
        "file counts falls in the city that year",
        *(first.severe_code_9, first.code_9),
    )
    says(
        f"the other {WORDS[int(first.code_9 - first.severe_code_9)]} had neither, against {{}} of "
        "the {} coded 19 and {}-{}% of those coded 9 in each later year",
        *(first.severe_code_19, first.code_19),
        *_over(_percent(later.severe_code_9, later.code_9), 2017, 2025),
    )
    says(
        "codes 9 and 19 together hold {} to {} crashes a year in 2016-2018",
        *_over(city.code_9 + city.code_19, 2016, 2018),
    )
    others = later.code_20 - later.severe_code_20, later.crashes - later.severe_crashes
    says(
        '"other" to at most {}% of their crashes with such an outcome a year and to {}-{}% of the '
        "others",
        _percent(later.severe_code_20, later.severe_crashes).max(),
        *_over(_percent(*others), 2017, 2025),
    )
    run_offs = _types(madrid, *range(11, 20))
    fewest, most = _over(madrid.code_1, 2016, 2018)
    says(
        f"code {WORDS[fewest]} to {WORDS[most]} head-on (1) and {{}} to {{}} side collisions (3) a "
        "year in 2016-2018, against {} to {} and {} to {} from 2019",
        *_over(madrid.code_3, 2016, 2018),
        *(*_over(madrid.code_1, 2019, 2025), *_over(madrid.code_3, 2019, 2025)),
    )
    says(
        "give the run-off codes (11 to 19) to {}-{}% of their crashes a year, against {}-{}% from",
        *(*_over(run_offs, 2016, 2018), *_over(run_offs, 2019, 2025)),
    )


def test_the_sources_give_the_crash_types_of_the_basque_country() -> None:
    says = partial(_quotes, SOURCES)
    basque, rest = _coded("Basque Country"), _coded("rest of Spain")
    falls, chain = basque.code_10, _types(basque, 5)
    assert falls[2016] == 0
    says(
        "no crash code 10 (fall) in 2016, against {} to {} a year after", *_over(falls, 2017, 2025)
    )
    says(
        "code 5 (chain collision) to {}% of their crashes in 2016, against at most {}% later",
        *(chain[2016], chain.loc[2017:].max()),
    )
    obstacle, run_off = _types(basque, 6), _types(basque, *range(11, 20))
    says(
        "In 2017-2020 they give code 6 (collision with an obstacle) to {}-{}% of their crashes a "
        "year and the run-off codes to {}-{}%, against {}% and {}% in 2016 and {}-{}% and {}-{}% "
        "from 2021",
        *(*_over(obstacle, 2017, 2020), *_over(run_off, 2017, 2020)),
        *(obstacle[2016], run_off[2016]),
        *(*_over(obstacle, 2021, 2025), *_over(run_off, 2021, 2025)),
    )
    other = _types(basque, 20)
    says(
        'They give "other" (20) to {}-{}% of their crashes a year in 2016-2020, against {}% in the '
        "rest of Spain's records, then to {}% in 2021 and to {}-{}% from 2022",
        *(*_over(other, 2016, 2020), _types(rest, 20).loc[:2020].mean(), other[2021]),
        *_over(other, 2022, 2025),
    )
    struck = _types(basque, 7)
    jumps = _rows("dgt_audit_code_jumps", field="TIPO_ACCIDENTE", year=2017)
    (bilbao,) = jumps[jumps.name.eq("Bilbao") & jumps.code.astype(str).eq("7")].itertuples()
    assert bilbao.with_code == 0
    says(
        "They give code 7 (pedestrian struck) to {} crashes in 2021, {}% of theirs, against {}-{}% "
        "in every other year, and in Bilbao to {} of {} crashes in 2016 and to none of {} in 2017",
        *(basque.code_7[2021], struck[2021], *_over(struck.drop(2021), 2016, 2025)),
        *(bilbao.with_code_before, bilbao.crashes_before, bilbao.crashes),
    )
    overturn, fall, fall_rest = _types(basque, 9), _types(basque, 10), _types(rest, 10)
    says(
        "They give code 9 (overturn on the carriageway) to {}-{}% of their crashes a year in "
        "2016-2022, against {}-{}% in the rest of Spain's records, and to {}-{}% from 2023",
        *(*_over(overturn, 2016, 2022), *_over(_types(rest, 9), 2016, 2022)),
        *_over(overturn, 2023, 2025),
    )
    says(
        "code 10 (fall) goes from {}-{}% of their crashes a year in 2017-2021 to {}-{}% from 2022, "
        "against {}-{}% and {}-{}% in the rest of Spain's records in the same years ({}% against "
        "{}% in 2025)",
        *(*_over(fall, 2017, 2021), *_over(fall, 2022, 2025)),
        *(*_over(fall_rest, 2017, 2021), *_over(fall_rest, 2022, 2025)),
        *(fall[2025], fall_rest[2025]),
    )
    refits = _rows("q3_regime_sensitivity", regime="basque_country", predictor="crash_type")
    fatal = refits[refits.outcome == "fatal"].set_index("level")
    says(
        "no crash type's odds ratio moves by more than {}% (for a death, that of a run-off or "
        "overturn stays at {} and that of a fall goes from {} to {};",
        100 * (refits.ratio_without_to_full[~refits.is_nuisance] - 1).abs().max(),
        fatal.odds_ratio["run-off or overturn"],
        *fatal.loc["fall", ["odds_ratio", "odds_ratio_without"]],
        within=REBUILT,
    )
    # "Stays" is of the two decimals given.
    run_off = fatal.loc["run-off or overturn", ["odds_ratio", "odds_ratio_without"]]
    assert len({f"{float(ratio):.2f}" for ratio in run_off}) == 1


def test_the_sources_give_the_values_some_records_leave_missing() -> None:
    says = partial(_quotes, SOURCES)
    basque, andalusia, madrid = map(_coded, ("Basque Country", "Andalusia", "Madrid city"))
    unknown = [
        _percent(basque[f"{field}_unknown"], basque.crashes)
        for field in ("weather", "surface", "alignment")
    ]
    says(
        '"unknown" to {}%, {}% and {}% of their 2016 crashes, against at most {}%, {}% and {}% later',
        *(share[2016] for share in unknown),
        *(share.loc[2017:].max() for share in unknown),
    )
    same = {basque[f"{f}_not_specified"][2024] for f in ("lighting", "weather", "surface")}
    says('"not specified" to {} crashes each in 2024', *same)
    weather, surface = (
        _percent(andalusia[f"{field}_unknown"], andalusia.crashes)
        for field in ("weather", "surface")
    )
    says(
        'Andalusia\'s give the weather "unknown" to {}-{}% and the road surface to {}-{}% of their '
        "crashes a year in 2016-2018, against at most {}% and {}% from 2019",
        *(*_over(weather, 2016, 2018), *_over(surface, 2016, 2018)),
        *(weather.loc[2019:].max(), surface.loc[2019:].max()),
    )
    not_specified = _percent(madrid.weather_not_specified, madrid.crashes)
    assert not_specified.loc[2019:].max() == 0
    for share in not_specified.loc[:2018]:
        says("give it to {}% of their crashes a year in 2016-2018 and to none after", share)

    records = _recodings()
    zero, empty = records.island_zero_islands, records.island_empty_islands
    says(
        "{} crashes that year, {}-{} a year in 2019-2020, {}-{} a year in 2021-2024 and {} in 2025",
        *(zero[2018], *_over(zero, 2019, 2020), *_over(zero, 2021, 2024), zero[2025]),
    )
    says(
        "({}-{} crashes a year in 2016-2024 and {} in 2025)", *_over(empty, 2016, 2024), empty[2025]
    )
    mainland, crashes = records.island_zero_mainland, records.mainland_crashes
    says(
        "the code appears on {} crashes in 2024 and on {} of the {} of 2025 ({}%)",
        *(mainland[2024], mainland[2025], crashes[2025], _percent(mainland[2025], crashes[2025])),
    )

    audit = _table("dgt_audit_outcome_recording")
    rest = audit[audit.region == "rest of Spain"].set_index(["zone", "field"])
    shares = 100 * rest[["unrecorded_share_fatal", "unrecorded_share_not_fatal"]]
    fields = ["CONDICION_METEO", "CONDICION_FIRME"]
    says(
        "leave the weather unrecorded in {}% of cases against {}% of the others, and the road "
        "surface in {}% against {}%",
        *shares.loc["all zones"].loc[fields].values.ravel(),
    )
    says(
        "the shares are {}% and {}% for the weather and {}% and {}% for the surface",
        *shares.loc["urban streets"].loc[fields].values.ravel(),
    )
    passing = audit[audit.outcome_dependent & (audit.zone == "all zones")]
    says(f"{WORDS[passing.field_group.nunique()].capitalize()} fields pass the recording rule")


def test_the_sources_give_where_the_records_of_2025_put_barcelona_s_ring_roads() -> None:
    says, methods = partial(_quotes, SOURCES), partial(_quotes, METHODS)
    records = _recodings()
    before, now = records.loc[2024], records.loc[2025]
    named, read = now.barcelona_rondes_crashes, now.rondes_read_interurban
    says(
        "code {} of the {} named crashes inside the city as urban crossings",
        *(now.barcelona_rondes_urban_crossing, named),
    )
    says(
        "{} of the {} on the sections outside it",
        now.rondes_outside_urban,
        now.rondes_outside_crashes,
    )
    says("moves those {} crashes into towns", read)
    says("Spain's interurban crashes lose all {}.", read)
    says(
        "Barcelona's crashes on urban crossings rise from {} to {}",
        *(before.barcelona_urban_crossing, now.barcelona_urban_crossing),
    )
    assert now.barcelona_rondes_last_month == 10
    in_2024 = before.barcelona_rondes_crashes
    says("none in November and December, {} in all against {} in 2024", named, in_2024)
    for roads in ("the rondes", "them"):
        methods(
            f"name {{}} crashes on {roads} in 2025, none after October, against {{}} in 2024",
            *(named, in_2024),
        )
    # A crash of 2016 and one of 2021, both outside the city, are coded as on an urban road.
    earlier = records.loc[:2024]
    urban = (earlier.barcelona_rondes_urban_crossing + earlier.rondes_outside_urban).sum()
    crashes = (earlier.barcelona_rondes_crashes + earlier.rondes_outside_crashes).sum()
    assert 0 < urban < 0.01 * crashes
    methods("where the earlier years code nearly all of them as on interurban roads")
    zone = before.barcelona_interurban_zone, now.barcelona_interurban_zone
    says(
        "fall from {} in 2024 to {} in 2025, {} with those the rule reads as interurban",
        *(*zone, now.barcelona_read_interurban),
    )
    methods(
        "fall from {} in 2024 to {}, and those in DGT's interurban zone to {}",
        *(zone[0], now.barcelona_read_interurban, zone[1]),
    )


def test_the_sources_give_the_urban_crossings_and_the_unnamed_roads_of_2025() -> None:
    says, methods = partial(_quotes, SOURCES), partial(_quotes, METHODS)
    records = _recodings()
    before, now = records.loc[2024], records.loc[2025]
    crossing, rest = (
        _percent(records[f"{region}_named_urban_crossing"], records[f"{region}_named_crashes"])
        for region in ("catalan", "rest")
    )
    assert crossing.loc[2017:2019].max() == 0
    says(
        "code {} of their {} crashes on numbered roads in 2025 as urban crossings (`ZONA = 2`), "
        "{}%, against {}-{}% in each year from 2020 to 2024 ({}% in 2016; none in 2017-2019, when "
        "they name no road on an urban crossing, {}-{} a year)",
        *(now.catalan_named_urban_crossing, now.catalan_named_crashes, crossing[2025]),
        *(*_over(crossing, 2020, 2024), crossing[2016]),
        *_over(records.catalan_crossing_unnamed, 2017, 2019),
    )
    says(
        "in the rest of Spain the share is {}% in 2025 and {}-{}% in 2020-2024",
        *(rest[2025], *_over(rest, 2020, 2024)),
    )
    deaths = records.catalan_named_crossing_deaths
    says("fall from {}-{} a year in 2022-2024 to {}", *_over(deaths, 2022, 2024), deaths[2025])
    unnamed, rest = (
        _percent(records[f"{region}_interurban_unnamed"], records[f"{region}_interurban_crashes"])
        for region in ("catalan", "rest")
    )
    says(
        "{} of their {} interurban crashes in 2025 (`ZONA_AGRUPADA = 1`), {}%, against {}-{}% in "
        "each year of 2016-2024 ({} in 2024)",
        *(now.catalan_interurban_unnamed, now.catalan_interurban_crashes, unnamed[2025]),
        *(*_over(unnamed, 2016, 2024), before.catalan_interurban_unnamed),
    )
    says(
        "{} of their {} crashes on urban crossings, against {} of {}; in the rest of Spain the "
        "interurban share falls from {}% to {}%",
        *(now.catalan_crossing_unnamed, now.catalan_crossing_crashes),
        *(before.catalan_crossing_unnamed, before.catalan_crossing_crashes),
        *(rest[2024], rest[2025]),
    )
    rises = unnamed.diff()
    says(
        "rose by {} points in 2025, but it also rose by {} in 2020 and {} in 2023",
        *(rises[2025], rises[2020], rises[2023]),
    )

    outside = records.catalan_deaths_outside_unnamed
    assert outside[2025] == now.catalan_deaths_outside
    cover = _table("longrun_km_coverage").set_index("year")
    says("{}%-{}% of interurban deaths", *_over(100 * cover.outside_share, 2016, 2025))
    says("all {} Catalan deaths it counts outside the networks in 2025 are on them", outside[2025])
    says("are on them, against {}-{} a year in 2016-2024", *_over(outside, 2016, 2024))
    methods("all {} Catalan deaths the share counts outside the networks that year", outside[2025])
    year = cover.loc[2025]
    share = 100 * year.outside_share
    named_share = _percent(
        year.deaths_outside - outside[2025], year.deaths_counted_network + year.deaths_outside
    )
    base = 1 - cover.outside_share[risk_trends.BASE_YEAR]
    higher, lower = (100 - named_share) / base - 100, 100 - (100 - share) / base
    says(
        "the share would be {}% rather than {}%, which would move the 2025 comparison per measured "
        "kilometre {}% higher rather than {}% lower",
        *(named_share, share, higher, lower),
    )
    methods(
        "the share would be {}% rather than {}%, which would move the 2025 comparison {}% higher "
        "rather than {}% lower",
        *(named_share, share, higher, lower),
    )


def test_the_sources_give_the_placeholder_records_and_the_basque_towns_of_2025() -> None:
    says = partial(_quotes, SOURCES)
    records = _recodings()
    held = _rows("dgt_audit_detectors", year=2025).set_index("province_name").placeholder_records
    total = records.placeholder_records[2025]
    assert held["Barcelona"] + held["Girona"] == held.sum() == total == 14
    says(
        "Fourteen Catalan records of 2025 ({} in Barcelona, {} in Girona)",
        *(held["Barcelona"], held["Girona"]),
    )
    says("DGT's less these {} while its deaths are DGT's", total)
    _quotes(METHODS, "leave out {} Catalan crashes of 2025 whose records carry", total)

    years = records.loc[[2024, 2025]]
    towns = years.basque_urban_crashes
    capitals = years[[f"basque_urban_{c}" for c in ("vitoria_gasteiz", "donostia", "bilbao")]]
    says(
        "The Basque records hold {} crashes in towns in 2025, {}% fewer than the {} of 2024",
        *(towns[2025], 100 - _percent(towns[2025], towns[2024]), towns[2024]),
    )
    says(
        "(Vitoria-Gasteiz {} to {}, Donostia/San Sebastián {} to {}, Bilbao {} to {}) while the "
        "other Basque towns go from {} to {}",
        *(*capitals.values.T.ravel(), *(towns - capitals.sum(axis=1))),
    )
    says(
        "their interurban crashes go from {} to {}, their deaths at 30 days from {} to {}, and "
        "Spain's crashes in towns rise from {} to {}",
        *(*years.basque_interurban_crashes, *years.basque_deaths, *years.urban_crashes),
    )
    names = ["Vitoria-Gasteiz", "Donostia/San Sebastián", "Bilbao"]
    blank, kept = dgt_places.fall_recording(_table("dgt_audit_town_coverage"), names, 2025)
    ((_, month),) = blank.iterrows()
    assert (month["name"], month.month, month.first_year) == (names[1], 7, 2016)
    says(
        f"{names[1]}'s records hold no crash in towns in July 2025, against {{}} to {{}} in the "
        "Julys of 2016-2024",
        *(month.low, month.high),
    )
    assert kept.name.tolist() == names[:2]
    falls = capitals.loc[2024] - capitals.loc[2025]
    assert falls.nlargest(2).index.str.endswith(("donostia", "vitoria_gasteiz")).all()
    says(
        "the crashes with a death or a hospital admission within 24 hours go from {} to {} while "
        "the others go from {} to {}",
        *kept[["severe_before", "severe", "others_before", "others"]].sum(),
    )


def test_the_sources_give_the_towns_the_records_cover() -> None:
    says = partial(_quotes, SOURCES)
    coverage = _table("dgt_audit_town_coverage")
    towns = coverage.groupby("name").crashes
    low = set(coverage.name[coverage.low_year])
    says(
        "Of the {} municipalities with at least {} crashes in towns in some year, {} have a low "
        "year, one with under a third of their most",
        *((towns.max() >= dgt_places.COVERED_CRASHES).sum(), dgt_places.COVERED_CRASHES, len(low)),
    )
    assert dgt_places.LOW_YEAR_SHARE == 1 / 3
    for has, town in zip((" has", "", ""), dgt_places.widest_ranges(coverage, 3).itertuples()):
        says(
            f"{town.name}{has} {{}} in {town.low_year} and {{}} in {town.high_year}",
            *(town.low, town.high),
        )
    moves = dgt_places.region_moves(coverage).groupby("community").year.agg(_span)
    listed = re.search(
        r"change by 10% or more from the year before in (.+?); `dgt_places\.region_moves`",
        _flat(SOURCES),
    )
    found = re.findall(r"(?:the |and )*([A-Z][^(]+) \(([^)]+)", listed[1])
    assert dict(found) == moves.to_dict() and dgt_places.REGION_MOVE == 0.1

    spain = _recodings().urban_crashes
    others = spain - coverage[coverage.name.isin(low)].groupby("year").crashes.sum()
    says(
        "Spain's crashes in towns rise {}% from 2016 to 2025; without the {} municipalities they "
        "fall {}%",
        *(_percent(spain[2025], spain[2016]) - 100, len(low)),
        100 - _percent(others[2025], others[2016]),
    )
    years = coverage[coverage.name.isin(low)].groupby("low_year")[["severe_crashes", "crashes"]]
    severe = _percent(*(years.sum()[column] for column in ("severe_crashes", "crashes")))
    says(
        "in the low years {}% of these municipalities' recorded crashes in towns had a death or a "
        "hospital admission within 24 hours, against {}% in their other years",
        *(severe[True], severe[False]),
    )

    thin = dgt_places.thin_months(coverage)
    says(
        "{} of them, in {} of the {} municipalities with at least {} crashes in towns over the ten "
        "years, hold under a quarter of the median of the twelve months around them, and {} of "
        "those hold no crash",
        *(len(thin), thin.name.nunique(), (towns.sum() >= dgt_places.MONTHLY_CRASHES).sum()),
        *(dgt_places.MONTHLY_CRASHES, thin.crashes.eq(0).sum()),
    )
    assert (dgt_places.THIN_SHARE, 2 * dgt_places.MONTHS_AROUND) == (1 / 4, 12)
    says("nor those with a median under {})", dgt_places.THIN_MEDIAN)
    sevilla = thin[thin.name.eq("Sevilla") & thin.year.eq(2023)]
    valencia = thin[thin.name.eq("Valencia") & thin.year.eq(2016)]
    assert (sevilla.month.tolist(), valencia.month.tolist()) == ([9, 10], [12])
    says(
        "Sevilla's records have {} and {} crashes in towns in September and October 2023, against "
        "medians of {} and {}, and Valencia's {} in December 2016, against {}",
        *(*sevilla.crashes, *sevilla.around, *valencia.crashes, *valencia.around),
    )


def test_the_sources_give_the_steps_in_the_people_admitted() -> None:
    says = partial(_quotes, SOURCES)
    admissions = _table("dgt_audit_town_admissions")
    steps = dgt_places.admission_steps(admissions).set_index(["name", "year"])
    listed = [("Madrid", 2019), ("Valencia", 2018), ("Valencia", 2023)]
    assert set(steps.index) == set(listed) and dgt_places.STEP_FALL == 1 / 3
    counts = steps.loc[listed, ["admitted_before", "admitted", "crashes_before", "crashes"]]
    says(
        "in Madrid city's records of 2019 ({} people to {}, with {} and {} crashes) and in Valencia "
        "city's of 2018 ({} to {}, with {} and {}) and 2023 ({} to {}, with {} and {};",
        *counts.to_numpy().ravel(),
    )
    says(
        "hold {} and {} people in Madrid, {} and {} in Valencia in 2018, and {} and {} in 2023",
        *steps.loc[listed, ["last_months", "first_months"]].to_numpy().ravel(),
    )
    compared = admissions[admissions.compared]
    says(
        "compares the {} pairs of consecutive years, in {} cities, with at least {} crashes in both "
        "and {} people admitted in the first",
        *(len(compared), compared.name.nunique()),
        *(dgt_places.ADMISSION_CRASHES, dgt_places.ADMISSION_PEOPLE),
    )
    says(
        "be at least {}% of the year before's and that chance not explain the fall (a binomial "
        "test, p below {}% shared among the {} pairs)",
        *(100 * dgt_places.CRASHES_HELD, 100 * dgt_places.STEP_LEVEL, len(compared)),
    )
    before = admissions.shift()
    held = admissions.crashes >= dgt_places.CRASHES_HELD * before.crashes
    fallen = admissions.compared & (admissions.ratio < 1 - dgt_places.STEP_FALL) & held
    ((row, nearly),) = admissions[fallen & ~admissions.step].iterrows()
    assert (nearly["name"], nearly.year) == ("L'Hospitalet de Llobregat", 2025)
    says(
        "L'Hospitalet de Llobregat's fall of 2025, {} people to {}, meets all but the last (p = {})",
        *(before.admitted[row], nearly.admitted, nearly.p_value),
    )
    people = _table("risk_annual_panel").set_index("year").hospitalised_30d
    years = risk_trends.SCATTER_YEARS
    published = risk_trends.fit_segment(
        people.loc[slice(*years)].index.to_numpy(), people.loc[slice(*years)].to_numpy(), None
    )
    without = dgt_places.trend_without_step(admissions, people, *years)
    says(
        f"their fall over {years[0]}-{years[1]} is {{}}% a year, and {{}}% had Madrid city kept its "
        "rate per crash of 2018 in 2019",
        *(-100 * published.annual_change, -100 * without.annual_change),
        within=REBUILT,
    )


def test_the_sources_give_the_other_roads_streets_and_the_municipalities_left_empty() -> None:
    says = partial(_quotes, SOURCES)
    periods = _table("q2_other_road_by_period").set_index("period").street_share
    says(
        "{}% of its crashes are on urban streets in 2024, against {}% in 2016-2023 and {}% in 2025",
        *(100 * periods[["2024", "2016-2023", "2025"]]),
    )
    crashes = _recodings().basque_interurban_crashes[2016]
    says(
        "empty for the {} interurban crashes of the three Basque provinces in 2016",
        crashes,
    )
    gaps = _rows("missingness_by_year", column="COD_MUNICIPIO").set_index("year")
    assert gaps.share_empty[2016] == pytest.approx(crashes / gaps.rows[2016], abs=5e-5)
    assert not gaps.share_empty.loc[2017:].any()


def test_the_sources_give_the_codes_for_a_visibility_and_a_traffic_level_not_known() -> None:
    says = partial(_quotes, SOURCES)
    table = _table("dgt_audit_detectors")
    counts = ["visibility_unknown", "visibility_not_specified", "visibility_other", "crashes"]
    by_year = table[table.community.eq("Catalonia")].groupby("year")[counts].sum()
    unknown, not_specified, other = (
        _percent(by_year[column], by_year.crashes) for column in counts[:3]
    )
    changed = [2021, 2023, 2024, 2025]
    assert not by_year.visibility_unknown[changed].any()
    (share,) = {round(value) for value in unknown.drop(changed)}
    says("the visibility as `18` (unknown) on {}% of their crashes a year in 2016-2020", share)
    says(
        "when {}-{}% carry 999 and {}-{}% code `17`",
        *(not_specified[changed].min(), not_specified[changed].max()),
        *(other[changed].min(), other[changed].max()),
    )
    read = table[table.visibility_other > codes.OTHER_CODE_SHARE * table.crashes]
    assert set(read.community) == {"Catalonia"} and set(read.year) == set(changed)
    assert len(read) == len(CATALAN_PROVINCES) * len(changed)
    says("to more than {}% of their crashes in a year", 100 * codes.OTHER_CODE_SHARE)

    profile = _table("missingness_by_year").set_index(["column", "year"])
    missing = 100 * profile.filter(like="share_").drop(
        columns=["share_observed", "share_not_applicable"]
    ).sum(axis=1)
    says(
        "the visibility is unrecorded in {}-{}% of Spain's crashes a year from 2021",
        *_over(missing["VISIB_RESTRINGIDA_POR"], 2021, 2025),
    )
    level = 100 * profile.share_not_specified["CONDICION_NIVEL_CIRCULA"]
    says(
        "from about {}% of Spain's crashes in 2019, 2020 and 2022", level[[2019, 2020, 2022]].mean()
    )
    says("and 2022 to {}-{}%;", level[changed].min(), level[changed].max())
    says("in 2016-2018 it is on {}-{}%", *_over(level, 2016, 2018))

    basque = _coded("Basque Country")
    says(
        "of {} crashes, {}% of theirs, in 2024",
        *(
            basque.weather_not_specified[2024],
            _percent(basque.weather_not_specified, basque.crashes)[2024],
        ),
    )
    owner = profile.loc[("TITULARIDAD_VIA", 2021)]
    says("`TITULARIDAD_VIA = 999` is on {}% of the rows of 2021", 100 * owner.share_not_specified)
    streets = table[table.year.eq(2021)].set_index("province_name").street_owner_not_specified
    assert streets.sum() - streets[list(CATALAN_PROVINCES)].sum() == 1
    says("{} crashes on urban streets (`ZONA = 3`), all but one of them Catalan", streets.sum())
    madrid = _coded("Madrid city")
    visibility, level = (
        _percent(madrid[f"{field}_not_specified"], madrid.crashes)
        for field in ("visibility", "traffic_level")
    )
    says("they give 999 to the visibility of {}-{}% of", *_over(visibility, 2016, 2018))
    (share,) = {round(value) for value in level.loc[:2018]}
    assert not madrid.visibility_not_specified.loc[2019:].any()
    says(
        "to the traffic level of {}%, and after them to none and to at most {}%",
        *(share, level.loc[2019:].max()),
    )


def test_the_sources_give_the_wind_the_fog_and_the_lighting_codes() -> None:
    says = partial(_quotes, SOURCES)
    table = _table("dgt_audit_presence_coding")
    spain = table.groupby("year")[["CONDICION_VIENTO_recorded", "crashes"]].sum()
    wind = _percent(spain.CONDICION_VIENTO_recorded, spain.crashes)
    sevilla = table[table.province_name.eq("Sevilla")].set_index("year")
    says(
        "is on {}-{}% of crashes in most years, on {}% and {}% in 2017 and 2018, when Sevilla "
        "province's records give it to {} and {} crashes, {}% and {}% of theirs",
        *(wind.drop([2017, 2018, 2021]).min(), wind.drop([2017, 2018, 2021]).max()),
        *(*wind[[2017, 2018]], *sevilla.CONDICION_VIENTO_recorded[[2017, 2018]]),
        *(100 * sevilla.CONDICION_VIENTO_share[[2017, 2018]]),
    )
    says("and on {}% in 2021, when the four Catalan provinces' give it to every crash", wind[2021])
    catalan = table[table.province_name.isin(CATALAN_PROVINCES)].set_index("year")
    assert (catalan.CONDICION_VIENTO_share[2021] == 1).all()
    others = table[~table.CONDICION_VIENTO_coding_break]
    assert (others.CONDICION_VIENTO_share < 0.03).all()

    barcelona = table[table.province_name.eq("Barcelona")].set_index("year")
    fog = 100 * barcelona.CONDICION_NIEBLA_share
    says("its records code fog in {}-{}% of crashes a year from 2017", *_over(fog, 2017, 2025))
    both = barcelona[barcelona.cat_file_fog.notna()]
    assert (both.severe_CONDICION_NIEBLA_recorded == both.cat_file_fog).all()
    first, last = _ends(both.index)
    assert f"in every year of {first}-{last}, so the two files carry the same coding" in _flat(
        SOURCES
    )

    city = _table("dgt_audit_city_coding").set_index("year")
    assert dgt_coding.city_lighting_change(city.reset_index()) == (2017, 4)
    before, after = 2016, 2018
    says(
        "code 5 goes from {} crashes in 2016 to {} in 2018 and code 4 from {} to {}, which takes "
        "Spain's crashes with code 5 from {} to {}",
        *(*city.dark_not_lit[[before, after]], *city.dark_lit[[before, after]]),
        *city.spain_dark_not_lit[[before, after]],
    )


def test_the_sources_give_the_kilometre_posts() -> None:
    says = partial(_quotes, SOURCES)
    profile = _rows("missingness_by_year", column="KM").set_index("year")
    placeholders = [2019, 2020, 2022]
    empty = 100 * profile.share_empty
    says(
        "null in about {}% of rows in most years but {}-{}% in 2019, 2020 and 2022",
        *(empty.drop(placeholders).median(), empty[placeholders].min(), empty[placeholders].max()),
    )
    says(
        "the kilometre post is then unrecorded in {}-{}% of crashes every year",
        *_over(100 * (profile.share_empty + profile.share_not_specified), 2016, 2025),
    )
    assert set(codes.NUMERIC_PLACEHOLDERS["KM"]) == {0, 1000, 9999}


def test_the_sources_give_what_the_scan_of_the_codes_lists() -> None:
    says = partial(_quotes, SOURCES)
    jumps = _table("dgt_audit_code_jumps")
    levels = jumps.level.value_counts()
    says(
        "lists {} jumps from one year to the next, {} in provinces and {} in municipalities: "
        "changes of at least {} points in the share of a place's crashes given one code, and of at "
        "least {} crashes",
        *(len(jumps), levels["province"], levels["municipality"]),
        *(100 * dgt_places.JUMP_SHARE, dgt_places.JUMP_CRASHES),
    )
    read = {spec["source"] for spec in features.PREDICTORS.values()}
    unread = ~jumps.field.isin(read)
    says("Of them, {} are in fields the association analysis does not read", unread.sum())
    city = jumps[jumps.place.eq("08019")]
    assert not city.field.isin(["CONDICION_ILUMINACION", "TIPO_ACCIDENTE"]).any()
    assert "Barcelona city's lighting and crash types (above) are not in it" in _flat(SOURCES)


def test_the_documents_give_the_kilometres_and_the_catalan_road_types() -> None:
    says = partial(_quotes, SOURCES)
    estimates = _table("risk_km_crosscheck").set_index("year")
    says("the 2023 total, {} billion,", estimates.billion_km[2023])
    says("the 2023 total ({} billion vehicle-km)", estimates.billion_km[2023])
    # Which of DGT's yearly exercises the study compares.
    (like,) = estimates.index[estimates.comparable_with_year_before]
    _quotes(
        METHODS,
        "this study compares only {} with {}: the {} exercise followed the approach of {},",
        *(like - 1, like, like, like - 1),
    )
    _quotes(CONTRACT, "only {} and {} are compared", like - 1, like)
    says("only {} to {} compares estimates made by the same approach", like - 1, like)
    traffic = _table("longrun_km_panel").set_index("year").vehicle_km
    total, interurban, fuel = (
        100 * (series[2025] / series[2024] - 1)
        for series in (estimates.billion_km, traffic, estimates.road_fuel_tonnes)
    )
    says(
        "DGT's total falls {}% while the Ministry's interurban traffic, partly estimated for 2025, "
        "rises {}% and road fuel sold {}%",
        *(-total, interurban, fuel),
    )

    file = _catalan_file()
    coded = file[file.file_codes_motorways.astype(bool)]
    years = _ends(coded.year)
    crashes = [rows.groupby("label").crashes.sum() for rows in (coded, file)]
    says(
        "in {}-{}: {} of its {} motorway crashes and {} of its {} dual-carriageway crashes",
        *years,
        *(count[road] for road in ("motorway", "dual carriageway") for count in crashes),
    )
    road = _row("cat_road_type_by_road", road="AP-7")
    says(
        "the AP-7 is a motorway in {} of its {} crashes of 2013-2015 and a conventional road in {} "
        "of its {} crashes of the other years",
        *(road.motorway_coded_years, road.crashes_coded_years),
        *(road.conventional_other_years, road.crashes_other_years),
    )
    for name in (METHODS, CONTRACT, SEVERITY):
        _quotes(name, "as such almost only in {}-{}", *years)
    ratios = _table("cat_dgt_road_type_ratios")
    assert set(ratios.road_type) == {"motorway", "dual carriageway"}
    (compared,) = ratios.years.unique()
    _quotes(
        METHODS,
        "In DGT's coding, motorways and dual carriageways are compared with conventional roads "
        "over {}-{} by the ratio of their fatal shares",
        *map(int, compared.split("-")),
    )
    employed = exposure.CENSUS_EMPLOYED_65_PLUS_CATALONIA
    says("({} employed people aged 65 and over in Catalonia)", employed)
    says("employed people aged 65 and over in Catalonia ({})", employed)


def test_the_sources_set_barcelona_s_records_beside_dgt_s() -> None:
    says = partial(_quotes, SOURCES)
    months = _table("bcn_vs_dgt_month").set_index("month")
    force, dgt = months.gu_crashes_with_victim, months.dgt_crashes_with_victim_24h
    year = months.sum()
    says(
        "In 2025 the force's crashes with a victim number {}, of the {} it attended, and DGT's "
        "records with a victim within 24 hours {}; the victims {} and {}",
        *(force.sum(), year.gu_crashes, dgt.sum(), year.gu_victims, year.dgt_victims_24h),
    )
    says(
        "the seriously injured {} and the people in hospital for more than 24 hours {}; the deaths "
        "within 24 hours {} and {}, and DGT's within 30 days {}.",
        *(year.gu_serious_injuries, year.dgt_hospitalised_24h),
        *(year.gu_deaths_24h, year.dgt_deaths_24h, year.dgt_deaths_30d),
    )
    apart = (force - dgt).abs()
    assert apart.idxmax() == 7
    says(
        "the crashes differ by at most {}, except in July ({} against {})",
        *(apart.drop(7).max(), force[7], dgt[7]),
    )
    says(
        "slightly injured {} people who refused medical care, the only casualties its person table "
        "records in {} crashes, yet DGT's records hold {} injured people who were not in hospital "
        "for more than 24 hours against the force's {} slightly injured",
        *(year.gu_refused_care, year.gu_crashes_refused_care_only),
        *(year.dgt_not_hospitalised_24h, year.gu_slight_injuries),
    )


def test_no_choice_is_said_to_come_before_a_result_the_history_does_not_date() -> None:
    # The severity model's benchmark table and the trees' settings entered the repository together
    # with their scores on the test years, and the benchmark's road types were changed after them. So
    # nothing says that a choice was set before a test or in advance.
    claim = re.compile(
        r"\b(?:set|declared|fixed|chosen|picked|written)\s+(?:down\s+)?"
        r"(?:in\s+advance|beforehand|before\s+(?:the|any|a)\s+(?:test|result|score)s?)\b",
        re.IGNORECASE,
    )
    root = paths.PROJECT_ROOT
    files = [root / README, *(root / "docs").glob("*.md"), *(root / "src").rglob("*.py")]
    assert len(files) > 50
    said = [
        f"{file.relative_to(root)}: {found.group()}"
        for file in files
        for found in claim.finditer(file.read_text(encoding="utf-8"))
    ]
    assert not said, said
