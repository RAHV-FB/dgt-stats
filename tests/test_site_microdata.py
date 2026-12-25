"""The microdata pages: numbers come from the result tables, never from the page code."""

import ast
import calendar
import html
import json
import re

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.proportion import proportion_confint

from dgt_stats.paths import FIGURES_DIR, PROJECT_ROOT, TABLES_DIR
from dgt_stats.site.components import _fmt_int, _fmt_pct

PAGES = ("catalonia", "barcelona", "severity-models", "sources")
# The modules that write the pages, and the helpers they share. Two are left out: components,
# whose navigation labels and publication titles carry years, and data, which cites a law by its
# number.
MODULES = tuple(
    path.stem
    for path in sorted((PROJECT_ROOT / "src/dgt_stats/site").glob("*.py"))
    if path.stem not in {"components", "data", "script", "style"}
)
NEEDED = (
    "cat_fatal_share",
    "bcn_person_severity_share",
    "sev_tests",
    "sev_rolling_scores",
    "source_comparison",
)

pytestmark = pytest.mark.skipif(
    not all((TABLES_DIR / f"{name}.csv").exists() for name in NEEDED)
    or not (FIGURES_DIR / "captions.json").exists(),
    reason="run `python scripts/microdata.py all` and `python scripts/analyse.py all` first",
)


@pytest.fixture(scope="module")
def pages(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    from dgt_stats import site

    target = tmp_path_factory.mktemp("site")
    site.build(target)
    # The methodology page too, which holds the regional pages' technical notes, and the national
    # severity page, which cites the sources page on how DGT's records are recorded.
    return {
        slug: (target / f"{slug}.html").read_text(encoding="utf-8")
        for slug in (*PAGES, "data", "severity")
    }


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / f"{name}.csv")


def _notes(data: str, anchor: str) -> str:
    """One page's technical notes on the methodology page: its section, up to the next one."""
    start = data.index(f'<h2 id="{anchor}">')
    return data[start : data.index("<h2", start + 1)]


def test_page_code_types_no_year_and_no_result() -> None:
    source = "\n".join(
        (PROJECT_ROOT / f"src/dgt_stats/site/{name}.py").read_text(encoding="utf-8")
        for name in MODULES
    )
    strings = re.findall(r'"[^"\n]*"', source)
    years = [s for s in strings if re.search(r"\b(19|20)\d\d\b", s)]
    assert not years, years
    # Percentages other than the 95% of an interval would be results typed into the page.
    shares = [s for s in strings if re.search(r"\b(?!95%)\d+(\.\d+)?%", s)]
    assert not shares, shares


def test_page_code_types_no_year_as_a_number() -> None:
    # A year typed in the code stays behind when the tables move on. The one other number of that
    # size is how much of a chart's file is read to find its size.
    typed = []
    for path in sorted((PROJECT_ROOT / "src/dgt_stats/site").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        exempt = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and [getattr(target, "id", None) for target in node.targets] == ["SVG_HEAD_CHARACTERS"]
        }
        typed += [
            f"{path.name}:{node.lineno}: {node.value}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and type(node.value) in (int, float)
            and 1900 <= node.value <= 2100
            and node not in exempt
        ]
    assert not typed, typed


def test_microdata_pages_open_with_a_summary_and_link_their_tables(pages: dict[str, str]) -> None:
    for slug, text in pages.items():
        if slug not in PAGES:
            continue
        # The old furniture is gone: no source block, no layer line. (A model's description
        # may say in prose what one row is; the old per-page "unit" block is what is banned.)
        assert '<details class="about">' not in text, slug
        assert '<p class="level">' not in text and "Layer:" not in text, slug
        assert text.count('<p class="summary">') == 1, slug
        assert 'href="tables/' in text, slug
    # Each regional page links its technical notes on the methodology page, and the notes link
    # the methodology's account of how police crash records are read.
    for slug in ("catalonia", "barcelona"):
        assert f'href="data.html#{slug}-method"' in pages[slug], slug
        assert 'href="#records"' in _notes(pages["data"], f"{slug}-method"), slug


def test_catalonia_headline_numbers_come_from_the_tables(pages: dict[str, str]) -> None:
    shares = _table("cat_fatal_share")
    overall = shares[(shares.dimension == "unit type involved") & (shares.level == "all")].iloc[0]
    text = pages["catalonia"]
    assert _fmt_int(overall.n) in text
    assert _fmt_pct(overall.share) in text
    comparison = _table("cat_vs_dgt_province_year")
    assert bool((comparison.ratio_fatal_24h == 1).all())
    assert f"in all {len(comparison)} province-years" in text


def _summary(text: str) -> str:
    return re.search(r'<p class="summary">(.*?)</p>', text, re.S).group(1)


def _headings(text: str) -> list[str]:
    main = text[text.find("<main>") : text.find("</main>")]
    return re.findall(r"<h2[^>]*>(.*?)</h2>", main, re.S)


def test_regional_pages_state_their_population_and_link_the_other_two(
    pages: dict[str, str],
) -> None:
    # Spain's, Catalonia's and Barcelona's pages answer related questions for different crashes
    # and definitions: each says so in its first paragraph and links the other two once.
    others = {"catalonia": ("severity", "barcelona"), "barcelona": ("severity", "catalonia")}
    for slug, linked in others.items():
        opening = _summary(pages[slug])
        for other in linked:
            assert opening.count(f'href="{other}.html"') == 1, (slug, other)
        assert "within 30 days" in opening and "within 24 hours" in opening, slug
        assert '<p class="scope">' not in pages[slug], slug


def test_catalonia_leads_with_its_results_and_links_the_model(
    pages: dict[str, str],
) -> None:
    text = pages["catalonia"]
    headings = _headings(text)
    # The checks on the file are technical notes on the methodology page, not sections of the
    # page. The page keeps the agreement with DGT's 24-hour counts, under the anchor the sources
    # page cites; the comparison in full is in the notes.
    assert "Agreement with DGT's national records" not in headings
    assert "Fields recorded unevenly" not in headings
    assert '<details class="technical"' not in text
    main = text[text.find("<main>") : text.find("</main>")]
    assert headings[-1] == "Data and method"
    agreement = re.search(r'<p id="dgt-agreement">(.*?)</p>', main, re.S).group(1)
    comparison = _table("cat_vs_dgt_province_year")
    assert f"in all {len(comparison)} province-years" in agreement
    assert "a death within 24 hours" in agreement
    notes = _notes(pages["data"], "catalonia-method")
    ratio30 = comparison.ratio_fatal_30d
    assert (
        f"{_fmt_pct(ratio30.min(), 0).removesuffix('%')}–{_fmt_pct(ratio30.max(), 0)} of DGT's "
        "count of crashes with a death within 30 days" in notes
    )
    # Where it shows fatal shares by circumstance, the page sends the reader to the model
    # before its first chart.
    first = main.find("<h2")
    model = main.find('href="severity-models.html"')
    assert first < model < main.find("cat1_fatal_by_road")


def test_barcelona_tables_name_each_breakdown_once(pages: dict[str, str]) -> None:
    # The shares of people by road user, age and sex are linked from the Barcelona page's notes.
    text = _notes(pages["data"], "barcelona-method")
    for prefix in ("Road user: ", "Age: ", "Sex: "):
        assert f">{prefix}" not in text, prefix
    # The shares by road user, age and sex are one table, published as CSV.
    assert 'href="tables/bcn_person_severity_share.csv"' in text


def test_barcelona_headline_numbers_come_from_the_tables(pages: dict[str, str]) -> None:
    people = _table("bcn_person_severity_share")
    pedestrian = people[(people.dimension == "road user") & (people.level == "pedestrian")]
    assert _fmt_pct(float(pedestrian.share.iloc[0])) in pages["barcelona"]
    structure = _table("mq_bcn_structure").set_index("table")
    assert _fmt_int(structure.loc["bcn_accidents", "rows"]) in pages["barcelona"]
    # The person table holds the people the police recorded, not every person involved: the
    # notes give the slight injuries the crash table counts beyond it.
    text = pages["barcelona"]
    assert "every person involved" not in text and "each person involved" not in text
    checks = _table("mq_bcn_count_semantics").set_index("check").value
    missing = int(checks["minor injuries in the crash table (Numero_lesionats_lleus)"]) - int(
        checks["persons with a minor injury"]
    )
    notes = _notes(pages["data"], "barcelona-method")
    assert f"counts {_fmt_int(missing)} more slightly injured people than the person table" in notes


def _plain(text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())


def test_barcelona_counts_are_set_beside_dgt_s_records_of_the_city(
    pages: dict[str, str],
) -> None:
    from dgt_stats.microdata import crosssource

    months = _table("bcn_vs_dgt_month")
    total = months.drop(columns=["year", "month"]).sum()
    notes = _notes(pages["data"], "barcelona-method")
    text = _plain(notes)
    assert 'href="tables/bcn_vs_dgt_month.csv"' in notes
    # The year's totals under each source's own definitions, and the definitions that differ.
    assert (
        f"the force recorded {_fmt_int(total.gu_crashes_with_victim)} crashes with a victim, and "
        f"DGT's records hold {_fmt_int(total.dgt_crashes_with_victim_24h)} with a victim within "
        "24 hours" in text
    )
    assert (
        f"the victims number {_fmt_int(total.gu_victims)} against "
        f"{_fmt_int(total.dgt_victims_24h)}" in text
    )
    assert (
        f"counts as slightly injured {_fmt_int(total.gu_refused_care)} people who refused medical "
        f"care, the only casualties its person table records in "
        f"{_fmt_int(total.gu_crashes_refused_care_only)} crashes" in text
    )
    assert f"DGT also counts deaths within 30 days, {_fmt_int(total.dgt_deaths_30d)}" in text
    # The attendance rule is DGT's definition, not a description of DGT's records: the totals
    # leave open whether the records count the people who refused care. The definitions the note
    # links to say the same.
    assert (
        "DGT's definition counts an injured person who was not in hospital for more than 24 "
        "hours only if the health services attended them" in text
    )
    assert "DGT counts an injured person" not in text
    assert (
        f"DGT's records hold {_fmt_int(total.dgt_not_hospitalised_24h)} injured people who were "
        "not in hospital for more than 24 hours against the force's "
        f"{_fmt_int(total.gu_slight_injuries)} slightly injured" in text
    )
    assert "or some of each; the totals cannot tell which" in text
    # The definitions entry the note links to uses the note's words for DGT's definition.
    definitions = _plain(pages["data"])
    assert (
        "count only injury crashes, and DGT's definition counts an injured person who was not in "
        "hospital for more than 24 hours only if the health services attended them" in definitions
    )
    assert "a slight injury needs medical care" not in definitions
    # The month that differs most is named with its counts; agreement of the totals is not read
    # as agreement of the records.
    gap = months.gu_crashes_with_victim - months.dgt_crashes_with_victim_24h
    worst = months.loc[(gap.abs() / months.dgt_crashes_with_victim_24h).idxmax()]
    month = calendar.month_name[int(worst.month)]
    assert (
        f"except in {month}, when the force recorded {_fmt_int(worst.gu_crashes_with_victim)} "
        f"and DGT's records hold {_fmt_int(worst.dgt_crashes_with_victim_24h)}" in text
    )
    assert "Close totals do not show that the two files hold the same crashes" in text
    # The Barcelona page says what the comparison does and does not show beside its limits, and
    # the sources page names it among the places where sources meet.
    page = _plain(pages["barcelona"])
    assert (
        f"DGT's records of the city hold {_fmt_int(total.dgt_crashes_with_victim_24h)} crashes "
        f"with a victim within 24 hours against the force's "
        f"{_fmt_int(total.gu_crashes_with_victim)}" in page
    )
    assert "close totals do not show that the two hold the same crashes" in page
    assert 'href="data.html#barcelona-dgt"' in pages["barcelona"]
    # Spain's figures come from DGT's records, which hold the city's crashes too (and Catalonia's):
    # each regional summary, and the severity page's, says the other sources cover different sets
    # of crashes, not other ones.
    for slug in ("barcelona", "catalonia", "severity"):
        summary = _plain(re.search(r'<p class="summary">(.*?)</p>', pages[slug], re.S).group(1))
        assert "cover different sets of crashes" in summary, slug
        assert "cover other crashes" not in summary, slug
    assert "set beside DGT's records of the city in totals by month only" in _plain(
        pages["sources"]
    )
    # The module that builds it no longer says Barcelona is compared with nothing.
    assert "compared with nothing" not in crosssource.__doc__
    assert "barcelona_vs_dgt" in crosssource.__doc__
    assert "DGT's definition (Orden INT/2223/2014, annex II.B, 1.c)" in crosssource.__doc__


def _fisher(a: pd.Series, b: pd.Series) -> float:
    from scipy import stats

    table = [[int(a.events), int(a.n - a.events)], [int(b.events), int(b.n - b.events)]]
    return float(stats.fisher_exact(table)[1])


def _tied(frame: pd.DataFrame, dimension: str) -> tuple[pd.Series, list[pd.Series]]:
    """A dimension's group with the highest share, among groups of at least 30, and every other
    group that a two-sided test at 5% cannot tell apart from it."""
    groups = frame[(frame.dimension == dimension) & (frame.n >= 30) & (frame.level != "all")]
    groups = groups[~groups.level.isin(["not recorded"])]
    groups = groups[~groups.level.str.startswith("not determined")]
    groups = groups.sort_values("share", ascending=False, kind="stable")
    first = groups.iloc[0]
    return first, [row for _, row in groups.iloc[1:].iterrows() if _fisher(first, row) >= 0.05]


def _causes(crashes: pd.DataFrame) -> pd.DataFrame:
    """Every cause the police recorded in at least 30 crashes, from their three lists (driver
    causes, contributing factors and pedestrian causes), the highest share first."""
    named = crashes[
        crashes.dimension.isin(["cause recorded", "pedestrian cause"])
        & ~crashes.level.isin(["all", "not determined (driver)", "none recorded"])
        & (crashes.n >= 30)
    ]
    return named.sort_values("share", ascending=False, kind="stable")


def test_barcelona_ranks_only_what_a_test_of_the_difference_supports(
    pages: dict[str, str],
) -> None:
    # Each superlative is tested against every group in its figure or table, not only against
    # the runner-up: a small group far down the ranking can be as uncertain as the next one.
    text = pages["barcelona"]
    people = _table("bcn_person_severity_share")
    crashes = _table("bcn_crash_severity_share")
    # Road users: a plain "the road users most often" only when a test tells pedestrians apart
    # from every other road user; otherwise the groups it cannot are named with their counts.
    first, tied = _tied(people, "road user")
    assert first.level == "pedestrian"
    assert "Pedestrians and people aged 75 and over were most often seriously hurt" not in text
    plain = "Pedestrians were the road users most often seriously hurt"
    if tied:
        assert plain not in text
        assert "Pedestrians were among the road users most often seriously hurt" in text
        assert "pedestrians have the highest share" not in text
        for row in tied:
            assert f"({_fmt_int(row.events)} of {_fmt_int(row.n)})" in text, row.level
    else:
        assert plain in text
    # Age bands: the oldest are said to be the age group most often seriously hurt, which a test
    # against every younger band supports. The heading says that alone, and the first sentence
    # below it gives their share with its interval and the range of the others.
    oldest, tied = _tied(people, "age band")
    assert oldest.level == "75+" and not tied
    younger = people[(people.dimension == "age band") & ~people.level.isin(["75+", "not recorded"])]
    assert (
        '<h2 id="age">People aged 75 and over were the age group most often seriously hurt</h2>'
        f"<p>Of the people aged 75 and over in these crashes, {_fmt_pct(oldest.share)} were "
        f"seriously injured or killed (95% interval {_interval(oldest)}); in every younger age band "
        f"the share lies between {_fmt_pct(younger.share.min())} and "
        f"{_fmt_pct(younger.share.max())} (Figure " in text
    )
    # Crash types: the same rule.
    first, tied = _tied(crashes, "crash type")
    plain = "Crashes in which a pedestrian was struck were most often serious"
    if tied:
        assert plain not in text and "were among the most often serious" in text
        for row in tied:
            assert f"({_fmt_pct(row.share)} of {_fmt_int(row.n)})" in text, row.level
    else:
        assert plain in text
    assert "more than twice the average" not in text
    # Recorded causes: the highest share is quoted with the interval that allows for its being
    # the highest of every cause ranked, whichever list it comes from, and beside every cause a
    # test cannot tell apart from it, each under its list, since the lists share names.
    causes = _causes(crashes)
    top = causes.iloc[0]
    tied = [row for _, row in causes.iloc[1:].iterrows() if _fisher(top, row) >= 0.05]
    assert "a serious or fatal injury was most often recorded where" not in text
    low, high = proportion_confint(
        int(top.events), int(top.n), alpha=0.05 / len(causes), method="wilson"
    )
    assert (
        f"{100 * low:.1f}–{100 * high:.1f}% allowing for its being the highest of "
        f"{len(causes)} causes" in text
    )
    for row in tied:
        assert f"({_fmt_pct(row.share)} of {_fmt_int(row.n)})" in text, row.level
    assert [(row.level, row.n) for row in tied] == [
        ("crossing outside a pedestrian crossing", 140),
        ("disobeying the traffic light", 204),
        ("walking on the carriageway", 53),
        ("not giving way to the right (driver)", 67),
    ]
    assert (
        "With so few crashes that share cannot be told apart from the next four, the pedestrian "
        "causes crossing outside a pedestrian crossing (" in text
    )
    assert "and the driver cause not giving way to the right (" in text
    # Shares whose difference a test cannot establish are not said to differ, or to be alike.
    assert "differ little" not in text
    assert "for women" in text and "cannot be told apart: their ratio is" in text
    assert "which reflects which drivers were tested" not in text
    assert "a difference the data cannot tell from chance" in text


def test_barcelona_notes_list_every_cause_the_page_ranks(pages: dict[str, str]) -> None:
    crashes = _table("bcn_crash_severity_share")
    causes = _causes(crashes)
    notes = _notes(pages["data"], "barcelona-method")
    listed = notes[notes.index('<h3 id="barcelona-causes">') :]
    kinds = {
        " (driver)": "driver cause",
        " (mediate)": "contributing factor",
        "": "pedestrian cause",
    }
    wanted = set()
    for row in causes.itertuples():
        suffix = next(s for s in kinds if row.level.endswith(s))
        name = row.level.removesuffix(suffix)
        wanted.add((name[:1].upper() + name[1:], kinds[suffix], _fmt_int(row.n), str(row.events)))
    rows = [
        tuple(_plain(cell) for cell in re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, re.S)[:4])
        for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", listed, re.S)
    ]
    # A header row, then one row for each cause: none is missing and none is added.
    assert len(rows) == len(causes) + 1 and set(rows[1:]) == wanted
    # What the list leaves out is said, with where to find it, on both pages; the list is not
    # called every recorded cause.
    rest = '<a href="tables/bcn_crash_severity_share.csv">table of crashes with a serious'
    page = pages["barcelona"]
    assert "Every cause recorded in at least 30 crashes</h3>" in listed and rest in listed
    assert "list every cause recorded in at least 30 crashes; the others are in the" in page
    assert rest in page
    for source in (page, pages["data"]):
        assert "very recorded cause" not in source
    # The pedestrian causes are counted with the other lists, and named among the records'
    # fields and beside the file that holds them.
    of_pedestrians = crashes[crashes.dimension == "pedestrian cause"].set_index("level").n
    held = int(of_pedestrians.drop("none recorded").sum())
    assert held == int(of_pedestrians.sum() - of_pedestrians["none recorded"]) == 521
    assert f"and a pedestrian cause for {_fmt_int(held)}." in listed
    assert "contributing factors, driver causes and pedestrian causes" in _plain(pages["data"])
    sources = (PROJECT_ROOT / "docs/data_sources.md").read_text(encoding="utf-8")
    assert "the cause recorded for a pedestrian, blank when none was" in sources


def test_barcelona_compares_riders_by_tests_of_the_difference(
    pages: dict[str, str], mutate
) -> None:
    from dgt_stats.site import regional

    people = _table("bcn_person_severity_share")
    users = people[people.dimension == "road user"].set_index("level")
    car, motorcycle = users.loc["car driver"], users.loc["motorcycle driver"]
    riders = {
        "cyclists": "bicycle driver",
        "moped riders": "moped driver",
        "personal mobility vehicle riders": "personal mobility vehicle driver",
    }
    for level in riders.values():
        row = users.loc[level]
        assert row.share > car.share and _fisher(row, car) < 0.05, level
    lower = [name for name, level in riders.items() if _fisher(users.loc[level], motorcycle) < 0.05]
    assert lower == ["cyclists"]
    shares = {name: _fmt_pct(users.share[level]) for name, level in riders.items()}
    start = (
        f"The shares for cyclists ({shares['cyclists']}), moped riders ({shares['moped riders']}) "
        "and personal mobility vehicle riders "
        f"({shares['personal mobility vehicle riders']}) are higher than that of car drivers"
    )
    assert (
        f"{start}; of the three, only that of cyclists is lower than that of motorcyclists "
        "beyond chance." in pages["barcelona"]
    )
    assert "lie between those of car drivers and motorcyclists" not in pages["barcelona"]

    # The sentence follows the tests, whichever of the three they put below motorcyclists.
    def with_events(events: dict[str, int]):
        def change(frame: pd.DataFrame) -> pd.DataFrame:
            for level, count in events.items():
                row = (frame.dimension == "road user") & (frame.level == level)
                frame.loc[row, "events"] = count
                frame.loc[row, "share"] = count / frame.loc[row, "n"]
            return frame

        return change

    captions = json.loads((FIGURES_DIR / "captions.json").read_text(encoding="utf-8"))
    for events, ending in (
        (
            {"moped driver": 3, "personal mobility vehicle driver": 5},
            " and lower than that of motorcyclists, each beyond chance.",
        ),
        (
            {"moped driver": 3},
            "; of the three, only those of cyclists and moped riders are lower than that of "
            "motorcyclists beyond chance.",
        ),
        (
            {"bicycle driver": 18},
            ", but none of them can be told apart from that of motorcyclists.",
        ),
    ):
        mutate("bcn_person_severity_share", with_events(events))
        assert f"are higher than that of car drivers{ending}" in regional.page_barcelona(captions)


def test_barcelona_rear_end_group_takes_in_all_three_codes(pages: dict[str, str]) -> None:
    crashes = _table("bcn_crash_severity_share")
    types = crashes[crashes.dimension == "crash type"].set_index("level")
    codes = crashes[crashes.dimension == "crash-type code as recorded"].set_index("level")
    three = codes.loc[["Abast", "Abast multiple", "Encalç"]]
    # The codes keep the file's own terms, each with its English beside it, and the crashes with
    # no code are a level of their own rather than an empty cell.
    assert set(three.label) == {
        "rear-end collision",
        "multiple rear-end collision",
        "rear collision while catching up",
    }
    assert codes.label["blank"] == "not recorded" and "" not in codes.index
    assert codes.n["blank"] == types.n["not recorded"]
    by_vehicles = crashes[crashes.dimension == "rear-end code by vehicles involved"]
    assert by_vehicles.label.str.contains("rear").all()
    assert not by_vehicles.label.str.contains("Abast|Encalç").any()
    rear_end = types.loc["rear-end collision"]
    assert rear_end.n == three.n.sum() and rear_end.events == three.events.sum()
    assert "multiple rear-end collision" not in types.index
    assert f"{_fmt_pct(rear_end.share)} of {_fmt_int(rear_end.n)} crashes" in pages["barcelona"]
    notes = _notes(pages["data"], "barcelona-method")
    assert "a crash type of their own" not in notes
    assert "The rear-end group joins three codes" in notes


def test_barcelona_says_how_many_people_the_figure_by_age_leaves_out(
    pages: dict[str, str],
) -> None:
    people = _table("bcn_person_severity_share")
    ages = people[people.dimension == "age band"].set_index("level")
    no_age = ages.loc["not recorded"]
    assert (no_age.n, no_age.events) == (101, 0)
    drawn = int(ages.n.drop("not recorded").sum())
    assert drawn + no_age.n == int(people[people.dimension == "road user"].n.sum())
    notes = _notes(pages["data"], "barcelona-method")
    assert (
        f"The figure by age leaves out the {_fmt_int(no_age.n)} people whose outcome was "
        "recorded but not their age, none of them seriously or fatally injured." in notes
    )


def test_barcelona_shares_with_the_unrecorded_people_counted_in() -> None:
    people = _table("bcn_person_severity_share")
    # Counted in as not seriously hurt, the people without a recorded outcome add to each
    # group's people and to none of its serious injuries.
    assert (people.n_incl_unrecorded >= people.n).all()
    recomputed = people.events / people.n_incl_unrecorded
    assert np.allclose(people.share_incl_unrecorded, recomputed, rtol=1e-5)


def test_catalonia_notes_count_the_rows_that_probably_record_a_crash_twice(
    pages: dict[str, str],
) -> None:
    from dgt_stats.site.regional import _count_word

    notes = _notes(pages["data"], "catalonia-method")
    checks = _table("mq_cat_checks").set_index("check").value
    same = _fmt_int(checks["pairs of rows sharing them at the same minute"])
    apart = _fmt_int(checks["pairs of rows sharing them one minute apart"])
    assert "no row is an exact copy of another" in notes
    assert "Otherwise the file is consistent" not in notes
    assert f"{same} pairs of rows match that way at the same minute, against {apart} pairs" in notes
    # The rows that differ only in the time are counted with the time's band left out as well
    # (quality.differ_only_in_time), and none of them is among the rows repeated at the same
    # minute, so the notes count them as more rows.
    only_time = int(checks["rows identical in every source column except the time"])
    both = (
        "rows identical in every source column except the time that also share another row's "
        "date and minute"
    )
    assert int(checks[both]) == 0
    assert (
        f"{_count_word(only_time)} more rows are identical to another in everything but the time"
        in notes
    )
    # DGT's records equal the file's fatal crashes in every province-year, repeats included.
    shared = _table("cat_vs_dgt_province_year")
    assert (shared.cat_crashes_fatal == shared.dgt_crashes_fatal_24h).all()
    repeated = int(shared.cat_crashes_fatal_repeated.sum())
    fatal = int(checks["fatal rows in those groups beyond the first of each"])
    assert 0 < repeated <= fatal
    assert (
        "so the national counts probably include these repeats too: "
        f"{_count_word(repeated)} of the {_count_word(fatal)} fatal rows fall in "
        f"{shared.year.min()}–{shared.year.max()}." in notes
    )


def test_severity_page_does_not_say_uneven_recording_rules_out_a_predictive_model(
    pages: dict[str, str],
) -> None:
    text = pages["severity"]
    assert "too unevenly between provinces to train a predictive model" not in text


def test_model_scores_come_from_the_tables(pages: dict[str, str]) -> None:
    text, notes = pages["severity-models"], pages["data"]
    scores = _table("sev_rolling_scores")
    pooled = scores[scores.subset.str.fullmatch(r"\d{4}-\d{4}")].set_index("estimator")
    calc, table = pooled.loc["model"], pooled.loc["road_x_crash_table"]
    trees = pooled.loc["boosted_trees"]
    # Ranking is given as ROC-AUC to two decimals, and a difference of two to three, so that
    # rounding does not move a small lead's ends.
    assert f"is {calc.roc_auc:.2f} and the table's {table.roc_auc:.2f}" in text
    assert f"({trees.roc_auc:.2f}) but gives no interval" in notes
    # The lead gives the score in words, and the page names it first where it says what it is; a
    # table's columns name it too.
    main = _prose(text)
    assert f"above a non-fatal one {_fmt_pct(calc.roc_auc, 0)} of the time." in main
    explained = "the model's ROC-AUC, the chance that it rates a fatal crash above a non-fatal one"
    assert main.index("ROC-AUC") == main.index(explained) + len("the model's ")
    for header in ("ROC-AUC, model", "ROC-AUC, table"):
        assert text.count(f"{header}</th>") == 2, header
    assert "ROC-AUC, same model fitted in the test crashes</th>" in text
    gap = _table("sev_comparison").set_index(["subset", "estimator", "metric"])
    lead = gap.loc[(calc.subset, "road_x_crash_table", "roc_auc_minus_model")]
    assert f"lead is {-lead.high:.3f}–{-lead.low:.3f} (95% interval)" in text
    assert _fmt_pct(calc.mean_predicted) in text and _fmt_pct(calc.prevalence) in text
    # The contrasts lead, predicted against observed follows the ranking, and no score box.
    body = text[text.find("<main>") : text.find("</main>")]
    assert body.find("sev1_predicted_observed") < body.find("sev2_held_out")
    assert 'class="key-result"' not in body
    calibration = _table("sev_calibration")
    model = calibration[calibration.estimator == "model"].sort_values("group")
    top = model.tail(2).positives.sum() / model.tail(2).n.sum()
    assert f"rated most likely to have been fatal, {_fmt_pct(top, 0)} were" in text


def _outside(row: pd.Series) -> bool:
    return not row.observed_low <= row.mean_predicted <= row.observed_high


def test_model_page_says_where_its_estimates_miss_and_what_moves_them(
    pages: dict[str, str],
) -> None:
    text = _main(pages["severity-models"])
    assert "On on" not in text
    scores = _table("sev_rolling_scores")
    by_subset = scores.set_index(["subset", "estimator"])
    # The urban miss in the province of Barcelona is placed outside the city, with the city's
    # own result beside it; the Catalonia-wide figure is no longer put next to the province's.
    city = by_subset.loc[("Barcelona city, urban streets", "model")]
    rest = by_subset.loc[("urban streets in the province of Barcelona outside the city", "model")]
    assert not _outside(city) and _outside(rest)
    assert (
        f"on Barcelona city's streets the estimates were close ({_fmt_pct(city.mean_predicted)} "
        f"estimated and {_fmt_pct(city.prevalence)} observed" in text
    )
    assert (
        f"they ran high ({_fmt_pct(rest.mean_predicted)} estimated and "
        f"{_fmt_pct(rest.prevalence)} observed" in text
    )
    assert "On urban streets outside Barcelona city the estimates ran high" not in text
    # A group inside its interval by less than 0.1 points is named: just inside it where the
    # figures printed show that, at its end where the estimate and that end print alike.
    cells = scores[scores.subset.str.startswith("province and zone: ")]
    model_cells = cells[cells.estimator == "model"]
    edge = model_cells[
        ~model_cells.apply(_outside, axis=1)
        & (
            model_cells[["mean_predicted", "observed_high"]].diff(axis=1).observed_high.abs()
            < 0.001
        )
    ]
    assert len(edge) == 1 and edge.subset.iloc[0].endswith("Barcelona|interurban")
    at_end = edge.iloc[0]
    printed = _fmt_pct(at_end.mean_predicted)
    assert printed == _fmt_pct(at_end.observed_high)
    assert (
        "It lay at the interval's upper end on interurban roads in the province of Barcelona "
        f"({printed} estimated and {_fmt_pct(at_end.prevalence)} observed, "
        f"{100 * at_end.observed_low:.1f}–{printed})." in text
    )
    # The misses without the option of a level for each province, counted from the table.
    misses = int(model_cells.apply(_outside, axis=1).sum())
    flat = cells[cells.estimator == "model_without_province_option"]
    words = {3: "three", 5: "five", 12: "twelve"}
    assert (
        f"its estimates miss in {words[int(flat.apply(_outside, axis=1).sum())]} of the "
        f"{words[len(model_cells)]} province-and-road groups instead of {words[misses]}" in text
    )
    # Scored with the crashes left out for their owner field, Barcelona's interurban estimate
    # falls below its interval with their network read from the road's name and just inside it
    # with all of them on the regional network: the verdict depends on the rule, and the page
    # gives both.
    left = _table("sev_left_out_scores").set_index(["network", "subset", "estimator"])
    cell = ("province and zone: Barcelona|interurban", "model")
    by_name = left.loc[("read from the road's name", *cell)]
    regional = left.loc[("all on the regional network", *cell)]
    assert by_name.mean_predicted < by_name.observed_low
    assert regional.observed_low <= regional.mean_predicted < regional.observed_low + 0.001
    assert "whether their network is read from the road's name or all of them are put" in text
    assert (
        "In the province of Barcelona they fall below it under the first rule "
        f"({_fmt_pct(by_name.mean_predicted)} estimated and {_fmt_pct(by_name.prevalence)} "
        "observed" in text
    )
    assert f"just inside it under the second ({_fmt_pct(regional.mean_predicted)})" in text
    # The rules differ only in how the left-out crashes are placed: the same crashes, outcomes
    # and kept crashes' estimates under both.
    by_rule = left.reset_index().groupby("network")
    assert by_rule.n.apply(tuple).nunique() == 1 and by_rule.prevalence.apply(tuple).nunique() == 1
    urban = left.reset_index()
    urban = urban[urban.subset.str.endswith("|urban")].groupby("network").mean_predicted
    assert urban.apply(tuple).nunique() == 1
    # The options the rule chose from are not said to be untouched by the test years.
    assert "were set after earlier results on these years had been seen" in text


HEAVY = ("users", "heavy_vehicle")
AVERAGE = "every fitted crash"
PERIODS = ["2010-2016", "2017-2023"]


def _prose(page: str) -> str:
    """A page's main text without its tags, as a reader sees it.

    The tags go before the entities are read: the sign in “p < 0.001” opens none, and would take
    the rest of its paragraph with it.
    """
    main = page[page.find("<main>") : page.find("</main>")]
    return _plain(main).replace(" ,", ",")


def _ratio(row: pd.Series, between: str = " (") -> str:
    end = ")" if between.endswith("(") else ""
    return f"{row.ratio:.2f}{between}{row.ratio_low:.2f}–{row.ratio_high:.2f}{end}"


def _from_the_reference(base: str = "interurban") -> pd.DataFrame:
    contrasts = _table("sev_contrasts")
    return contrasts[contrasts.base == base].set_index(["input", "level"])


def _under(variant: str) -> pd.DataFrame:
    """The contrasts from the reference crash with one choice made otherwise."""
    rows = _table("sev_sensitivity")
    return rows[(rows.variant == variant) & (rows.base == "interurban")].set_index(
        ["input", "level"]
    )


def test_the_model_page_leads_with_the_heavy_vehicle_averaged_over_the_crashes(
    pages: dict[str, str],
) -> None:
    text = _prose(pages["severity-models"])
    average = _from_the_reference(AVERAGE).loc[HEAVY]
    fitted = _under("published").crashes.iloc[0]
    headline = (
        f"Averaged over the {_fmt_int(fitted)} crashes it is fitted on, each as recorded but for "
        "the heavy vehicle, the model's estimated fatal share with a truck or bus involved is "
        f"{average.ratio:.2f} times its estimate without one (95% interval "
        f"{average.ratio_low:.2f}–{average.ratio_high:.2f})."
    )
    assert headline in text
    # It opens the section, before the reference crash and its table.
    section = text[text.index("Crashes involving a heavy vehicle: about twice the fatal share") :]
    assert section.index(headline) < section.index("reference crash")
    # The range is that of the averaged ratio in every variant and in both periods' refits.
    variants, refits = _table("sev_sensitivity"), _table("sev_stability")
    ratios = [
        *variants[variants.base == AVERAGE].ratio,
        *refits[(refits.base == AVERAGE) & refits.subset.isin(PERIODS)].ratio,
    ]
    assert len(ratios) == variants.variant.nunique() + 2
    assert 1.75 <= min(ratios) <= max(ratios) <= 2.25
    assert (
        "It is about twice in every version of the model tried, from "
        f"{min(ratios):.2f} to {max(ratios):.2f} times:" in text
    )
    # Neither the reference crash nor the heavy vehicle is presented as more than it is: the crash
    # is one of a kind recorded a few hundred times, and other inputs move the share more.
    for claim in ("typical", "largest estimated increase", "largest contrast", "largest increase"):
        assert claim not in text.lower(), claim


def test_the_model_page_gives_the_averaged_ratio_by_kind_of_road(pages: dict[str, str]) -> None:
    from dgt_stats.severity_model import AVERAGE_ZONE_BASES

    text = _prose(pages["severity-models"])
    urban, interurban, town = (
        _from_the_reference(AVERAGE_ZONE_BASES[zone]).loc[HEAVY]
        for zone in ("urban", "interurban", "through_town")
    )
    assert min(row.ratio_low for row in (urban, interurban, town)) > 1
    assert (
        f"By kind of road the averaged ratio is {_ratio(urban)} on urban streets, "
        f"{_ratio(interurban)} on interurban roads and {_ratio(town)} on roads through towns, where "
        "the published model gives the provincial average instead."
    ) in text
    # What such an average does, so that nobody reads it as adding a vehicle to a crash.
    assert (
        "Each average changes the heavy vehicle alone and keeps the recorded number of vehicles and "
        "pedestrians, so it also reads the model's term in crashes that could not hold one more"
    ) in text
    # The urban average holds a term that the records bear out only beside a pedestrian or a rider.
    additive = _table("sev_additivity").set_index(["zone", "vulnerable_user", "units"]).loc["urban"]
    clear = additive[additive.ratio_low > 1]
    assert list(clear.index) == [(True, "any")]
    assert (
        "On urban streets the records show a clear excess only where a pedestrian, a cyclist or a rider "
        "was involved" in text
    )
    # The three averages count every fitted crash with a heavy vehicle once.
    every = _from_the_reference(AVERAGE).loc[HEAVY]
    assert every.crashes_with_level == sum(
        row.crashes_with_level for row in (urban, interurban, town)
    )


def test_the_worked_examples_sit_beside_the_crashes_recorded_like_them(
    pages: dict[str, str],
) -> None:
    from dgt_stats.metrics import share_ratio
    from dgt_stats.severity_model import WORKED_EXAMPLES

    page = _main(pages["severity-models"])
    body = page[page.index("<tbody>") : page.index("</tbody>")]
    table = [
        [" ".join(cell.split()) for cell in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.S)]
        for row in re.findall(r"<tr>(.*?)</tr>", body, re.S)
    ]
    contrasts = _from_the_reference()
    nearest = _table("sev_nearest_crashes").set_index(["input", "level"])
    assert list(nearest.index) == [("reference", "reference"), *WORKED_EXAMPLES]
    assert len(table) == len(nearest)
    outside = []
    for (example, like), row in zip(nearest.iterrows(), table):
        assert len(row) == 6, example
        if example == ("reference", "reference"):
            base = contrasts.iloc[0]
            share, ends = (
                base.base_probability,
                (base.base_probability_low, base.base_probability_high),
            )
            assert row[2] == "1"
        else:
            estimate = contrasts.loc[example]
            share, ends = (
                estimate.probability,
                (estimate.probability_low, estimate.probability_high),
            )
            assert row[2] == _ratio(estimate)
        assert row[1] == f"{_fmt_pct(share)} ({100 * ends[0]:.1f}–{_fmt_pct(ends[1])})", example
        assert row[3] == _fmt_int(like.crashes), example
        assert row[4] == (
            f"{_fmt_pct(like.fatal_share)} "
            f"({100 * like.fatal_share_low:.1f}–{_fmt_pct(like.fatal_share_high)})"
        ), example
        assert row[5] == _fmt_pct(like.model_mean), example
        if not like.fatal_share_low <= like.model_mean <= like.fatal_share_high:
            outside.append(example)
    # The two rows whose mean estimate lies outside the recorded interval are named under the table.
    assert outside == [("reference", "reference"), ("road", "urban_street")]
    text = _prose(pages["severity-models"])
    reference, street = (nearest.loc[example] for example in outside)
    assert (
        f"The model puts the reference crash too low: of the {_fmt_int(reference.crashes)} "
        f"recorded collisions like it {_fmt_pct(reference.fatal_share)} were fatal, against a "
        f"mean estimate of {_fmt_pct(reference.model_mean)}. That raises the ratios to it, and all "
        "but the urban street's lie above those of the recorded shares. The model puts the crash on "
        "an urban street too low by a larger factor "
        f"({_fmt_pct(street.fatal_share)} of {_fmt_int(street.crashes)} recorded, "
        f"{_fmt_pct(street.model_mean)} estimated), so its ratio lies below, though the gap is "
        "within chance." in text
    )
    # Each printed ratio beside that of the recorded shares, with its interval.
    recorded = {
        example: share_ratio(
            *nearest.loc[example, ["fatal", "crashes"]], *reference[["fatal", "crashes"]]
        )
        for example in WORKED_EXAMPLES
    }
    printed = contrasts.ratio[list(WORKED_EXAMPLES)]
    below = [example for example, (ratio, _, _) in recorded.items() if printed[example] <= ratio]
    assert below == outside[1:]
    assert recorded[below[0]][1] < printed[below[0]] < recorded[below[0]][2]
    assert street.model_mean / street.fatal_share < reference.model_mean / reference.fatal_share
    # No row changes the weather of a crash in clear daylight on a dry road.
    assert "heavy rain" not in text.lower()
    assert 'href="tables/sev_nearest_crashes.csv"' in pages["severity-models"]


def test_the_model_page_says_what_a_term_for_the_reference_collisions_changes(
    pages: dict[str, str],
) -> None:
    from dgt_stats import severity_model

    text = _prose(pages["severity-models"])
    published = _from_the_reference()
    with_term = [
        _under(severity_model.WITH_FRONT_SIDE_CARS),
        _under(severity_model.WITH_FRONT_SIDE_VEHICLES),
    ]
    raised = [("crash_type", level) for level in ("head_on", "run_off_road", "pedestrian_struck")]
    before = published.loc[raised].ratio
    after = pd.concat([rows.loc[raised].ratio for rows in with_term])
    heavy = [rows.loc[HEAVY].ratio for rows in with_term]
    street = ("road", "urban_street")
    # Every worked example whose ratio leaves its interval with either set of terms is named, and
    # each of them falls below it.
    for rows in with_term:
        ratio = rows.ratio[list(severity_model.WORKED_EXAMPLES)]
        ends = published.loc[ratio.index]
        assert set(ratio.index[ratio < ends.ratio_low]) == {*raised, HEAVY, street}
        assert not (ratio > ends.ratio_high).any()
    averages = _table("sev_sensitivity")
    averages = averages[averages.base == AVERAGE].set_index("variant").ratio
    assert (
        "five of the table's ratios fall below their intervals: those of a head-on collision, a "
        f"car running off the road and a pedestrian struck, from {before.min():.2f}–"
        f"{before.max():.2f} to {after.min():.2f}–{after.max():.2f}; a heavy vehicle's, from "
        f"{published.loc[HEAVY].ratio:.2f} to {heavy[0]:.2f} or {heavy[1]:.2f}, depending on the "
        f"terms; and an urban street's, from {published.loc[street].ratio:.2f} to "
        f"{with_term[0].loc[street].ratio:.2f}." in text
    )
    assert "they were found on every year, the test years included" in text
    # Hardly: by less than a twentieth, about half of what the average's interval allows.
    with_terms = averages[
        [severity_model.WITH_FRONT_SIDE_CARS, severity_model.WITH_FRONT_SIDE_VEHICLES]
    ]
    assert (with_terms / averages["published"] - 1).abs().max() < 0.05
    assert (
        "The average over all crashes hardly depends on them "
        f"({with_terms.iloc[0]:.2f} or {with_terms.iloc[1]:.2f} with them, "
        f"{averages['published']:.2f} without)." in text
    )


def test_model_page_gives_the_contrasts_under_other_choices(pages: dict[str, str]) -> None:
    text = _prose(pages["severity-models"])
    contrasts = _from_the_reference()
    # What the intervals leave out is said once, where the other choices follow.
    assert (
        "The estimates' intervals cover only the uncertainty of the model's coefficients, for the "
        "choices it was built with, and some of those choices move the estimates." in text
    )
    assert text.count("uncertainty of the") == 1
    # The intervals are centred on terms the penalty shrinks: how often they hold the model's own.
    coverage = _table("sev_interval_coverage").set_index("level")
    street = coverage.loc["urban_street"]
    others = coverage.ratio_coverage.drop(index=["reference", "urban_street"])
    assert (
        f"In {street.simulated_sets} sets of outcomes drawn from the model itself, each refitted, "
        f"that row's ratio averaged {street.mean_refitted_ratio:.2f} where the model's own is "
        f"{street.ratio:.2f}, and its 95% interval held the model's own in "
        f"{street.simulated_sets * street.ratio_coverage:.0f} of them. Those of the other rows held "
        f"theirs in {street.simulated_sets * others.min():.0f}–"
        f"{street.simulated_sets * others.max():.0f}." in text
    )
    kept = _under("kept, network read from the road's name")
    heavy, run_off = kept.loc[HEAVY], ("crash_type", "run_off_road")
    assert (
        f"they would put the reference crash at {_fmt_pct(heavy.base_probability)} and the same "
        f"crash with a heavy vehicle at {_fmt_pct(heavy.probability)} (ratio {heavy.ratio:.2f}), "
        f"and the ratio of a car running off the road at {kept.loc[run_off].ratio:.2f}, below its "
        "interval." in text
    )
    assert kept.loc[run_off].ratio < contrasts.loc[run_off].ratio_low
    # The crashes left out are those on conventional roads with such an owner: most of the
    # crashes on urban streets the model is fitted on have one too.
    assert "crashes on conventional roads whose owner is recorded as “other” or left blank" in text
    assert "crashes whose road owner is recorded" not in text
    assert "a choice made after results on every year had been seen" in text
    # Under the other specification the reference crash's share and two of the worked examples'
    # ratios leave their intervals.
    other = _under("the other specification at its own best penalty")
    street, limit = ("road", "urban_street"), ("speed_limit", "40_50")
    reference = contrasts.iloc[0]
    assert float(other.base_probability.iloc[0]) < float(reference.base_probability_low)
    assert (
        f"It puts the reference crash at {_fmt_pct(other.base_probability.iloc[0])}, below its "
        f"interval ({100 * reference.base_probability_low:.1f}–"
        f"{_fmt_pct(reference.base_probability_high)}), and two ratios outside theirs: "
        f"{other.loc[street].ratio:.2f} instead of "
        f"{contrasts.loc[street].ratio:.2f} on an urban street, and {other.loc[limit].ratio:.2f} "
        f"instead of {contrasts.loc[limit].ratio:.2f} at a posted limit of 40–50 km/h." in text
    )
    # A crash within a junction, a head-on collision and a low posted limit read differently from
    # the reference crash on an urban street.
    urban = _from_the_reference("urban")
    junction, head_on = ("junction", "junction"), ("crash_type", "head_on")
    assert (
        "From the interurban reference crash, one within a junction carries "
        f"{contrasts.loc[junction].ratio:.2f} times the share of one between junctions. From the "
        "same crash on an urban street the model finds no clear difference within a junction "
        f"({_ratio(urban.loc[junction], ', ')}) or for a head-on collision "
        f"({_ratio(urban.loc[head_on], ', ')}), and a higher share at a posted limit of "
        f"40–50 km/h than where the generic limit applied ({_ratio(urban.loc[limit], ', ')})."
        in text
    )
    # Each changed circumstance was recorded often enough in the reference's light and hours, and
    # the sentence says that the other circumstances of those crashes vary.
    from dgt_stats.severity_model import WORKED_EXAMPLES

    fewest = contrasts.loc[list(WORKED_EXAMPLES)].crashes_like_scenario.min()
    assert (
        f"Each changed circumstance was recorded on at least {_fmt_int(fewest)} crashes in clear "
        "daylight between 10:00 and 13:59, as in the reference crash, whatever their crash type "
        "and road users." in text
    )
    # The lead over the table that also splits by heavy vehicle is given to three decimals, as two
    # would print its lower end 0.006 as 0.01.
    gap = _table("sev_comparison").set_index(["subset", "estimator", "metric"])
    gap = gap.loc[("2016-2023", "road_x_crash_x_heavy_table", "roc_auc_minus_model")]
    assert f"the lead is smaller, {-gap.high:.3f}–{-gap.low:.3f} (95% interval)" in text
    assert 'href="tables/sev_sensitivity.csv"' in pages["severity-models"]


def test_the_model_page_reads_urban_collisions_within_chance(pages: dict[str, str]) -> None:
    text = _prose(pages["severity-models"])
    additive = _table("sev_additivity").set_index(["zone", "vulnerable_user", "units"])

    def shares(row: pd.Series) -> list[str]:
        """The shares with a heavy vehicle and without one, each with its interval."""
        return [
            f"{_fmt_pct(row[share])} ({100 * row[f'{share}_low']:.1f}–"
            f"{_fmt_pct(row[f'{share}_high'])})"
            for share in ("share_with_heavy_vehicle", "share_without_heavy_vehicle")
        ]

    riders = additive.loc[("urban", True, "any")]
    collisions = additive.loc[("urban", False, "two or more")]
    assert (
        f"{_fmt_pct(riders.share_with_heavy_vehicle)} of crashes with a truck or bus were fatal "
        f"against {_fmt_pct(riders.share_without_heavy_vehicle)} of those without one" in text
    )
    assert riders.ratio_low > 1 and collisions.ratio_low < 1 < collisions.ratio_high
    with_heavy, without = shares(collisions)
    assert (
        f"in crashes of two or more vehicles with no such road user, {with_heavy} against "
        f"{without}, a difference within chance" in text
    )
    # How sure the records are that the two terms do not simply add up, by kind of road, without
    # the test's name.
    interurban = additive.loc[("interurban", True, "any")]
    assert riders.p_value < 0.001 < interurban.p_value < 0.05
    assert (
        "A term for a heavy vehicle together with such a road user improves the fit on urban "
        "streets (p < 0.001) and, less clearly, on interurban roads "
        f"(p = {interurban.p_value:.2f})" in text
    )
    assert "likelihood" not in text
    # Not all of them are collisions, and crashes of one vehicle alone are not among them.
    assert "between motor vehicles alone" not in text
    assert 'href="tables/sev_additivity.csv"' in pages["severity-models"]


def test_the_model_page_cannot_tell_which_ranks_better_through_towns(
    pages: dict[str, str],
) -> None:
    text = _prose(pages["severity-models"])
    subset = "zone: through_town"
    scores = _table("sev_rolling_scores").set_index(["subset", "estimator"])
    model, table = scores.loc[(subset, "model")], scores.loc[(subset, "road_x_crash_table")]
    gap = _table("sev_comparison").set_index(["subset", "estimator", "metric"])
    gap = gap.loc[(subset, "road_x_crash_table", "roc_auc_minus_model")]
    assert gap.low < 0 < gap.high
    assert (
        f"On roads through towns it reaches {model.roc_auc:.2f} and the table "
        f"{table.roc_auc:.2f}, but the {_fmt_int(model.n)} crashes there, "
        f"{_fmt_int(model.positives)} of them fatal, are too few to tell which ranks better: the "
        f"model's lead lies between {-gap.high:.3f} and {-gap.low:.3f} (95% interval)."
    ).replace("-", "−") in text.replace("-", "−")
    assert "does not beat the table" not in text
    assert "except on roads through towns" not in text
    # Nor, on urban streets too, whether it ranks better than the table split by heavy vehicle.
    gaps = _table("sev_comparison").set_index(["estimator", "metric", "subset"])
    gaps = gaps.loc[("road_x_crash_x_heavy_table", "roc_auc_minus_model")]
    lead = {
        zone: (-gaps.high[f"zone: {zone}"], -gaps.low[f"zone: {zone}"])
        for zone in ("interurban", "urban", "through_town")
    }
    assert lead["interurban"][0] > 0 > max(lead["urban"][0], lead["through_town"][0])
    assert (
        "Against the table that also splits by heavy vehicle, the lead within one kind of road is "
        "clear only on interurban roads ({:.3f}–{:.3f}, 95% interval). On urban streets it lies between "
        "{:.3f} and {:.3f} and on roads through towns between {:.3f} and {:.3f}, so the records "
        "cannot tell there which ranks better.".format(
            *lead["interurban"], *lead["urban"], *lead["through_town"]
        )
    ).replace("-", "−") in text.replace("-", "−")


def test_the_model_page_gives_the_coding_limits_of_its_inputs(pages: dict[str, str]) -> None:
    from dgt_stats import severity_model

    text = _prose(pages["severity-models"])
    limit = text[text.index("Limitations.") :]
    coding = _table("sev_condition_coding").set_index(["check", "year"])
    rain, night = (
        coding.loc[check]
        for check in (severity_model.RAIN_CODED_DRY, severity_model.NIGHT_CODED_DAY)
    )
    rain = rain.loc[2012:].sum()
    assert (
        f"Of the crashes the model is fitted on, {rain.fitted_coded_so:.0f} of the "
        f"{rain.fitted:.0f} in rain on interurban roads since 2012 are coded as on a dry surface, "
        f"and {night.fitted_coded_so.sum()} of the {night.fitted.sum()} between 01:00 and 04:59 "
        "as in daylight." in limit
    )
    assert (
        "so what the model reads as a regional road, as in the reference crash, includes some of "
        "them" in limit
    )
    examples = list(severity_model.WORKED_EXAMPLES)
    published = _from_the_reference().loc[examples].ratio
    without = _under(severity_model.WITHOUT_SURFACE_AND_LIGHTING).loc[examples].ratio
    alike = _table("sev_road_coding").set_index(["input", "level"]).loc[examples].ratio
    moves = [(ratios - published).abs().max() for ratios in (without, alike)]
    assert (
        f"the ratios in the first table move by at most {moves[0]:.2f} and {moves[1]:.2f}" in limit
    )


def test_the_24_hour_definition_is_set_beside_the_30_day_one(pages: dict[str, str]) -> None:
    late = _table("cat_dgt_late_deaths").set_index(["dimension", "level"])
    # The shares from their counts, not from the table's rounded ones.
    severe = late.crashes_fatal_or_serious_24h
    late["fatal_share_24h"] = late.of_which_fatal_24h / severe
    late["fatal_share_30d"] = late.of_which_fatal_30d / severe
    interurban, street = late.loc[("zone", "interurban road")], late.loc[("zone", "urban street")]
    at_24h = interurban.fatal_share_24h / street.fatal_share_24h
    at_30d = interurban.fatal_share_30d / street.fatal_share_30d
    assert at_30d < at_24h
    import html

    # The ratio stands in the paragraph after the agreement, with the crashes, the place and the
    # years it is taken over: DGT's records hold every injury crash of the whole country, among
    # which the ratio is another.
    agreement = html.unescape(
        re.search(r'<p id="dgt-agreement">.*?</p><p>(.*?)</p>', pages["catalonia"], re.S).group(1)
    )
    population = "mong the crashes with a death or serious injury within 24 hours in "
    assert (
        f"a{population}DGT's records of the same provinces and years, the interurban fatal share "
        f"is {at_24h:.1f} times the urban one counting deaths within 24 hours and {at_30d:.1f} "
        "times counting deaths within 30 days" in agreement
    )
    # The 30-day count lowers the ratio between the zones, not necessarily the gap in percentage
    # points (which in these records it does not narrow), and the page says ratio.
    assert "the ratio between zones would be smaller" in agreement
    assert "the gap between zones would be narrower" not in agreement
    # The pedestrian shortfall is set beside the 24-hour definition, which lowers it: the four
    # shares come from the table, and the 30-day difference is within chance.
    pedestrian = late.loc[("crash type", "pedestrian struck")]
    other = late.loc[("crash type", "other")]
    assert pedestrian.fatal_share_24h < other.fatal_share_24h
    assert (
        pedestrian.fatal_share_30d / other.fatal_share_30d
        > pedestrian.fatal_share_24h / other.fatal_share_24h
    )
    catalonia = _main(pages["catalonia"])
    # Three passages take shares from DGT's records: the road types', the pedestrian crashes' and
    # the ratio between zones. Those records hold the whole country's crashes, so each passage
    # names the place and the years, not only the crashes, before its first share.
    years = re.escape(pedestrian.years.replace("-", "–"))
    passages = catalonia.split(population)[1:]
    assert len(passages) == 3
    for passage in passages:
        named = re.split(r"\d+\.\d", passage, maxsplit=1)[0]
        assert re.search(rf"\bfor Catalonia in {years}|\bof the same provinces and years", named), (
            named
        )
    assert (
        "The 24-hour definition also lowers the fatal share of crashes involving a pedestrian. "
        f"A{population}the records of DGT, Spain's traffic authority, for Catalonia in "
        f"{pedestrian.years.replace('-', '–')}, "
        f"{_fmt_pct(pedestrian.fatal_share_24h)} of crashes in which a pedestrian was struck "
        f"were fatal within 24 hours against {_fmt_pct(other.fatal_share_24h)} of the others, "
        f"and within 30 days {_fmt_pct(pedestrian.fatal_share_30d)} against "
        f"{_fmt_pct(other.fatal_share_30d)}, a difference within chance" in catalonia
    )
    # The Catalonia page no longer promises a combination of circumstances the model page lacks.
    assert "for a combination of circumstances" not in pages["catalonia"]
    notes = html.unescape(_notes(pages["data"], "catalonia-method"))
    assert (
        f"{_fmt_pct(interurban.share_fatal_within_24h, 0)} of interurban crashes with a death "
        f"within 30 days had one within 24 hours, against "
        f"{_fmt_pct(street.share_fatal_within_24h, 0)} of those on urban streets" in notes
    )
    assert (
        f"and {_fmt_pct(interurban.fatal_share_30d)} and {_fmt_pct(street.fatal_share_30d)} "
        f"counting deaths within 30 days ({at_30d:.1f} times)" in notes
    )
    assert "21.7% and 8.7% counting deaths within 30 days" in notes
    model = _main(pages["severity-models"])
    assert "Later deaths are commoner after urban and pedestrian crashes" in model
    # A 30-day count raises the urban and pedestrian shares proportionally more, not by more
    # percentage points: the page says so and gives each ratio from the table.
    rise = {
        name: row.fatal_share_30d / row.fatal_share_24h
        for name, row in (("street", street), ("pedestrian", pedestrian), ("road", interurban))
    }
    assert min(rise["street"], rise["pedestrian"]) > rise["road"]
    # Each ratio is that of one group's two shares, of the crashes with a death or serious injury
    # within 24 hours in DGT's records, not of the crashes in those records.
    assert (
        "pedestrian crashes proportionally more than that of interurban ones: among those "
        "records' crashes with a death or serious injury within 24 hours it is "
        f"{rise['street']:.2f} times the 24-hour share on urban streets and "
        f"{rise['pedestrian']:.2f} times for crashes in which a pedestrian was struck, against "
        f"{rise['road']:.2f} times on interurban roads" in model
    )


def test_the_model_notes_say_how_clearly_each_choice_won(pages: dict[str, str]) -> None:
    notes = _main(pages["data"])
    notes = notes[notes.index("How the Catalan severity model was built") :]
    published = _table("sev_choices").set_index("fit").loc["published model"]

    def chance(name: str) -> str:
        within = published[f"{name}_margin_low"] <= 0 <= published[f"{name}_margin_high"]
        return "a difference within chance" if within else "a difference beyond chance"

    chosen, rejected = (
        ("average", "model") if published.through_town == "average" else ("model", "average")
    )
    assert (
        f"(log loss {published[f'through_town_log_loss_{chosen}']:.3f} against "
        f"{published[f'through_town_log_loss_{rejected}']:.3f} on "
        f"{_fmt_int(published.through_town_validation_crashes)} crashes, "
        f"{chance('through_town')})" in notes
    )
    assert f"{chance('specification')}), with a penalty setting C" in notes
    assert f"{chance('provinces')}). The options the rule chooses from" in notes
    # The exclusion is named as a choice made on every year, with its effect by province.
    assert "The choice to leave them out was made after results on every year" in notes
    population = _table("sev_population")
    barcelona = population[
        (population.province == "Barcelona") & (population.period == "2016-2023")
    ]
    barcelona = barcelona.set_index("population")
    assert (
        f"from {_fmt_pct(barcelona.loc['all crashes in the file'].fatal_share)} to "
        f"{_fmt_pct(barcelona.loc[barcelona.index.str.startswith('fitted')].fatal_share.iloc[0])}"
        in notes
    )


def test_the_held_out_tests_come_from_the_table(pages: dict[str, str]) -> None:
    text = pages["severity-models"]
    tests = _table("sev_tests")
    for row in tests.itertuples():
        assert f"{row.roc_auc:.2f}" in text and f"{row.table_roc_auc:.2f}" in text
        assert _fmt_int(row.test_n) in text
    assert 'href="tables/sev_tests.csv"' in text
    assert "has been tested only on crashes from the same file" in text


def test_the_models_page_links_its_method_notes(pages: dict[str, str]) -> None:
    text = pages["severity-models"]
    assert 'href="data.html#how-the-model-was-built"' in text
    assert 'id="how-the-model-was-built"' in pages["data"]


def test_sources_page_describes_the_uneven_recording_of_dgt_fields(pages: dict[str, str]) -> None:
    text = pages["sources"]
    assert 'id="scope"' in text
    # Fields that do not apply are not unrecorded.
    assert "in a crash it applies to" in text
    # The junction flag is described as inverted, not as a new way of marking missing types.
    assert "the junction flag the wrong way round" in text
    assert "instead of leaving it blank" not in text


def _main(text: str) -> str:
    import html

    return html.unescape(text[text.find("<main>") : text.find("</main>")])


def _interval(row: pd.Series) -> str:
    """A share's 95% interval as the pages print it: '15.2–18.5%'."""
    return f"{_fmt_pct(row.ci_low).removesuffix('%')}–{_fmt_pct(row.ci_high)}"


def test_catalonia_opens_its_first_section_with_what_the_heading_says(
    pages: dict[str, str],
) -> None:
    """The heading names three circumstances: the first paragraph gives the share of each, beside
    the figure that shows it, before the caution on how to read them."""
    text = _main(pages["catalonia"])
    share = _table("cat_fatal_share").set_index(["dimension", "label"]).share.map(_fmt_pct)
    number = {
        name: re.search(rf'id="figure-{name}"><span class="figure-label">Figure (\d+)\.', text)[1]
        for name in ("cat1_fatal_by_road", "cat3_fatal_by_unit")
    }
    section = text[text.index('<h2 id="circumstances">') :]
    first, second = re.findall(r"<p>(.*?)</p>", section, re.S)[:2]
    assert first == (
        f"On interurban roads {share['zone', 'interurban road']} of crashes with a death or "
        f"serious injury were fatal, against {share['zone', 'through-town road']} on roads through "
        f"towns and {share['zone', 'urban street']} on urban streets "
        f"(Figure {number['cat1_fatal_by_road']}). Crashes involving a heavy vehicle were fatal in "
        f"{share['unit type involved', 'heavy vehicle']} of cases "
        f"(Figure {number['cat3_fatal_by_unit']}), and night crashes on roads without street "
        f"lighting in {share['lighting', 'night, no street lighting']}."
    )
    assert second.startswith("Each share looks at one circumstance at a time")
    # The road types have a heading of their own, which states the finding that DGT's coding of
    # the same crashes supports, and that finding is its first paragraph.
    heading = (
        '<h3 id="road-types">On motorways serious crashes were more often fatal than on '
        "conventional roads</h3><p>DGT's records hold the same crashes from "
    )
    assert heading in text


def test_catalonia_compares_road_types_only_in_the_years_that_code_them(
    pages: dict[str, str],
) -> None:
    """The file codes motorways and dual carriageways as such only in 2013-2015, so the page
    compares road types within those years and makes no claim from the pooled coding."""
    text = _main(pages["catalonia"])
    # The pooled coding's claims are gone.
    assert "Most fatal crashes were on conventional roads" not in text
    assert "overlaps that of conventional roads" not in text
    shares = _table("cat_fatal_share")
    roads = shares[shares.dimension == "road type"].set_index("level")
    assert set(roads.dataset) == {"Catalonia 2013-2015"}
    conventional = roads.loc["Carretera convencional"]
    motorway = roads.loc["Autopista"]
    assert "codes motorways and dual carriageways as such almost only in 2013–2015" in text
    assert "The file's road types are therefore compared within 2013–2015 only" in text
    assert (
        "about half of the fatal crashes were on conventional roads "
        f"({_fmt_int(conventional.events)} of {_fmt_int(roads.events.sum())})" in text
    )
    # Fisher's exact test tells the motorways' share, the highest, apart from the urban streets'
    # alone, so the page says which of the differences it stands on.
    from scipy import stats

    def p_value(a: pd.Series, b: pd.Series) -> float:
        table = [[int(r.events), int(r.n) - int(r.events)] for r in (a, b)]
        return float(stats.fisher_exact(table)[1])

    street = roads[roads.label == "urban street"].iloc[0]
    assert motorway.share == roads.share.max() and street.share == roads.share.min()
    assert p_value(motorway, street) < 0.05
    assert all(
        p_value(motorway, roads.loc[r]) >= 0.05 for r in ("Autovia", "Carretera convencional")
    )
    assert (
        f"The share was highest on motorways, {_fmt_pct(motorway.share)} of "
        f"{_fmt_int(motorway.n)} crashes ({_interval(motorway)}), but with so few crashes it can "
        f"be told apart only from the share on urban streets ({_fmt_pct(street.share)})" in text
    )
    # The motorway that switches coding is named with its counts.
    road = _table("cat_road_type_by_road").set_index("road").loc["AP-7"]
    assert (
        f"The AP-7 motorway, for example, is coded as a motorway in all "
        f"{_fmt_int(road.crashes_coded_years)} of its crashes" in text
    )
    assert (
        f"conventional road in {_fmt_int(road.conventional_other_years)} of its "
        f"{_fmt_int(road.crashes_other_years)} crashes in the other years" in text
    )
    # In those years a test cannot tell the shares on conventional roads and on dual carriageways
    # apart, which does not make them the same: the page prints both with their intervals and says
    # what the numbers cannot tell.
    dual = roads.loc["Autovia"]
    assert p_value(dual, conventional) >= 0.05
    assert "about the same" not in text
    assert (
        f"where {_fmt_pct(conventional.share)} of serious crashes were fatal (95% interval "
        f"{_interval(conventional)}), against {_fmt_pct(dual.share)} ({_interval(dual)}) on dual "
        "carriageways, a difference these numbers cannot tell from chance." in text
    )
    # DGT's coding of the same crashes, from 2016. The share on motorways lies above that on
    # conventional roads. The share on dual carriageways scatters between years, and by the study's
    # rule for a ratio pooled over years, which allows for that, the records cannot tell it from
    # the conventional roads' share. Two intervals of the pooled shares, which allow for chance
    # only, do not overlap, and the page does not read that as a difference.
    years = _table("cat_road_type_by_year")
    dgt = years[years.source == "DGT"]
    on = dgt.groupby("label")[["crashes", "fatal_crashes"]].sum()
    on = on.fatal_crashes / on.crashes
    assert int(dgt.year.min()) == 2016
    ratios = _table("cat_dgt_road_type_ratios").set_index(["road_type", "reference"])
    fast = ratios.loc[("motorway", "conventional road")]
    dual_ratio = ratios.loc[("dual carriageway", "conventional road")]
    assert fast.ratio == pytest.approx(on["motorway"] / on["conventional road"], rel=1e-4)
    assert fast.ratio_low > 1
    assert dual_ratio.ratio_low < 1 < dual_ratio.ratio_high and dual_ratio.dispersion > 1
    yearly = dgt[dgt.label == "dual carriageway"]
    yearly = yearly.fatal_crashes / yearly.crashes
    assert (
        "DGT's records hold the same crashes from 2016 and code motorways and dual carriageways "
        "in every year. Among the crashes with a death or serious injury within 24 hours in those "
        "records for Catalonia in 2016–2023, crashes on motorways were more often fatal than "
        f"crashes on conventional roads: {_fmt_pct(on['motorway'])} against "
        f"{_fmt_pct(on['conventional road'])}, {fast.ratio:.2f} times (95% interval "
        f"{fast.ratio_low:.2f}–{fast.ratio_high:.2f}).</p><p>On dual carriageways the fatal share "
        f"was {_fmt_pct(on['dual carriageway'])}, but it ran from {_fmt_pct(yearly.min())} to "
        f"{_fmt_pct(yearly.max())} between years, and allowing for that the data cannot tell it "
        f"from the conventional roads' share ({dual_ratio.ratio:.2f} times, "
        f"{dual_ratio.ratio_low:.2f}–{dual_ratio.ratio_high:.2f})." in text
    )
    assert "(1.23 times, 0.98–1.55)" in text and "crashes on both were more often fatal" not in text
    # DGT codes some of these crashes only as "other", most of them in the last year: the page says
    # how many, and that counting them on conventional roads changes neither result.
    other = dgt[dgt.label == "other"].set_index("year").crashes
    assert other.idxmax() == 2023 and other[2023] > other.sum() / 2
    assert (
        f"Counting the {_fmt_int(other.sum())} crashes DGT codes on “other” roads, "
        f'{_fmt_int(other[2023])} of them in 2023 (<a href="data.html#coding-breaks">coding '
        "breaks</a>), as on conventional roads changes neither this result nor the one for "
        "motorways." in text
    )
    with_other = ratios.xs("conventional or other road", level="reference")
    assert with_other.loc["motorway"].ratio_low > 1
    assert with_other.loc["dual carriageway"].ratio_low < 1
    for name in ("cat_road_type_by_year", "cat_dgt_road_type_ratios"):
        assert f'href="tables/{name}.csv"' in pages["catalonia"], name
    assert (
        "How the motorways and dual carriageways of 2013–2015 are coded then and in the other "
        "years" in text
    )
    # The page's first figure shows the zone over every year and road type over the years that
    # code it, and its caption names both periods.
    import json

    from dgt_stats.paths import FIGURES_DIR

    caption = json.loads((FIGURES_DIR / "captions.json").read_text(encoding="utf-8"))[
        "cat1_fatal_by_road"
    ]
    assert "by zone in 2010–2023, and by road type in 2013–2015" in caption
    assert "5,715 of them in 2013–2015" in caption


def test_catalonia_states_where_a_pooled_ranking_reverses_or_levels_off(
    pages: dict[str, str],
) -> None:
    text = _main(pages["catalonia"])
    shares = _table("cat_fatal_share")
    by_zone = shares[shares.dimension == "pedestrian involved, by zone"].set_index("label")
    # The order reverses in the two largest zones, by a test in each; on roads through towns the
    # difference is within chance, and the page says so.
    pairs = {
        zone: (
            by_zone.loc[f"{zone}, pedestrian involved"],
            by_zone.loc[f"{zone}, no pedestrian involved"],
        )
        for zone in ("interurban road", "urban street", "through-town road")
    }
    assert {zone for zone, rows in pairs.items() if _fisher(*rows) < 0.05} == {
        "interurban road",
        "urban street",
    }
    assert min(pairs, key=lambda zone: sum(row.n for row in pairs[zone])) == "through-town road"
    share = {zone: [_fmt_pct(row.share) for row in rows] for zone, rows in pairs.items()}
    assert (
        "Within each of the two largest zones the order reverses: on interurban roads "
        f"{share['interurban road'][0]} of crashes involving a pedestrian were fatal, against "
        f"{share['interurban road'][1]} of the others, and on urban streets "
        f"{share['urban street'][0]} against {share['urban street'][1]}. On roads through towns "
        f"the difference ({share['through-town road'][0]} against "
        f"{share['through-town road'][1]}) is within chance." in text
    )
    # So with the lighting with the lowest share and the type of crash with the highest: both follow
    # the zones, and on urban streets a test in each finds the order reversed.
    lights = shares[shares.dimension == "lighting, by zone"].set_index("label")
    lit = lights.loc["urban street, night, adequate street lighting"]
    day = lights.loc["urban street, daylight, clear"]
    kinds = shares[shares.dimension == "head-on collision, by zone"].set_index("label")
    head_on = kinds.loc["urban street, head-on collision"]
    others = kinds.loc["urban street, other type of crash"]
    assert lit.share > day.share and _fisher(lit, day) < 0.05
    assert head_on.share < others.share and _fisher(head_on, others) < 0.05
    pooled = shares.set_index(["dimension", "label"])
    all_lit = pooled.loc[("lighting", "night, adequate street lighting")]
    all_head_on = pooled.loc[("crash subtype", "head-on collision")]
    assert lights[lights.index.str.endswith("night, adequate street lighting")].n.sum() == all_lit.n
    assert kinds[kinds.index.str.endswith("head-on collision")].n.sum() == all_head_on.n
    interurban = kinds.loc["interurban road, head-on collision"]
    assert (
        "Both rankings follow the zones. Most crashes under adequate lighting "
        f"({_fmt_pct(lit.n / all_lit.n, 0)}) were on urban streets, where few crashes are fatal, "
        f"and there {_fmt_pct(lit.share)} of them were fatal against {_fmt_pct(day.share)} of "
        "those in clear daylight. Head-on collisions were the most often fatal type of crash "
        f"({_fmt_pct(all_head_on.share)}), but most of them "
        f"({_fmt_pct(interurban.n / all_head_on.n, 0)}) were on interurban roads; on urban streets "
        f"{_fmt_pct(head_on.share)} were fatal, against {_fmt_pct(others.share)} of the other "
        "crashes there." in text
    )
    # The fatal share rises with the posted limit up to 70 km/h and is level from there. The
    # bands of the figure put 60 with 70 km/h, so the page reads the shape from each limit on its
    # own; overlapping band intervals are not taken to show that the share stops rising.
    exact = shares[(shares.dimension == "posted speed limit") & ~shares.small_n.astype(bool)]
    exact = exact.set_index("level").share
    level = exact[[f"posted {kmh} km/h" for kmh in (70, 80, 90, 100, 120)]]
    assert "The fatal share rises with the posted speed limit up to 70 km/h" in text
    assert (
        f"the fatal share rises from {_fmt_pct(exact['posted 20 km/h'])} at 20 km/h to "
        f"{_fmt_pct(exact['posted 60 km/h'])} at 60 km/h, then stays at about "
        f"{_fmt_pct(level.min(), 0).removesuffix('%')}–{_fmt_pct(level.max(), 0)} from 70 to "
        "120 km/h, where the differences between limits are within chance" in text
    )
    assert "about 22–24% from 70 to 120 km/h" in text
    bands = shares[shares.dimension == "speed limit"].set_index("level").share
    assert (
        f"its 60–70 km/h band ({_fmt_pct(bands['posted 60-70 km/h'])}) lies between the share "
        "at 60 km/h and the level from 70 km/h" in text
    )
    assert "changes little above that" not in text and "the intervals overlap" not in text
    import html

    notes = html.unescape(_notes(pages["data"], "catalonia-method"))
    assert (
        "From 70 to 120 km/h, the shares at the limits with at least 30 crashes differ by no more "
        "than chance: a chi-square test of equal shares gives" in notes
    )
    assert f"The share at 60 km/h, {_fmt_pct(exact['posted 60 km/h'])} (95% interval" in notes


def test_catalonia_names_the_years_a_province_leads_by_no_more_than_chance(
    pages: dict[str, str],
) -> None:
    # Lleida has the highest rate per resident in every year. The exact test of two Poisson rates
    # (its crashes, given both provinces' crashes, against its part of their residents) finds the
    # years in which another province's rate could be the same.
    from scipy import stats

    rates = _table("cat_per_resident_province_year")
    column = "crashes_fatal_or_serious_per_100k_residents"
    leader = rates.loc[rates.groupby("year")[column].idxmax()]
    assert set(leader.demarcation) == {"Lleida"}
    close = []
    for year, rows in rates.groupby("year"):
        lead = rows[rows.demarcation == "Lleida"].iloc[0]
        others = rows[rows.demarcation != "Lleida"]
        p_values = [
            stats.binomtest(
                int(lead.crashes_fatal_or_serious),
                int(lead.crashes_fatal_or_serious + other.crashes_fatal_or_serious),
                lead.population / (lead.population + other.population),
            ).pvalue
            for other in others.itertuples()
        ]
        if max(p_values) >= 0.05:
            close.append(str(year))
    assert close == ["2010", "2018", "2020", "2022"]
    assert (
        "Relative to population, crashes with a death or serious injury were most frequent in the "
        f"province of Lleida in every year, though in {', '.join(close[:-1])} and {close[-1]} by "
        "no more than chance." in _main(pages["catalonia"])
    )
    assert "only narrowly" not in pages["catalonia"]


def test_each_posted_limit_adds_up_to_its_band() -> None:
    shares = _table("cat_fatal_share")
    exact = shares[shares.dimension == "posted speed limit"]
    kmh = exact.level.str.extract(r"^posted (\d+) km/h$", expand=False).astype(int)
    bands = shares[(shares.dimension == "speed limit") & shares.level.str.match(r"posted \d")]
    ends = bands.level.str.extract(r"(\d+)-(\d+)").astype(int)
    assert len(bands) == 5 and set(exact.dataset) == set(bands.dataset)
    for (low, high), band in zip(ends.itertuples(index=False), bands.itertuples()):
        inside = exact[kmh.between(low, high).to_numpy()]
        assert (inside.n.sum(), inside.events.sum()) == (band.n, band.events), band.level
    assert exact.n.sum() == bands.n.sum()


def test_coding_breaks_list_the_catalan_files_road_types(pages: dict[str, str]) -> None:
    import html

    data = pages["data"]
    start = data.index('id="coding-breaks"')
    block = html.unescape(data[start : data.index("<p>No analysis here reads the fields", start)])
    assert "Coding breaks in the police records" in block
    # The list is of DGT's records, and the first of their road-type changes says so; the Catalan
    # file's own break names that file.
    assert (
        "Until 2020 DGT's records for the Catalan provinces code almost every crash on a conv"
        in (block)
    )
    assert "those records code" not in block
    years = _table("cat_road_type_by_year")
    cat = years[years.source == "Servei Català de Trànsit"]
    motorway = cat[cat.road_type == "Autopista"]
    coded = _fmt_int(motorway[motorway.file_codes_motorways].crashes.sum())
    assert (
        "<li>The Servei Català de Trànsit's file codes motorways and dual carriageways as such "
        f"almost only in 2013–2015: {coded} of the {_fmt_int(motorway.crashes.sum())} crashes it "
        "codes as on a motorway" in block
    )
    dgt = years[(years.source == "DGT") & years.label.isin(["motorway", "dual carriageway"])]
    assert (
        f"code {_fmt_int(dgt.crashes.sum())} of them as on motorways or dual carriageways" in block
    )


def test_coding_breaks_list_the_catalan_files_surfaces_and_lighting(pages: dict[str, str]) -> None:
    from dgt_stats import severity_model

    data = _prose(pages["data"])
    start = data.index("The Servei Català de Trànsit's file also codes the road surface")
    item = data[start : start + 1200]
    coding = _table("sev_condition_coding").set_index(["check", "year"])
    rain, night, city = (
        coding.loc[check]
        for check in (
            severity_model.RAIN_CODED_DRY,
            severity_model.NIGHT_CODED_DAY,
            severity_model.CITY_CODED_POOR,
        )
    )
    before, since = rain.loc[:2011].sum(), rain.loc[2012:].sum()
    assert before.crashes_coded_so / before.crashes < 0.05
    assert since.crashes_coded_so / since.crashes > 0.9
    assert (
        f"Of its crashes in rain on interurban roads, {before.crashes_coded_so} of "
        f"{before.crashes} in 2010–2011 and {since.crashes_coded_so} of {since.crashes} in "
        "2012–2023 are coded as on a dry surface;" in item
    )
    turned, settled = city.loc[2017], city.loc[2018:].sum()
    assert city.loc[:2016].crashes_coded_so.sum() == 0
    assert (
        "of its crashes at night on Barcelona city's lit streets, none before 2017, "
        f"{turned.crashes_coded_so} of {turned.crashes} in that year and "
        f"{settled.crashes_coded_so} of {settled.crashes} since are coded as poorly lit;" in item
    )
    assert (
        "and of all its crashes between 01:00 and 04:59, when it is dark all year, "
        f"{night.crashes_coded_so.sum()} of {_fmt_int(night.crashes.sum())} are coded as in "
        "daylight." in item
    )
    assert "reads both fields, and is refitted without them as a check" in item
    # It is the item after the file's road types, in the list of what moves a share a reader could
    # compare.
    road_types = data.index("The Servei Català de Trànsit's file codes motorways")
    assert road_types < start < data.index("Road-type series are therefore read year by year")


def test_the_model_notes_disclose_the_surface_and_lighting_coding(pages: dict[str, str]) -> None:
    from scipy import stats

    from dgt_stats import severity_model

    notes = _prose(pages["data"])
    notes = notes[notes.index("How the Catalan severity model was built") :]
    coding = _table("sev_condition_coding").set_index(["check", "year"])
    rain = coding.loc[severity_model.RAIN_CODED_DRY].loc[2012:].sum()
    night = coding.loc[severity_model.NIGHT_CODED_DAY].sum()

    def groups(row: pd.Series) -> tuple[list[int], list[int]]:
        """The crashes with the code and all of the group, for the fatal ones and the others."""
        coded = [row.fitted_fatal_coded_so, row.fitted_coded_so - row.fitted_fatal_coded_so]
        return coded, [row.fitted_fatal, row.fitted - row.fitted_fatal]

    for row in (rain, night):
        (fatal, others), (all_fatal, all_others) = groups(row)
        table = [[fatal, all_fatal - fatal], [others, all_others - others]]
        assert stats.fisher_exact(table).pvalue > 0.05
        assert f"{fatal} of the {all_fatal} fatal ones and {others} of the {all_others} others" in (
            notes
        )
    assert "neither is clearly miscoded more often on fatal crashes or on the others" in notes
    variants = _table("sev_sensitivity")
    averages = variants[variants.base == AVERAGE].set_index("variant").ratio
    published = f"{averages['published']:.2f}"
    without = f"{averages[severity_model.WITHOUT_SURFACE_AND_LIGHTING]:.2f}"
    assert (
        f"stays at {published}" in notes
        if published == without
        else f"goes from {published} to {without}" in notes
    )
    assert 'href="tables/sev_condition_coding.csv"' in pages["data"]


def test_the_notes_say_how_the_models_read_unspecified_values(pages: dict[str, str]) -> None:
    data = _prose(pages["data"])
    values = _table("sev_unspecified").set_index("input")
    total = values.loc["any of these"]
    fitted = _under("published").crashes.iloc[0]
    assert total.fatal == 0
    assert (
        f"{_fmt_int(total.crashes)} of the {_fmt_int(fitted)} crashes have such a value, none of "
        "them fatal, too few to estimate a term of their own" in data
    )
    assert set(values.read_as.dropna()) == {"day", "fine", "dry", "other", "not_recorded"}
    assert 'href="tables/sev_unspecified.csv"' in pages["data"]
    # The statement that missing values keep their own categories names the exceptions.
    records = data[data.index("Missing values keep their own categories") :]
    assert "The severity models merge the missing values too rare to estimate a term" in records


def test_the_model_notes_disclose_the_road_type_break(pages: dict[str, str]) -> None:
    notes = _main(pages["data"])
    start = notes.index("How the Catalan severity model was built")
    notes = notes[start:]
    levels = _table("sev_road_levels")
    motorway = levels[levels.road == "motorway"]
    in_years = motorway[motorway.year.between(2013, 2015)].crashes.sum()
    assert (
        f"{_fmt_int(in_years)} of the {_fmt_int(motorway.crashes.sum())} at its motorway level"
        in notes
    )
    tested = levels[levels.year.between(2016, 2023) & levels.road.isin(["motorway"])]
    assert f"hold only {_fmt_int(tested.crashes.sum())} and" in notes
    assert "no estimate on the model page uses them" in notes
    assert "therefore describe almost only crashes of those years" in notes
    for name in ("sev_road_levels", "sev_road_coding"):
        assert f'href="tables/{name}.csv"' in notes, name
    assert "the ratios of the worked examples on the model page move by at most" in notes
