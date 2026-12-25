import inspect
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from dgt_stats import (
    dgt_coding,
    driver_risk,
    edm2018,
    features,
    policy,
    risk_trends,
    seasonality,
    site,
    summaries,
)
from dgt_stats.emef import exposure as emef_exposure
from dgt_stats.emef import variables as emef_variables
from dgt_stats.exposure_risk import barcelona as city_design
from dgt_stats.exposure_risk import national
from dgt_stats.exposure_risk import ranges as alternatives
from dgt_stats.exposure_risk.ranges import end_text, part_alone, span_text
from dgt_stats.paths import FIGURES_DIR, PROJECT_ROOT, TABLES_DIR
from dgt_stats.site import components, long_run, retired
from dgt_stats.site import numbers as site_numbers
from dgt_stats.site.script import JS_FLAG

# The national analysis pages in navigation order; then the regional, model and sources pages.
ANALYSIS_PAGES = tuple(slug for slug, _ in components.SPAIN_PAGES)
REGIONAL_PAGES = ("catalonia", "barcelona", "severity-models", "sources")
# Every page the site has published, with the old addresses that keep a notice, and the page for
# any other missing address.
PUBLISHED = {slug for slug, _ in site.ALL_PAGES} | set(retired.RETIRED)
WRITTEN = PUBLISHED | {retired.NOT_FOUND}


def _local(text: str) -> str:
    """A page's links as the other pages write them: the not-found page writes its own from the
    site's root, so that they work at any depth."""
    return text.replace(f'="{retired.SITE_PATH}', '="')


pytestmark = pytest.mark.skipif(
    not (FIGURES_DIR / "captions.json").exists()
    or not (TABLES_DIR / "risk_annual_panel.csv").exists()
    or not summaries.model_tables_present(),
    reason="run `python scripts/model.py` and `python scripts/analyse.py all` first",
)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("site")
    site.build(target)
    return target


def test_every_page_is_written_with_one_heading(built: Path) -> None:
    for slug, _ in site.ALL_PAGES:
        page = built / f"{slug}.html"
        assert page.exists(), slug
        text = page.read_text(encoding="utf-8")
        assert text.count("<h1>") == 1, slug
        _runs_no_script(slug, text)
        assert 'lang="en"' in text
        assert f'href="{slug}.html" aria-current="page"' in text
    # The navigation follows the questions a reader brings: deaths over time; drivers, vehicles
    # and recorded factors; how deadly a crash is once it has happened; the two tools; and the
    # data and methods.
    assert [group for group, _ in site.NAV_GROUPS] == [
        "Overview",
        "Over time",
        "Drivers and vehicles",
        "Crash severity",
        "Tools",
        "Data and methods",
    ]
    assert [slug for slug, _ in dict(site.NAV_GROUPS)["Tools"]] == [
        "driver-risk",
        "crash-explorer",
    ]
    assert [slug for slug, _ in dict(site.NAV_GROUPS)["Crash severity"]] == [
        "severity",
        "catalonia",
        "barcelona",
        "severity-models",
    ]
    assert WRITTEN == {p.stem for p in built.glob("*.html")}
    # The site's one site-wide script is its own reading aid. The tools' scripts and data live
    # apart in tools/, and only the tool pages load them.
    assert [p.name for p in built.glob("*.js")] == ["site.js"]
    tools = {p.name for p in (built / "tools").iterdir()}
    assert {"tools.js", "driver-risk.js", "crash-explorer.js"} <= tools
    assert {p.suffix for p in (built / "tools").iterdir()} <= {".js", ".json"}


def _runs_no_script(slug: str, text: str) -> None:
    """No page runs a script of its own, except the tools.

    Every page loads the site's reading aid (menus and contents), after a one-line flag that says
    scripting is on; each tool page also loads the tools' shared helpers and its own script.
    """
    expected = ["<script>", '<script src="site.js" defer>']
    if slug in site.components.TOOL_SLUGS:
        expected.append('<script src="tools/tools.js" defer>')
        expected.append(f'<script src="tools/{slug}.js" defer>')
    assert re.findall(r"<script[^>]*>", text) == expected, slug
    assert JS_FLAG in text, slug


def test_the_build_removes_a_page_no_builder_writes(tmp_path: Path) -> None:
    (tmp_path / "old-page.html").write_text("<p>stale</p>", encoding="utf-8")
    site.build(tmp_path)
    assert not (tmp_path / "old-page.html").exists()
    assert WRITTEN == {p.stem for p in tmp_path.glob("*.html")}


def test_every_address_the_site_published_still_leads_somewhere(built: Path) -> None:
    # The pages live at e593b6b, before six were folded into others or withdrawn. Removing a page
    # must leave a notice at its address, so this list only grows.
    published_once = {
        "index", "long-run", "seasons", "policy", "drivers", "vehicles", "factors", "severity",
        "catalonia", "barcelona", "severity-models", "driver-risk", "crash-explorer", "sources",
        "data", "trends", "speed", "validation", "explore", "calculator", "trends-explorer",
    }  # fmt: skip
    assert published_once <= PUBLISHED
    pages = {p.stem: p.read_text(encoding="utf-8") for p in built.glob("*.html")}
    ids = {slug: set(re.findall(r'\sid="([^"]+)"', text)) for slug, text in pages.items()}
    live = {slug for slug, _ in site.ALL_PAGES}
    for slug, page in retired.RETIRED.items():
        text = pages[slug]
        # Kept out of search results, and out of the navigation of every page.
        assert '<meta name="robots" content="noindex">' in text, slug
        assert not any(f'href="{slug}.html' in pages[other] for other in pages), slug
        # Its notice leads to a live page and a section that exist.
        target, _, anchor = page.target.partition("#")
        assert target.removesuffix(".html") in live, slug
        assert not anchor or anchor in ids[target.removesuffix(".html")], slug
        assert f'href="{page.target}"' in text, slug
        refresh = f'<meta http-equiv="refresh" content="0; url={page.target}">'
        canonical = f'<link rel="canonical" href="{components.SITE_URL}/{target}">'
        if page.moved:
            assert refresh in text and canonical in text, slug
        else:
            # A withdrawn tool says so, and stays rather than sending the reader on.
            assert "was withdrawn" in page.title and 'http-equiv="refresh"' not in text, slug
    assert not (live & set(retired.RETIRED))


def test_the_not_found_page_works_at_any_depth(built: Path) -> None:
    # GitHub Pages serves it for any missing address under the site, so every link and file is
    # written from the site's root, and only the skip link stays within the page.
    text = (built / "404.html").read_text(encoding="utf-8")
    assert retired.SITE_PATH == "/dgt-stats/"
    assert '<meta name="robots" content="noindex">' in text
    assert "<h1>Page not found</h1>" in text
    for attribute, value in re.findall(r'\b(href|src)="([^"]*)"', text):
        if value.startswith(("https://", "data:", "#")):
            assert value == "#content" or not value.startswith("#"), value
            continue
        assert value.startswith(retired.SITE_PATH), (attribute, value)
        path = value.removeprefix(retired.SITE_PATH).partition("#")[0]
        assert (built / path).exists(), value
    assert f'href="{retired.SITE_PATH}index.html#the-pages"' in text


def test_reuse_names_each_provider_its_terms_and_its_dates(built: Path) -> None:
    text = (built / "data.html").read_text(encoding="utf-8")
    start = text.find('id="reuse"')
    reuse = text[start : text.find("<h2", start + 1)]
    for terms in (
        "https://datos.gob.es/avisolegal",
        "https://creativecommons.org/licenses/by/4.0/",
        "https://www.ine.es/aviso_legal/",
        "https://www.transportes.gob.es/ministerio/aviso-legal",
        "https://www.omc.cat/ca/avis-legal",
        "https://www.idescat.cat/institut/web/?lang=en",
        "https://www.cores.es/es/aviso-legal",
        "https://web.gencat.cat/ca/generalitat/dades-indicadors/dades-obertes/llicencies",
    ):
        assert f'href="{terms}"' in reuse, terms
    assert "CORES" in reuse and "Idescat" in reuse
    # The dates of last update are the source register's; where none is published, the text
    # gives the download dates and says so.
    manifest = pd.read_csv(PROJECT_ROOT / "data/raw/manifest.csv")
    described = " ".join(manifest.description.astype(str))
    for pattern, dayfirst in (
        (r"last updated (\d{4}-\d{2}-\d{2})", False),
        (r"Actualizado el (\d{2}-\d{2}-\d{4})", True),
        (r"por última vez el (\d{2}-\d{2}-\d{4})", True),
    ):
        for found in re.findall(pattern, described):
            stamp = pd.to_datetime(found, dayfirst=dayfirst)
            assert f"{stamp.day} {stamp:%B %Y}" in reuse, found
    assert reuse.count("carry no date of last update") == 2
    # Every provider is named in the footer of every page.
    for page in built.glob("*.html"):
        footer = page.read_text(encoding="utf-8").split('<footer class="site-footer">')[1]
        assert "Idescat" in footer and "CORES" in footer, page.name


def test_sources_date_the_mobility_survey_by_its_microdata(built: Path) -> None:
    # Documents archived beside the microdata (the 2003-2018 methodology report) must not
    # stretch the years the study holds.
    years = sorted(
        int(path.name.split("_")[1])
        for path in (PROJECT_ROOT / "data/raw/emef").glob("*/emef_*_persons.csv")
    )
    assert years == list(range(years[0], years[-1] + 1))
    text = (built / "sources.html").read_text(encoding="utf-8")
    assert f"Barcelona area, working days, {years[0]}–{years[-1]}" in text
    # The area is each edition's own (Table 1 of the survey's technical document, which
    # tests/test_emef.py reads), not the latest one's for them all.
    assert (
        "of residents aged 16 and over (of the area of the ATM's integrated fares to 2018, of the "
        "province of Barcelona since 2019):"
    ) in text.replace("&#x27;", "'")


def test_sources_say_which_editions_give_the_survey_s_distances_and_kilometres(
    built: Path,
) -> None:
    # Not every edition holds a distance, and the kilometres are not those of every edition: the
    # trips carry a band of straight-line distance from one year on, the model of the trips
    # without one is fitted on them, and only the latest editions' respondents give the profile.
    text = _plain((built / "sources.html").read_text(encoding="utf-8"))
    first = emef_variables.DISTANCE_FROM
    editions = emef_exposure.CONTEMPORARY_YEARS
    assert editions == tuple(range(editions[0], editions[-1] + 1)) and editions[0] > first
    assert editions[-1] == max(emef_variables.YEARS) and first > min(emef_variables.YEARS)
    assert (
        "one row per respondent and per trip, with sex, age group and mode and, from "
        f"{first}, the trip's straight-line distance in bands."
    ) in text
    assert (
        "Car-driving kilometres by age, from the respondents of the "
        f"{editions[0]}–{editions[-1]} editions, their trip distances estimated by a model fitted "
        f"on every edition from {first}: the age profile behind the national rates per kilometre "
        "by driver age, and the kilometres driven inside Barcelona city behind its working-day "
        "rates."
    ) in text


def test_sources_give_the_census_tables_car_licence_holders_from_2015(built: Path) -> None:
    # The tables give them in two layouts, combinations of the classes held to 2020 and the census
    # total less the drivers without a B permit from 2021 (tests/test_exposure.py checks both).
    text = (built / "sources.html").read_text(encoding="utf-8")
    assert (
        "holders of a car licence (B permit) by age and sex in the tables for 2015–2023 (to 2020 "
        "as combinations of the classes held) and in the text files from 2023." in text
    )


def test_referenced_assets_exist(built: Path) -> None:
    for page in built.glob("*.html"):
        text = _local(page.read_text(encoding="utf-8"))
        for src in re.findall(r'src="([^"]+)"', text):
            assert (built / src).exists(), (page.name, src)
        for href in re.findall(r'href="([^"]+\.(?:css|csv))"', text):
            assert (built / href).exists(), (page.name, href)
        for href in re.findall(r'href="([a-z-]+\.html)"', text):
            assert (built / href).exists(), (page.name, href)


def test_full_result_tables_are_published_as_csv(built: Path) -> None:
    published = {p.name for p in (built / "tables").glob("*.csv")}
    # Exactly the tables some page links are published; the others stay in the repository.
    linked = {
        name
        for page in built.glob("*.html")
        for name in re.findall(r'href="tables/([^"/]+\.csv)"', page.read_text("utf-8"))
    }
    assert published == linked
    # The severity page links the model tables its text rests on; the rest stay unpublished.
    severity_tables = {
        "q3_model_coefficients.csv",
        "q3_location_contrasts.csv",
        "q3_location_sensitivity.csv",
        "q3_zone_strata.csv",
        "q3_adverse_conditions.csv",
        "q3_junction_sensitivity.csv",
        "q3_regime_sensitivity.csv",
        "q3_regime_locations.csv",
        "q3_holdout_summary.csv",
        "q3_calibration.csv",
        "q3_outcome_recording.csv",
        "q3_crash_type_recording.csv",
        "q3_city_year_recording.csv",
        "q3_city_year_sensitivity.csv",
        "q3_level_ratios.csv",
        "q3_road_coding.csv",
    }
    assert {f"{name}.csv" for name in summaries.MODEL_TABLES} >= severity_tables
    assert severity_tables <= published
    # So do the audit tables behind the coding breaks and the outcome recording.
    assert {
        "dgt_audit_place_coding.csv",
        "dgt_audit_fall_coding.csv",
        "dgt_audit_city_coding.csv",
        "dgt_audit_outcome_recording.csv",
    } <= published
    assert "validation.csv" in published
    # Every page that shows a headline number also links the table it came from.
    for slug in ANALYSIS_PAGES + ("severity", "policy"):
        text = (built / f"{slug}.html").read_text(encoding="utf-8")
        assert 'href="tables/' in text, slug


def test_a_page_that_links_a_missing_table_fails_the_build(tmp_path: Path) -> None:
    page = tmp_path / "page.html"
    page.write_text('<a href="tables/no_such_table.csv">x</a>', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no_such_table.csv"):
        site.publish_tables(tmp_path / "site", [page])


def test_figures_are_copied_and_captioned(built: Path) -> None:
    # Exactly the figures the pages show are published, each with its drawing for a phone.
    shown = {
        name
        for page in built.glob("*.html")
        for name in re.findall(
            r'<img class="figure-wide" src="figures/([^"/]+)\.svg"', page.read_text("utf-8")
        )
    }
    published = {p.stem for p in (built / "figures").glob("*.svg")}
    assert published == shown and len(shown) > 20
    assert {p.stem for p in (built / "figures" / "narrow").glob("*.svg")} == shown
    for path in (built / "figures").rglob("*.svg"):
        source = FIGURES_DIR / path.relative_to(built / "figures")
        assert path.read_bytes() == source.read_bytes(), path.name
    captions = site.read_captions()
    text = (built / "long-run.html").read_text(encoding="utf-8")
    # The caption is set in two parts: what is shown, then its source on a line of its own.
    shown, source = components._split_source(captions["l1_trend_projection"])
    assert source.startswith("Source: ")
    assert site.mark_languages(f"<figcaption><p>{site.esc(shown)}</p>") in text
    assert site.mark_languages(f'<p class="figure-source">{site.esc(source)}</p>') in text


def test_table_formats_numbers() -> None:
    frame = pd.DataFrame({"Year": [2024], "Crashes": [101996], "Share": [0.1234]})
    out = site.table(frame, "Caption", {"Crashes": "int", "Share": "pct"})
    # Numbers are right-aligned and the row label is a header cell.
    assert '<th scope="row">2024</th>' in out
    assert '<td class="num">101,996</td>' in out
    assert '<td class="num">12.3%</td>' in out
    # The title is set above the scrolling box, and the caption carries it for screen readers.
    assert out.index('<p class="table-title" aria-hidden="true">Caption</p>') < out.index(
        '<div class="table-wrap"'
    )
    assert '<caption class="visually-hidden">Caption</caption>' in out
    # A table of numbers keeps its columns; a table of prose alone is stacked on a small screen.
    assert "<table>" in out
    prose = pd.DataFrame({"Source": ["DGT"], "Publisher": ["DGT"], "Use": ["deaths"]})
    stacked = site.table(prose, "Sources. Each source used.")
    assert '<table class="stack">' in stacked and 'data-label="Use"' in stacked
    assert '<p class="table-note" aria-hidden="true">Each source used.</p>' in stacked


def test_the_most_a_share_reaches_is_rounded_up() -> None:
    # "At most 0.7%" would be false of 0.74%, so the sentences on the checks' gaps round upwards. A
    # share that the printed decimals give exactly is not raised.
    assert components._pct_at_most(0.0074) == "0.8%"
    assert components._pct_at_most(0.00031, 2) == "0.04%"
    assert components._pct_at_most(0.008) == "0.8%"
    assert components._pct_at_most(0.011) == "1.1%"


def test_severity_page_leads_with_the_adverse_finding(built: Path) -> None:
    from dgt_stats import models

    text = (built / "severity.html").read_text(encoding="utf-8")
    # How the regressions are specified and checked, the junction flag's evidence, the model
    # variants and the missing-value levels are the page's technical notes on the methodology
    # page, which it links to.
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="severity-method"') :]
    notes = notes[: notes.index("<h2", 1)]
    assert 'href="data.html#severity-method"' in text
    adverse = pd.read_csv(TABLES_DIR / "q3_adverse_conditions.csv")
    fatal = adverse[adverse.outcome == "fatal"].set_index(["variant", "level"])
    # The variants: the full model, each of weather and surface left out, and the two kinds of road.
    assert set(adverse.variant) == {"full", "no_surface", "no_weather", "interurban", "street"}
    # The wet-surface odds ratio is the full model's, with its interval, not the no-weather one.
    wet = fatal.loc[("full", "wet")]
    assert f"{wet.odds_ratio:.2f}, {wet.or_low:.2f}–{wet.or_high:.2f}" in text
    # What each of the two has with the other left out follows in a paragraph of its own.
    alone = [fatal.loc[key].odds_ratio for key in (("no_weather", "wet"), ("no_surface", "rain"))]
    assert (
        f"With weather left out a wet surface has {alone[0]:.2f} times the odds, and with surface "
        f"left out rain has {alone[1]:.2f}.</p>" in text
    )
    opening = re.search(r'<p class="summary">(.*?)</p>', text, re.S).group(1)
    assert f"({wet.odds_ratio:.2f}, {wet.or_low:.2f}–{wet.or_high:.2f})" in opening
    assert "Odds ratios for a wet surface, rain and a junction under each model variant" in notes
    assert 'src="figures/s1_forest_fatal.svg"' in text
    # The page says what kind of analysis it is, and the distinction the finding depends on.
    assert "an analysis of associations, not a predictive model" in text
    assert "nothing about how often crashes happen" in text
    # No outside study explains the associations, and the subtitle claims no explanation.
    for phrase in ("doi.org", "literature", "et al", "point the wrong way", "Naturalistic"):
        assert phrase not in text + notes, phrase
    # The missing-value levels are nuisance terms: flagged, quantified by province and refitted
    # without the provinces that record most of them; the numbers come from the tables.
    coefficients = pd.read_csv(TABLES_DIR / "q3_model_coefficients.csv")
    nuisance = coefficients[coefficients.is_nuisance.astype(bool)]
    assert set(nuisance.level) <= {
        "unknown",
        "not specified",
        "not applicable",
        "not read",
        "not read (city-year)",
    }
    assert set(nuisance.level) <= set(features.MISSING_LEVELS)
    # The Catalan records fill alignment, surface and lighting in according to the outcome,
    # Barcelona city's the crash type and a few other cities' some fields of their streets: the page
    # says so in one paragraph, and that the regressions read none of them there, and the notes
    # give the evidence from their tables. The four "not read" levels hold every Catalan crash and
    # share one coefficient.
    cells = features.city_years_not_read(pd.read_csv(TABLES_DIR / "q3_city_year_recording.csv"))
    assert (
        "In some records, how a field is filled in depends on whether someone died or was admitted "
        "to hospital. This holds for road alignment, road surface and lighting in the records of "
        "the four Catalan provinces, for the type of crash in those of Barcelona city, and for some "
        f"fields in the street records of {components_count(cells.city.nunique())} other cities. "
        "The regressions do not read those fields there (technical notes)." in _visible(text)
    )
    assert "The regressions therefore read none of the three in those records, nor the weather" in (
        notes
    )
    assert "in daylight more often than the others by more than a percentage point" in notes
    recording = pd.read_csv(TABLES_DIR / "q3_outcome_recording.csv")
    catalan = recording[recording.catalan.astype(bool)].sum(numeric_only=True)
    elsewhere = recording[~recording.catalan.astype(bool)].sum(numeric_only=True)
    for part in ("other", "severe"):
        unknown = catalan[f"{part}_off_street_alignment_unknown"] / catalan[f"{part}_off_street"]
        assert components._fmt_pct(float(unknown)) in notes
        for counts in (catalan, elsewhere):
            daylight = counts[f"{part}_dark_hours_daylight"] / counts[f"{part}_dark_hours"]
            assert components._fmt_pct(float(daylight)) in notes
    assert "Between 01:00 and 04:59, dark all year in Spain, their lighting is coded" in notes
    assert 'href="tables/q3_outcome_recording.csv"' in notes
    # The weather is left unread too; the notes say what the table shows of its recording,
    # without calling it the same as elsewhere.
    rain_ratio = {
        name: (counts.severe_rain / counts.severe_crashes)
        / (counts.other_rain / counts.other_crashes)
        for name, counts in (("Catalonia", catalan), ("elsewhere", elsewhere))
    }
    assert (
        f"In those records rain is {rain_ratio['Catalonia']:.2f} times as common among the "
        "crashes with such an outcome as among the others, against "
        f"{rain_ratio['elsewhere']:.2f} in the rest of Spain" in notes
    )
    assert "recorded there as elsewhere" not in notes
    regime = pd.read_csv(TABLES_DIR / "q3_recording_regime.csv")
    unread = regime[regime.level == "not read"].set_index("predictor")
    assert set(unread.index) == {
        "lighting",
        "weather",
        "surface",
        "alignment",
        "crash_type",
        "vehicles",
    }
    assert (unread.catalan_share_of_level == 1).all()
    catalan_unread = unread.drop(index=["crash_type", "vehicles"])
    assert (catalan_unread.share_of_catalan_crashes == 1).all()
    # The crash type is not read in Barcelona city's records alone, which give it according to
    # the outcome.
    city = unread.loc["crash_type"]
    assert 0 < city.share_of_catalan_crashes < 1
    assert city.crashes == int(
        pd.read_csv(TABLES_DIR / "q3_crash_type_recording.csv")
        .query("municipality == 8019")
        .groupby("crash_type")[["severe", "other"]]
        .sum()
        .to_numpy()
        .sum()
    )
    # Nor is the vehicle count, in the crashes with a pedestrian struck of the four provinces'
    # records of the year that counts the pedestrians in it.
    detectors = pd.read_csv(TABLES_DIR / "dgt_audit_detectors.csv")
    counted = detectors[detectors.pedestrians_among_vehicles.astype(bool)]
    assert {str(code) for code in counted.province} == set(features.CATALAN_PROVINCES)
    assert counted.year.nunique() == 1
    assert unread.loc["vehicles"].crashes == counted.pedestrian_crashes.sum()
    assert (
        f"In {int(counted.year.iloc[0])} the four provinces' records count the pedestrians struck "
        "among the vehicles (coding breaks). The files do not say how many a crash struck, so the "
        "regressions leave the vehicle count unread in those "
        f"{int(counted.pedestrian_crashes.sum()):,} crashes, which take a level “not read” of "
        "their own in it." in components.html.unescape(_visible(notes))
    )
    unread_odds = coefficients[
        (coefficients.outcome == "fatal") & (coefficients.level == "not read")
    ].set_index("predictor")
    # One coefficient for the four Catalan levels, reported under lighting, and the city's and the
    # vehicle count's own.
    assert set(unread_odds.odds_ratio.dropna().index) == {"lighting", "crash_type", "vehicles"}
    assert 'href="tables/q3_crash_type_recording.csv"' in notes
    # Read as recorded, the four fields would inflate the location contrasts; the notes give the
    # inflated values beside the model's, and neither they nor the page rank a contrast as the
    # largest.
    location_fits = pd.read_csv(TABLES_DIR / "q3_location_sensitivity.csv")
    interurban = location_fits[
        (location_fits.outcome == "fatal")
        & (location_fits.zone == "interurban road")
        & (location_fits.road == "conventional")
    ].set_index("specification")
    assert (
        f"the conventional interurban one from {interurban.odds_ratio['model']:.2f} to "
        f"{interurban.odds_ratio['as_recorded']:.2f}" in notes
    )
    # The page gives the range of the other ways that keep the outcome out of the predictors.
    others = interurban.odds_ratio.drop(["model", "as_recorded"])
    assert (
        f"Fitted in {components_count(len(others))} other ways that keep the outcome out of the "
        f"predictors, a conventional interurban road has between {others.min():.2f} and "
        f"{others.max():.2f} times the odds of an urban street." in text
    )
    assert 'href="tables/q3_location_sensitivity.csv"' in text
    for phrase in ("largest location contrast", "highest contrast", "the largest contrast"):
        assert phrase not in text + notes, phrase
    # The crash-type odds ratios are averages weighted towards interurban roads; the page gives
    # the head-on odds ratio on urban streets alone, from the table of the zones fitted apart.
    strata = pd.read_csv(TABLES_DIR / "q3_zone_strata.csv")
    street = strata[(strata.outcome == "fatal") & (strata.stratum == "street")].set_index("level")
    head_on_street = street.loc["head-on collision"]
    assert (
        "Fitted on urban streets alone, a head-on collision has "
        f"{head_on_street.odds_ratio:.2f} ({head_on_street.or_low:.2f}–"
        f"{head_on_street.or_high:.2f}) times the odds" in text
    )
    assert "weighted towards interurban roads" in text
    assert 'href="tables/q3_zone_strata.csv"' in text
    assert 'href="tables/q3_regime_sensitivity.csv"' in text
    # The refits without one region's or city's records; the table also holds those without two
    # codings of single cities, which the coding breaks give.
    sensitivity = pd.read_csv(TABLES_DIR / "q3_regime_sensitivity.csv")
    assert set(sensitivity.regime) == {*features.REGIME_RECORDS, *models.CITY_REGIMES}
    sensitivity = sensitivity[
        (sensitivity.outcome == "fatal") & sensitivity.regime.isin(list(features.REGIME_RECORDS))
    ]
    catalonia = sensitivity[sensitivity.regime == "catalonia"]
    wet_row = catalonia[catalonia.level == "wet"].iloc[0]
    assert f"Without Catalonia the wet-surface odds ratio is {wet_row.odds_ratio_without:.2f}" in (
        notes
    )
    # The robustness statement compares in both directions: how many full-model estimates lie
    # inside the without-Catalonia interval, of the terms the refit gives one, and the largest moves
    # by name.
    kept = catalonia[~catalonia.is_nuisance.astype(bool)]
    refitted = kept[kept.or_low_without.notna()]
    inside = int(
        refitted.odds_ratio.between(refitted.or_low_without, refitted.or_high_without).sum()
    )
    assert inside < len(refitted) < len(kept)
    assert (
        f"Without Catalonia the full model's odds ratio lies inside the interval of the refit "
        f"for {inside} of the {len(refitted)} terms of the regression for a death that have one"
        in notes
    )
    moves = kept.loc[(kept.ratio_without_to_full - 1).abs().sort_values(ascending=False).index]
    biggest = moves.iloc[0]
    assert f"({biggest.odds_ratio:.2f} to {biggest.odds_ratio_without:.2f})" in notes
    # Without Catalonia one term leaves the full model's interval; without each of the other
    # sets none does, and the notes say so only of those. A term the full model gives no interval,
    # as its crashes with a death come from too few provinces, has an empty flag: it can neither
    # leave an interval nor stay inside one, and no claim of either kind counts it.
    left = kept[kept.within_full_interval.eq(False)]
    assert len(left) == 1
    # It lies just above that interval, which rests on few provinces, and inside the one that allows
    # for them: the interval as many times as wide on the log scale as the coefficient table gives.
    crossing = coefficients[
        (coefficients.outcome == "fatal") & (coefficients.level == left.level.iloc[0])
    ].iloc[0]
    reach = crossing.cr2_width_ratio * np.log(crossing.or_high / crossing.odds_ratio)
    wide_low, wide_high = crossing.odds_ratio * np.exp([-reach, reach])
    assert crossing.or_high < left.odds_ratio_without.iloc[0] < wide_high
    assert (
        "The first is the zone whose crashes are mostly Catalan: without them its odds ratio lies "
        f"just above the full model's interval, {crossing.or_low:.2f}–{crossing.or_high:.2f}, and "
        "inside the one that allows for the few provinces behind it, "
        f"{wide_low:.2f}–{wide_high:.2f}." in notes
    )
    assert (
        "Where the full model has an interval, every refit lies inside it except urban crossing "
        "(zone) without Catalonia, which lies just above it and inside the one that allows for the "
        "few provinces behind it." in notes
    )
    assert "the only one to leave the full model's interval" not in notes
    assert (sensitivity.within_full_interval.isna() == sensitivity.or_low.isna()).all()
    others = sensitivity[
        (sensitivity.regime != "catalonia") & ~sensitivity.is_nuisance.astype(bool)
    ]
    assessed = others.within_full_interval.notna()
    assert others[assessed].within_full_interval.eq(True).all()
    assert (
        "Without each of the other three sets the regression for a death keeps each recorded "
        "circumstance's odds ratio inside the full model's interval, where there is one" in notes
    )
    # The one recorded circumstance without an interval is named, with its move and the crashes
    # that those records hold of it, as many as the city's own count.
    zone = others[~assessed]
    assert set(zone.level) == {"urban motorway or dual carriageway"}
    zone = zone.set_index("regime").loc["madrid_city_2016_2018"]
    places = pd.read_csv(TABLES_DIR / "dgt_audit_place_coding.csv")
    madrid = places[places.place.eq("Madrid city") & places.year.le(dgt_coding.EARLY_LAST_YEAR)]
    held = int(zone.crashes - zone.crashes_without)
    assert held == madrid.zone_4.sum()
    assert (
        "The urban-motorway zone has none, and moves most, from "
        f"{zone.odds_ratio:.2f} to {zone.odds_ratio_without:.2f} without Madrid city's records, "
        f"which hold {held:,} of its {int(zone.crashes):,} crashes." in notes
    )
    # The missing-value levels are not among them, so no refit claim covers every odds ratio.
    assert "keeps every odds ratio" not in text and "sets every odds ratio" not in notes
    # Of the missing-value levels and those that mark a field not read, the two with an interval
    # stay inside it; the notes say that the others have none, and give the one that moves most.
    nuisance = sensitivity[
        (sensitivity.regime != "catalonia")
        & sensitivity.is_nuisance.astype(bool)
        & sensitivity.odds_ratio.notna()
    ]
    assessed = nuisance.within_full_interval.notna()
    assert nuisance[assessed].within_full_interval.eq(True).all()
    inside_names = [
        f"the {label.lower()} “{level}”"
        for label, level in nuisance[assessed]
        .drop_duplicates(["predictor", "level"])[["predictor_label", "level"]]
        .itertuples(index=False)
    ]
    assert len(inside_names) == 2
    assert (
        "Of the levels for a missing value or a field not read, which the regression fits but "
        f"never reads as an effect, {' and '.join(inside_names)} have an interval and stay inside "
        "it without each of the three" in notes
    )
    without_one = nuisance[~assessed]
    count = without_one.groupby(["predictor", "level"]).ngroups
    furthest = without_one.loc[np.log(without_one.ratio_without_to_full).abs().idxmax()]
    assert (
        f"The other {components_count(count)} have none to judge their moves by; the largest is "
        f"that of the {furthest.predictor_label.lower()} “{furthest.level}”, from "
        f"{furthest.odds_ratio:.2f} to {furthest.odds_ratio_without:.2f} without "
        f"{features.REGIME_RECORDS[furthest.regime]}" in notes
    )
    # A level that one of the refits leaves out has no move there, and the notes name it.
    left_out = without_one[without_one.odds_ratio_without.isna()]
    assert set(left_out.regime) == {"basque_country"} and (left_out.crashes_without > 0).all()
    names = [
        f"the {label.lower()} “{level}”"
        for label, level in left_out[["predictor_label", "level"]].itertuples(index=False)
    ]
    assert f"the road surface “{features.NOT_READ_CITY_YEAR}”" in names
    assert (
        f"The refit without the Basque Country's records leaves out {' and '.join(names)}, which "
        f"{'has' if len(names) == 1 else 'have'} no odds ratio there." in notes
    )
    for phrase in ("less stable", "report but do not read", "leaves its interval"):
        assert phrase not in notes, phrase
    # The contrasts of zone and road type, in either regression, are read the same way.
    contrasts = pd.read_csv(TABLES_DIR / "q3_regime_locations.csv")
    contrasts = contrasts[contrasts.regime != "catalonia"]
    assert (contrasts.within_full_interval.isna() == contrasts.or_low.isna()).all()
    assert not contrasts.within_full_interval.eq(False).any()
    assert (
        "Every contrast of zone and road type with an interval, in either regression, also stays "
        "inside it without each of the three" in notes
    )
    without_one = contrasts[contrasts.or_low.isna()]
    furthest = without_one.loc[np.log(without_one.ratio_without_to_full).abs().idxmax()]
    assert (furthest.outcome, furthest.road) == ("fatal", "autovía")
    assert (
        f"the largest move is that of “{furthest.zone}, dual carriageway” for a death, from "
        f"{furthest.odds_ratio:.2f} to {furthest.odds_ratio_without:.2f} without "
        f"{features.REGIME_RECORDS[furthest.regime]}" in notes
    )
    assert 'href="tables/q3_regime_locations.csv"' in notes
    # The later-years check gives the AUC and the calibration beside the Brier skill, and says
    # the regressions are not used for prediction as a matter of purpose.
    holdout = pd.read_csv(TABLES_DIR / "q3_holdout_summary.csv").set_index("outcome")
    assert components._fmt_pct(float(holdout.loc["fatal", "brier_skill"])) in notes
    assert f"in {holdout.loc['fatal', 'auc']:.2f} of pairs" in notes
    assert "not used for prediction, as a matter of purpose" in notes
    # The calibration is described as the tenths show it, not called calibrated; the table of
    # tenths is linked.
    assert "calibrated" not in notes and "The probabilities are also" not in notes
    assert 'href="tables/q3_calibration.csv"' in notes
    calibration = pd.read_csv(TABLES_DIR / "q3_calibration.csv")
    calibration = calibration.assign(miss=calibration.observed / calibration.predicted - 1)
    for outcome, rows in calibration.groupby("outcome"):
        worst = rows[rows.decile < rows.decile.max()].miss.abs().idxmax()
        row = calibration.loc[worst]
        # Two decimals, or more where the shares are a few tenths of a per cent, so that the
        # shares as printed agree with the gap given beside them.
        printed = {
            decimals: float(components._fmt_pct(float(row.observed), decimals)[:-1])
            / float(components._fmt_pct(float(row.predicted), decimals)[:-1])
            for decimals in range(2, 6)
        }
        decimals = next(
            d for d, ratio in printed.items() if abs(ratio - 1 - float(row.miss)) < 0.01
        )
        observed = re.escape(components._fmt_pct(float(row.observed), decimals))
        predicted = re.escape(components._fmt_pct(float(row.predicted), decimals))
        assert re.search(rf"{observed}( observed)? against {predicted}", notes), outcome
        gap = components._fmt_pct(abs(float(row.miss)), 0)
        more = "more" if float(row.miss) > 0 else "less"
        assert re.search(rf"{predicted}( fitted)? \({re.escape(gap)} {more}\)", notes), outcome
    assert "every tenth's observed share is within half of its fitted share" in notes
    assert "improve little" not in text + notes
    # The full coefficient table is linked, not printed, and the list of tables to download holds
    # about a dozen, the junction flag's readings and the recording regimes the page counts among
    # them.
    assert 'href="tables/q3_model_coefficients.csv"' in text
    assert text.count("<table>") <= 4
    block = re.search(r'<section class="data-method".*?</section>', text, re.S).group(0)
    links = re.findall(r'href="tables/([a-z0-9_]+)\.csv"', block)
    assert len(links) == len(set(links)) <= 15
    assert {"q3_junction_coding", "q3_recording_regime", "q3_city_year_recording"} <= set(links)
    # The summary answers the page's question first: the type of crash and the place, far more than
    # the weather or the light. It gives the three largest odds ratios, the location's from the
    # joint zone and road-type contrast, and then the two below 1.
    locations = pd.read_csv(TABLES_DIR / "q3_location_contrasts.csv")
    conventional = locations[
        (locations.outcome == "fatal")
        & (locations.zone == "interurban road")
        & (locations.road == "conventional")
    ].iloc[0]
    odds = coefficients[coefficients.outcome == "fatal"].set_index("level").odds_ratio
    one = pd.read_csv(TABLES_DIR / "q3_one_vehicle_types.csv")
    one = one[(one.outcome == "fatal") & (one.stratum == "all zones")].set_index("level")
    assert (
        "crash type and place went with a death within 30 days far more than weather or "
        "light. Other recorded circumstances held equal, a pedestrian struck by one vehicle had "
        f"{one.odds_ratio['pedestrian struck']:.2f} times the odds, a head-on collision "
        f"{odds['head-on collision']:.2f} (both against a side or front-side collision of "
        f"two) and a conventional interurban road {conventional.odds_ratio:.2f} (against "
        "urban streets)." in opening
    )
    junction = coefficients[
        (coefficients.outcome == "fatal") & (coefficients.level == "at a junction")
    ].iloc[0]
    assert f"({junction.odds_ratio:.2f}, {junction.or_low:.2f}–{junction.or_high:.2f})" in opening
    assert "had lower odds, which says nothing about how often crashes happen" in opening
    # Odds and the odds ratio are explained before the first result of the text.
    body = _visible(text[text.index('id="type-and-location"') :])
    explained = body.index(
        "The odds of a death are the crashes with a death divided by the crashes"
    )
    assert explained < body.index("Outside zone and road type, a pedestrian struck")
    assert "crashes at its reference level (for the type of crash, a side or front-side" in body
    assert "1 means no difference. The range beside it is its 95% interval." in body
    # The inverted Catalan flag is explained where the junction's odds ratio is discussed.
    wet_roads = text[text.index('id="wet-roads-and-junctions"') :]
    assert "so the analysis reads it the other way round for these" in wet_roads
    assert "inverted" not in opening
    # The page states the junction coding problem, how it was corrected, the period refits and
    # the flag as published; the notes add the evidence and the one alternative reading, every
    # number from the tables.
    junction_sensitivity = pd.read_csv(TABLES_DIR / "q3_junction_sensitivity.csv")
    assert set(junction_sensitivity.treatment) == {"flip", "as published"}
    assert set(junction_sensitivity.fit) == {"full", "from break"}
    full = junction_sensitivity[
        (junction_sensitivity.outcome == "fatal") & (junction_sensitivity.fit == "full")
    ].set_index("treatment")
    published = full.loc["as published"]
    assert f"{published.odds_ratio:.2f} ({published.or_low:.2f}–{published.or_high:.2f})" in text
    # The flag as published is read over every year and from the coding break: each odds ratio
    # stands beside its own period, so that neither is set against another period's.
    from_break = junction_sensitivity[
        (junction_sensitivity.outcome == "fatal") & (junction_sensitivity.fit == "from break")
    ].set_index("treatment")
    later_published = from_break.loc["as published"]
    assert (
        f"With the flag as published it is {published.odds_ratio:.2f} "
        f"({published.or_low:.2f}–{published.or_high:.2f}) over {published.first_year}–"
        f"{published.last_year} and {later_published.odds_ratio:.2f} "
        f"({later_published.or_low:.2f}–{later_published.or_high:.2f}) in "
        f"{later_published.first_year}–{later_published.last_year}." in text
    )
    recoded = int(pd.read_csv(TABLES_DIR / "q3_junction_coding.csv").recoded.sum())
    assert f"{recoded:,} crashes" in text and f"{recoded:,} crashes" in notes
    periods = pd.read_csv(TABLES_DIR / "q3_period_refits.csv")
    later = periods[
        (periods.outcome == "fatal")
        & (periods.scope == "all provinces")
        & (periods.period == "from")
        & (periods.level == "at a junction")
    ].iloc[0]
    assert f"{later.odds_ratio:.2f} ({later.or_low:.2f}–{later.or_high:.2f})" in text
    # The as-published fit from the break covers the later period the page quotes.
    assert (later.first_year, later.last_year) == (
        later_published.first_year,
        later_published.last_year,
    )
    assert from_break.loc["flip", "odds_ratio"] == pytest.approx(later.odds_ratio, rel=1e-5)
    # After the pedestrian struck and the head-on collision, no term is ranked against another:
    # the page gives the lowest and the highest odds ratio of the rest, each with its interval.
    rest = coefficients[
        (coefficients.outcome == "fatal")
        & ~coefficients.is_nuisance.astype(bool)
        & ~coefficients.is_reference.astype(bool)
        & ~coefficients.predictor.isin(["zone", "road", "year"])
        & ~coefficients.level.isin(["pedestrian struck", "head-on collision"])
        & coefficients.odds_ratio.notna()
    ].sort_values("odds_ratio")
    ends = [
        ("" if row.predictor == "crash_type" else f"the {row.predictor_label.lower()} ")
        + f"“{row.level}” ({row.odds_ratio:.2f}, {row.or_low:.2f}–{row.or_high:.2f})"
        for _, row in rest.iloc[[0, -1]].iterrows()
    ]
    assert (
        f"stand far above every other circumstance, from {ends[0]} to {ends[1]} (Figure 1)." in text
    )
    assert "next strongest" not in text
    assert 'href="tables/q3_junction_sensitivity.csv"' in text
    for phrase in ("until the coding changed", "only the junction term", "Cochran"):
        assert phrase not in text + notes, phrase
    # The ranking is quoted with what the missing-value levels contribute to it, as ROC-AUC to
    # two decimals, the scale of the severity model page.
    recorded_only = holdout.loc["fatal", "auc_recorded_only"]
    missing_only = holdout.loc["fatal", "auc_missing_only"]
    assert (
        f"death scores {recorded_only:.2f}, and those levels on their own {missing_only:.2f}"
        in (notes)
    )
    assert "times in 100" not in text + notes
    # The page leads with what the records show: the results come first, then what the records
    # cannot show; the description of the records and the regressions opens the notes.
    main = text[text.find("<main>") : text.find("</main>")]
    headings = re.findall(r"<h2[^>]*>(.*?)</h2>", main, re.S)
    assert headings[0] == "Crash type and location go most strongly with a death"
    assert headings[1].startswith("Lower odds of a death on wet roads")
    assert headings[2].startswith("The records show which crashes were deadlier")
    assert "The records and the regressions" not in headings
    assert '<h3 id="severity-regressions">The records and the regressions</h3>' in notes
    # The opening paragraph names the other two pages on severity, once each, with their
    # populations and definitions.
    assert opening.count('href="catalonia.html"') == opening.count('href="barcelona.html"') == 1
    assert "within 30 days" in opening and "within 24 hours" in opening
    # The weekend is defined, and the file's per-crash counts are not called absent.
    assert "from 20:00 on Friday" in notes
    assert "no fields for drivers" not in text + notes


def test_intervals_are_printed_at_the_precision_their_monte_carlo_error_supports() -> None:
    # A unit of the last digit at least twice the larger error of the two ends.
    assert site_numbers.mc_digits(0.004, 0.002) == 2
    assert site_numbers.mc_digits(0.006, 0.002) == 1
    assert site_numbers.mc_digits(0.06) == 0
    assert site_numbers.mc_digits(3.8, coarsest=-2) == -1
    assert site_numbers.mc_digits(0.49, coarsest=-2) == 0
    assert site_numbers.mc_interval(2.2426, 2.8230, 0.0174, 0.0159) == "2.2–2.8"
    assert site_numbers.mc_interval(585.06, 704.95, 3.81, 3.43, coarsest=-2) == "590–700"
    assert site_numbers.mc_interval(1.6311, 2.6429, 0.019, 0.033, sep=" to ") == "1.6 to 2.6"
    # An interval wholly on one side of 1 is not printed as reaching it: an end three errors
    # clear of 1 gets the decimal it needs (men against women per km), an end closer to 1 does
    # not (65 and over).
    assert site_numbers.mc_interval(0.8559, 0.9802, 0.0061, 0.0036) == "0.86–0.98"
    assert site_numbers.mc_interval(1.0242, 1.362, 0.0103, 0.0148) == "1.0–1.4"
    assert site_numbers.mc_interval(0.9988, 1.82, 0.012, 0.03) == "1.0–1.8"
    # An interval that includes 1 keeps the supported precision.
    assert site_numbers.mc_interval(0.9501, 1.2626, 0.0088, 0.012) == "1.0–1.3"
    row = pd.Series(
        {"ratio_low": 1.0242, "ratio_high": 1.362, "mc_se_low": 0.0103, "mc_se_high": 0.0148}
    )
    assert site_numbers.joint_interval(row) == "1.0–1.4"
    rate = pd.Series(
        {
            "involved_ratio_low": 1.0242,
            "involved_ratio_high": 1.362,
            "involved_ratio_mc_se_low": 0.0103,
            "involved_ratio_mc_se_high": 0.0148,
        }
    )
    assert site_numbers.rate_interval(rate, "involved_ratio") == "1.0–1.4"


def test_where_an_interval_lies_against_1_is_read_at_monte_carlo_precision() -> None:
    # An end that stands three Monte Carlo errors or more from 1 lies where it is printed; an end
    # nearer than that only reaches 1, and no wording may say on which side of it.
    side = site_numbers.side_of_one
    assert side(2.48, 2.86, 0.011, 0.014) == site_numbers.ABOVE
    assert side(0.86, 0.98, 0.0061, 0.0036) == site_numbers.BELOW
    assert side(0.83, 1.34, 0.0039, 0.0062) == site_numbers.INCLUDES
    # 65-74 against 45-64: the lower end, 0.996, is 0.74 errors below 1.
    assert side(0.9960, 1.2420, 0.0054, 0.0062) == site_numbers.REACHES
    assert side(1.0040, 1.2420, 0.0054, 0.0062) == site_numbers.REACHES
    assert side(0.80, 0.9990, 0.004, 0.0036) == site_numbers.REACHES
    # Just over three errors from 1 is clear of it, on either side.
    assert side(1.0170, 1.2420, 0.0054, 0.0062) == site_numbers.ABOVE
    assert side(0.9830, 1.2420, 0.0054, 0.0062) == site_numbers.INCLUDES
    assert side(1.0150, 1.2420, 0.0054, 0.0062) == site_numbers.REACHES


def _sections(body: str) -> dict[str, str]:
    """A page's sections by the id of their heading, each up to the next heading."""
    anchors = re.findall(r'<h2 id="([^"]+)"', body)
    return dict(zip(anchors, re.split(r"<h2[^>]*>", body)[1:], strict=True))


def _paragraphs(section: str) -> list[str]:
    """The text of a section's paragraphs in order, without titles and notes, which have a class."""
    plain = (
        re.sub(r"<[^>]+>", "", paragraph)
        for paragraph in re.findall(r"<p>(.*?)</p>", section, re.S)
    )
    return [" ".join(components.html.unescape(text).split()) for text in plain]


def _driver_notes(built: Path) -> tuple[str, str, str]:
    """The drivers page's technical notes on the methodology page: all of them, the section on
    kilometres and crashes per kilometre, and the part on drivers aged 75 and over."""
    data = (built / "data.html").read_text(encoding="utf-8")
    main = data[data.find("<main>") : data.find("</main>")]
    per_km = _sections(main)["drivers-per-km"]
    older = per_km[per_km.index('id="drivers-75-and-over"') :]
    return per_km, per_km, older


def test_drivers_page_separates_the_two_questions(built: Path) -> None:
    text = (built / "drivers.html").read_text(encoding="utf-8")
    body = text[text.find("<main>") : text.find("</main>")]
    ranges = pd.read_csv(TABLES_DIR / "risk_national_ranges.csv")
    involved = ranges[ranges.measure == "involved per km"].set_index("group")
    severity = pd.read_csv(TABLES_DIR / "risk_severity_and_licences.csv").set_index("group")
    # The opening states the results in the order of how firmly they are known. First the two that
    # are counted in DGT's statistical tables (the crash records hold no driver rows), each with
    # its interval: deaths once involved at 75 and over, and men's deaths per licence holder
    # against women's. Then involvement per km at 18-29, an estimate, to one decimal with its
    # sampling interval and the range beside it.
    opening = re.search(r'<p class="summary">(.*?)</p>', body, re.S).group(1)
    old = severity.loc["75+"]
    sex = pd.read_csv(TABLES_DIR / "drivers_sex_ratios.csv").set_index(["scope", "band", "measure"])
    killed_men = sex.loc[("car", "18+", "deaths_per_million_licences")]
    pooled = f"{min(driver_risk.SEX_POOL_YEARS)}–{max(driver_risk.SEX_POOL_YEARS)}"
    assert opening.startswith(
        f"In {national.YEAR}, car drivers aged 75 and over in an injury crash died "
        f"{old.killed_ratio_to_45_64:.1f} times as often as drivers aged 45–64 (95% interval "
        f"{old.killed_ratio_low:.1f}–{old.killed_ratio_high:.1f}). Per car-licence holder, male "
        f"drivers were killed {killed_men.ratio:.1f} times as often as female drivers in {pooled} "
        f"({killed_men.low:.1f}–{killed_men.high:.1f}). Per kilometre, "
    )
    assert "crash records" not in opening
    young = involved.loc["18-29"]
    assert (
        f"drivers aged 18–29 were involved in injury crashes {young.ratio:.1f} times as often as "
        "drivers aged 45–64 (95% "
    ) in opening
    # A range end that one decimal would print as 1.0 gets two (0.95 lies below 1).
    for low, high in ((young.ratio_low, young.ratio_high), (young.range_min, young.range_max)):
        assert span_text(low, high) in opening
    assert "whoever caused them" in opening
    # At 65-74 the range includes 1: a difference is not established, said in those words.
    assert "at 65–74 a difference is not established" in opening
    assert "cannot be told apart" not in opening
    # One rule for every age group. At 30-44 and at 75 and over every alternative lies above 1,
    # but the lowest rests on a profile whose own sampling interval, which the range leaves out,
    # takes that end to 1: the whole Madrid survey carried per licence holder at 30-44, one part
    # of the Barcelona area alone at 75 and over. The opening says the direction is only
    # suggested at both; the figures and the reasons are in the first section's table and list.
    numbers = site_numbers._driver_numbers()
    middle, oldest = involved.loc["30-44"], involved.loc["75+"]
    ends = {g: site_numbers.end_reach(numbers, g) for g in ("30-44", "75+")}
    assert all(end["crosses"] and end["reach"] < 1 < end["end"] for end in ends.values())
    assert middle.range_min_from == alternatives.MADRID_LICENCE_PROFILE == ends["30-44"]["profile"]
    assert oldest.range_min_from.startswith(ends["75+"]["profile"])
    assert ends["75+"]["profile"] in {part_alone(area) for area in emef_exposure.AREAS}
    assert site_numbers.end_reach(numbers, "18-29")["crosses"] is False
    assert "At 30–44 and 75 and over a higher rate is only suggested;" in opening
    assert "come out above the 45–64 rate under every assumption tested" not in opening
    assert f"drivers aged 30–44 {middle.ratio:.1f} times as often" not in opening
    assert 'class="key-result"' not in body
    # Three sections whose headings state the findings.
    sections = _sections(body)
    assert list(sections)[:3] == [
        "involvement-in-crashes-per-kilometre-driven",
        "deaths-once-a-crash-has-happened",
        "men-and-women",
    ]
    per_km = sections["involvement-in-crashes-per-kilometre-driven"]
    deaths, sexes = sections["deaths-once-a-crash-has-happened"], sections["men-and-women"]
    # The list gives what the opening leaves out: the range and the reason at each age whose
    # direction is only suggested, and the split at 75 the 65-74 figure rests on too.
    listed = components.html.unescape(re.sub(r"<[^>]+>", "", per_km))
    assert (
        f"30–44: {middle.ratio:.1f} times the 45–64 rate, and above it under every alternative "
        f"(range {middle.range_min:.2f}–{middle.range_max:.2f}), but the lowest" in listed
    )
    between = involved.loc["65-74"]
    assert (
        f"65–74: not established. The estimate, {between.ratio:.1f} times, has a sampling interval "
        f"above 1 ({span_text(between.ratio_low, between.ratio_high)}) but a range of "
        f"{span_text(between.range_min, between.range_max)}, which includes 1; like the one for 75 "
        "and over, it rests on the Madrid survey's split of the 65-and-over kilometres at 75"
        in listed
    )
    assert (
        "75 and over: every alternative tried lies above the 45–64 rate (range "
        f"{span_text(oldest.range_min, oldest.range_max)}), but" in listed
    )
    # Per km: one table with a row for every age group, each with its sampling interval and the
    # range under other assumptions; the method linked once; the caveat on 75 and over said in
    # plain words with the Madrid survey credited.
    assert "average of two travel surveys" in per_km
    assert 'href="data.html#drivers-per-km"' in per_km
    assert 'href="data.html#drivers-75-and-over"' in per_km
    assert "Powered by CRTM" in per_km and 'href="https://www.crtm.es"' in per_km
    assert per_km.count("<table") == 1
    for group in ("18-29", "30-44", "65+", "65-74", "75+"):
        row = involved.loc[group]
        assert span_text(row.ratio_low, row.ratio_high) in per_km, group
        assert span_text(row.range_min, row.range_max) in per_km, group
    # The direction holds under every alternative where the range excludes 1 and the sampling
    # error of the profile its end nearest 1 comes from leaves that end clear of 1: at 18-29
    # only. At 30-44 and at 75 and over it does not, so the direction is only suggested; at 65
    # and over taken together and at 65-74 the range includes 1.
    # The section opens with those results, before the method.
    assert _paragraphs(per_km)[0] == (
        "Per kilometre, drivers aged 18–29 were involved in injury crashes more often than drivers "
        "aged 45–64 under every assumption tested. A higher rate is only suggested at 30–44 and 75 "
        "and over, and a difference is not established at 65–74 or at 65 and over taken together "
        "(the table below and Figure 1)."
    )
    assert "is robust" not in per_km
    young_row = involved.loc["18-29"]
    assert (
        "above it under every alternative (range "
        f"{span_text(young_row.range_min, young_row.range_max)})" in per_km
    )
    # The estimate for 75 and over, with the condition it holds on: the place and the years. The
    # Madrid split is a ratio of kilometres per resident, so the condition is about people of
    # those ages, not about licence holders (another split, among the alternatives).
    assert "is a <a" in per_km and "conditional estimate</a>: it holds only if" in per_km
    assert (
        f"people aged 75 and over in Spain in {national.YEAR} drive as much less than those "
        f"aged 65–74 as in Madrid in {edm2018.SURVEY_YEAR}" in per_km
    )
    # 65-74 rests on the same split, and its bullet says so; its sampling interval lies above 1
    # but its range includes 1.
    middle_bullet = re.search(r"<li><strong>65–74</strong>(.*?)</li>", per_km, re.S).group(1)
    mid = involved.loc["65-74"]
    assert mid.ratio_low > 1 and mid.range_min < 1 < mid.range_max
    assert (
        f"has a sampling interval above 1 ({span_text(mid.ratio_low, mid.ratio_high)}) but a "
        f"range of {span_text(mid.range_min, mid.range_max)}, which includes 1" in middle_bullet
    )
    # The bullet for 30-44 gives the lowest alternative and its own interval, which reaches 1:
    # that profile alone, as the rates publish it.
    rates = pd.read_csv(TABLES_DIR / "risk_national_rates.csv")
    own = rates[(rates.method == national.MADRID_LICENCE_METHOD) & (rates.group == "30-44")].iloc[0]
    assert own.involved_ratio == pytest.approx(middle.range_min)
    assert own.involved_ratio_low < 1 < own.involved_ratio
    middle_bullet_30 = re.search(r"<li><strong>30–44</strong>(.*?)</li>", per_km, re.S).group(1)
    # The range is printed to two decimals here, the precision of the lowest end beside it.
    assert middle_bullet_30 == (
        f": {middle.ratio:.1f} times the 45–64 rate, and above it under every alternative (range "
        f"{middle.range_min:.2f}–{middle.range_max:.2f}), but the lowest, "
        f"{middle.range_min:.2f}, comes from the Madrid survey carried per licence holder, whose "
        f"own 95% sampling interval, {own.involved_ratio_low:.2f}–{own.involved_ratio_high:.2f}, "
        "reaches 1 and is left out of the range, so the direction is only suggested."
    )
    assert "modestly above" not in per_km
    # The bullet for 75 and over gives the range and why its direction is only suggested
    # first, then the estimate with its condition.
    oldest_bullet = re.search(r"<li><strong>75 and over</strong>(.*?)</li>", per_km, re.S).group(1)
    assert oldest_bullet.startswith(
        ": every alternative tried lies above the 45–64 rate (range "
        f"{span_text(oldest.range_min, oldest.range_max)}), but the lowest comes from one part of "
        "the Barcelona area alone, whose own sampling error, left out of the range, takes it to "
        "1, so the direction is only suggested."
    )
    assert "the range takes in the other splits tried" in oldest_bullet
    assert "rests on the Madrid survey's split of the 65-and-over kilometres at 75" in middle_bullet
    assert "survey cannot supply" not in per_km
    assert 'src="figures/dr1_involved_per_km.svg"' in per_km
    alt = re.search(r'src="figures/dr1_involved_per_km.svg" alt="([^"]*)"', body).group(1)
    for group in ("18-29", "30-44", "65-74", "75+"):
        row = involved.loc[group]
        assert span_text(row.range_min, row.range_max) in alt, group
    # The chart's text says what its bands and hollow dots are, and what is not established.
    assert "range across alternative assumptions as a band" in alt
    assert "conditional on Madrid" in alt and "not established" in alt
    assert (
        "At 30–44 and at 75 and over every alternative lies above 1, but at each age the lowest "
        "comes from a profile whose own sampling error, left out of the range, takes it to 1 "
        "(the Madrid survey carried per licence holder at 30–44; one part of the Barcelona area "
        "alone at 75 and over), so a higher rate is only suggested." in alt
    )
    # Beside the 18-29 estimate, the direction the transfer from two metropolitan surveys errs,
    # with where the two surveys' provinces stand in Spain's ranking of young licence holding.
    # Their young adults hold licences least often relative to those aged 45-64 only: on holding
    # at 18-29 alone another province is lower.
    from dgt_stats.site import drivers

    licence = pd.read_csv(TABLES_DIR / "risk_licence_18_29.csv", dtype={"place": str})
    ranks = licence.set_index("place").loc[
        [national.BARCELONA_PROVINCE, national.MADRID_PROVINCE], "rank"
    ]
    last_rank = int(ranks.max())
    provinces = (
        "the two provinces"
        if last_rank == 2
        else f"two of the {drivers.LOWEST_PROVINCES[last_rank]} provinces"
    )
    bullet = per_km[per_km.index("<strong>18–29</strong>") :].split("</li>")[0]
    assert (
        f"Both surveys come from {provinces} where young adults hold car licences least often "
        "relative to those aged 45–64" in bullet
    )
    assert "more likely errs high" in bullet
    assert 'href="driver-risk.html"' in body
    # Deaths once involved: counted, with the ratio and what the rate cannot show.
    assert f"{severity.loc['75+', 'killed_per_1000_involved']:.1f}" in deaths
    assert f"{old.killed_ratio_to_45_64:.1f} times the 45–64 rate" in deaths
    assert "more dangerous to others" in deaths and "who caused a crash" in deaths

    # Between drivers of the same sex, each group's ratio with its interval, and the sex mix
    # that separates them from the crude ratios; what the records cannot adjust for, and how
    # much under-recording of non-fatal crashes it would take to matter.
    def same(group: str) -> str:
        row = severity.loc[group]
        return (
            f"{row.killed_ratio_same_sex:.1f} ({row.killed_ratio_same_sex_low:.1f}–"
            f"{row.killed_ratio_same_sex_high:.1f})"
        )

    assert f"the ratios are lower: {same('75+')} at 75 and over and {same('65-74')} at" in deaths
    assert f"{old.men_share_of_involved * 100:.0f}% of the drivers aged 75 and over" in deaths
    assert "recorded by the police" in deaths and "cannot be adjusted" in deaths
    # One idea a paragraph: the rates and ratios, counted; the same between drivers of one sex;
    # what the rate does not show; and how much under-recording would lower the ratio.
    counted, one_sex, unshown, unrecorded = _paragraphs(deaths)[:4]
    assert counted.startswith("Counted directly in DGT's statistical tables, with no kilometres, ")
    assert "(Figure 2): " in counted
    assert one_sex.startswith("Between drivers of the same sex, ")
    assert unshown.startswith("The rate counts only the driver's own death, so it does not show ")
    assert unrecorded == (
        "If the records missed more of older drivers' non-fatal injury crashes than of younger "
        f"drivers', the ratio would be too high. For {old.killed_ratio_to_45_64:.1f} to fall to 2, "
        "with every driver's death recorded and no driver aged 45–64 missing, the records would "
        f"have to miss about {(1 - 2 / old.killed_ratio_to_45_64) * 100:.0f}% of the drivers aged "
        "75 and over in injury crashes."
    )
    assert 'src="figures/dr2_killed_per_involved.svg"' in deaths
    assert body.count("<figure") == 3
    # Figure 2's text names every age group's rate.
    alt = re.search(
        r'<img class="figure-wide" src="figures/dr2_killed_per_involved.svg" alt="([^"]*)"', body
    ).group(1)
    for group, label in (("18-29", "18–29"), ("30-44", "30–44"), ("45-64", "45–64")):
        assert f"{severity.loc[group, 'killed_per_1000_involved']:.1f} at {label}" in alt
    # Figure references are computed.
    numbers = re.findall(r'<span class="figure-label">Figure (\d+)\.</span>', body)
    names = re.findall(r'id="figure-([a-z0-9_]+)"', body)
    order = dict(zip(names, numbers))
    assert f"Figure {order['a3_sex_ratios']})" in sexes
    assert "[[figure:" not in body
    assert 'class="figure-narrow" src="figures/narrow/dr1_involved_per_km.svg"' in body
    # Sex: what is counted comes first, deaths per car-licence holder, then involvement per
    # licence holder and deaths once involved, crude and at equal age, with intervals, and the
    # band where men's excess once involved is smallest; last the per-km ratios, which are not
    # established for involvement, with the range across the regional profiles, at 18 and over and
    # at every age.
    said = _paragraphs(sexes)
    assert said[0].startswith(
        f"Per car-licence holder, male car drivers were killed {killed_men.ratio:.1f} times as "
        f"often as female drivers in {pooled} (95% interval {killed_men.low:.1f}–"
        f"{killed_men.high:.1f}), and {killed_men.ratio_age_adjusted:.1f} times at equal age "
        f"({killed_men.age_adjusted_low:.1f}–{killed_men.age_adjusted_high:.1f}). Men were involved "
        "in injury crashes more often per licence holder, and they died more often once involved."
    )
    openings = (
        f"Per car-licence holder, pooling {pooled}, men were involved ",
        "Once involved, men died ",
        "For the distance driven, neither sex is shown to be involved in injury crashes more "
        f"often. Per kilometre in {national.YEAR}, ",
        "By age, the central estimate puts men aged 18–29 above women, ",
        "On the central estimate of the kilometres, men's excess per licence holder at 30–64 is ",
    )
    for paragraph, start in zip(said[1:6], openings, strict=True):
        assert paragraph.startswith(start), paragraph[:120]
    fatality_men = sex.loc[("car", "18+", "deaths_per_1000_involved")]
    assert (
        f"Once involved, men died {fatality_men.ratio:.2f} times as often as women (95% interval "
        f"{fatality_men.low:.2f}–{fatality_men.high:.2f}), and "
        f"{fatality_men.ratio_age_adjusted:.2f} times at equal age "
        f"({fatality_men.age_adjusted_low:.2f}–{fatality_men.age_adjusted_high:.2f}), since the "
        "men involved are older."
    ) in sexes
    involved_men = sex.loc[("car", "18+", "involved_per_1000_licences")]
    assert (
        f"Per car-licence holder, pooling {pooled}, men were involved {involved_men.ratio:.2f} "
        f"times as often as women ({involved_men.ratio_lowest_year:.2f} to "
        f"{involved_men.ratio_highest_year:.2f} in the three years), and "
        f"{involved_men.ratio_age_adjusted:.2f} times at equal age "
        f"({involved_men.age_adjusted_lowest_year:.2f} to "
        f"{involved_men.age_adjusted_highest_year:.2f}), since men holding a car licence are older."
    ) in sexes
    # The three years differ by more than chance in the counts, so no interval of the pooled counts
    # is printed for them, and the page and the figure say what the other intervals leave out.
    assert len(driver_risk.SEX_POOL_YEARS) == 3
    assert f"({involved_men.low:.2f}–{involved_men.high:.2f})" not in sexes
    # The range is not an interval of the rule used for the vehicles, which is wider and is given.
    widened = [
        driver_risk.widened_interval(*involved_men[[ratio, high, dispersion, "df"]].astype(float))
        for ratio, high, dispersion in (
            ("ratio", "high", "dispersion"),
            ("ratio_age_adjusted", "age_adjusted_high", "age_adjusted_dispersion"),
        )
    ]
    crude_ends, equal_ends = (f"{low:.2f}–{high:.2f}" for low, high in widened)
    assert (
        "so the lowest and the highest year stand in place of a 95% interval. That range is "
        "narrower than a 95% interval widened for the scatter between years would be: "
        f"{crude_ends}, and {equal_ends} at equal age." in said[1]
    )
    only_chance = "allow for chance in the counts only, not for differences between years"
    assert (
        "The 95% intervals per licence holder and once involved, here and in Figure "
        f"{order['a3_sex_ratios']}, {only_chance}." in sexes
    )
    caption = sexes[sexes.index('id="figure-a3_sex_ratios"') :].split("</figcaption>")[0]
    assert f"with 95% intervals, which {only_chance}" in caption
    once = sex.xs(("car", "deaths_per_1000_involved"), level=("scope", "measure")).drop("18+")
    least = once.loc[once.ratio.idxmin()]
    assert f"{least.ratio:.2f} at {least.band_label} (95% interval {least.low:.2f}–" in sexes
    per_km_sex = pd.read_csv(TABLES_DIR / "risk_sex_per_km.csv").set_index("measure")
    row = per_km_sex.loc["involved per km"]
    assert f"{row.ratio_men_to_women:.2f} times" in sexes
    assert f"range across the regional profiles {row.range_low:.2f}–{row.range_high:.2f}" in sexes
    assert f"{row.ratio_age_adjusted:.2f} times as often at equal age" in sexes
    adjusted = f"{row.age_adjusted_range_low:.2f}–{row.age_adjusted_range_high:.2f}"
    assert f"; range {adjusted}). Both ranges span 1" in sexes
    by_age = pd.read_csv(TABLES_DIR / "risk_sex_per_km_by_age.csv")
    young = by_age[
        (by_age.profile == national.CENTRAL_METHOD)
        & (by_age.measure == "involved per km")
        & (by_age.group == "18-29")
    ].iloc[0]
    # By age the central estimate puts men above women at 18-29 and below them at 30-44 and
    # 45-64, but at every age the range across the regional profiles includes 1.
    assert young.ratio_low > 1 and young.range_low < 1 < young.range_high
    assert (
        "By age, the central estimate puts men aged 18–29 above women, at "
        f"{young.ratio_men_to_women:.1f} times their rate per kilometre "
        f"({young.ratio_low:.1f}–{young.ratio_high:.1f})"
    ) in sexes
    middle = by_age[
        (by_age.profile == national.CENTRAL_METHOD)
        & (by_age.measure == "involved per km")
        & by_age.group.isin(["30-44", "45-64"])
    ].set_index("group")
    assert (middle.ratio_high < 1).all()
    assert ((middle.range_low < 1) & (middle.range_high > 1)).all()
    # At 65 and over the central estimate's own interval includes 1 too, so "at every age" names
    # all four of the survey's age groups, each with its range.
    older = by_age[
        (by_age.profile == national.CENTRAL_METHOD)
        & (by_age.measure == "involved per km")
        & (by_age.group == "65+")
    ].iloc[0]
    assert older.ratio_low < 1 < older.ratio_high and older.range_low < 1 < older.range_high
    assert (
        f"At 65 and over it is {older.ratio_men_to_women:.1f} times, with an interval that includes "
        f"1 ({older.ratio_low:.1f}–{older.ratio_high:.1f}). At every age the range across the "
        f"regional profiles includes 1: {young.range_low:.1f}–{young.range_high:.1f} at 18–29, the "
        f"lowest from Barcelona city alone, {middle.loc['30-44', 'range_low']:.2f}–"
        f"{middle.loc['30-44', 'range_high']:.2f} at 30–44, {middle.loc['45-64', 'range_low']:.2f}–"
        f"{middle.loc['45-64', 'range_high']:.2f} at 45–64 and {older.range_low:.1f}–"
        f"{older.range_high:.1f} at 65 and over."
    ) in sexes
    assert "men aged 18–29 were involved" not in sexes
    assert "On the central estimate of the kilometres" in sexes
    assert f"Per kilometre in {national.YEAR}" in sexes
    # The limitation names both groups of drivers whom no rate counts.
    numerator = pd.read_csv(TABLES_DIR / "risk_national_numerator.csv").set_index("group")
    assert (
        "Every rate leaves out the drivers whose age is not recorded "
        f"({components._fmt_pct(numerator.unknown_share.iloc[0])} of those involved in "
        f"{national.YEAR}) and those under 18 "
        f"({numerator.loc[national.UNDER_18, 'involved']:.0f} in {national.YEAR}), who cannot hold "
        "a car licence."
    ) in body
    assert 'src="figures/a3_sex_ratios.svg"' in sexes
    # About a dozen tables are offered for download, among them the ones behind the comparison of
    # men and women: the rates the figure counts and the per-kilometre ratio the text quotes.
    links = set(re.findall(r'href="tables/([a-z0-9_]+)\.csv"', body))
    assert 8 <= len(links) <= 15 and "risk_national_ranges" in links
    assert {"drivers_sex_rates", "risk_sex_per_km_by_age", "emef_sensitivity"} <= links
    # The two rows of ``risk_sex_per_km`` are the published profile's 18+ rows of the table by age,
    # which is the one the page reads and links.
    assert "risk_sex_per_km" not in links
    overall = by_age[(by_age.profile == national.CENTRAL_METHOD) & (by_age.group == "18+")]
    shared = [column for column in per_km_sex.columns if column in overall.columns]
    assert {"men", "women", "ratio_men_to_women", "ratio_age_adjusted"} <= set(shared)
    pd.testing.assert_frame_equal(
        overall.set_index("measure")[shared], per_km_sex[shared], check_like=True
    )


def test_drivers_technical_notes_hold_the_method_and_the_checks(built: Path) -> None:
    from dgt_stats.site import drivers

    notes, per_km, section = _driver_notes(built)
    ranges = pd.read_csv(TABLES_DIR / "risk_national_ranges.csv")
    involved = ranges[ranges.measure == "involved per km"].set_index("group")
    # The method: the average of the two surveys' age profiles, with each one's shares.
    shares = pd.read_csv(TABLES_DIR / "risk_national_shares.csv")
    for method in (national.BARCELONA_METHOD, national.MADRID_METHOD, national.CENTRAL_METHOD):
        share = shares[(shares.method == method) & (shares.group == "65+")].share_of_km.iloc[0]
        assert components._fmt_pct(share) in per_km, method
    assert "average of the two shares" in per_km
    # The surveys disagree most at 65 and over in relation to the size of the share, not in
    # percentage points, so the notes name the measure and give both shares.
    barcelona, madrid = (
        shares[shares.method == method].set_index("group").share_of_km
        for method in (national.BARCELONA_METHOD, national.MADRID_METHOD)
    )
    apart = (barcelona / madrid).map(math.log).abs()
    assert len(apart) == 4 and apart.idxmax() == "65+"
    assert (barcelona - madrid).abs().idxmax() != "65+"
    assert (
        "the two disagree most, relative to the size of the share, at 65 and over "
        f"({components._fmt_pct(barcelona['65+'])} against {components._fmt_pct(madrid['65+'])})"
    ) in per_km
    # Both surveys' provinces are among Spain's lowest in young licence holding relative to 45-64,
    # each measured over the residents of those ages; per licence holder the two surveys put the
    # 18-29 ratio lower, with its interval.
    rates = pd.read_csv(TABLES_DIR / "risk_national_rates.csv")
    per_licence = rates[
        (rates.method == national.AVERAGE_LICENCE_METHOD) & (rates.group == "18-29")
    ].iloc[0]
    licence = pd.read_csv(TABLES_DIR / "risk_licence_18_29.csv", dtype={"place": str})
    licence = licence.set_index("place")
    ranks = licence.loc[[national.BARCELONA_PROVINCE, national.MADRID_PROVINCE], "rank"]
    last_rank = int(ranks.max())
    assert last_rank in drivers.LOWEST_PROVINCES
    provinces = (
        "the two provinces"
        if last_rank == 2
        else f"two of the {drivers.LOWEST_PROVINCES[last_rank]} provinces"
    )
    assert (
        f"{provinces} where young adults hold car licences least often relative to those "
        "aged 45–64" in per_km
    )
    ratios = licence.ratio_18_29_to_45_64
    for place in (national.BARCELONA_PROVINCE, national.MADRID_PROVINCE):
        assert f"{ratios[place]:.2f}" in per_km, place
    assert f"against {ratios['Spain']:.2f} in Spain" in per_km
    assert f"18–29 at {per_licence.involved_ratio:.1f} times the 45–64 rate" in per_km
    assert (
        f"(95% sampling interval {per_licence.involved_ratio_low:.1f}–"
        f"{per_licence.involved_ratio_high:.1f})" in per_km
    )
    # The notes stay short: about sixteen kilobytes of text beside their three tables. They hold
    # the change in DGT's kilometre method, the young-licence and fled-driver checks, the four
    # splits at 75 and the averaged interval with the earlier profile's figures (13,000 together),
    # and since then the qualifications and other versions of the comparison inside Barcelona and
    # the comparison of men and women per car-licence holder; each of those two fitted under
    # 12,000 characters alone, and with the rest they need 16,300. The 2025 update added the check
    # of the distance model against the survey's measured distances and the comparison inside
    # Barcelona on the latest edition alone within the same length, leaving the earlier
    # profile's figures to the technical documentation. Until then the p-value of the fled
    # drivers' test printed a bare "<", from which the count below dropped the rest of its
    # paragraph (about 190 characters); it is escaped now, no bare "<" is left in the text, and
    # the parts of the coverage the table lists are no longer listed again before it. The cap
    # then rose from 16,300 to 16,600 to carry two required qualifications: the rule that reads
    # every age group's range with the sampling error of the profile its end nearest 1 comes
    # from (which makes 30-44 only suggested), and that the latest edition alone raises every
    # version of the comparison inside Barcelona above its pooled value. To make room, the list
    # of trip-distance treatments moved to the technical documentation. It rose again, to 17,200,
    # to say how the Madrid survey's kilometres differ from the EMEF's and at which setting of the
    # coverage table the ranges weight its parts; and to 17,300, to name every type of vehicle
    # counted among all motor-vehicle drivers and to state in that table the two assumptions its
    # parts rest on.
    assert not re.search(r"<(?![a-zA-Z/!])", per_km)
    assert len(re.sub(r"<[^>]+>", "", per_km)) < 17_300
    # The coverage of DGT's kilometres: the working days' share and the table of its parts.
    parts = pd.read_csv(TABLES_DIR / "risk_coverage.csv").set_index("component")
    assert components._fmt_pct(parts.loc["working days", "share_least_explained"], 0) in per_km
    non_working = national.working_days(national.YEAR)[1]
    assert (
        f"the table gives the other parts, weekends and public holidays ({non_working} days) "
        "among them" in per_km
    )
    # No data size two of the parts: each rests on an assumption at either setting, and its row
    # says which beside its kilometres and its share.
    rows = {
        components.html.unescape(name): cells
        for name, cells in re.findall(r"<tr><th[^>]*>([^<]*)</th>(.*?)</tr>", per_km)
    }
    for part, label, assumed in (
        (
            "non-working days",
            "Weekends and public holidays (each day assumed to carry {} or {} of a working day's "
            "driving)",
            national.NON_WORKING_RATIOS,
        ),
        (
            "professionals' work driving",
            "Work trips of people who drive for a living (counted, not described; {} or {} "
            "assumed to be by car)",
            emef_exposure.PROFESSIONAL_CAR_SHARES,
        ),
    ):
        row = rows[label.format(*(components._fmt_pct(share, 0) for share in assumed))]
        for setting in ("least", "most"):
            km = parts.loc[part, f"bn_km_{setting}_explained"]
            assert components._fmt_dec(km) in row, (part, setting)
            share = parts.loc[part, f"share_{setting}_explained"]
            assert components._fmt_pct(share, 0) in row, (part, setting)
    assert "What DGT&#x27;s kilometres are made of" in per_km or "What DGT's kilometres" in per_km
    # The two surveys measure driving differently, and the notes say how.
    assert "gives the same measure" not in per_km
    assert (
        "measured differently: the straight-line distances of trips from Monday to Thursday whose "
        "main mode is car driving, where the EMEF" in per_km
    )
    # The ranges: how they weight the parts, what they span, and what produces the ends at 18-29.
    left, holidays = parts.loc["remainder (not explained)"], parts.loc["non-working days"]
    assert (
        "weighted only as at the setting that explains least, which gives the remainder its "
        f"largest share ({components._fmt_pct(left.share_least_explained, 0)}) and the weekends "
        f"and holidays {components._fmt_pct(holidays.share_least_explained, 0)}, against "
        f"{components._fmt_pct(holidays.share_most_explained, 0)} at the setting that explains most"
    ) in per_km
    assert "not a confidence interval and not a bound" in per_km
    assert "the Madrid survey or both carrying driving per licence holder" in per_km
    assert "another treatment of the Barcelona-area survey&#x27;s trip distances" in per_km or (
        "another treatment of the Barcelona-area survey's trip distances" in per_km
    )
    assert involved.loc["18-29", "range_min_from"] in per_km
    assert involved.loc["18-29", "range_max_from"] in per_km
    # The rule that reads every age group: the range leaves out each alternative's own sampling
    # error, and where that of the profile giving the end nearest 1 takes it to 1 the direction
    # is only suggested; at 30-44 the notes give that profile's own interval, from the rates.
    rates_30 = pd.read_csv(TABLES_DIR / "risk_national_rates.csv")
    own = rates_30[
        (rates_30.method == national.MADRID_LICENCE_METHOD) & (rates_30.group == "30-44")
    ].iloc[0]
    assert (
        "It also leaves out each alternative's own sampling error: where every alternative lies "
        "on one side of 1 but the sampling interval of the profile giving the end nearest 1 "
        "takes it to 1, the direction is only suggested, as at 30–44 (lowest "
        f"{involved.loc['30-44', 'range_min']:.2f}, from the Madrid survey carried per licence "
        f"holder; own interval {own.involved_ratio_low:.2f}–{own.involved_ratio_high:.2f}) and "
        "at 75 and over (below)." in per_km
    )
    # The trip-distance treatments are listed in the technical documentation, not here.
    assert "another treatment of the Barcelona-area survey's trip distances; and" in per_km.replace(
        "&#x27;", "'"
    )
    # The road distance is the ratio the distance model uses, printed to two decimals.
    assert f"{emef_exposure.ROAD_RATIO:.2f}" == "1.45"
    assert f"(road distance is {emef_exposure.ROAD_RATIO:.2f} times the straight line)" in per_km
    # DGT's 2025 kilometres: for cars a refit of the 2024 car model to the 2025 inspections, with
    # the same variables, filter and use of observed readings; the step from 2024 mixes any
    # change in driving with that refit, and the step from 2023 to 2024 crosses the change of
    # method.
    exercises = pd.read_csv(TABLES_DIR / "risk_km_crosscheck.csv").set_index("year")
    step = exercises.loc[national.YEAR, "car_mean_change"]
    assert (
        f"DGT estimated its {national.YEAR} kilometres by refitting its {national.YEAR - 1} car "
        "model, with the same variables, filter of extreme readings and use of valid observed "
        f"readings, to the inspections of {national.YEAR} (with other variables in the model of "
        f"every vehicle type but cars): its {national.YEAR} mean per car is "
        f"{components._fmt_pct(abs(step))} below "
        f"its {national.YEAR - 1} estimate, a step that mixes any change in driving with the "
        f"refit, while the step from {national.YEAR - 2} to {national.YEAR - 1} crosses the change "
        "of method" in per_km.replace("&#x27;", "'")
    )
    assert "method with variables added" not in per_km
    assert "adding variables only for other vehicles" not in per_km
    # The employed share of the survey's older respondents is mentioned once.
    assert per_km.count("were in work more often") == 1
    # Deaths per km: the 65-and-over ratio with its range.
    killed = ranges[ranges.measure == "killed per km"].set_index("group").loc["65+"]
    assert f"{killed.ratio:.1f} times as often per kilometre" in per_km
    assert f"{killed.range_min:.1f}–{killed.range_max:.1f}" in per_km
    # Most of that excess comes from how often a crash kills an older driver, because the ratio of
    # deaths once involved is above that of involvement under every alternative.
    once, most = killed.ratio / involved.loc["65+", "ratio"], involved.loc["65+", "range_max"]
    assert once > most
    assert (
        f"Under every alternative the ratio of deaths once involved ({once:.1f}) is above that of "
        f"involvement (at most {most:.1f}), so most of the excess in deaths per kilometre comes "
        "from how often a crash kills an older driver." in per_km
    )
    # The separate comparison inside Barcelona on working days, from its table: what it cannot
    # do, the three versions the table shows, which do not bound the ratio, and the two more, the
    # few young respondents, the two other counts and what they leave open.
    city_all = pd.read_csv(TABLES_DIR / "risk_barcelona_rates.csv")
    city = city_all[city_all.numerator == city_design.NUMERATORS[0]]
    older = city[city.age4 == "65+"].set_index("denominator")
    assert "A check in Barcelona" not in per_km
    bcn = per_km[
        per_km.index("A separate comparison inside Barcelona") : per_km.index("<h3>Men and women")
    ]
    assert "so it cannot confirm or bound the national ratios" in bcn
    shown = older.loc[list(city_design.VERSIONS)].ratio_to_45_64
    assert f"at {shown.min():.1f}–{shown.max():.1f} times the rate of drivers aged 45–64" in bcn
    assert "bound the residents' kilometres inside the city but not the ratios between ages" in bcn
    shorter, longer = (older.loc[name] for name in city_design.MORE_VERSIONS)
    middle = older.loc[city_design.VERSIONS[1]]
    assert (
        f"counting at most {shorter.crossing_cap_km:g} or {longer.crossing_cap_km:g} km of each "
        f"crossing trip, either side of the middle version's {middle.crossing_cap_km:.1f} km"
    ) in bcn
    # To two decimals, so the shorter version reads below the middle one (one decimal in the
    # table) and the longer above it, as they are.
    assert shorter.ratio_to_45_64 < middle.ratio_to_45_64 < longer.ratio_to_45_64
    assert (
        f"give {shorter.ratio_to_45_64:.2f} and {longer.ratio_to_45_64:.2f} at 65 and over"
    ) in bcn
    young = city[(city.age4 == "18-29") & (city.denominator == city_design.VERSIONS[0])].iloc[0]
    assert f"few survey respondents at 18–29 ({young.respondents_with_km})" in bcn
    # Its intervals are probably too narrow (below), for the reason the notes give for every
    # interval from the surveys: respondents are resampled as if independent.
    assert "although the surveys sample them in clusters" in per_km
    on_duty = city_all[
        (city_all.numerator == city_design.NUMERATORS[1]) & (city_all.age4 == "65+")
    ].set_index("denominator")
    top = on_duty.loc[on_duty.ratio_to_45_64.idxmax()]
    assert (
        f"raises it in every version, to {on_duty.ratio_to_45_64.min():.1f}–"
        f"{on_duty.ratio_to_45_64.max():.1f}; the highest, counting at most "
        f"{top.crossing_cap_km:g} km of each crossing trip, is {top.ratio_to_45_64:.1f} (95% "
        f"interval {site_numbers.joint_interval(top)}, above 1)."
    ) in bcn
    drivers = city[city.denominator == city_design.VERSIONS[0]].set_index("age4")
    unknown = (drivers.motive_not_recorded_share * drivers.drivers_involved).sum() / (
        drivers.drivers_involved.sum()
    )
    assert (
        f"no motive for {components._fmt_pct(unknown, 0)} of the drivers of known age "
        f"({components._fmt_pct(drivers.loc['65+', 'motive_not_recorded_share'], 0)} at 65 and "
        "over)"
    ) in bcn
    assert "the survey records residents' trips on work errands" in bcn
    refused = city_all[
        (city_all.numerator == city_design.NUMERATORS[2]) & (city_all.age4 == "65+")
    ].set_index("denominator")
    drop = older.ratio_to_45_64 - refused.ratio_to_45_64.reindex(older.index)
    assert f"ratio by {drop.min():.2f}–{drop.max():.2f} in every version" in bcn
    # DGT's injury-crash rule is its definition, not a description of its records: the notes do
    # not say the refusals are crashes DGT would not count.
    assert "which DGT's definition would not count as injury crashes" in bcn
    assert "which DGT would not count" not in bcn
    # The highest interval at 65 and over, with the on-duty drivers left out, lies above 1 by
    # more than three Monte Carlo errors of its lower end. Every other one includes 1 or starts at
    # 1.0 as printed (an end within three such errors of 1, so which side of 1 it lies on is not
    # settled). The notes say so, and rest the reading on those and on the intervals being too
    # narrow.
    every = city_all[city_all.age4 == "65+"].set_index(["numerator", "denominator"])
    rest = every.drop(index=(city_design.NUMERATORS[1], top.name))
    assert top.ratio_low - 1 > 3 * top.mc_se_low
    for name, row in rest.iterrows():
        shown = site_numbers.joint_interval(row)
        assert row.ratio_low < 1 < row.ratio_high or shown.startswith("1.0–"), name
    assert (
        "All the other 95% intervals at 65 and over, under each count and version, include 1 or "
        "start at 1.0, and every interval is probably too narrow, so this comparison cannot tell "
        "the older drivers' rate from that of drivers aged 45–64" in bcn
    )
    # The latest survey edition alone, the crashes' year: the older drivers' ratio across the
    # five versions, the highest with its interval, which lies above 1 while every other version's
    # includes 1 or starts at 1.0 as printed, and the one version of the five whose respondents
    # at 18-29 are too few to publish.
    latest = pd.read_csv(TABLES_DIR / "risk_barcelona_latest_survey.csv")
    latest_older = latest[latest.age4 == "65+"].set_index("denominator")
    latest_top = latest_older.loc[latest_older.ratio_to_45_64.idxmax()]
    assert latest_top.ratio_low - 1 > 3 * latest_top.mc_se_low
    for name, row in latest_older.drop(index=latest_top.name).iterrows():
        shown = site_numbers.joint_interval(row)
        assert row.ratio_low < 1 < row.ratio_high or shown.startswith("1.0–"), name
    empty = latest[latest.suppressed]
    assert list(empty.age4) == ["18-29"] and empty.ratio_to_45_64.isna().all()
    assert list(empty.denominator) == [city_design.VERSIONS[0]] == ["internal trips only"]
    published = latest[(latest.age4 == "18-29") & ~latest.suppressed]
    assert len(published) == latest.denominator.nunique() - 1 == 4
    assert published.ratio_to_45_64.notna().all()
    # That edition alone raises the older drivers' ratio above its pooled value in every version
    # of the kilometres, and the notes say so beside it.
    pooled = older.ratio_to_45_64
    assert set(latest.numerator) == {city_design.NUMERATORS[0]}
    assert (latest_older.ratio_to_45_64 > pooled.reindex(latest_older.index)).all()
    first, last = min(emef_exposure.CONTEMPORARY_YEARS), max(emef_exposure.CONTEMPORARY_YEARS)
    assert (
        f"On the EMEF {int(latest.survey_year.iloc[0])} alone, the older drivers' ratio is "
        f"higher in every version than on the {first}–{last} editions pooled "
        f"({latest_older.ratio_to_45_64.min():.1f}–{latest_older.ratio_to_45_64.max():.1f} "
        f"against {pooled.min():.1f}–{pooled.max():.1f}), highest counting each crossing trip in "
        f"full (interval {site_numbers.joint_interval(latest_top)}; the others include 1 or start "
        f"at 1.0); at 18–29 the inside-city version rests on "
        f"{int(empty.respondents_with_km.iloc[0])} respondents, too few to publish"
    ) in bcn
    assert 'href="tables/risk_barcelona_latest_survey.csv"' in bcn
    # Drivers of unrecorded age: many fled, and those of recorded age who fled were younger, on
    # the share under 45, tested against those who stayed.
    from scipy import stats

    fled = pd.read_csv(TABLES_DIR / "risk_fled_drivers.csv").set_index("band")
    assert f"{components._fmt_pct(fled.loc['unknown', 'fled_share'], 0)} of the drivers" in per_km
    assert "left the scene" in per_km
    recorded = fled.drop(index="unknown")
    younger = ["0-13", "14-17", "18-24", "25-44"]
    stayed = recorded.involved - recorded.fled
    table = [
        [int(recorded.fled[younger].sum()), int(recorded.fled.drop(index=younger).sum())],
        [int(stayed[younger].sum()), int(stayed.drop(index=younger).sum())],
    ]
    assert stats.fisher_exact(table)[1] < 0.05
    fled_share = recorded.fled[younger].sum() / recorded.fled.sum()
    involved_share = recorded.involved[younger].sum() / recorded.involved.sum()
    assert (
        f"{components._fmt_pct(fled_share, 0)} of them were under 45, against "
        f"{components._fmt_pct(involved_share, 0)} (Fisher's exact test" in per_km
    )
    assert "aged 18–24, against" not in per_km
    # The sampling interval is that of an average of two surveys: narrower than either survey's
    # own, whose intervals at 18-29 are quoted, and the surveys differ by more than chance at
    # 30-44 and 65 and over.
    rates = pd.read_csv(TABLES_DIR / "risk_national_rates.csv").set_index(["method", "group"])
    for method in (national.BARCELONA_METHOD, national.MADRID_METHOD):
        row = rates.loc[(method, "18-29")]
        assert f"{row.involved_ratio_low:.1f}–{row.involved_ratio_high:.1f}" in per_km, method
    assert "interval of an equal-weight average of the two surveys" in per_km
    assert "differ by more than chance at 30–44 and at 65 and over" in per_km
    # Until the profile changed, the published estimates were the Barcelona-area profile's. The
    # technical documentation says so and that they lie inside the ranges; the notes leave the
    # history out to stay short.
    earlier = rates.loc[(national.BARCELONA_METHOD, "18-29")]
    split = pd.read_csv(TABLES_DIR / "risk_older_split.csv")
    split = split[
        (split.profile == national.BARCELONA_METHOD)
        & (split.assumption == national.REFERENCE_SPLIT)
    ].set_index("group")
    for group, value in (
        ("18-29", earlier.involved_ratio),
        ("75+", split.loc["75+", "ratio_to_45_64"]),
    ):
        assert involved.loc[group, "range_min"] <= value <= involved.loc[group, "range_max"]
    exposure_doc = " ".join(
        (PROJECT_ROOT / "docs" / "DRIVER_AGE_EXPOSURE.md").read_text(encoding="utf-8").split()
    )
    assert "the published estimates used the Barcelona-area profile alone" in exposure_doc
    assert "Earlier versions of this site" not in per_km
    # Men and women: what the range covers and which way the metropolitan surveys lean; car
    # drivers per car-licence holder, and what counting licence holders of any class would do.
    assert "varies only the regional profile" in per_km
    assert "keep the working-day split by sex" in per_km
    by_age = pd.read_csv(TABLES_DIR / "risk_sex_per_km_by_age.csv")
    adult = by_age[(by_age.group == "18+") & (by_age.measure == "involved per km")]
    adult = adult.set_index("profile").ratio_men_to_women
    for name in (national.LICENCE_METHOD, national.MADRID_LICENCE_METHOD):
        assert f"{adult[name]:.2f}" in per_km, name
    assert "more likely understates men's involvement per kilometre" in per_km
    assert "holders of a car (B) licence" in per_km
    # The pooled years' car-licence holders: the census tables to 2023, the text files after.
    assert "census tables for 2023 and the census text files for 2024 and 2025" in per_km
    # Every type counted among all motor-vehicle drivers, the unclassified ones included.
    assert (
        "All motor-vehicle drivers are those of cars, taxis and ride-hailing cars, motorcycles, "
        "mopeds, quadricycles, vans, trucks, buses, tractors and other machinery, and vehicles DGT "
        "leaves unclassified."
    ) in per_km
    classes = pd.read_csv(TABLES_DIR / "drivers_sex_licence_class.csv")
    classes = classes[classes.measure == "involved_per_1000_licences"]
    oldest = classes[classes.band == "75+"].set_index("denominator").ratio
    lowered = f"{oldest['car-licence holders']:.2f} to {oldest['licence holders of any class']:.2f}"
    assert f"would fall from {lowered} at 75 and over" in per_km
    assert "Mantel–Haenszel" in per_km
    motor = pd.read_csv(TABLES_DIR / "drivers_sex_ratios.csv").set_index(
        ["scope", "band", "measure"]
    )
    motor = motor.loc[("motor", "18+", "deaths_per_million_licences")]
    assert (
        "Across them the gaps per licence holder are wider: men were killed "
        f"{motor.ratio:.2f} times as often as women "
        f"({min(driver_risk.SEX_POOL_YEARS)}–{max(driver_risk.SEX_POOL_YEARS)}; 95% interval "
        f"{motor.low:.2f}–{motor.high:.2f})"
    ) in per_km
    # Ages 75 and over: the conditional estimate with its place and years, its four other splits
    # (women given men's fall, which sets the top, and licence holding moved to 2025, lower) and
    # the range that includes 1; it is the survey's public files that group 65 and over.
    row = involved.loc["75+"]
    assert row.range_min > 1
    assert (
        f"the range ({span_text(row.range_min, row.range_max)}) lies above 1 under every split "
        "and alternative tried, but the lowest comes from one part of the Barcelona area alone, "
        "whose own sampling error, left out of the range, takes it to 1, so the data only "
        "suggest that drivers aged 75 and over are involved more often per kilometre than those "
        "aged 45–64, by an amount that depends on the split." in section
    )
    # The number of other splits is read from the splits tried, here and in the technical
    # documentation.
    others = ("two", "three", "four", "five", "six")[len(national.SPLITS) - 3]
    assert f"{others.capitalize()} other splits are tried in the range." in section
    assert f"{others.capitalize()} other splits are tried (`risk_older_split`)" in exposure_doc
    assert "come out more often involved per kilometre" not in section
    assert "conditional estimate" in section
    assert (
        f"people aged 75 and over in Spain in {national.YEAR} drive as much less than those "
        f"aged 65–74 as in Madrid in {edm2018.SURVEY_YEAR}" in section
    )
    assert "no public file separates them" in section
    assert "the survey measures their driving as one group" not in section
    split = pd.read_csv(TABLES_DIR / "risk_older_split.csv")
    split = split[(split.profile == national.CENTRAL_METHOD) & (split.group == "75+")]
    split = split.set_index("assumption").ratio_to_45_64
    # What two of the other splits do, and why the first changes little.
    assert (
        "Madrid's kilometres per licence holder applied to Spain's licence holders change the "
        "estimate little, because licence holding falls from 65–74 to 75 and over about as much in "
        "the province of Madrid as in Spain; equal kilometres per licence holder at both ages give "
        "the lowest ratio at 75 and over." in section.replace("&#x27;", "'")
    )
    central = split[national.REFERENCE_SPLIT]
    assert split[national.LICENCE_SPLIT] == pytest.approx(central, rel=0.05)
    assert split.idxmin() == national.EQUAL_SPLIT
    assert f"the estimate would be {split[national.MEN_PATTERN_SPLIT]:.1f}" in section
    assert f"the estimate would be {split[national.COHORT_SPLIT]:.1f}" in section
    # Per licence holder, Madrid's men's fall is given with its interval; its women's ratio rests
    # on about a hundred drivers and its interval includes 1, so the notes do not say they drive
    # about as far.
    holder = pd.read_csv(TABLES_DIR / "risk_older_per_licence_holder.csv").set_index("sex")
    men, women = holder.loc["male"], holder.loc["female"]
    assert f"(95% interval {men.ratio_low:.2f}–{men.ratio_high:.2f})" in section
    assert f"from {int(women.drivers_75_plus)} drivers aged 75 and over" in section
    assert f"interval of {women.ratio_low:.2f}–{women.ratio_high:.2f}" in section
    assert women.ratio_low < 1 < women.ratio_high
    assert "cannot tell whether their driving falls at all" in section
    assert "about as far" not in section
    assert "care homes" in section and "the top of the range is not a limit" in section
    assert 'href="drivers.html#deaths-once-a-crash-has-happened"' in section


def test_the_75_and_over_range_reads_the_same_everywhere(built: Path) -> None:
    # The lower end of the 75-and-over range of involvement per km has lain near 1 (0.97 with the
    # EMEF 2022-2024, 1.11 with 2023-2025). Printed at one decimal an end just below 1 would read
    # 1.0, as if the range touched 1, so every end is printed by ranges.end_text: the range reads
    # the same on each page that gives it, in the findings and in the driver risk comparison's
    # data, and where its one-decimal form differs, that form appears nowhere.
    table = pd.read_csv(TABLES_DIR / "risk_national_ranges.csv")
    row = table[table.measure == "involved per km"].set_index("group").loc["75+"]
    shown = span_text(row.range_min, row.range_max)
    texts = {page.name: page.read_text(encoding="utf-8") for page in built.glob("*.html")}
    texts["FINDINGS.md"] = (PROJECT_ROOT / "docs" / "FINDINGS.md").read_text(encoding="utf-8")
    tool = json.loads((built / "tools" / "driver-risk.json").read_text(encoding="utf-8"))
    texts["driver-risk.json"] = json.dumps(tool, ensure_ascii=False)
    for name in ("drivers.html", "data.html", "FINDINGS.md"):
        assert shown in texts[name], name
    estimate = next(m for m in tool["age"] if m["id"] == "involved_per_km")["groups"]["75+"]
    if "range" in estimate:
        assert estimate["range"] == shown
    one_decimal = f"{row.range_min:.1f}–{row.range_max:.1f}"
    if one_decimal != shown:
        for name, text in texts.items():
            assert one_decimal not in text, name
    # The rule itself: two decimals only where one would print 1.0 for a ratio that is not 1.
    assert [end_text(v) for v in (0.9505, 0.9489, 0.996, 1.04, 1.06)] == [
        "0.95",
        "0.9",
        "1.0",
        "1.04",
        "1.1",
    ]


def test_policy_page_reports_the_falsification_not_the_headline(built: Path) -> None:
    text = (built / "policy.html").read_text(encoding="utf-8")
    pretrends = pd.read_csv(TABLES_DIR / "q8_points_pretrends.csv")
    chosen = pretrends[pretrends.form != "weighted"]
    weighted = pretrends[pretrends.form == "weighted"].iloc[0]
    signed = components._signed_pct
    # Signed percentages are typeset with a real minus sign, not a hyphen.
    assert not re.search(r"(?<![\w-])-\d+(\.\d+)?%", text)
    # The heading no longer says the fall did not last: whether it did depends on the pre-trend,
    # and the page gives the range across the six pre-trends and their weighted average.
    assert "did not last" not in text and "rejoin the projected path" not in text
    assert (
        '<h2 id="estimate">A fall at the change; whether it lasted depends on the trend assumed '
        "before it</h2>"
    ) in text
    opening = re.search(r'<p class="summary">(.*?)</p>', text, re.S).group(1)
    assert "cannot show that the licence caused" in opening
    assert "Whether the fall lasted depends on that trend" in opening
    steps = chosen.level_change.abs()
    assert f"step down of {steps.min() * 100:.0f}% to {steps.max() * 100:.0f}%" in opening
    # The spread of the six estimates is not the step's uncertainty: the weighted estimate and its
    # interval, which allows for not knowing the trend, stand beside it.
    step = (
        f"{signed(weighted.level_change, 1)} (95% interval {signed(weighted.level_low, 1)} to "
        f"{signed(weighted.level_high, 1)})"
    )
    assert step.replace(" (", ", ").replace(")", "") in opening
    assert (
        f"from {signed(chosen.mean_change.max(), 1)} to {signed(chosen.mean_change.min(), 1)}"
        in (opening)
    )
    assert (
        f"{signed(weighted.mean_change, 1)} (95% interval {signed(weighted.mean_low, 1)} to "
        f"{signed(weighted.mean_high, 1)})"
    ) in opening
    # The section's first paragraph gives the step, how sure it is, and that under two of the six
    # trends the interval of the step includes zero; the second, whether the fall lasted.
    assert (
        f"Weighted, the step at July 2006 is {step}. Every trend gives a fall, of "
        f"{steps.min() * 100:.1f}% to {steps.max() * 100:.1f}%, but under two of the six, a bend "
        "in August 2003 and a curve, the 95% interval includes zero, that is, no change (the "
        "table below)."
    ) in text
    open_steps = chosen[chosen.level_high >= 0]
    assert set(open_steps.form) == {"bend", "curve"} and (chosen.level_low < 0).all()
    assert "Whether the fall lasted is not clear." in text
    shift, bend = (chosen.set_index("form").loc[form] for form in ("shift", "bend"))
    assert (
        "If deaths dropped in January 2004 and then went on falling as slowly as before, by "
        f"{abs(shift.slope_after) * 100:.1f}% a year, the model has them end the window, in "
        f"November 2007, {abs(shift.end_change) * 100:.1f}% below that path. If instead their "
        f"decline steepened in August 2003, to {abs(bend.slope_after) * 100:.1f}% a year, the "
        f"model has them back on that path by about July 2007 and {bend.end_change * 100:.1f}% "
        "above it at the end."
    ) in text
    # Every pre-trend is in the table, with its weight, its step and its 17-month change; how each
    # fits the earlier months by QAIC is in the technical notes.
    for row in pretrends.itertuples():
        assert f">{row.label}</th>" in text, row.label
        assert f"{signed(row.level_change, 1)} ({signed(row.level_low, 1)} to" in text, row.label
        assert f"{signed(row.mean_change, 1)} ({signed(row.mean_low, 1)} to" in text, row.label
    assert "QAIC" not in text and "strong evidence" not in text
    assert (
        "The best two trends have deaths drop in January 2004, by 7.9% or 9.7%; the bend in "
        "August 2003 fits less well but is not ruled out, and a straight line fits clearly worse"
    ) in text
    # A placebo is not named as such on the page: it is the same calculation at another July.
    assert "placebo" not in _visible(text)
    # The monthly pattern is described, not only the fitted step and slope: July and August
    # together, then each month on its own, for July alone falls less short of the projections.
    assert "The fall was largest in the first two months" in text
    assert "Month by month" not in text
    series = pd.read_csv(TABLES_DIR / "q8_points_series.csv")
    after = series[series.post.astype(bool)].reset_index(drop=True)
    forms = chosen.form.tolist()

    def gaps(rows: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {form: rows.deaths.sum() / rows[f"counterfactual_{form}"].sum() - 1 for form in forms}
        )

    def shortfalls(values: pd.Series) -> str:
        return f"{abs(values.max()) * 100:.0f}% to {abs(values.min()) * 100:.0f}%"

    # The later months lie close to the dashed projection and below the dotted one on average only,
    # so the chart's alternative text says so: some months lie well off the first or above the second.
    later = after.iloc[2:]
    assert (later.deaths > later.counterfactual_shift).any()
    assert (later.deaths / later.counterfactual_bend - 1).abs().max() > 0.1
    assert (
        "Deaths drop below both at the change; afterwards they run, on average, close to the "
        "dashed projection and below the dotted one."
    ) in text
    together, july_alone, august = gaps(after.iloc[:2]), gaps(after.iloc[:1]), gaps(after.iloc[1:2])
    assert shortfalls(july_alone) == "7% to 13%"
    assert (
        f"Deaths in July and August 2006 together were {shortfalls(together)} below every "
        f"projection, {shortfalls(july_alone)} in July and {shortfalls(august)} in August;"
    ) in text
    # The July placebos are fitted as the main estimate is. July 2006 has the largest step and
    # July 2004 the largest fall over 17 months; falls and rises as large follow other Julys, and
    # the page names them with their signs.
    calendar = pd.read_csv(TABLES_DIR / "q8_points_calendar_placebo.csv")
    july = calendar[calendar.design == "weighted"]
    true = july[july.is_true].iloc[0]
    runner_up = july[~july.is_true].sort_values("level_change").iloc[0]
    assert (int(true["rank"]), int(true.mean_rank), int(true.n_fits)) == (1, 2, 15)
    assert (
        '<h2 id="placebos">July 2006 has the largest step of 15 Julys, but not the largest '
        "17-month fall</h2>"
    ) in text
    assert (
        f"July 2006 has the largest step of the 15, {signed(true.level_change, 1)}, and July "
        f"{int(runner_up.year)} the next, {signed(runner_up.level_change, 1)} (Figure 2)."
    ) in text
    by_mean = july.sort_values("mean_change")
    assert list(by_mean.year[:3]) == [2004, 2006, 2016]
    assert list(by_mean.year[:-3:-1]) == [2013, 2014]
    named = {
        int(row.year): f"July {int(row.year)} ({signed(row.mean_change, 1)})"
        for row in july.itertuples()
    }
    assert (
        f"The largest falls follow {named[2004]}, {named[2006]} and {named[2016]}, and the largest "
        f"rises {named[2013]} and {named[2014]}."
    ) in text
    assert july.set_index("year").mean_change.loc[[2004, 2016]].lt(0).all()
    assert july.set_index("year").mean_change.loc[[2013, 2014]].gt(0).all()
    # Which intervals exclude zero, and that two of the three averages are rises.
    others = july[~july.is_true]
    assert list(others[(others.low > 0) | (others.high < 0)].year) == [2004]
    assert list(others[others.mean_high < 0].year) == [2004]
    assert sorted(others[others.mean_low > 0].year) == [2013, 2014]
    assert (
        "At the 14 other Julys the calculation's 95% intervals exclude zero once for the step "
        "(July 2004) and three times for the 17-month average: a fall after July 2004 and rises "
        "after July 2013 and July 2014. If nothing had changed at those Julys, about 0.7 would be "
        "expected for each."
    ) in text
    calibration = pd.read_csv(TABLES_DIR / "q8_points_calibration.csv").set_index(
        ["design", "measure"]
    )
    step = calibration.loc[("weighted", "step")]
    mean = calibration.loc[("weighted", "mean")]
    assert (
        f"{signed(step.calibrated_low, 1)} to {signed(step.calibrated_high, 1)}, which excludes "
        "zero"
    ) in text
    # Windows a year apart overlap, so the placebos are not independent: the page says so, and
    # the technical notes say by how much (below).
    assert (
        "An interval set by the spread of the steps at the other Julys, a rough guide since their "
        "windows overlap, puts the July 2006 step at"
    ) in text
    assert (
        f"{signed(mean.calibrated_low, 1)} to {signed(mean.calibrated_high, 1)}, includes zero."
    ) in text
    forecast = pd.read_csv(TABLES_DIR / "q8_points_forecast.csv")
    true_forecast = forecast[(forecast.design == "weighted") & forecast.is_true].iloc[0]
    ordinal = components._ordinal(int(true_forecast["rank"]))
    assert f"{ordinal} largest shortfall of {int(true_forecast.n_fits)}" in text
    assert "agree with the 17-month averages: the months after July 2006" in text
    # The forecast shortfall is printed as the proportional change the rank orders.
    assert f"{abs(np.expm1(true_forecast.log_ratio)) * 100:.1f}% below their forecast" in text
    assert 'src="figures/p2_july_placebos.svg"' in text
    # The drop of January 2004 and the fall after July 2004 are one fall, placed twice:
    # the July 2004 placebo cannot place a change in the months in which the drop falls, so it
    # is not a second piece of evidence.
    assert "Deaths had already fallen by about as much in 2004, two years before the licence." in (
        text
    )
    assert "The two best-fitting trends place that fall in January 2004, a drop of" in text
    assert (
        f"The estimate at July 2004 cannot place a change in the {policy.EDGE_MONTHS} months "
        "before it, so it counts that fall, or part of it, as coming after July 2004."
    ) in text
    assert "show the same fall" not in text
    # The reform after the window made driving far above the limits a crime in itself. To drive under
    # the influence was a crime before it, so the page does not say that the reform made it one.
    assert (
        "before the Penal Code reform that made driving far above the speed limit or the alcohol "
        f'limit a crime in itself (<a href="{policy.PENAL_REFORM_URL}">Organic Law 15/2007</a>) and '
        "before the recession that followed"
    ) in text
    assert "criminal offences" not in text
    # The model's notes are on the methodology page: quasi-Poisson errors, with the residual
    # diagnostics that justify them, and the window starts.
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="policy-method"') :]
    notes = notes[: notes.index("<h2", 1)]
    assert 'href="data.html#policy-method"' in text
    assert "quasi-Poisson" in notes and "Ljung–Box" in notes
    # Quasi-Poisson scales the variances by the dispersion, so the standard errors by its root.
    assert "the Poisson variances are scaled by the Pearson dispersion" in notes
    assert "so the standard errors are scaled by its square root" in notes
    assert "standard errors scaled by the Pearson dispersion" not in notes
    # The quantile of the intervals, and what Student's t would change.
    terms = pd.read_csv(TABLES_DIR / "q8_points_fit.csv").groupby("form").size()
    fewest = int((chosen.set_index("form").n_months - terms).min())
    wider = stats.t.ppf(0.975, fewest) / stats.norm.ppf(0.975) - 1
    assert (
        "They use the normal quantile; Student's t on the fits' residual degrees of freedom "
        f"({fewest} at the fewest) would make them at most {wider * 100:.1f}% wider." in notes
    )
    assert f"p-values of {np.floor(chosen.ljung_box_min_p.min() * 100) / 100:.2f} or more" in notes
    # No correction for autocorrelation, and Newey–West's would not be a safe one: the notes cite
    # the simulation that found its intervals too narrow in interrupted time series with
    # autocorrelated errors, and say the intervals are checked against the placebos instead.
    assert "No allowance for autocorrelation is made." in notes
    assert f'<a href="{policy.LINDEN_2026_URL}">Linden, 2026</a>' in notes
    assert (
        "least-squares fits with Newey–West standard errors also found a change where there was "
        "none too often, and their intervals missed the true change too often"
    ) in notes
    assert (
        "The intervals are checked against the July placebos instead: the same calculation made at "
        "other Julys, when no licence began. The spread of the placebo estimates also sets an "
        'interval of its own (<a href="policy.html#placebos">The 2006 points licence</a>).'
    ) in notes
    assert "(below)" not in notes
    # The tests of the residuals read as many lags as the function that makes them.
    lags = inspect.signature(policy.residual_diagnostics).parameters["max_lag"].default
    assert lags == policy.LJUNG_BOX_LAGS == 24
    assert f"Ljung–Box tests at lags 1 to {lags} give" in notes
    # How each form fits the months before the change, by QAIC, with the slopes and the drops.
    behind = chosen.set_index("form").delta_qaic
    assert (
        "The best fit has deaths drop 7.9% in January 2004 and then decline 5.0% a year, against "
        "2.1% before. A drop of 9.7% in the same month, on an unchanged decline of 2.6% a year, is "
        f"{behind['shift']:.1f} QAIC points behind. Two bends, in November 2003 and November 2004, "
        f"are {behind['two_bends']:.1f} points behind; a decline that steepens once, in August "
        f"2003, from 2.8% to 7.7% a year, {behind['bend']:.1f}; the curve {behind['curve']:.1f}; "
        f"and the straight line {behind['straight']:.1f}, a clearly worse fit."
    ) in notes
    # The placebo averages vary more than their errors imply: the ratio says by how much.
    assert f"the 17-month averages more ({mean.se_ratio:.1f} times)" in notes
    assert "a little more" not in notes
    # Beside the six forms, the method whose intervals widen where extrapolated fits diverge, and
    # what the weighted interval leaves out: for the choice of trend it has only the six forms,
    # while each form's own variance is in it too.
    assert (
        f'<a href="{risk_trends.CHO_KIM_HAZLETT_2026_URL}">Cho, Kim and Hazlett, 2026</a>' in notes
    )
    # One constant per paper: the points-licence and long-run notes cite the same definition.
    assert not hasattr(policy, "CHO_KIM_HAZLETT_2026_URL")
    assert "adds the spread between them to their own variances" in notes
    assert (
        "for the choice of trend, the weighted interval here allows only for the spread across "
        "the six forms"
    ) in notes
    assert "doi.org" not in text
    # The placebos sit at other Julys because deaths usually peak in July or August, as they do in
    # most years of the series.
    assert "Deaths usually peak in July or August" in text
    peaks = pd.read_csv(TABLES_DIR / "q8_points_transitions.csv").peak_month
    assert peaks.notna().all() and peaks.isin((7, 8)).sum() > len(peaks) / 2
    window = policy.CALENDAR_PRE_MONTHS + policy.INTERVENTIONS["points_licence"].post_months
    assert f"Windows a year apart share {window - 12} of their {window} months" in notes
    # The window starts run from the first January of the series, 1993, to 2002, and the one
    # start whose 17-month interval excludes zero is named with its interval.
    starts = pd.read_csv(TABLES_DIR / "q8_points_window_starts.csv")
    assert list(starts.start_year) == list(range(1993, 2003))
    for year in starts.start_year:
        if year != 2000:
            assert f"Window from January {year}" in notes, year
    assert "every January from 1993, where the series begins, to 2002" in notes
    assert "every interval of the average" not in notes
    clear = starts[(starts.mean_low > 0) | (starts.mean_high < 0)]
    assert list(clear.start_year) == [1993]
    first = clear.iloc[0]
    assert (
        "The interval of the average includes zero for every start but January 1993, where the "
        f"average is {signed(first.mean_change, 1)} ({signed(first.mean_low, 1)} to "
        f"{signed(first.mean_high, 1)}) and the best fit puts a bend in July 1994"
    ) in notes
    assert (
        f"the {first.post_months}-month average from {signed(starts.mean_change.max(), 1)} to "
        f"{signed(starts.mean_change.min(), 1)}"
    ) in notes
    # The twelve-month comparison ranks every July whose twenty-four months miss the pandemic,
    # which leaves out 2022 (its months run from July 2021) as well as 2019-2021.
    transitions = pd.read_csv(TABLES_DIR / "q8_points_transitions.csv")
    assert set(transitions[transitions.excluded].year) == {2019, 2020, 2021, 2022}
    transition = transitions[transitions.year == 2006].iloc[0]
    ranked = transitions[transitions["rank"].notna()]
    assert (
        f"the {components._ordinal(int(transition['rank']))} largest fall of the "
        f"{int(transition.n_ranked)} Julys from {int(ranked.year.min())} to "
        f"{int(ranked.year.max())} whose twenty-four months avoid the pandemic"
    ) in notes
    # With the series to December 2025: 1994 to 2024, less the four.
    assert int(transition.n_ranked) == 27 and int(ranked.year.max()) == 2024
    assert "Newey" not in text


def test_factors_page_carries_speed_severity_and_reads_trends_within_comparable_runs(
    built: Path,
) -> None:
    text = (built / "factors.html").read_text(encoding="utf-8")
    pooled = pd.read_csv(TABLES_DIR / "speed_severity_pooled.csv").set_index("road_type")
    adjusted = pooled.loc["adjusted"]
    opening = re.search(r'<p class="summary">(.*?)</p>', text, re.S).group(1)
    # The page opens with the ratio on the same kind of road, as the home page and FINDINGS do; the
    # crude ratio stands in the first section, beside what lowers it.
    assert (
        f"had {adjusted.rate_ratio:.2f} times as many deaths per crash as other crashes on the "
        f"same kind of road in 2016–2023 (95% interval {adjusted.ratio_low:.2f}–"
        f"{adjusted.ratio_high:.2f}): from {pooled.loc['dual_carriageway', 'rate_ratio']:.2f} "
        "times on dual carriageways, where the difference is not clear, to "
        f"{pooled.loc['urban', 'rate_ratio']:.2f} times on urban streets."
    ) in opening
    assert f"{adjusted.crude_ratio:.2f}" not in opening
    assert (
        "on the same kind of road and in the same year lowers the ratio of deaths per crash from "
        f"{adjusted.crude_ratio:.2f}, all roads together, to {adjusted.rate_ratio:.2f}."
    ) in _section(text, "road-types")
    assert (
        "so the all-roads summary of "
        f"{adjusted.rate_ratio:.2f} describes no single kind of road: it is weighted towards other "
        "interurban roads"
    ) in _section(text, "road-types")
    home = (built / "index.html").read_text(encoding="utf-8")
    assert f"{pooled.loc['urban', 'rate_ratio']:.1f} times on urban streets" in home
    assert f"{adjusted.rate_ratio:.1f} times as many deaths per crash" in home
    assert 'href="factors.html#road-types"' in home
    assert "These are associations in police records, not estimates of what speed causes" in (
        opening
    )
    # Recorded speed is not called a steady decline, and a change in recording is not excluded.
    assert (
        "On interurban roads the share of crashes with speed recorded was flat to 2020 and fell in "
        "2021–2022; a change in recording cannot be excluded."
    ) in opening
    assert "which would raise it" in text and "which would lower it" in text
    # The driver tables' break is stated once.
    shares = pd.read_csv(TABLES_DIR / "q9_infraction_shares.csv")
    all_roads = shares[shares.zone == "all"].set_index("year")
    assert "no trend in speeding" in text
    for year in (2015, 2016):
        assert f"{all_roads.loc[year, 'share_unknown'] * 100:.0f}%" in text
    for column in shares.columns:
        assert "known" not in column.replace("unknown", "")
    # Interurban alcohol and the speed series come from the published shares.
    factor_shares = pd.read_csv(TABLES_DIR / "factor_shares.csv")
    assert "Drugs" not in set(factor_shares.factor)
    alcohol = factor_shares[
        (factor_shares.zone == "interurban") & (factor_shares.factor == "Alcohol")
    ]
    assert f"{alcohol.share.iloc[0] * 100:.1f}%" in text
    assert f"{alcohol.share.iloc[-1] * 100:.1f}%" in text
    assert 'src="figures/f2_factor_shares.svg"' in text
    assert 'src="figures/f1_speed_severity.svg"' in text
    # The rule cannot tell where a break comes from, so none is laid to recording.
    assert "break in comparability" in text
    assert "cannot say whether a break" in text and "from recording or from both" in text
    assert "Where the series are not comparable" in text
    assert "The lines break where a series stops being comparable: " in text
    for name in ("factors", "data", "downloads"):
        for wording in ("recording break", "recording is not comparable", "recording stops being"):
            assert wording not in (built / f"{name}.html").read_text(encoding="utf-8"), name
    # The paragraph compares urban distraction across 2015, so it names the years it cannot cross.
    jumps = factor_shares[
        (factor_shares.zone == "urban") & (factor_shares.factor == "Distraction or inattention")
    ].set_index("year")
    starts = [year for year in jumps.index[1:] if jumps.segment[year] != jumps.segment[year - 1]]
    assert starts[-2:] == [2016, 2019]
    assert "so it is not compared across 2016 or 2019." in text
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="factors-method"') :]
    notes = notes[: notes.index("<h2", 1)]
    assert 'href="data.html#factors-method"' in text
    assert "only through the interurban total" in notes
    for page in built.glob("*.html"):
        page_text = page.read_text(encoding="utf-8")
        assert "by the road's speed limit" not in page_text, page.name
        assert "licence class" not in page_text, page.name


def test_the_factors_page_says_why_the_speed_series_stop(built: Path) -> None:
    # The speed report ends before the crash records do. DGT has published final counts for later
    # years since, so the page and FINDINGS say what those reports hold and why they extend neither
    # the ratios nor the shares by kind of road; the provisional report comes after them. No figure
    # of any of these reports is quoted.
    from dgt_stats import factors

    last = int(pd.read_csv(TABLES_DIR / "factor_shares.csv").year.max())
    provisional = factors.PROVISIONAL_SPEED_YEAR
    page = (built / "factors.html").read_text("utf-8")
    text = _visible(components.html.unescape(page))
    (paragraph,) = [
        plain
        for block in re.findall(r"<p>(.*?)</p>", page, re.S)
        if (plain := _visible(components.html.unescape(block))).startswith("The series stop at")
    ]
    assert paragraph.startswith(
        f"The series stop at {last}, the speed report's last year. DGT's annual reports for later "
        "years count the crashes with speed recorded on all roads together. They give the share on "
        "interurban roads only in whole per cent, and the fatal crashes rather than the deaths, so "
        "they extend neither the ratios nor the shares by kind of road."
    )
    assert (
        f"DGT's provisional report on conventional roads for {provisional} still lists the speed "
        "infraction of many of its deaths as pending confirmation" in paragraph
    )
    assert "source register names these reports and gives DGT's definitions" in paragraph
    assert f'href="{components.SOURCE_REGISTER}">source register</a> names these reports' in page
    assert "also stop" not in text
    findings = (PROJECT_ROOT / "docs" / "FINDINGS.md").read_text(encoding="utf-8")
    section = " ".join(findings[findings.index("## 7.") : findings.index("## 8.")].split())
    assert (
        f"ends in {last}; DGT's annual reports for later years count the crashes with speed "
        "recorded, but not the deaths in them." in section
    )
    assert "provisional" not in section
    for block in (paragraph, section[section.index("DGT's annual reports") :]):
        assert not re.search(r"\d\s?%|\d,\d{3}", block), block
    # What can bias the ratio is recording by severity, which the rest of the sentence quantifies;
    # the report gives no count by place.
    assert "recorded more or less often by year and severity, so the association is open" in section
    assert "by year and place" not in section
    # The recording ratio the limit gives is a comparison: fatal crashes against the others.
    assert "times as often in fatal crashes as in others would alone give" in section


def test_the_recorded_factors_are_described_by_how_dgt_counts_them(built: Path) -> None:
    # Three factors are the officers' judgement. DGT counts alcohol from tests, and only in crashes
    # whose drivers were all tested, so no page calls that share a judgement; speed is a union of
    # two fields, one of them the infraction field whose gap the driver tables show.
    from dgt_stats import factors

    def plain(name: str) -> str:
        return _visible(components.html.unescape((built / f"{name}.html").read_text("utf-8")))

    page = plain("factors")
    assert "A recorded factor is a police record, not a cause" in page
    assert (
        "For speed, distraction and illegal manoeuvres that record is the officers' judgement about "
        "the crash, not a finding that the factor caused it. For alcohol DGT counts only crashes in "
        "which every driver was tested and at least one tested positive, so that share also rises "
        "when more crashes are fully tested."
    ) in page
    assert "in which officers recorded the factor" not in page
    assert "outcome is known" not in page  # no source says when the judgement is made
    status = pd.read_csv(TABLES_DIR / "q9_infraction_shares.csv").query("zone == 'all'")
    jump = int(status.set_index("year").share_unknown.diff().idxmax())
    assert (
        "counts a crash when officers marked a speed infraction as having influenced it or named "
        f"inappropriate speed as a factor in it, and shows no jump in {jump}."
    ) in page
    shares = pd.read_csv(TABLES_DIR / "factor_shares.csv")
    speed = shares[shares.factor == "Inappropriate speed"].set_index(["zone", "year"]).share
    for zone in speed.index.unique("zone"):  # a jump is what the page's own rule calls one
        ratio = speed.loc[(zone, jump)] / speed.loc[(zone, jump - 1)]
        assert 1 / factors.BREAK_RATIO < ratio < factors.BREAK_RATIO, zone
    assert (
        "It is a police judgement or, for DGT's alcohol counts, a test result, not a finding by "
        "this study that the circumstance caused the crash."
    ) in plain("data")
    sources = plain("sources")
    assert (
        "no crash or person record holds a test result. DGT's speed report counts, by year, the "
        "crashes in which every driver was tested and at least one was positive for alcohol."
    ) in sources
    assert "no source holds a test result" not in sources
    downloads = plain("downloads")
    assert (
        "for alcohol, those in which every driver was tested and at least one tested positive"
        in downloads
    )
    assert (
        "officers marked a speed infraction as having influenced the crash or named inappropriate "
        "speed as a factor in it"
    ) in downloads


def test_a_speed_report_reaching_the_provisional_year_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Were the speed series to reach the provisional report's year, the sentence would no longer
    # hold: the build stops until it is revisited.
    from dgt_stats.site import factors as factors_page

    factors_page._facts()  # the committed tables pass
    last = int(pd.read_csv(TABLES_DIR / "factor_shares.csv").year.max())
    monkeypatch.setattr("dgt_stats.factors.PROVISIONAL_SPEED_YEAR", last)
    with pytest.raises(ValueError, match="before the provisional report's"):
        factors_page._facts()


def test_factors_page_states_what_each_speed_ratio_and_factor_trend_can_bear(
    built: Path,
) -> None:
    def words(page: str) -> str:
        return " ".join(components.html.unescape(re.sub(r"<[^>]+>", " ", page)).split())

    text = (built / "factors.html").read_text(encoding="utf-8")
    plain = words(text)
    home = (built / "index.html").read_text(encoding="utf-8")
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="factors-method"') :]
    notes = words(notes[: notes.index("<h2", 1)])
    pooled = pd.read_csv(TABLES_DIR / "speed_severity_pooled.csv").set_index("road_type")
    dual = pooled.loc["dual_carriageway"]
    # The road-type intervals use Student's t, and on dual carriageways the interval reaches
    # below one: the page does not say every interval lies above one.
    assert dual.ratio_low < 1 < dual.rate_ratio
    assert "Every interval lies above one" not in text
    assert "every road type" not in _section(text, "road-types").split("</h2>")[0]
    assert "More deaths per crash with speed recorded, clearly so on all but dual" in plain
    assert (
        "smallest on dual carriageways, where it is not clearly above one (95% interval "
        f"{dual.ratio_low:.2f}–{dual.ratio_high:.2f})"
    ) in plain
    assert "The estimated ratio (Figure 1 and the table above) was largest on urban" in plain
    assert (
        'times on dual carriageways (<span lang="es">autovías</span>), where the difference is not '
        "clear"
    ) in home
    assert "Student's t" in notes
    # The summary's interval holds for its weighting, not as a range for one road type.
    assert "its interval holds for that weighting, not for any one road type" in plain
    assert "widened to allow for how much the ratios differ" not in plain
    # The heterogeneity test is scaled by the dispersion that remains once the ratios differ.
    adjusted = pooled.loc["adjusted"]
    assert (
        f"F statistic of {adjusted.heterogeneity_f:.1f} on {int(adjusted.heterogeneity_df)} and "
        f"{int(adjusted.heterogeneity_df_resid)} degrees of freedom"
    ) in notes
    # The labels say what the report's road types hold.
    assert "the roads DGT, Spain's traffic authority, calls autovías" in plain
    assert "stretches of interurban roads through towns (DGT's urban crossings)" in plain
    parts = pd.read_csv(TABLES_DIR / "speed_urban_parts.csv").set_index("code")
    assert f"{parts.loc[2, 'share_of_deaths'] * 100:.1f}% of its deaths" in plain
    # How large a recording difference would produce each ratio by itself: with no real
    # difference, a death as likely in every crash of a road type and speed recorded k times as
    # often when someone died, solved for the k that gives each observed ratio.
    from scipy.optimize import brentq

    types = pooled.drop(index="adjusted")
    needed = {}
    for road_type, row in types.iterrows():
        crashes_all = row.speed_crashes + row.other_crashes
        q = row.speed_crashes / crashes_all
        d = (row.speed_deaths + row.other_deaths) / crashes_all

        def produced(k: float, q: float = q, d: float = d) -> float:
            base = q / (1 + d * (k - 1))  # the chance of recording speed when no one died
            fatal = d * k * base / q  # deaths per crash where speed is recorded
            other = d * (1 - k * base) / (1 - q)  # and where it is not
            return fatal / other

        observed = float(row.rate_ratio)
        needed[road_type] = brentq(lambda k, r=observed: produced(k) - r, 1.0, 0.99 / q)
    needed = pd.Series(needed)
    interurban = needed.drop(index="urban")
    assert (
        f"speed recorded {interurban.min():.1f} to {interurban.max():.1f} times as often in "
        "fatal crashes"
    ) in plain
    assert f"would need it {needed.loc['urban']:.1f} times as often" in plain
    # Night-time and weekend driving: the ratio within the same hour and day of the week.
    week = pd.read_csv(TABLES_DIR / "speed_time_of_week.csv").set_index("zone")
    assert (
        f"{-week.loc['urban', 'change'] * 100:.0f}% lower on urban streets "
        f"({week.loc['urban', 'adjusted_ratio']:.2f} against "
        f"{week.loc['urban', 'crude_ratio']:.2f})"
    ) in plain
    assert "night-time and weekend driving" in plain
    # The 2015 step in recorded urban crashes, the crash mix and the urban speed fall.
    shares = pd.read_csv(TABLES_DIR / "factor_shares.csv")
    crashes = shares.drop_duplicates(["zone", "year"]).pivot(
        index="year", columns="zone", values="all_crashes"
    )
    step = crashes.loc[2015, "urban"] / crashes.loc[2014, "urban"] - 1
    # The national rise that year was smaller, so the sentence names the report's scope.
    assert (
        "in 2015, when, outside Catalonia and the Basque Country, recorded urban injury crashes "
        f"rose {step * 100:.0f}%"
    ) in plain
    # That year the urban share of each of the four factors the page follows fell, each by less
    # than the rule's 20%; the report's fifth factor, drugs, is not followed (its urban share rose).
    assert "the urban shares of all four factors the page follows fell" in plain
    assert "the share of every factor recorded on urban streets fell" not in plain
    urban = shares[shares.zone == "urban"].pivot(index="year", columns="factor", values="share")
    falls = 1 - urban.loc[2015] / urban.loc[2014]
    assert len(falls) == 4 and (falls > 0).all() and falls.max() < 0.2
    assert (
        "each by less than its threshold: in 2015 the four urban shares fell by "
        f"{falls.min() * 100:.0f}% to {falls.max() * 100:.0f}%, against the rule's 20%"
    ) in plain
    assert "a little in the same year" not in plain + notes
    assert (
        "the injury crashes with each of five factors recorded, four of which the page follows"
        in notes
    )
    mix = crashes.interurban / crashes["all"]
    in_step = (mix[2014] - mix[2015]) / (mix[2014] - mix[2023])
    assert f"Of that move, {in_step * 100:.0f}% came in 2015" in plain
    assert "because crashes shifted to urban streets" not in plain
    assert "The rule also misses a change that moves every series" in plain
    assert "each by less than the threshold, breaks none of them, as in 2015" in notes
    # The heading, and the speed shares in the years of each change.
    share = shares.set_index(["zone", "factor", "year"]).share
    speed = share.xs("Inappropriate speed", level="factor")

    def fell(zone: str, first: int, last: int) -> str:
        start, end = speed[zone][first], speed[zone][last]
        return f"it fell from {start * 100:.1f}% in {first} to {end * 100:.1f}% in {last}"

    flat = speed["interurban"].loc[:2020]
    assert (
        '<h2 id="trends">Recorded alcohol rose; on interurban roads recorded speed was flat to '
        "2020, then fell</h2>"
    ) in text
    assert (
        f"stayed between {flat.min() * 100:.1f}% and {flat.max() * 100:.1f}% of crashes until "
        "2020, then fell from "
        f"{speed['interurban'][2020] * 100:.1f}% that year to "
        f"{speed['interurban'][2022] * 100:.1f}% in 2022 (Figure 2)."
    ) in plain
    urban_fall = fell("urban", 2014, 2023).removeprefix("it ")
    assert (
        f"On urban streets recorded inappropriate speed {urban_fall}. About half of that came in"
    ) in plain
    assert f"On all roads {fell('all', 2014, 2023)}, more than on either kind of road" in plain
    # The two largest one-year rises of interurban alcohol, each with its shares and its year, and
    # the breaks they fall in; the urban rise has its years too.
    alcohol = share.loc[("interurban", "Alcohol")]
    rises = (alcohol / alcohol.shift()).nlargest(2)
    assert sorted(rises.index) == [2016, 2019]
    urban_alcohol = share.loc[("urban", "Alcohol")]
    assert (
        "its two largest one-year rises came in years when a series on urban streets broke: from "
        f"{alcohol[2015] * 100:.1f}% to {alcohol[2016] * 100:.1f}% in 2016, and from "
        f"{alcohol[2018] * 100:.1f}% to {alcohol[2019] * 100:.1f}% in 2019, about half of the rise "
        "after 2016."
    ) in plain
    assert 0.4 < (alcohol[2019] - alcohol[2018]) / (alcohol[2023] - alcohol[2016]) < 0.6
    assert (
        f"On urban streets recorded alcohol rose from {urban_alcohol[2016] * 100:.1f}% in 2016, "
        f"when its comparable run starts, to {urban_alcohol[2023] * 100:.1f}% in 2023."
    ) in plain
    # The knife-edge of the manoeuvres run, and the whole of the level years after it.
    manoeuvres = share.loc[("interurban", "Illegal manoeuvres")]
    assert (
        f"rose on interurban roads from {manoeuvres[2014] * 100:.1f}% in 2014 to "
        f"{manoeuvres[2023] * 100:.1f}% in 2023, a level they had already reached by 2017."
    ) in plain
    assert (
        f"That year's rise, {(manoeuvres[2017] / manoeuvres[2016] - 1) * 100:.0f}%, is just under "
        "the 25% break rule"
    ) in plain
    level = manoeuvres.loc[2017:]
    assert (
        f"the series breaks in 2017, and from 2017 to 2023 it stayed between "
        f"{level.min() * 100:.1f}% and {level.max() * 100:.1f}%."
    ) in plain
    # What the page calls flat or level, in the notes, holds for every year of both runs.
    assert (
        "The page calls a share flat, or says that it levels off, over years in which its highest "
        "value is less than 15% above its lowest."
    ) in notes
    for run in (flat, level):
        assert run.max() < 1.15 * run.min()
    # The notes publish the range of thresholds that leave the runs as they are, and the
    # scatter around each run's trend.
    assert "from a rise of 22.4% to one of 57.4%" in notes
    # They were chosen after the shares had been seen, which the notes say.
    assert "The thresholds were set with the shares already in view" in notes
    # The crash records reproduce the report's totals in the years they cover, not before.
    scope = pd.read_csv(TABLES_DIR / "validation.csv")
    scope = scope[scope.check == "speed_report_scope"]
    assert scope.passed.all() and (int(scope.year.min()), int(scope.year.max())) == (2016, 2023)
    assert "reproduce the report's totals exactly in every year both cover, 2016 to 2023" in notes
    assert "in every year from 2014 to 2023" not in notes and "2014 to 2023" not in notes
    # A dispersion is a ratio of variances, so the notes do not call it how much the shares scatter.
    trends = pd.read_csv(TABLES_DIR / "factor_trends.csv")
    by_road = trends[trends.zone != "all"]
    assert (
        "the variance of the shares around a log-linear trend is "
        f"{by_road.pearson_dispersion.min():.1f} to {by_road.pearson_dispersion.max():.0f} times "
        "what chance alone would give"
    ) in notes
    # Each stated direction is that of its run's trend: the four urban falls of 2015 are the
    # exception the notes make, where the run is too short for one.
    assert trends.n_years.min() == 3
    assert (
        "Each rise or fall the page states within a run of three years or more is also the "
        "direction of a trend fitted to every year of the run"
    ) in notes
    runs = trends.sort_values("first_year").groupby(["zone", "factor"]).last()
    stated = {
        ("interurban", "Alcohol"): 1,
        ("urban", "Alcohol"): 1,
        ("interurban", "Illegal manoeuvres"): 1,
        ("urban", "Illegal manoeuvres"): -1,
        ("interurban", "Inappropriate speed"): -1,
        ("urban", "Inappropriate speed"): -1,
        ("all", "Inappropriate speed"): -1,
    }
    for run, sign in stated.items():
        assert runs.trend_change[run] * sign > 0, run
    # The intervals take the years as independent. None is read, or printed, for the three trends
    # whose neighbouring years go together; the other four lie on one side of zero.
    together = [
        ("interurban", "Illegal manoeuvres"),
        ("urban", "Illegal manoeuvres"),
        ("interurban", "Inappropriate speed"),
    ]
    assert {run for run in stated if runs.residual_lag1[run] > 0.25} == set(together)
    first, second, third = (f"{runs.residual_lag1[run]:.2f}" for run in together)
    assert set(runs.n_years[together]) == {10}
    assert (
        "A trend's interval takes the years as independent, which so few years can hardly check. "
        "In interurban and urban illegal manoeuvres and in interurban speed, neighbouring years "
        "tend to fall on the same side of the trend: the correlation between one year's residual "
        f"and the next is {first}, {second} and {third}, where independent years would give about "
        "−0.2. No interval is read for these."
    ) in notes
    # The limit, when it was set, and what staying below it does not show.
    read = [runs.residual_lag1[run] for run in stated.keys() - set(together)]
    unread = [runs.residual_lag1[run] for run in together]
    assert max(read) <= 0.15 < 0.25 < 0.33 <= min(unread)
    assert (
        "The limit on that correlation is 0.25, which independent years exceed less than one time "
        "in twenty. It was set with these values in view; any limit from 0.15 to 0.33 divides the "
        "trends the same way. Staying below it does not show that the years are independent: over "
        "eight or ten years, neighbouring years that go together strongly usually stay below it "
        "too, and the interval is then too narrow. In the other four trends behind the page's "
        "statements the interval lies wholly above zero for a rise and wholly below zero for a "
        "fall, and would at twice the width."
    ) in notes
    assert {int(runs.n_years[run]) for run in stated} == {8, 10}
    for run in stated.keys() - set(together):
        centre = np.log1p(runs.trend_change[run])
        assert abs(centre) > 2 * abs(np.log1p(runs.trend_high[run]) - centre), run
        assert min(runs.trend_low[run] * stated[run], runs.trend_high[run] * stated[run]) > 0, run
    alcohol_trend = runs.loc[("interurban", "Alcohol")]
    assert (
        f"For interurban alcohol the trend gives +{alcohol_trend.trend_change * 100:.0f}% (95% "
        f"interval +{alcohol_trend.trend_low * 100:.0f}% to +{alcohol_trend.trend_high * 100:.0f}%)"
    ) in notes
    for run in together:
        assert f"{abs(runs.trend_change[run]) * 100:.0f}% (" not in notes, run
    assert "excludes no change" not in notes
    # The glossary's zone holds every part of the urban zone, urban motorways included.
    glossary = words(data[data.index('id="definitions"') :])
    assert (
        "Its urban roads are streets, urban crossings (stretches of interurban roads through towns) "
        "and urban motorways and dual carriageways."
    ) in glossary
    for name in ("speed_time_of_week", "speed_urban_parts", "factor_trends"):
        assert f'href="tables/{name}.csv"' in text, name


def test_long_run_page_shows_the_trends_the_projection_and_the_last_year(built: Path) -> None:
    long_run = (built / "long-run.html").read_text(encoding="utf-8")
    index = pd.read_csv(TABLES_DIR / "risk_index.csv")
    # The last year against 2019: deaths as a count, per resident and per tonne of fuel, and
    # admissions per tonne, each with its change and the interval of the change, widened for an
    # ordinary year's variation (an interval centred on the change, not a range around no change).
    since = long_run[long_run.index('id="since-2019"') :]
    since = since[: since.index("<h2", 1)]
    latest = index[index.year == index.year.max()].set_index(["outcome", "denominator"])
    shown = (
        ("deaths_30d", "count"),
        ("deaths_30d", "residents"),
        ("deaths_30d", "road_fuel"),
        ("hospitalised_30d", "road_fuel"),
    )
    for outcome, key in shown:
        row = latest.loc[(outcome, key)]
        assert components._change(float(row.ratio_to_base)) in since, (outcome, key)
        assert components._change(float(row.ratio_low_yty)) in since, (outcome, key)
        assert components._change(float(row.ratio_high_yty)) in since, (outcome, key)
    assert "95% interval of the change" in since and "for an ordinary year" not in since
    assert "licence holder" not in since and "registered vehicle" not in since
    dispersion = pd.read_csv(TABLES_DIR / "risk_dispersion.csv").set_index("outcome")
    assert components._fmt_dec(dispersion.loc["deaths_30d", "dispersion"]) in since
    # The admissions excess against 2019 is just beyond ordinary variation, and not once the
    # table's four comparisons are allowed for (for the smallest p-value, Holm's adjustment
    # multiplies it by their number); the threshold drift is stated since 2019.
    p_values = [float(latest.loc[pair, "p_value"]) for pair in shown]
    together = len(p_values) * p_values[-1]
    assert p_values[-1] == min(p_values) and 0.01 < p_values[-1] < 0.05 < together
    assert f"p = {p_values[-1]:.2f}, or {together:.2f} allowing" in since
    assert "a year since 2019" in since and "a year faster.</p>" not in since
    # Under that drift the excess would fall within ordinary variation; it would not vanish.
    assert "would vanish" not in since and "rise would fall within that variation had" in since
    # Who the extra admissions were, and the rise without personal mobility and other vehicles,
    # whose travel burns no road fuel.
    panel = pd.read_csv(TABLES_DIR / "risk_annual_panel.csv").set_index("year")
    rise = panel.loc[int(index.year.max())] - panel.loc[2019]
    assert f"{components._fmt_int(rise.hospitalised_30d)} more people admitted" in since
    assert f"{components._fmt_int(rise.hospitalised_urban)} were hurt on urban streets" in since
    assert (
        "vehicles DGT groups as “other” account for "
        f"{components._fmt_int(rise.hospitalised_pmv_other)} of the rise"
    ) in since
    assert f"motorcyclists for {components._fmt_int(rise.hospitalised_motorcycle)}" in since
    without = latest.loc[("hospitalised_without_pmv_other", "road_fuel")]
    assert without.ratio_low_yty < 1 < without.ratio_to_base
    for value in (without.ratio_low_yty, without.ratio_high_yty):
        assert components._change(float(value)) in since
    # Against the trend admissions were on over 2013-2019, continued, they lie far above it. The
    # gaps are read by their size and by how many trends fitted the same way to earlier stretches
    # were at least as far off as far ahead, not against the trend's range, which ranges built
    # that way do not show to hold that far ahead; nor is the drift the one that would bring the
    # year inside the range, but the one that would close the gap.
    trend = pd.read_csv(TABLES_DIR / "risk_trend_reading.csv")
    trend = trend[trend.year == trend.year.max()].set_index(["outcome", "denominator"])
    per_tonne = trend.loc[("hospitalised_30d", "road_fuel")]
    assert per_tonne.trend_annual_change < 0 and per_tonne.ratio_to_trend > 1
    assert f"{components._fmt_pct(-per_tonne.trend_annual_change)} a year per tonne" in since
    assert f"{components._fmt_pct(per_tonne.ratio_to_trend - 1, 0)} above it, and" in since
    # Without personal mobility and other vehicles the subset is read against its own trend.
    subset = trend.loc[("hospitalised_without_pmv_other", "road_fuel")]
    above = components._fmt_pct(subset.ratio_to_trend - 1, 0)
    assert subset.ratio_to_trend > 1
    assert f"“other” vehicles {above} above their own." in since
    for row in (per_tonne, subset):
        for value in (row.ratio_to_trend_low, row.ratio_to_trend_high):
            assert components._change(float(value), 0) not in since
    assert "the trend's range" not in since and "within the trend" not in since
    reading = pd.read_csv(TABLES_DIR / "risk_trend_reading_backtest.csv")
    fuel_rows = reading[reading.denominator == "road_fuel"]
    ahead = int(trend.reset_index().year.max()) - 2019
    far = [
        risk_trends.as_far_off(
            fuel_rows, outcome, ahead, float(row.ratio_to_trend), "outcome", "ratio_to_trend"
        )
        for outcome, row in (
            ("hospitalised_30d", per_tonne),
            ("hospitalised_without_pmv_other", subset),
        )
    ]
    assert far[0][1] == far[1][1] == 12 and all(count > 0 for count, _ in far)
    assert (
        f"Fitted the same way to each of the 12 earlier stretches of seven years with fuel sales, "
        f"such trends were at least as far off six years ahead in {far[0][0]} of them for all "
        f"admissions and {far[1][0]} without those vehicles, so these gaps do not by themselves "
        "show a change after the pandemic."
    ) in " ".join(since.split())
    closing = float(per_tonne.ratio_to_trend) ** (1 / ahead) - 1
    assert f"grow {math.ceil(closing * 1000) / 10:.1f}% a year faster than over 2013–2019 to " in (
        since
    )
    assert 'href="tables/risk_trend_reading.csv"' in long_run
    # The trend table carries deaths and admissions only: over 2013-2019 the injury crashes'
    # trend carries the step in recorded urban crashes.
    assert set(trend.index.get_level_values("outcome")) == {
        "deaths_30d",
        "hospitalised_30d",
        "hospitalised_without_pmv_other",
    }
    # Since the count's last turning point no year but the pandemic ones has had fewer deaths, and
    # a rise is not clear; the 24-hour count, which the police count directly, rose less, and the
    # years back inside the range lie near the plateau's average.
    projections = pd.read_csv(TABLES_DIR / "longrun_projection_sensitivity.csv")
    first_years = projections.groupby(["measure", "variant"]).first()
    alone, alone_24h = first_years.loc[("count", "main")], first_years.loc[("count", "deaths_24h")]
    turn = int(alone.segment_start)
    assert alone.annual_change_low < 0 < alone.annual_change < alone.annual_change_high
    pandemic = list(seasonality.PANDEMIC_YEARS)
    ordinary = panel.deaths_30d.loc[turn + 1 :].drop(pandemic)
    assert ordinary.min() >= panel.deaths_30d[turn] > panel.deaths_30d[pandemic].max()
    first_year, last_year = int(panel.index.min()), int(index.year.max())
    assert 0.7 < 1 - panel.deaths_30d[turn] / panel.deaths_30d[first_year] < 0.8
    assert (
        f"Road deaths in Spain fell by about three quarters from {first_year} to {turn} and, "
        "outside the pandemic years, have not been lower since: "
        f"{components._fmt_int(panel.deaths_30d[turn])} died in {turn} and "
        f"{components._fmt_int(panel.deaths_30d[last_year])} in {last_year}."
    ) in long_run
    # The lead no longer gives the yearly fall of the steep years, so the first section does.
    segments = pd.read_csv(TABLES_DIR / "longrun_segments.csv")
    steep = segments[(segments.measure == "count") & (segments.end == turn)].iloc[0]
    assert (
        f"most of it after {int(steep.start)}, when it fell "
        f"{components._fmt_pct(-steep.annual_change)} a year (Figure 1)."
    ) in long_run
    assert (
        f"Outside the pandemic years, {components._join([str(year) for year in pandemic])}, no "
        f"year since {turn} has had fewer deaths."
    ) in long_run
    for page in (long_run, (built / "index.html").read_text(encoding="utf-8")):
        assert "no clear rise or fall" not in page and "levelled off" not in page
        assert "not fallen since" not in page
        assert "outside the pandemic years, have not been lower since" in page
        interval = f"(95% interval {site._signed_pct(alone.annual_change_low, 1)} to"
        assert interval in _visible(page)
    assert (
        f"from {components._fmt_int(panel.deaths_24h[turn])} in {turn} to "
        f"{components._fmt_int(panel.deaths_24h[last_year])} in {last_year}"
    ) in long_run
    assert int(alone_24h.segment_start) == turn
    assert f"{site._signed_pct(alone_24h.annual_change_high, 1)})" in long_run
    mean = dispersion.loc["deaths_30d", "mean_count"]
    assert f"average of {components._fmt_int(mean)} deaths a year" in long_run
    assert site._signed_pct(panel.deaths_30d[last_year] / mean - 1, 1) in long_run
    # The projection under other choices is a technical note on the methodology page; the
    # measured-kilometre check, with its figure in the notes, is stated on the page itself.
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="long-run-method"') :]
    notes = notes[: notes.index("<h2", 1)]
    assert 'src="figures/l4_km_against_fuel.svg"' in notes and "l4_km" not in long_run
    assert "l2_observed_over_trend" not in long_run + notes
    assert 'href="tables/longrun_segments.csv"' in notes
    # What the segments' intervals take for granted.
    assert "take the turning points as known and the years as independent (<a" in notes
    assert 'href="data.html#long-run-method"' in long_run
    # The notes say what the section on the last year sets against the trend, admissions per
    # tonne of fuel and not every count, and why the trend table leaves injury crashes out.
    assert "reads each count against its own" not in notes
    assert "also sets hospital admissions per tonne of fuel" in notes
    assert "it leaves out injury crashes" in notes and "recorded urban crashes" in notes
    # For deaths as a count the table's ranges and the projection's differ only in the scale on
    # which each is symmetric, which the notes say.
    assert "symmetric on the logarithmic scale" in notes
    assert "projection's ranges are symmetric on the scale of the count" in notes
    assert "occupant" not in long_run.lower() and "per registered vehicle" not in long_run
    series = pd.read_csv(TABLES_DIR / "longrun_series.csv")
    assert set(series.measure) == {"count", "road_fuel"}
    fuel = series[(series.measure == "road_fuel") & (series.period == "projected")]
    last = fuel[fuel.year == fuel.year.max()].iloc[0]
    assert site._signed_pct(float(last.ratio) - 1, 0) in long_run
    # The per-km headline and the municipal-road gap beside it come from the tables.
    km_check = pd.read_csv(TABLES_DIR / "longrun_km_check.csv")
    per_km = km_check[km_check.measure == "per_km"]
    km_last = per_km[per_km.year == per_km.year.max()].iloc[0]
    # The per-km year is read against the trend's own range around it, not against the interval
    # of the ratio, which contains the ratio by construction.
    assert f"{components._fmt_pct(abs(float(km_last.ratio) - 1), 0)} above the trend" in long_run
    assert f"range of ±{components._fmt_pct(float(km_last.range_high) - 1, 0)}" in long_run
    coverage = pd.read_csv(TABLES_DIR / "longrun_km_coverage.csv")
    assert components._fmt_pct(float(coverage.outside_share.min())) in long_run
    assert components._fmt_pct(float(coverage.outside_share.max())) in long_run
    assert "carries more traffic" not in long_run and "carried more traffic" not in long_run
    assert "diagnostic" not in long_run
    assert "As a check on road fuel, the same interurban deaths were" in long_run
    # The long-run fall split into crashes per tonne of fuel and deaths per crash is one
    # paragraph and a table; the road-type comparison per measured kilometre lives on this page.
    assert "l3_frequency_severity" not in long_run
    assert 'href="tables/risk_frequency_severity.csv"' in long_run
    assert 'href="tables/road_class_risk.csv"' in long_run
    # The split is shown both ways and not attributed to severity (the home page leaves it to this
    # page, and the findings label it not established); the per-fuel excess is shown under another
    # start of the trend.
    assert "admitted to hospital" in long_run
    document = (PROJECT_ROOT / "docs" / "FINDINGS.md").read_text(encoding="utf-8")
    for page in (long_run, (built / "index.html").read_text(encoding="utf-8"), document):
        assert "mostly because crashes became less deadly" not in page
        assert "the fall is mostly in deaths per crash" not in page
    assert 'href="tables/longrun_projection_sensitivity.csv"' in long_run
    # The per-fuel gap is qualified by the extra growth in kilometres per tonne that would close
    # it in each of the last two years, read from the drift table and rounded up, so the stated
    # drift is enough. Beyond one year ahead the trend's range is too narrow to bring a year
    # inside, so the drift no longer targets it.
    fit_end = int(series[series.period == "fitted"].year.max())
    drifts = pd.read_csv(TABLES_DIR / "longrun_efficiency.csv")
    at_pace = drifts[drifts.hypothetical_extra_annual_gain == 0].set_index("year")
    for year in (int(fuel.year.max()) - 1, int(fuel.year.max())):
        needed = float(at_pace.loc[year, "ratio"]) ** (1 / (year - fit_end)) - 1
        assert f"{math.ceil(needed * 1000) / 10:.1f} percentage points" in long_run or (
            f"{math.ceil(needed * 1000) / 10:.1f} points would be enough" in long_run
        ), year
    assert "deaths per tonne of fuel would be" not in long_run
    assert "would also fall within the range" not in long_run
    # The range is read one year ahead only, as far as ranges built the same way held before the
    # pandemic; later years by their distance from the trend and by how often the projections
    # rebuilt before the pandemic were at least as far off at the same horizon.
    recent = long_run[long_run.index('id="recent-years"') :]
    recent = recent[: recent.index("<h2", 1)]
    assert (
        "So beyond one year ahead a year outside its range is not called unusual, only given its "
        "distance from the trend; a year inside it would be inside a wider range too."
    ) in recent
    assert (
        "They held one year ahead for both measures and no further, so beyond that a year outside "
        "its range is not called unusual, only given its distance from the trend (<a"
    ) in notes
    for page in (recent, notes):
        assert "read against its range only" not in page
        assert "only the first projected year is read" not in page
    assert set(series.held_horizon) == {1}
    backtest = pd.read_csv(TABLES_DIR / "longrun_projection_backtest.csv")
    assert set(backtest.measure) == {"count", "road_fuel"}
    last_two = fuel[fuel.year >= fuel.year.max() - 1]
    further = sum(
        risk_trends.as_far_off(backtest, "road_fuel", int(row.year) - fit_end, float(row.ratio))[0]
        for row in last_two.itertuples()
    )
    far = backtest[
        (backtest.measure == "road_fuel") & backtest.horizon.isin(last_two.year - fit_end)
    ]
    # Each of those projections is read twice, five and six years ahead, and two of them can read
    # one year: the counts are of readings, and the page says of how many projections and years.
    projections_read, years_read = far.origin.nunique(), far.year.nunique()
    assert len(far) == 2 * projections_read > years_read > projections_read
    first, second = (int(year) for year in last_two.year)
    assert (
        f"were at least as far off as in {first} and {second} in {further} of those {len(far)} "
        "readings, so gaps of this size do not by themselves show a change after the pandemic."
    ) in recent
    # The lead calls that usual: at least two in three of the rebuilt projections, for each year.
    for row in last_two.itertuples():
        off_as_far, read = risk_trends.as_far_off(
            backtest, "road_fuel", int(row.year) - fit_end, float(row.ratio)
        )
        assert off_as_far >= 2 / 3 * read, row.year
    opening = " ".join(re.search(r'<p class="summary">(.*?)</p>', long_run, re.S).group(1).split())
    gaps = [components._fmt_pct(float(row.ratio) - 1, 0) for row in last_two.itertuples()]
    assert (
        f"Per tonne of road fuel sold, a stand-in for traffic, deaths in {first} and {second} were "
        f"{gaps[0]} and {gaps[1]} above their pre-pandemic trend; such trends fitted before "
        f"{fit_end + 1} were usually as far off that far ahead, and the gap depends on where the "
        "trend starts."
    ) in opening
    # The section opens with the gaps themselves. In both pandemic years fuel sales as well as
    # deaths were below their 2019 level, although fuel sales rose from the first to the second.
    fuel_sold = panel.road_fuel_tonnes
    assert (
        panel.loc[pandemic, ["deaths_30d", "road_fuel_tonnes"]].max()
        < panel.loc[fit_end, ["deaths_30d", "road_fuel_tonnes"]]
    ).all()
    assert fuel_sold[pandemic[1]] > fuel_sold[pandemic[0]]
    assert (
        f"Deaths per tonne of fuel have been above the trend since 2022, by {gaps[0]} and "
        f"{gaps[1]} in {first} and {second}. In {pandemic[0]} and {pandemic[1]} they stayed "
        f"within its range, as fuel sales, like deaths, were below their {fit_end} level."
    ) in recent
    assert recent.index("Deaths per tonne of fuel have been above") < recent.index("The range is")
    assert (
        f"per tonne of fuel {int(far.outside_interval.sum())} of the {len(far)} readings five and "
        f"six years ahead ({projections_read} projections over {years_read} different years), "
        "where a 95% range would miss about one."
    ) in recent
    # Only a year no further ahead than the ranges held is flagged outside its range: the count's
    # first projected year, not the per-fuel years beyond the range years ahead.
    projected = series[series.period == "projected"]
    flagged = projected[projected.outside_interval & (projected.horizon <= projected.held_horizon)]
    assert recent.count("(below)") == len(flagged[flagged.ratio < 1]) == 1
    assert "(above)" not in recent and flagged[flagged.ratio > 1].empty
    # That year's reading does not rest on the published range alone: no projection rebuilt
    # before the pandemic left as large a gap one year ahead.
    first_read = flagged.iloc[0]
    assert risk_trends.as_far_off(
        backtest, str(first_read.measure), int(first_read.horizon), float(first_read.ratio)
    ) == (0, 15)
    assert (
        f"The gap of the count in {int(first_read.year)} was larger than any of the 15 projections "
        "rebuilt before 2020 left one year ahead."
    ) in " ".join(recent.split())
    for page in (long_run, notes):
        assert "above the range" not in page and "above their range" not in page
        assert "outside the range in" not in page and "outside a range" not in page
    # The autovías are named dual carriageways, as on every page, with DGT's word beside it once.
    assert 'motorways and dual carriageways (<span lang="es">autovías</span>) together' in long_run
    # The page gives each year's count since the count's last turning point.
    base = latest.loc[("deaths_30d", "road_fuel")]
    assert f"{components._fmt_pct(float(base.ratio_to_base) - 1)} above 2019" in notes
    counts = pd.read_csv(TABLES_DIR / "risk_annual_panel.csv").set_index("year").deaths_30d
    plateau = int(
        pd.read_csv(TABLES_DIR / "longrun_segments.csv").query("measure == 'count'").start.max()
    )
    for year in range(plateau, int(fuel.year.max()) + 1):
        assert f'<td class="num">{components._fmt_int(counts.loc[year])}</td>' in long_run, year
    # The notes say why the range widens so little, citing the method paper, and how far ahead it
    # was read; and they state what the Ministry's current edition revised and that its last
    # year's regional and provincial lengths are the year before's.
    paper = risk_trends.CHO_KIM_HAZLETT_2026_URL
    assert f'href="{paper}">Cho, Kim and Hazlett, 2026</a>' in notes
    assert "an exact binomial test" in notes
    assert 'href="tables/longrun_projection_backtest.csv"' in notes
    # The test is approximate because neighbouring origins share most of their fitted years and
    # consecutive years leave a trend together; at one horizon no projected year is shared.
    flat_notes = " ".join(notes.split())
    assert "share projected years" not in flat_notes
    assert (
        "At one horizon each origin reads a different year, but neighbouring origins are fitted "
        "to nearly the same years and consecutive years depart from a trend together, so their "
        "misses are correlated and the test is approximate"
    ) in flat_notes
    for horizon in backtest.horizon.unique():
        years = backtest[(backtest.measure == "road_fuel") & (backtest.horizon == horizon)].year
        assert years.is_unique, horizon
    # The rebuilt ranges were mostly wider than the published ones: read against the published
    # ranges, the same years one year ahead miss more than chance allows; the notes say so.
    narrow = []
    for measure in ("count", "road_fuel"):
        rows = backtest[(backtest.measure == measure) & (backtest.horizon == 1)]
        published = projected[projected.measure == measure].set_index("horizon")
        outside = risk_trends.outside_ranges(rows, published)
        narrow.append(f"{int(outside.sum())} of {len(rows)}")
    assert (
        "One year ahead, most rebuilt ranges were wider than the published ones, as each carries "
        "the scatter and the slope's uncertainty of its own years: read against the published "
        f"ranges instead, the same years would have missed {narrow[0]} and {narrow[1]}, more "
        "than chance leaves a 95% range to miss."
    ) in flat_notes
    assert 'href="tables/longrun_series.csv"' in notes
    assert "the 2025 edition shares with the 2023 edition it replaced, it revises 2021 alone" in (
        " ".join(notes.split())
    )
    km_years = pd.read_csv(TABLES_DIR / "longrun_km_panel.csv").year
    assert f"keep their {int(km_years.max()) - 1} lengths, the latest published" in notes
    # Table 1.2.15 estimates the traffic of those that sent no counts from the others' growth or,
    # for some provincial councils, from a curve fitted to the counts received.
    assert (
        "the traffic of the administrations that sent no counts is estimated from the others' "
        "growth or counts;"
    ) in " ".join(notes.split())
    # The trend reading of admissions per tonne of fuel, rebuilt over earlier stretches, missed
    # few years against its own ranges, but those ranges were far wider than the published ones:
    # read against the published ranges, the same years miss more than chance allows. So the
    # notes do not read the last year against the published range six years ahead, but by its
    # gap and by how many rebuilt readings were at least as far off; they link the backtest.
    reading = pd.read_csv(TABLES_DIR / "risk_trend_reading_backtest.csv")
    published = pd.read_csv(TABLES_DIR / "risk_trend_reading.csv")
    admissions = reading[
        reading.outcome.isin(["hospitalised_30d", "hospitalised_without_pmv_other"])
        & (reading.denominator == "road_fuel")
    ]
    misses = admissions.groupby(["outcome", "horizon"]).outside_interval.sum()
    years = admissions.groupby(["outcome", "horizon"]).size()
    assert set(years) == {12}
    first, last = admissions.sort_values("last_year").iloc[[0, -1]].itertuples()
    assert (
        f"from {first.first_year}–{first.last_year} to {last.first_year}–{last.last_year}, and "
        "read up to six years ahead, such readings' own ranges missed at most "
        f"{int(misses.max())} of the 12 years at any horizon"
    ) in flat_notes
    narrow_misses = {}
    for outcome, rows in admissions.groupby("outcome"):
        ranges = published[
            (published.outcome == outcome) & (published.denominator == "road_fuel")
        ].assign(horizon=lambda frame: frame.year - 2019)
        outside = risk_trends.outside_ranges(rows, ranges.set_index("horizon"), "ratio_to_trend")
        narrow_misses[outcome] = rows.assign(outside=outside).groupby("horizon").outside.sum()
    # The notes give the misses two and six years ahead, the same for both readings there.
    for horizon in (2, 6):
        assert (
            narrow_misses["hospitalised_30d"][horizon]
            == narrow_misses["hospitalised_without_pmv_other"][horizon]
        ), horizon
    two, six = int(narrow_misses["hospitalised_30d"][2]), int(narrow_misses["hospitalised_30d"][6])
    assert (
        f"the same years would have missed {two} of the 12 two years ahead and {six} six years "
        "ahead, all admissions and without those riders alike, more than chance leaves a 95% "
        "range to miss. So the backtest does not show that the published ranges hold six years "
        "ahead"
    ) in flat_notes
    assert "so 2025 is read against them" not in flat_notes
    assert 'href="tables/risk_trend_reading_backtest.csv"' in notes
    # DGT's inspection-based kilometres are three estimation exercises, the last by a different
    # method; the notes name the change, cite DGT's report and say that the estimates cannot
    # measure the change across it.
    assert "different method" in notes and f'href="{risk_trends.KM_REPORT_2024_URL}"' in notes
    assert "one series" not in notes and "in 2024 than in 2022" not in notes
    assert "in 2025 than in 2024" not in notes
    seasons = (built / "seasons.html").read_text(encoding="utf-8")
    for name in ("m1_season_profile", "m2_month_effects", "m3_lockdown"):
        assert f'src="figures/{name}.svg"' in seasons
    # Deaths are divided only by road fuel; under it July, August and September, and no other
    # month, stay above 1, and the summary gives the three ratios in that order.
    effects = pd.read_csv(TABLES_DIR / "season_month_effects.csv")
    assert set(effects.exposure) == {"none", "road_fuel_tonnes"}
    fuel_effects = effects[effects.exposure == "road_fuel_tonnes"].set_index("month")
    assert list(fuel_effects.index[fuel_effects.low > 1]) == [7, 8, 9]
    july, august, september = (f"{fuel_effects.rate_ratio[month]:.2f}" for month in (7, 8, 9))
    per_day = effects[effects.exposure == "none"].set_index("month").rate_ratio
    assert (
        f"per day, July had {per_day[7]:.2f} times the average month's deaths, August "
        f"{per_day[8]:.2f} and September {per_day[9]:.2f}. Per tonne of road fuel, the only "
        f"monthly stand-in for traffic covering all roads, they were {july}, {august} and "
        f"{september}."
    ) in seasons
    assert "per unit of petrol" not in seasons.lower()


def test_dgts_kilometre_estimates_are_separate_exercises_not_one_series(built: Path) -> None:
    """DGT's latest kilometre release sets four estimation exercises side by side; its report on
    2024 says that exercise used a different method, and the 2025 one follows it with other
    variables in the model of every category but cars.
    Wherever the years are described the pages say so and cite the reports; the long-run notes
    compare only the step made by one approach, name the change on the others and say that the
    change over the whole span is not measured."""
    exercises = pd.read_csv(TABLES_DIR / "risk_km_crosscheck.csv").set_index("year")
    assert exercises.comparable_with_year_before.tolist() == [False, True, False, False]
    first, like_year, changed_year, later_year = (int(year) for year in exercises.index)
    data = (built / "data.html").read_text(encoding="utf-8")
    sources = (built / "sources.html").read_text(encoding="utf-8")
    for text in (data, sources):
        # DGT says the 2023 exercise followed the approach of 2022, with refitted models, not that
        # it was made the same way; and the estimates do not measure the change over the span,
        # which is not to say that they show none.
        for wrong in (
            "as one series",
            "same basis",
            "one basis",
            "points the other way",
            "made the same way",
            "give no change",
        ):
            assert wrong not in text, wrong
        assert f'href="{risk_trends.KM_REPORT_2024_URL}"' in text
        assert risk_trends.KM_REPORT_2024_TITLE in text
        assert f'href="{risk_trends.KM_REPORT_2025_URL}"' in text
        assert risk_trends.KM_REPORT_2025_TITLE in text
        assert "different method" in text
    main = data[data.find("<main>") : data.find("</main>")]
    notes = _sections(main)
    # The long-run notes: the like-for-like step and the step across the change, each a point now
    # that the latest release gives every exercise's vehicle-kilometres, and the later exercise
    # named but not compared.
    long_run_notes = notes["long-run-method"]
    like, across = exercises.loc[like_year], exercises.loc[changed_year]
    assert (
        f"Only the step from {first} to {like_year} compares estimates made by the same approach"
    ) in long_run_notes
    assert (
        "kilometres per tonne of fuel were "
        f"{long_run._higher_or_lower(like.km_per_tonne_change)} in {like_year} than in {first}"
    ) in long_run_notes
    assert (
        f"{long_run._higher_or_lower(across.km_per_tonne_change)} than in {like_year}, a step "
        "that crosses the change of method"
    ) in long_run_notes
    assert f"so its step from {changed_year} is not compared either" in long_run_notes
    # DGT's report on the later exercise gives each vehicle type's model its own variables, so
    # every model but the car's changes: some gain variables and some lose the class of service.
    assert (
        f"The {later_year} exercise follows the {changed_year} method but fits its models to the "
        f"inspections of {later_year}, with other variables in the model of every vehicle type "
        "but cars"
    ) in long_run_notes
    later_title = getattr(risk_trends, f"KM_REPORT_{later_year}_TITLE")
    assert f"{site.mark_languages(later_title)}</a>, pp. 4 and 12)" in long_run_notes
    assert "adds model variables" not in long_run_notes
    assert f"cannot measure the change over {first}–{later_year}" in long_run_notes
    later = exercises.loc[later_year]
    assert f"{long_run._higher_or_lower(later.km_per_tonne_change)} than in" not in long_run_notes
    # The change's words follow its sign, and a change that prints as 0.0% is given no direction.
    assert long_run._higher_or_lower(0.0062) == "0.6% higher"
    assert long_run._higher_or_lower(-0.028) == "2.8% lower"
    with pytest.raises(ValueError):
        long_run._higher_or_lower(-0.0004)
    # The vehicles notes: the later exercises, the first by the same approach with its models
    # refitted and some variables changed, as its report says, and the others by another method,
    # the last one's models changed for every type but cars.
    vehicle_notes = notes["vehicle-kilometres"]
    assert (
        f"for {like_year}, by the same approach with the models refitted and some variables "
        f"changed, and for {changed_year} and {later_year}"
    ) in vehicle_notes
    assert (
        f"by a different method that DGT says changed some values; its {later_year} exercise "
        f"followed that method but fitted its models to the inspections of {later_year}, with "
        "other variables in the model of every vehicle type but cars"
    ) in vehicle_notes
    # The vehicles page's rates use the first exercise's kilometres; its table on each year's own
    # kilometres sets only the year made by the same approach against the first, since a change
    # across a change of method could not be told apart from it.
    assert f"The vehicles page's rates use the kilometres for {first}" in vehicle_notes
    assert (
        f"sets a year against {first} only if DGT estimated it by the {first} approach, which "
        f"leaves {like_year}: a change from {first} to {changed_year} or {later_year} could not "
        "be told apart from the change of method"
    ) in vehicle_notes
    assert 'href="tables/q6_ratios_by_exercise.csv"' in vehicle_notes
    assert "uses the kilometres for" not in vehicle_notes
    assert 'href="sources.html#kilometre-estimates"' in vehicle_notes
    # The drivers notes: the level of the latest exercise and the step in its car mean, made for
    # cars by refitting the car model of the first changed exercise, with its variables, filter
    # and use of observed readings, to the later inspections.
    step = float(exercises.loc[later_year, "car_mean_change"])
    assert (
        f"its {later_year} mean per car is {components._fmt_pct(abs(step))} "
        f"{'below' if step < 0 else 'above'} its {changed_year} estimate"
    ) in notes["drivers-per-km"]
    assert (
        f"by refitting its {changed_year} car model, with the same variables, filter of extreme "
        f"readings and use of valid observed readings, to the inspections of {later_year}"
        in notes["drivers-per-km"]
    )
    assert "the central ratios between ages do not depend on it" in notes["drivers-per-km"]
    # The sources page: four exercises, three releases held, and what each exercise did.
    assert "in three of DGT&#x27;s four yearly releases" in sources or (
        "in three of DGT's four yearly releases" in sources
    )
    assert 'id="kilometre-estimates"' in sources
    assert f"compares only {first} with {like_year}" in sources
    assert "observed reading kept wherever a valid one exists" in sources
    # The 2023 exercise followed the approach of 2022 with refitted models, as its report says.
    assert (
        f"The {like_year} exercise followed the approach of {first}, with the models refitted on "
        "a partly different set of inspection years and some variables changed"
    ) in sources
    assert f'href="{risk_trends.KM_REPORT_2023_URL}"' in sources
    title = site.mark_languages(risk_trends.KM_REPORT_2023_TITLE)
    assert f"{title}</a>, pp. 4, 11 and 12" in sources
    assert f"The {later_year} exercise followed the {changed_year} method" in sources
    # One description of the later exercise everywhere, from its report: the long-run notes, the
    # vehicles notes and the sources page read it from risk_trends, and the sources page adds the
    # changes model by model, the class of service among them.
    brief, changes, _ = risk_trends.KM_LATER_EXERCISES[later_year]
    said = " ".join(components.html.unescape(sources).split())
    assert (
        f"The {later_year} exercise followed the {changed_year} method but fitted its models to "
        f"the inspections of {later_year} only, with {brief}: {changes} (DGT, "
    ) in said
    assert (
        f"claims comparability with {changed_year} for its cleaned inspection readings (p. 7), "
        f"not for the modelled kilometres, so the study reads {later_year} as an exercise of its "
        "own."
    ) in said
    assert "the class of service kept only in the car, van, motorcycle and bus models" in changes
    assert "(seats, standing places and maximum authorised mass added)" not in sources
    # The source register names both uses of the vehicle-kilometres by type: the rates on the
    # first exercise's kilometres and each year's ratios on its own.
    register = " ".join(components.html.unescape(re.sub(r"<[^>]+>", " ", sources)).split())
    assert (
        f"rates per kilometre by vehicle type ({first}), and each year's ratios to cars on its "
        f"own kilometres ({first}–{later_year})"
    ) in register


def test_seasons_page_qualifies_february_and_the_lockdown(built: Path) -> None:
    def plain(page: str) -> str:
        return " ".join(components.html.unescape(re.sub(r"<[^>]+>", " ", page)).split())

    seasons = plain((built / "seasons.html").read_text(encoding="utf-8"))
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = plain(data[data.index('id="seasons-method"') :].split("<h2", 1)[0])
    effects = pd.read_csv(TABLES_DIR / "season_month_effects.csv")
    fuel = effects[effects.exposure == "road_fuel_tonnes"].set_index("month")
    # The intervals are for each month alone: the months set apart that lose their place once the
    # twelve months compared are allowed for are named, each with its adjusted p-value.
    apart = fuel[(fuel.low > 1) | (fuel.high < 1)]
    unclear = apart[apart.p_holm >= 0.05]
    assert list(unclear.index) == [3, 5] and (unclear.high < 1).all()
    march, may = (f"{p:.3f}" for p in unclear.p_holm)
    # No month set apart loses its side when a pooled year is left out, as the windows say.
    windows = pd.read_csv(TABLES_DIR / "season_month_windows.csv")
    dropped = windows[windows.left_out_year.notna() & windows.month.isin(apart.index)]
    assert not ((dropped.low <= 1) & (dropped.high >= 1)).any()
    assert (
        "Allowing for the twelve months compared (Holm's method), the shortfalls of March and May "
        f"are no longer clear, with adjusted p-values of {march} and {may}, though their "
        "intervals stay below 1 whichever pooled year is left out." in seasons
    )
    kept = apart[apart.p_holm < 0.05]
    assert len(kept) == 5
    closest = kept.loc[kept.p_holm.idxmax()]
    closest_name = pd.Timestamp(2001, int(closest.name), 1).month_name()
    assert (
        "The other five months keep adjusted p-values below 0.05 over the pooled years, "
        f"{closest_name}'s the highest at {closest.p_holm:.3f}. With any one of those years left "
        "out, the intervals of all five stay on their side of the average month, but February's "
        "adjusted p-value passes 0.05 in five of the ten refits and August's in two." in seasons
    )
    refits = dropped[dropped.month.isin(kept.index)]
    assert refits.left_out_year.nunique() == 10
    slips = (refits.p_holm >= 0.05).groupby(refits.month).sum()
    assert slips[slips > 0].to_dict() == {2: 5, 8: 2}
    assert (
        "The 95% intervals are for each month taken alone and use Student's t on the model's "
        f"{fuel.df_resid.iloc[0]} residual degrees of freedom." in notes
    )
    assert "normal scale" not in notes
    assert "adjusted by Holm's method for the twelve months compared" in notes
    # The window's start is a choice, and a longer window sets the same months apart.
    assert "Starting in 2014 is a choice" in notes
    # The section on the measures of traffic names every month set apart per tonne of fuel that
    # road fuel, petrol sold or toll traffic puts on the other side of the average month on the
    # index, not February and August alone, and the lead names July as well as August.
    profile = pd.read_csv(TABLES_DIR / "season_profile.csv").set_index("month")
    measures = ("road_fuel_tonnes", "petrol_tonnes", "toll_intensity")

    def others(m: int) -> list[str]:
        """The measures that put month m on the other side from the model per tonne of fuel."""
        return [s for s in measures if (profile.deaths_all[m] > profile[s][m]) != (fuel.low[m] > 1)]

    disputed = [int(m) for m in apart.index if others(int(m))]
    names = [pd.Timestamp(2001, m, 1).month_name() for m in disputed]
    assert len(names) > 2
    heading = ", ".join(names[:-1]) + " and " + names[-1]
    assert f"The measures of traffic disagree about {heading}, so the pattern per kilometre" in (
        seasons
    )
    assert "disagree about February and August" not in seasons
    assert others(8) == ["petrol_tonnes", "toll_intensity"]
    assert others(7) == ["toll_intensity"]
    assert (
        "Other traffic measures disagree about August, and toll-motorway traffic about July, so "
        "whether summer is riskier per kilometre is unknown." in seasons
    )
    assert "disagree about August. In the April" not in seasons
    assert all(others(m) == ["toll_intensity"] for m in (3, 7))
    shown = {
        (m, s): f"{profile[s][m]:.0f}" for m in (3, 7) for s in ("deaths_all", "toll_intensity")
    }
    assert (
        "Toll-motorway traffic disagrees about March and July too, though petrol sold does not: "
        f"in the average March deaths stand at {shown[3, 'deaths_all']} and toll-motorway "
        f"traffic at {shown[3, 'toll_intensity']}, and in the average July at "
        f"{shown[7, 'deaths_all']} and {shown[7, 'toll_intensity']}" in seasons
    )
    assert "only monthly measure of traffic" not in seasons
    assert "the only monthly stand-in for traffic covering all roads" in seasons
    # The index is explained where it is first read.
    august = {name: f"{profile[name][8]:.0f}" for name in ("deaths_all", *measures)}
    assert (
        f"On an index with the average month at 100, deaths stand at {august['deaths_all']} in the "
        f"average August, road fuel sold at {august['road_fuel_tonnes']}, petrol sold at "
        f"{august['petrol_tonnes']} and toll-motorway traffic at {august['toll_intensity']}, so "
        "August's excess" in seasons
    )
    # The index averages monthly totals, so it differs from the per-day model by the length of the
    # month: by 7 points in February, and the notes say so rather than "a little".
    per_day = effects[effects.exposure == "none"].set_index("month")
    gaps = (profile.deaths_all - 100 * per_day.rate_ratio).abs()
    assert gaps.idxmax() == 2 and set(gaps.drop(2).round()) == {1, 2}
    per_tonne = 100 * profile.deaths_all / profile.road_fuel_tonnes
    assert (per_tonne - 100 * fuel.rate_ratio).abs().max() < 1
    assert (
        "averages each year's ratio to its mean month on monthly totals, so it does not allow for "
        "the length of the month as the per-day model does: February stands at "
        f"{profile.deaths_all[2]:.0f} on the index and at {100 * per_day.rate_ratio[2]:.0f} in the "
        "model, and the other months differ by 1 to 2 points. Per tonne of fuel the two agree to "
        "within 1 point." in notes
    )
    assert "it differs a little from the model" not in notes
    # Against petrol sold August's excess is gone, a gap no larger than February's, which the page
    # calls barely there; against toll traffic it becomes a shortfall.
    against = profile.deaths_all / profile[["petrol_tonnes", "toll_intensity"]].T
    assert abs(against[8]["petrol_tonnes"] - against[2]["petrol_tonnes"]) < 0.005
    assert (
        "so August's excess per tonne of fuel is gone against petrol sold and becomes a shortfall "
        "against toll-motorway traffic." in seasons
    )
    assert "barely there against petrol sold and gone against toll traffic" in seasons
    # Two of the three months that keep their side against every measure do so against toll traffic
    # by less than their own intervals per tonne of fuel reach.
    assert "On this index, of the months set apart per tonne of fuel only April and May" in seasons
    reach = pd.concat([fuel.high / fuel.rate_ratio - 1, 1 - fuel.low / fuel.rate_ratio], axis=1)
    gaps = (against.loc["toll_intensity"] - 1).abs()
    low, high = reach.loc[[5, 9]].min().min(), reach.loc[[5, 9]].max().max()
    assert max(gaps[5], gaps[9]) < low and gaps[4] > reach.loc[4].max()
    assert (
        f"Against toll traffic May and September do so by only {gaps[5]:.0%} and {gaps[9]:.0%}, "
        f"less than the {low:.0%} to {high:.0%} that their 95% intervals per tonne of fuel reach "
        "on either side." in seasons
    )
    # Fuel sold is not fuel burnt.
    assert "It is fuel sold, not fuel burnt" in notes
    # The April 2020 change per tonne carries its interval, which includes zero, and the heading
    # no longer says deaths fell more than road fuel.
    april = pd.read_csv(TABLES_DIR / "season_lockdown.csv").set_index("month").loc[4]
    low, high = (
        april.deaths_per_road_fuel_tonnes_change_low,
        april.deaths_per_road_fuel_tonnes_change_high,
    )
    assert low < 0 < high
    interval = f"(95% interval {components._signed_pct(low)} to {components._signed_pct(high)})"
    assert interval in seasons
    assert "the data cannot tell this change from no change" in seasons
    # So it is against every other baseline: a fall, with an interval that includes zero.
    baselines = pd.read_csv(TABLES_DIR / "season_lockdown_baselines.csv")
    others = baselines[~baselines.published]
    per_tonne = "deaths_per_road_fuel_tonnes_change"
    assert (others[f"{per_tonne}_low"] < 0).all() and (others[f"{per_tonne}_high"] > 0).all()
    falls = [components._fmt_pct(-f(others[per_tonne]), 0) for f in (max, min)]
    assert (
        f"the fall per tonne ranges from {falls[0]} to {falls[1]}, and each interval includes zero."
        in seasons
    )
    assert "fell more than road fuel" not in seasons
    diesel = components._fmt_pct(-april.diesel_tonnes_change, 0)
    petrol = components._fmt_pct(-april.petrol_tonnes_change, 0)
    assert (
        f"Diesel, the fuel of nearly all trucks, fell {diesel} against April 2017–2019 and petrol "
        f"{petrol}, so diesel made up more of the fuel still sold than in an ordinary April"
    ) in seasons
    # The lead gives the lockdown's two falls, the years they are taken against and the reading of
    # the difference between them.
    fell, fuel_fell = (
        components._fmt_pct(-april[f"{column}_change"], 0)
        for column in ("deaths", "road_fuel_tonnes")
    )
    assert (
        f"In the April 2020 lockdown deaths fell {fell} against April 2017–2019 and fuel sold "
        f"{fuel_fell}, a difference the data cannot tell from chance." in seasons
    )
    # Each section's figure is cited where the text states what it shows.
    for number, statement in enumerate(
        ("lie above 1 (Figure", "peak in August (Figure", f"road fuel sold {fuel_fell} (Figure"), 1
    ):
        assert f"{statement} {number})" in seasons
    assert "a sign that freight held up better than private travel" in seasons
    assert "the change per tonne cannot be read as a change per kilometre" in seasons
    # The interval allows for chance in the counts only, and the notes say so without claiming
    # it is too narrow, which ordinary months do not bear out.
    assert "if anything too narrow" not in notes
    assert "It does not allow for any change in deaths per tonne that 2020 would have" in notes
    # The 2020 months are compared per day, so February 2020's leap day is no rise.
    assert "Change per day in deaths" in seasons
    assert "The 2020 comparison is made per day" in notes
    assert "February 2020, with 29 days against 28 in the baseline years" in notes
    for table in ("season_month_windows", "season_lockdown_baselines"):
        assert f"tables/{table}.csv" in (built / "seasons.html").read_text(encoding="utf-8")
    # The findings keep the page's limits: fuel is not the only monthly traffic series, the other
    # two disagree with it about August and toll traffic about July, and a fall per unit of traffic
    # in the lockdown is not established.
    document = " ".join((PROJECT_ROOT / "docs" / "FINDINGS.md").read_text(encoding="utf-8").split())
    assert "only traffic series available by month" not in document
    assert (
        "Main limit: road fuel sold is not kilometres driven. Petrol sold disagrees with it about "
        "August, toll-motorway traffic about July and August, so whether summer is riskier per "
        "kilometre is unknown."
    ) in document
    assert "**Not established.** A fall in deaths per unit of traffic in the April 2020" in document


def test_every_internal_link_and_anchor_resolves(built: Path) -> None:
    pages = {p.name for p in built.glob("*.html")}
    ids = {
        p.name: set(re.findall(r'\sid="([^"]+)"', p.read_text(encoding="utf-8")))
        for p in built.glob("*.html")
    }
    for page in sorted(built.glob("*.html")):
        text = _local(page.read_text(encoding="utf-8"))
        for href in re.findall(r'href="([^"]+)"', text):
            if href.startswith(("http://", "https://", "mailto:", "data:")):
                continue
            target, _, anchor = href.partition("#")
            if target:
                assert target in pages or (built / target).exists(), (page.name, href)
            if anchor:
                host = target or page.name
                assert host in ids, (page.name, href)
                assert anchor in ids[host], (page.name, href)


def test_every_page_has_a_description_and_every_image_an_alt(built: Path) -> None:
    for page in sorted(built.glob("*.html")):
        text = _local(page.read_text(encoding="utf-8"))
        description = re.search(r'<meta name="description" content="([^"]*)"', text)
        assert description and len(description.group(1)) > 40, page.name
        if page.name == "index.html":
            assert "<title>Road safety in Spain</title>" in text
        else:
            assert re.search(r"<title>[^<]+ · Road safety in Spain</title>", text), page.name
        for image in re.findall(r"<img[^>]*>", text):
            alt = re.search(r'alt="([^"]*)"', image)
            assert alt and alt.group(1).strip(), (page.name, image[:80])
        _runs_no_script(page.stem, text)


def test_front_page_is_an_overview_of_the_study(built: Path) -> None:
    index = (built / "index.html").read_text(encoding="utf-8")
    body = index[index.find("<main>") : index.find("</main>")]
    # What the study measures, the way into the tools, then the main findings and the pages: no
    # numbered questions, no number tiles, boxed blocks or figures, and the page opens on a
    # summary paragraph.
    headings = re.findall(r"<h2[^>]*>([^<]+)</h2>", body)
    assert headings == ["Main findings", "The pages"]
    assert '<div class="finding">' not in body and "Finding 1" not in body
    assert "finding-value" not in body and "provenance" not in body
    assert "<figure" not in body
    assert body.find('<p class="summary">') < body.find("<h2")
    opening = re.search(r'<p class="summary">(.*?)</p>', body, re.S).group(1)
    assert "association" in opening
    # The lead names the three sets of crash records the study reads, DGT's national records
    # first, and says who DGT is.
    national = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").year
    catalan = pd.read_csv(TABLES_DIR / "cat_frequency.csv").year
    (barcelona,) = set(pd.read_csv(TABLES_DIR / "bcn_person_severity_share.csv").dataset)
    lead = components.html.unescape(re.search(r'<p class="lead">(.*?)</p>', body, re.S).group(1))
    assert (
        f"police crash records for Spain ({national.min()}–{national.max()}, from DGT, Spain's "
        f"traffic authority), Catalonia ({catalan.min()}–{catalan.max()}) and Barcelona "
        f"({barcelona.removeprefix('Barcelona ')})."
    ) in " ".join(lead.split())
    # The two interactive tools follow straight after the opening, before the findings: a list of
    # two, each named by its page's title, with what it shows.
    tools = re.search(r'<div class="home-tools">(.*?)</div>', body, re.S)
    assert body.find(opening) < tools.start() < body.find("<h2")
    entries = re.findall(r"<li>(.*?)</li>", tools.group(1), re.S)
    assert len(entries) == len(components.TOOL_SLUGS) == 2
    for slug, entry in zip(components.TOOL_SLUGS, entries):
        title = components.html.escape(dict(site.ALL_PAGES)[slug])
        assert entry.startswith(f'<a href="{slug}.html">{title}</a> '), slug
        assert len(re.sub(r"<[^>]+>", "", entry).split()) > 8 and entry.endswith("."), slug
    sections = dict(zip(headings, re.split(r"<h2[^>]*>[^<]+</h2>", body)[1:]))
    # Three to six findings, each one sentence led by its answer and linked to its page.
    findings = re.search(r'<ul class="findings">(.*?)</ul>', body, re.S).group(1)
    items = re.findall(r"<li>(.*?)</li>", findings, re.S)
    assert 3 <= len(items) <= 6
    for item in items:
        assert item.count("<strong>") == 1 and item.startswith("<p><strong>")
        sentence = components.html.unescape(re.sub(r"<[^>]+>", "", item.split("</p>")[0]))
        assert sentence.endswith(".") and not re.search(r"\.\s+[A-Z]", sentence), sentence
        assert re.search(r'<p class="finding-more"><a href="[a-z-]+\.html', item), item
    for slug in ("long-run", "drivers", "factors", "severity-models"):
        assert f'href="{slug}.html' in sections["Main findings"], slug
    # The list of pages follows the navigation's groups and lists every page once.
    groups = re.findall(r"<h3[^>]*>([^<]+)</h3>", sections["The pages"])
    assert groups == [group for group, _ in site.NAV_GROUPS][1:]
    linked = re.findall(r'href="([a-z-]+)\.html"', sections["The pages"])
    assert sorted(linked) == sorted(slug for slug, _ in site.ALL_PAGES if slug != "index")
    # The headline numbers are computed from the tables.
    risk = pd.read_csv(TABLES_DIR / "risk_index.csv")
    latest = risk[(risk.year == risk.year.max()) & (risk.outcome == "deaths_30d")]
    deaths = latest[latest.denominator == "count"].iloc[0]
    assert components._fmt_int(deaths["count"]) in sections["Main findings"]
    counts = pd.read_csv(TABLES_DIR / "risk_annual_panel.csv").set_index("year").deaths_30d
    steep_end = int(
        pd.read_csv(TABLES_DIR / "longrun_segments.csv").query("measure == 'count'").start.max()
    )
    first = int(counts.index.min())
    assert "fell by about three quarters" in sections["Main findings"]
    # What happened to the count, then to the trend before the pandemic, with its interval, then
    # relative to traffic, for which the road fuel sold stands in.
    main = pd.read_csv(TABLES_DIR / "longrun_projection_sensitivity.csv")
    main = main[(main.measure == "count") & (main.variant == "main")]
    trend = main.iloc[0]
    index_of = pd.read_csv(TABLES_DIR / "risk_frequency_severity.csv").set_index("year")
    per_fuel = index_of.deaths_per_fuel_index
    assert per_fuel.iloc[0] == 100 and per_fuel.index.max() == counts.index.max()
    signed = components._signed_pct
    assert (
        f"{components._fmt_int(counts.loc[first])} people died in {first} (DGT's estimate), "
        f"{components._fmt_int(counts.loc[steep_end])} in {steep_end} and "
        f"{components._fmt_int(counts.iloc[-1])} in {counts.index.max()}; the trend over "
        f"{steep_end}–{main.year.min() - 1}, before the pandemic, is a rise of "
        f"{components._fmt_pct(trend.annual_change)} a year that is not statistically clear (95% "
        f"interval {signed(trend.annual_change_low, 1)} to {signed(trend.annual_change_high, 1)}); "
        "per tonne of road fuel sold, a stand-in for traffic, deaths fell "
        f"{components._fmt_pct(1 - per_fuel.iloc[-1] / 100, 0)} between {per_fuel.index.min()} "
        f"and {per_fuel.index.max()}."
    ) in _visible(components.html.unescape(sections["Main findings"]))
    # DGT estimated the first year's deaths after the first 24 hours; the other two counts it
    # made, so the sentence says it of the first alone.
    assert first < risk_trends.DEATHS_30D_COUNTED_FROM <= steep_end
    # The heavy-vehicle ratio is the model's average over the recorded crashes, with the scope
    # of its interval, not the ratio of one reference crash presented as general.
    heavy = (
        pd.read_csv(TABLES_DIR / "sev_contrasts.csv")
        .query("base == 'every fitted crash'")
        .set_index(["input", "level"])
        .loc[("users", "heavy_vehicle")]
    )
    assert (
        f"{heavy.ratio:.1f} times as high with a truck or bus involved, averaged over the "
        "recorded crashes with their other recorded circumstances held equal (95% interval "
        f"{heavy.ratio_low:.1f}–{heavy.ratio_high:.1f}, coefficient uncertainty only)"
    ) in components.html.unescape(sections["Main findings"])
    rates = pd.read_csv(TABLES_DIR / "q6_summary_2022.csv").set_index("group")
    bike_ratio = (
        rates.loc["motorcycle", "fatal_involvement_per_bn_km"]
        / rates.loc["car", "fatal_involvement_per_bn_km"]
    )
    assert f"{bike_ratio:.1f} times as often as cars" in sections["Main findings"]
    assert 'href="vehicles.html"' in sections["Main findings"]
    severity = pd.read_csv(TABLES_DIR / "risk_severity_and_licences.csv").set_index("group")
    old = severity.loc["75+"]
    finding = sections["Main findings"]
    assert f"{old.killed_ratio_to_45_64:.1f} times as often" in finding
    assert f"(95% interval {old.killed_ratio_low:.1f}–{old.killed_ratio_high:.1f})" in finding
    assert (
        f"{old.killed_ratio_same_sex:.1f} times as often ({old.killed_ratio_same_sex_low:.1f}–"
        f"{old.killed_ratio_same_sex_high:.1f}) between drivers of the same sex"
    ) in finding
    ranges = pd.read_csv(TABLES_DIR / "risk_national_ranges.csv")
    young = ranges[(ranges.measure == "involved per km") & (ranges.group == "18-29")].iloc[0]
    # Involvement per km by the driver's age, the central estimate from the table to one decimal,
    # with its sampling interval and the range under other assumptions beside it; the caveat on
    # the older groups is said once, on the drivers page, not here.
    assert f"{young.ratio:.1f} times as often as drivers aged 45–64" in finding
    assert span_text(young.ratio_low, young.ratio_high) in finding
    assert span_text(young.range_min, young.range_max) in finding
    assert "Madrid" not in finding
    # The intervals and the range are linked to their definitions at first use, by the name of the
    # entry the link leads to.
    methodology = (built / "data.html").read_text(encoding="utf-8")
    for term, shown in (
        ("95% interval", "95% interval"),
        ("Sampling interval", "sampling interval"),
        ("Range under other assumptions", "range under other assumptions"),
    ):
        anchor = components.DEFINITION_IDS[term]
        assert f'<a href="data.html#{anchor}">{shown}</a>' in finding, anchor
        assert f'<dt id="{anchor}">{term}</dt>' in methodology, anchor
    for anchor in components.DEFINITION_IDS.values():
        assert f'<dt id="{anchor}">' in methodology, anchor
    # Drivers aged 75 and over: the deaths once involved, a count that needs no kilometres, and
    # a link to where the drivers page sets it out; no per-km figure for them here.
    assert 'href="drivers.html#deaths-once-a-crash-has-happened"' in finding
    assert "nearly seven" not in finding
    # A reader can follow the front page without the modelling vocabulary of the deeper pages.
    visible = re.sub(r"<[^>]+>", " ", body)
    for jargon in ("ROC-AUC", "calibration slope", "Jensen", "transportab", "odds ratio"):
        assert jargon not in visible, jargon
    assert "tested only within Catalonia" in sections["Main findings"]
    assert site.PROFILE_URL in index and "Russell Howard" in index
    assert len(body) < 8_500


def test_the_glossary_opens_with_the_interval_and_defines_what_pages_compare(built: Path) -> None:
    text = (built / "data.html").read_text(encoding="utf-8")
    block = text[text.index('<h2 id="definitions">') :]
    block = block[: block.index("<h2", 1)]
    terms = [components.html.unescape(term) for term in re.findall(r"<dt\b[^>]*>(.*?)</dt>", block)]
    # The term that stands beside nearly every number comes first, in words that need no other
    # entry; the kinds of road and the odds ratio have entries of their own.
    assert terms[0] == "95% interval"
    entries = {
        term: _visible(components.html.unescape(value))
        for term, value in zip(terms, re.findall(r"<dd>(.*?)</dd>", block, re.S), strict=True)
    }
    assert "allow for chance" in entries["95% interval"]
    assert "statisticians call it a confidence interval" in entries["95% interval"]
    assert "the data cannot tell the difference from none" in entries["95% interval"]
    for term, spanish in (
        ("Motorway", "autopista"),
        ("Dual carriageway", "autovía"),
        ("Conventional road", "vías para automóviles"),
    ):
        assert spanish in entries[term], term
    assert "An odds ratio of 1 means no difference" in entries["Odds ratio"]
    # The date at which DGT's census counts the holders, against a whole year's crashes.
    assert "counted on 31 December of the year" in entries["Licence holder"]
    assert "It carries no probability" in entries["Range under other assumptions"]
    # Every term other pages link to is an entry with its anchor, and the range keeps the address
    # it had under its old name, which no page uses.
    for term, anchor in components.DEFINITION_IDS.items():
        assert term in terms, term
        assert f'<dt id="{anchor}">{term}</dt>' in block, term
    assert components.DEFINITION_IDS["Range under other assumptions"] == "sensitivity-range"
    for page in built.glob("*.html"):
        assert "sensitivity range" not in _visible(page.read_text(encoding="utf-8")).lower(), page


def test_a_road_type_of_another_kind_than_the_glossary_says_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import data as data_page

    data_page._definitions()  # DGT's road types as the study groups them pass
    monkeypatch.setitem(data_page.ROAD_GROUP_BY_TYPE, 3, "motorway")
    with pytest.raises(ValueError, match="motorways are DGT's autopistas, with a toll or free"):
        data_page._definitions()


def test_a_page_says_who_dgt_is_where_its_text_first_names_it(built: Path) -> None:
    for slug in ("index", "sources", "data", "downloads"):
        text = (built / f"{slug}.html").read_text(encoding="utf-8")
        # The list of a page's sections is not its text.
        contents = r"<(nav|details)\b[^>]*(?:\btoc\b|On this page).*?</\1>"
        main = re.sub(contents, " ", text[text.index("<main") :], flags=re.S)
        said = _visible(components.html.unescape(main))
        first = said.index("DGT")
        assert "traffic authority" in said[first : first + 40], (slug, said[first : first + 80])
    # So does the line at the foot of every page.
    for page in built.glob("*.html"):
        footer = page.read_text(encoding="utf-8").rpartition("<footer")[2]
        assert "DGT" not in footer or "Dirección General de Tráfico" in footer, page


def test_no_page_closes_with_a_synthesis(built: Path) -> None:
    # The summary at the top carries a page's result, and no page repeats it in a box after the
    # evidence.
    for slug in ANALYSIS_PAGES + ("severity", "policy") + REGIONAL_PAGES:
        text = (built / f"{slug}.html").read_text(encoding="utf-8")
        assert '<p class="summary">' in text, slug
        assert not re.search(r'class="[^"]*\bconclusion\b', text), slug


def test_supporting_pages_name_their_group(built: Path) -> None:
    # The section line above the title names the page's group; the prose does not restate the
    # site's structure.
    for slug, group in (("severity", "Crash severity"), ("policy", "Over time")):
        text = (built / f"{slug}.html").read_text(encoding="utf-8")
        body = text[text.find("<main>") : text.find("</main>")]
        assert body.startswith(
            f'<main>\n<header class="page-header" id="content">\n<p class="eyebrow">{group}</p>'
        ), slug
        assert "Supporting analysis." not in body and "supporting analysis" not in body, slug


def test_no_page_uses_an_em_dash(built: Path) -> None:
    # House style: colons, commas, brackets and full stops instead. Checked on the rendered
    # pages because the prose is assembled from many fragments.
    for page in sorted(built.glob("*.html")):
        text = page.read_text(encoding="utf-8")
        assert "\u2014" not in text, page.name
        assert "&mdash;" not in text, page.name


def test_no_prose_paragraph_repeats_a_word(built: Path) -> None:
    # Prose is assembled from fragments, so a fragment that starts with the word its caller ends
    # with prints it twice ("On on urban streets"). Checked on every paragraph of every page;
    # tables, navigation and numbers are left out.
    for page in sorted(built.glob("*.html")):
        text = page.read_text(encoding="utf-8")
        main = text[text.find("<main") : text.find("</main>")]
        for paragraph in re.findall(r"<p\b[^>]*>(.*?)</p>", main, re.S):
            words = components.html.unescape(re.sub(r"<[^>]+>", " ", paragraph))
            repeated = re.search(r"\b([A-Za-z]+)\s+\1\b", words, re.I)
            assert repeated is None, (page.name, repeated and repeated.group(0))


def test_the_use_of_ai_assistants_is_disclosed_on_the_methodology_page(built: Path) -> None:
    data = (built / "data.html").read_text(encoding="utf-8")
    assert "AI coding assistants were used" in data
    for page in built.glob("*.html"):
        text = page.read_text(encoding="utf-8")
        if page.name != "data.html":
            assert "Claude Code" not in text


def test_coding_breaks_describe_the_inverted_catalan_junction_flag(built: Path) -> None:
    from dgt_stats import dgt_coding

    data = (built / "data.html").read_text(encoding="utf-8")
    # The changes that move a count or a share, and how the series are read, up to the fields that
    # no analysis reads.
    block = data[data.index('id="coding-breaks"') :]
    block = components.html.unescape(
        block[: block.index("<p>No analysis here reads the fields below")]
    )
    assert "the junction flag the wrong way round" in block
    assert "changes how it marks a missing value" not in block
    matched = dgt_coding.catalan_junction_years(
        pd.read_csv(TABLES_DIR / "dgt_audit_junction_coding.csv")
    )
    first = matched[matched.junction_flag_inverted].iloc[0]
    assert components._fmt_pct(first.dgt_share_at_junction) in block
    assert components._fmt_pct(first.cat_share_between_junctions) in block
    # The "other" road group and code 14 are named apart. Code 14 names no kind of road, so the
    # group is not called minor roads.
    assert "“other” road group" in block and "code 14" in block
    assert "roads DGT records only as “other”" in block and "minor" not in block
    # How the association analysis treats the inverted years, from the table it reads.
    assert "reads the flag the other way round in those province-years" in block
    assert "read from the years before it" not in block
    read = pd.read_csv(TABLES_DIR / "q3_junction_coding.csv")
    read = read[(read.region == "Catalonia") & (read.recoded > 0)]
    for row in read.itertuples():
        assert f"{components._fmt_pct(row.share_at_junction, 0)} in {row.year}" in block
    # How it reads the Catalan streets coded "other", from the table it reads.
    road = pd.read_csv(TABLES_DIR / "q3_road_coding.csv")
    assert (
        f"The association analysis reads the {int(road.recoded.sum()):,} on their urban streets "
        "as on streets"
    ) in block
    # Outside the inverted province-years, the one whose flag and junction type disagree most is
    # named with its counts, and its flag is read as published.
    audit = pd.read_csv(TABLES_DIR / "dgt_audit_junction_coding.csv")
    audit = audit[~audit.junction_flag_inverted.astype(bool)]
    mixed = audit.loc[
        (audit.at_junction_type_not_specified + audit.away_with_junction_type).idxmax()
    ]
    assert f"the records for {mixed.province_name} in {mixed.year}" in block
    assert (
        f"{int(mixed.away_with_junction_type):,} of the {int(mixed.away_from_junction):,}" in block
    )
    assert "the association analysis reads the flag there as published" in block
    # The year whose records count only crashes within a junction is named, and left out of the
    # range given for the earlier years.
    narrow = matched[matched.dgt_at_junction_matches == "within a junction"]
    assert len(narrow) == 1
    year = int(narrow.year.iloc[0])
    assert f"In {year} the records use a narrower definition of a junction" in block
    assert "under the narrower definition below" in block


def _coding_items(built: Path) -> list[str]:
    """The list items of the methodology page's coding section, as plain text."""
    data = (built / "data.html").read_text(encoding="utf-8")
    block = data[data.index('id="coding-breaks"') :]
    block = block[: block.index("<h2")]
    return [
        _visible(components.html.unescape(item[: item.index("</li>")]))
        for item in block.split("<li>")[1:]
    ]


def _coding_item(built: Path, start: str) -> str:
    """The one item of that section that opens with the words given."""
    (item,) = [item for item in _coding_items(built) if item.startswith(start)]
    return item


def _years_in(text: str) -> set[int]:
    """The years a text names, those inside its ranges too ("2016–2018")."""
    years = {int(year) for year in re.findall(r"\b20\d\d\b", text)}
    for first, last in re.findall(r"\b(20\d\d)–(20\d\d)\b", text):
        years |= set(range(int(first), int(last) + 1))
    return years


def test_the_coding_section_puts_first_what_moves_a_count(built: Path) -> None:
    # A reference list: the changes that move a count or a share a reader could compare come
    # first, then the latest year's, the codes some places use their own way, and last the fields
    # that no analysis reads. The opening says so and counts nothing, so it holds as the list grows.
    data = (built / "data.html").read_text(encoding="utf-8")
    block = data[data.index('id="coding-breaks"') :]
    block = block[: block.index("<h2")]
    opening = _visible(components.html.unescape(block[: block.index("<ul>")]))
    year = int(pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").year.max())
    assert (
        "The changes that move a count or a share a reader could compare come first, then those "
        f"of {year}, the codes that some places use their own way, and last the fields that no "
        "analysis here reads."
    ) in opening
    assert not re.search(r"\b(five|six|seven|eight|nine|ten)\b", opening, re.I)
    lists = [part[: part.index("</ul>")] for part in block.split("<ul>")[1:]]
    assert len(lists) == 4
    items = [
        [_visible(components.html.unescape(item)) for item in part.split("<li>")[1:]]
        for part in lists
    ]
    assert items[0][0].startswith("The towns whose crashes the records cover change")
    assert items[0][1].startswith("The people admitted to hospital per crash fall")
    assert any("into and out of the “other” road group" in item for item in items[0])
    assert items[1][0].startswith("The island field")
    assert items[2][0].startswith("The four Catalan provinces' records never use")
    assert items[3][0].startswith("The fog and strong-wind fields")
    # The last list is of fields the association analysis does not read, or not in those records.
    assert "No analysis here reads the fields below, or none reads them in the records named." in (
        _visible(block)
    )
    read = {str(spec["source"]) for spec in features.PREDICTORS.values()}
    assert not read & {
        "CONDICION_NIEBLA",
        "CONDICION_VIENTO",
        dgt_coding.VISIBILITY,
        "CONDICION_NIVEL_CIRCULA",
    }
    assert "lighting" in features.NOT_READ_FIELDS


def test_coding_breaks_name_the_towns_covered_in_some_years(built: Path) -> None:
    # Recomputed from the committed table: the towns with a year far below their largest, the
    # regions whose crashes in towns move through them, and Spain's change with and without them.
    item = _coding_item(built, "The towns whose crashes the records cover change")
    table = pd.read_csv(TABLES_DIR / "dgt_audit_town_coverage.csv", dtype={"municipality": str})
    largest = table.groupby("municipality").crashes.max()
    covered = largest[largest >= 150].index
    table["low"] = table.municipality.isin(covered) & (
        table.crashes < table.municipality.map(largest) / 3
    )
    assert table.low.eq(table.low_year).all()
    low = table[table.low]
    towns = set(low.municipality)
    assert (
        f"of the {len(covered)} municipalities with 150 or more crashes in towns in some year, "
        f"{len(towns)} have a year with less than a third as many as their largest" in item
    )
    # Its examples are the three widest ranges, with their years.
    top = table[table.municipality.isin(towns)].groupby("name").crashes.agg(["min", "max"])
    widest = (top["max"] - top["min"]).nlargest(3)
    for name in widest.index:
        rows = table[table.name.eq(name)].set_index("year").crashes
        least = f"{int(rows.min()):,}"
        assert re.search(
            rf"{name} \({least}(?: crashes)? in {rows.idxmin()} and {int(rows.max()):,} in "
            rf"{rows.idxmax()}\)",
            item,
        ), name
    # The regions whose crashes in towns change by a tenth or more through those towns, where a
    # low year starts or ends, and no other region or year.
    wide = table[table.municipality.isin(towns)].pivot(
        index="municipality", columns="year", values="crashes"
    )
    flags = table[table.municipality.isin(towns)].pivot(
        index="municipality", columns="year", values="low"
    )
    regions_of = table.drop_duplicates("municipality").set_index("municipality").community
    totals = table.drop_duplicates(["community", "year"]).set_index(["community", "year"])
    moved: dict[str, list[int]] = {}
    for year in sorted(table.year.unique())[1:]:
        turned = flags[year] != flags[year - 1]
        change = (wide[year] - wide[year - 1])[turned].groupby(regions_of).sum()
        for region, crashes in change.items():
            if abs(crashes) >= 0.1 * totals.loc[(region, year - 1), "community_crashes"]:
                moved.setdefault(region, []).append(int(year))
    clause = item[item.index("change by 10% or more") : item.index("and Spain's rise")]
    for region, years in moved.items():
        assert f"{region} ({components._join([str(year) for year in years])})" in clause, region
    assert len(re.findall(r"\(", clause)) == len(moved) > 3
    # Spain's crashes in towns, with those municipalities and without them.
    spain = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").set_index("year").urban_crashes
    without = spain - table[table.municipality.isin(towns)].groupby("year").crashes.sum()
    first, last = int(spain.index.min()), int(spain.index.max())
    rise, fall = spain[last] / spain[first] - 1, 1 - without[last] / without[first]
    assert rise > 0 and fall > 0
    assert (
        f"Spain's rise {components._fmt_pct(rise)} from {first} to {last} where without them they "
        f"fall {components._fmt_pct(fall)}" in item
    )
    others = table[table.municipality.isin(towns) & ~table.low]
    shares = [rows.severe_crashes.sum() / rows.crashes.sum() for rows in (low, others)]
    assert (
        f"in the low years {shares[0] * 100:.0f}% of the crashes in towns recorded for those "
        "municipalities had a death or a hospital admission within 24 hours, against "
        f"{shares[1] * 100:.0f}% in their other years" in item
    )
    # It says what is not to be compared, and links to the table.
    assert "Neither the crashes in towns nor shares of them can be compared" in item
    data = (built / "data.html").read_text(encoding="utf-8")
    assert 'href="tables/dgt_audit_town_coverage.csv"' in data


def test_coding_breaks_name_the_steps_in_the_people_admitted(built: Path) -> None:
    item = _coding_item(built, "The people admitted to hospital per crash fall by more than")
    table = pd.read_csv(TABLES_DIR / "dgt_audit_town_admissions.csv", dtype={"municipality": str})
    table = table.sort_values(["municipality", "year"])
    before = table.groupby("municipality")[["year", "crashes", "admitted"]].shift(1)
    pairs = table[before.year.eq(table.year - 1)].join(before.add_suffix("_before"))
    pairs = pairs[
        (pairs[["crashes", "crashes_before"]].min(axis=1) >= 300) & (pairs.admitted_before >= 60)
    ]
    ratio = (pairs.admitted / pairs.crashes) / (pairs.admitted_before / pairs.crashes_before)
    held = pairs.crashes >= 0.9 * pairs.crashes_before
    # Chance explains the falls left out, among as many pairs of years as the table compares: how
    # often it gives so few of the two years' people to the second, by its part of their crashes.
    chance = stats.binom.cdf(
        pairs.admitted,
        pairs.admitted + pairs.admitted_before,
        pairs.crashes / (pairs.crashes + pairs.crashes_before),
    )
    large = held & (ratio < 2 / 3)
    steps = pairs[large & (chance * len(pairs) < 0.05)]
    left_out = pairs[large & (chance * len(pairs) >= 0.05)]
    assert set(zip(steps.municipality, steps.year, strict=True)) == set(
        zip(table[table.step].municipality, table[table.step].year, strict=True)
    )
    assert "while the crashes hold and by more than chance explains, in " in item
    for row in left_out.itertuples():
        assert row.name not in item, (row.name, row.year)
    fmt = components._fmt_int
    for row in steps.itertuples():
        assert re.search(
            rf"{int(row.year)} \({fmt(row.admitted_before)}(?: people)? to {fmt(row.admitted)}, "
            rf"with {fmt(row.crashes_before)} and {fmt(row.crashes)}(?: crashes)?\)",
            item,
        ), (row.name, row.year)
        assert f"{row.name} city's" in item
    assert len(re.findall(r"\(\d[\d,]*(?: people)? to ", item)) == len(steps)
    # They are read as a change in the recording because they come with the turn of the year.
    months = {f"month_{month}" for month in range(1, 13)} & set(table)
    assert len(months) == 12
    by_month = table.set_index(["municipality", "year"])
    for row in steps.itertuples():
        now, prior = (
            by_month.loc[(row.municipality, row.year)],
            by_month.loc[(row.municipality, row.year - 1)],
        )
        first_months = now[[f"month_{m}" for m in range(1, 5)]].sum()
        last_months = prior[[f"month_{m}" for m in range(9, 13)]].sum()
        assert first_months < 2 / 3 * last_months, (row.name, row.year)
    assert "Each fall comes with the turn of the year" in item
    assert "is read here as a change in how the records count the people admitted" in item
    # The largest of them inside the trend's years is the one the long-run page sets out.
    trend = pd.read_csv(TABLES_DIR / "risk_dispersion.csv").set_index("outcome")
    span = trend.loc["hospitalised_30d"]
    inside = steps[steps.year.between(span.first_year + 1, span.last_year)]
    lost = inside.admitted_before * inside.crashes / inside.crashes_before - inside.admitted
    largest = inside.loc[lost.idxmax()]
    assert (largest["name"], largest.year) == ("Madrid", 2019)
    assert (
        f"says what the change in {largest['name']} city's records in {largest.year} does to the "
        "yearly fall in Spain's admissions" in item
    )


def test_coding_breaks_name_every_move_between_road_groups(built: Path) -> None:
    from dgt_stats import crash_cells, dgt_coding, regions

    fmt = components._fmt_int
    data = (built / "data.html").read_text(encoding="utf-8")
    assert 'href="tables/dgt_audit_road_breaks.csv"' in data
    moves = pd.read_csv(TABLES_DIR / "dgt_audit_road_breaks.csv")

    def count(value: float) -> str:
        return "none" if int(value) == 0 else fmt(value)

    def named(rows: pd.DataFrame, text: str) -> None:
        """Every year in which the rows' records move crashes in one zone is in the text with the
        counts of a group that moved; and the text names no year but those and the years before."""
        for year, flagged in rows.groupby("year"):
            assert any(
                f"{count(row.before)} in {year - 1}" in text
                and f"{count(row.after)} in {year}" in text
                for row in flagged.itertuples()
            ), (rows.community.iloc[0], rows.zone.iloc[0], year)
        years = {int(year) for year in rows.year}
        assert _years_in(text) <= years | {year - 1 for year in years}

    # The Catalan records' moves are into and out of the "other" group.
    catalan = _coding_item(built, "Those records also move crashes into and out of the “other”")
    moved = catalan[catalan.index("its interurban crashes") : catalan.index(". In ")]
    interurban, towns = moved.split(", and its crashes in towns ")
    here = moves[moves.community.eq("Catalonia")]
    named(here[here.zone.eq("interurban")], interurban)
    named(here[here.zone.eq("urban")], towns)
    # One year they code no crash as on an urban street, which the explorer's table confirms.
    streets = here[here.road_group.eq("urban_street")].set_index("year").sort_index()
    (year,) = streets.index[streets.after.eq(0)]
    assert (
        f"In {year} they code no crash as on an urban street, against "
        f"{fmt(streets.before[year])} in {year - 1} and {fmt(streets.after[year + 1])} in "
        f"{year + 1}" in catalan
    )
    explored = pd.read_csv(TABLES_DIR / f"{crash_cells.NAME}.csv")
    cells = explored[explored.community.eq("Catalonia") & explored.year.eq(year)]
    assert "Urban streets" not in set(cells.road_type)
    coding = pd.read_csv(TABLES_DIR / "gen_coding_by_region.csv")
    code_14 = coding[coding.year.eq(year)].set_index("region").road_type_14_other
    assert (
        f"{fmt(code_14['Catalonia'])} of the {fmt(code_14.sum())} crashes in Spain with code 14, "
        "“other” itself, are theirs" in catalan
    )
    # Every other region whose records move crashes between road groups is named with its moves.
    elsewhere = moves[~moves.community.eq("Catalonia")]
    listed = sorted(set(elsewhere.community))
    assert listed == [
        "Balearic Islands",
        "Basque Country",
        "Madrid",
        "Murcia",
        "Valencian Community",
    ]
    item = _coding_item(built, "The records of five other regions move crashes from one road group")
    sentence = item[: item.index("in towns go from 290 in 2021 to 132 in 2022.") + 45]
    starts = [sentence.index(f"in {regions.possessive(name)}, ") for name in listed]
    assert starts == sorted(starts)
    for name, start, end in zip(listed, starts, [*starts[1:], len(sentence)], strict=True):
        part = sentence[start:end]
        rows = elsewhere[elsewhere.community.eq(name)]
        assert _years_in(part) <= {int(y) for y in rows.year} | {int(y) - 1 for y in rows.year}
        for (zone, year), flagged in rows.groupby(["zone", "year"]):
            assert any(
                f"{count(row.before)} in {year - 1}" in part
                and f"{count(row.after)} in {year}" in part
                for row in flagged.itertuples()
            ), (name, zone, year)
    # Madrid's motorways: the two roads the records take out of the group for a year.
    motorway = elsewhere[elsewhere.community.eq("Madrid") & elsewhere.road_group.eq("motorway")]
    out, back = motorway.sort_values("year").itertuples()
    assert (out.year, back.year) == (2024, 2025) and out.after < out.before < back.before * 2
    for row in (out, back):
        assert {road for road, _, _ in dgt_coding.recoded_roads(pd.Series(row._asdict()))} == {
            "M-40",
            "M-45",
        }
    assert (
        "Madrid's records code the M-40 and the M-45 as dual carriageways in 2024 and as motorways "
        "in 2023 and 2025" in item
    )
    assert "Road groups are not compared across those years in those regions" in item
    # The explorer names the same moves, and the methodology page is where they are listed.
    explorer = (built / "crash-explorer.html").read_text(encoding="utf-8")
    explorer = " ".join(components.html.unescape(re.sub(r"<[^>]+>", " ", explorer)).split())
    changed = int(pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").year.max())
    assert (
        "The methodology lists under coding breaks the changes in the towns covered, the moves "
        "between road types and the records with a crash-type coding of their own; notes under the "
        "result name those that a selection includes, in the years selected, and the changes in "
        f"the records of {changed} that touch its counts. The notes stay where no crash is "
        "counted, since a coding can leave a selection empty."
    ) in explorer


def test_dual_carriageways_are_the_autovias_on_every_page(built: Path) -> None:
    from dgt_stats import derive

    # On the site, as in the crash explorer, dual carriageways are the autovías (code 3). Until
    # 2020 the Catalan records coded their conventional roads with code 5, a conventional road
    # with a dual carriageway, which the site counts as a conventional road, so no page says they
    # coded conventional roads as dual carriageways.
    assert [c for c, g in derive.ROAD_GROUP_BY_TYPE.items() if g == "dual_carriageway"] == [3]
    assert derive.ROAD_GROUP_BY_TYPE[5] == "conventional"
    for page in sorted(built.glob("*.html")):
        text = page.read_text(encoding="utf-8")
        text = " ".join(components.html.unescape(re.sub(r"<[^>]+>", " ", text)).split())
        assert "conventional roads as dual carriageways" not in text, page.name
        if page.name == "sources.html":
            assert (
                "code almost every crash on a conventional road as one on a conventional road "
                "with a dual carriageway (DGT's code 5) until"
            ) in text


def test_links_into_the_documents_name_sections_that_exist(built: Path) -> None:
    # A link to a section of a document in docs/ names one of its headings (as GitHub makes the
    # anchor: lower case, punctuation dropped, spaces as hyphens).
    def anchors(document: str) -> set[str]:
        text = (PROJECT_ROOT / "docs" / document).read_text(encoding="utf-8")
        headings = re.findall(r"^#+\s+(.+?)\s*$", text, re.M)
        return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}

    pattern = rf'href="{re.escape(components.DOCS_URL)}/([A-Za-z_]+\.md)#([^"]+)"'
    linked = [
        (page.name, document, anchor)
        for page in built.glob("*.html")
        for document, anchor in re.findall(pattern, page.read_text(encoding="utf-8"))
    ]
    assert linked
    for name, document, anchor in linked:
        assert anchor in anchors(document), (name, document, anchor)
    # The methods document summarises each page's method; the methodology page's notes give the
    # detail, and the coding breaks are listed on the methodology page, not in the document.
    data = (built / "data.html").read_text(encoding="utf-8")
    assert "gives the full account" not in data and "in its section on" not in data
    assert data.count("methods document</a> summarises the method, and these notes") == 3
    findings_text = (PROJECT_ROOT / "docs" / "FINDINGS.md").read_text(encoding="utf-8")
    assert "(methodology.md) lists the coding breaks" not in findings_text
    # The README says the same of the methods document.
    readme = " ".join((PROJECT_ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "full account" not in readme
    assert (
        "[`docs/methodology.md`](docs/methodology.md) summarises the methods. The notes on the "
        f"site's [methodology page]({components.SITE_URL}/data.html) give each analysis in "
        "detail."
    ) in readme


def test_a_share_that_only_rounds_to_all_is_not_printed_as_every_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import data as data_page

    def change(table: pd.DataFrame) -> pd.DataFrame:
        row = table.province_name.eq("Barcelona") & table.year.eq(2021)
        table.loc[row, "CONDICION_VIENTO_share"] = 0.996
        return table

    _mutated_table(monkeypatch, data_page, "dgt_audit_presence_coding", change)
    item = _visible(components.html.unescape(data_page._presence_break()))
    assert "in over 99% of Barcelona's crashes in 2021" in item
    assert "in every crash of Girona, Lleida and Tarragona in 2021" in item
    assert "every crash of Barcelona" not in item and "100%" not in item


def test_coding_breaks_name_the_fog_and_wind_fields_coded_another_way(built: Path) -> None:
    data = (built / "data.html").read_text(encoding="utf-8")
    item = _coding_item(built, "The fog and strong-wind fields are filled in only")
    presence = pd.read_csv(TABLES_DIR / "dgt_audit_presence_coding.csv")
    # Every province-year whose records give the condition to more than a tenth of their crashes
    # is in the item, by province and years, and no other province is.
    named = set()
    for field in ("CONDICION_NIEBLA", "CONDICION_VIENTO"):
        over = presence[presence[f"{field}_share"] > 0.1]
        assert set(over.index) == set(
            presence.index[presence[f"{field}_coding_break"].astype(bool)]
        )
        named |= set(over.province_name)
    assert {name for name in presence.province_name.unique() if name in item} == named
    fog = presence[presence.CONDICION_NIEBLA_share > 0.1]
    assert set(fog.province_name) == {"Barcelona"}
    own = presence[presence.province_name.eq("Barcelona")].set_index("year").CONDICION_NIEBLA_share
    pct = components._fmt_pct
    assert (
        f"The records for the province of Barcelona code fog in {pct(fog.CONDICION_NIEBLA_share.min(), 0)}"
        f" to {pct(fog.CONDICION_NIEBLA_share.max(), 0)} of crashes a year from {fog.year.min()}, "
        f"against {pct(own.loc[: fog.year.min() - 1].max())} in {fog.year.min() - 1}" in item
    )
    wind = presence[presence.CONDICION_VIENTO_share > 0.1]
    every = wind[wind.CONDICION_VIENTO_share.eq(1)]
    assert set(every.province_name) == {"Barcelona", "Girona", "Lleida", "Tarragona"}
    (year,) = set(every.year)
    seville = wind[wind.province_name.eq("Sevilla")]
    assert len(wind) == len(every) + len(seville)
    assert (
        "strong wind is recorded in every crash of Barcelona, Girona, Lleida and Tarragona in "
        f"{year} and in {pct(seville.CONDICION_VIENTO_share.min(), 0)} to "
        f"{pct(seville.CONDICION_VIENTO_share.max(), 0)} of Sevilla's crashes in "
        f"{seville.year.min()}–{seville.year.max()}" in item
    )
    rest = max(
        presence.loc[presence[f"{field}_share"] <= 0.1, f"{field}_share"].max()
        for field in ("CONDICION_NIEBLA", "CONDICION_VIENTO")
    )
    assert f"(elsewhere at most {pct(rest)} do)" in item
    assert "neither a value nor a blank says whether there was fog or strong wind" in item
    records = data[data.index('id="records"') : data.index('id="coding-breaks"')]
    assert "apart from a few province-years that code them another way" in components.html.unescape(
        records
    )


def test_coding_breaks_name_the_visibility_and_lighting_codes(built: Path) -> None:
    pct, fmt = components._fmt_pct, components._fmt_int
    item = _coding_item(built, "In 2021 and 2023–2025 the Catalan records never give the visib")
    detectors = pd.read_csv(TABLES_DIR / "dgt_audit_detectors.csv")
    catalan = detectors[detectors.province.isin((8, 17, 25, 43))].groupby("year")
    crashes = catalan.crashes.sum()
    unknown = catalan.visibility_unknown.sum() / crashes
    blank = catalan.visibility_not_specified.sum() / crashes
    other = catalan.visibility_other.sum() / crashes
    without = [int(year) for year in unknown.index[unknown.eq(0)]]
    assert without == [2021, 2023, 2024, 2025]
    kept = unknown.drop(without)

    def span(values: pd.Series) -> str:
        low, high = pct(values.min(), 0), pct(values.max(), 0)
        return low if low == high else f"{low}–{high}"

    assert f"as they do for {span(kept)} of their crashes a year in the other years" in item
    assert f"“not specified” for {span(blank.loc[without])}" in item
    assert f"limited by “other restrictions” (code 17) for {span(other.loc[without])}" in item
    # Only those provinces and years give the code to more than a tenth of their crashes.
    over = detectors[detectors.visibility_other > 0.1 * detectors.crashes]
    assert set(over.province) == {8, 17, 25, 43} and set(over.year) == set(without)
    assert "which only the four Catalan provinces' do" in item
    # The traffic level swaps its codes in the same records and years, as the scan shows.
    jumps = pd.read_csv(TABLES_DIR / "dgt_audit_code_jumps.csv", dtype=str)
    level = jumps[
        jumps.level.eq("province")
        & jumps.field.eq("CONDICION_NIVEL_CIRCULA")
        & jumps.code.eq("999")
        & jumps.community.eq("Catalonia")
    ]
    assert level.groupby("year").name.nunique().to_dict() == {
        "2021": 4,
        "2022": 4,
        "2023": 4,
    }
    # Barcelona city's lighting: the two codes for a street in the dark change places.
    lighting = _coding_item(built, "From April 2017 Barcelona city's records give crashes in the")
    city = pd.read_csv(TABLES_DIR / "dgt_audit_city_coding.csv").set_index("year")
    assert city.dark_lit_months[2016] == 12 and city.dark_lit_months[2017] == 3
    assert (
        f"the first goes from {fmt(city.dark_not_lit[2016])} crashes in 2016 to "
        f"{fmt(city.dark_not_lit[2018])} in 2018, the second from {fmt(city.dark_lit[2016])} to "
        f"{fmt(city.dark_lit[2018])}" in lighting
    )
    assert (
        f"Spain's crashes with lights not on from {fmt(city.spain_dark_not_lit[2016])} to "
        f"{fmt(city.spain_dark_not_lit[2018])}" in lighting
    )
    outside = city.spain_dark_not_lit - city.dark_not_lit
    assert outside[2018] <= outside[2016]
    assert "No analysis here reads the lighting of the Catalan records" in lighting


def test_coding_breaks_count_the_jumps_the_scan_lists(built: Path) -> None:
    item = _coding_item(built, "Other codes jump in single provinces and municipalities")
    jumps = pd.read_csv(TABLES_DIR / "dgt_audit_code_jumps.csv")
    read = {str(spec["source"]) for spec in features.PREDICTORS.values()}
    unread = int((~jumps.field.isin(read)).sum())
    assert (
        f"a scan of every coded field lists {len(jumps):,} jumps of at least 20 points and 150 "
        "crashes, from one year to the next" in item
    )
    assert f"Of them, {unread:,} are in fields the association analysis does not read" in item
    # The table holds the jumps the item describes, and the right-of-way flags count as one field.
    assert jumps.moved.min() >= 150
    assert (jumps.share - jumps.share_before).abs().min() >= 0.2 - 1e-6
    assert not jumps.field.str.match(r"PRIORI_(?!\*)").any()
    # The scan's thresholds leave some of the changes listed above it out: Barcelona city's
    # lighting codes are not in it, so the item does not say that it finds every change.
    lighting = jumps[jumps.name.eq("Barcelona") & jumps.field.eq("CONDICION_ILUMINACION")]
    assert not lighting.code.astype(str).isin(["4", "5"]).any()
    assert "every change" not in item and "all the changes" not in item
    data = (built / "data.html").read_text(encoding="utf-8")
    assert 'href="tables/dgt_audit_code_jumps.csv"' in data


def test_the_conventional_roads_group_names_the_roads_for_motor_vehicles(built: Path) -> None:
    from dgt_stats import derive

    # DGT's code 4, "Vía para automóviles", counts with the conventional roads of one carriageway
    # or two, and each page that defines the group says so.
    group = [code for code, name in derive.ROAD_GROUP_BY_TYPE.items() if name == "conventional"]
    assert sorted(group) == [4, 5, 6]
    marked = '<span lang="es">vías para automóviles</span>'
    data = (built / "data.html").read_text(encoding="utf-8")
    assert (
        "Every conventional road, with one carriageway or two, forms one group with the roads for "
        f"motor vehicles ({marked})"
    ) in data
    road_types = _section((built / "long-run.html").read_text(encoding="utf-8"), "road-types")
    assert (
        "Conventional roads here have one carriageway or two, and roads for motor vehicles "
        f"({marked}) count with them."
    ) in road_types


def test_the_missing_values_figure_leaves_not_applicable_out(built: Path) -> None:
    """The records section's figure and its text judge each field where it applies, read a blank
    fog or wind field as the recorded "no", and leave the junction fields out."""
    data = (built / "data.html").read_text(encoding="utf-8")
    block = data[data.index('id="records"') : data.index('id="coding-breaks"')]
    block = components.html.unescape(block)
    # The text cites the figure by the number above its title.
    (number,) = re.findall(r'<span class="figure-label">Figure (\d+)\.</span>', block)
    assert f"Figure {number} leaves “not applicable” out of each field's share" in block
    assert "In the figure an empty fog or strong-wind field counts as recorded" in block
    assert "so the three fields are not drawn" in block
    captions = json.loads((FIGURES_DIR / "captions.json").read_text(encoding="utf-8"))
    caption = captions["d1_missingness"]
    assert "fog or strong wind field counts as recorded" in caption
    assert "so the three fields are not drawn" in caption
    assert "kilometre post field" in caption
    assert "the flag is read the other way round" not in caption
    assert "recorded less often" not in caption
    # Outside the island provinces the island code 0 counts as not applicable, as an empty field
    # does, and inside them both count as missing, as in the text; "No inventariada" counts as
    # missing only on an interurban road coded to an owner whose roads carry numbers.
    profile = pd.read_csv(TABLES_DIR / "missingness_by_year.csv")
    island = profile[profile.column == "ISLA"].set_index("year").share_not_applicable
    assert (
        "outside the Balearic and Canary provinces, the island field is empty, which DGT's "
        "dictionary defines as not applicable, or carries the code 0, which the dictionary does "
        f"not list ({island.max() * 100:.1f}% of the records of {int(island.idxmax())}); inside "
        "them an empty island field or a 0 counts as missing" in caption
    )
    assert (
        "when the road is 'No inventariada' (no road number) anywhere but on an interurban road "
        "coded to the State, a region or a provincial council" in caption
    )
    # The placeholders are those the table counts: a kilometre post of 0 beside 1000 and 9999, on a
    # road with no name, and the visibility's code for other restrictions where a province gives it
    # in place of the unknown one.
    assert "a kilometre post of 0, 1000 or 9999 on a road with no name" in caption
    assert (
        "for the visibility also 17, other restrictions, where a province's records give it to "
        "more than 10% of their crashes in a year" in caption
    )
    assert "1000 in 2019" not in caption


def test_navigation_groups_its_pages_under_labels(built: Path) -> None:
    text = (built / "factors.html").read_text(encoding="utf-8")
    nav = re.search(r'<nav aria-label="Sections">(.*?)</nav>', text, re.S).group(1)
    labels = re.findall(r'<span class="nav-label" id="(label-[a-z-]+)">([^<]+)</span>', nav)
    # Every section but the overview link is labelled, in navigation order.
    assert [label for _, label in labels] == [group for group, _ in site.NAV_GROUPS][1:]
    # Every link sits in a list labelled by its group, opened by a button that names the group;
    # no label is itself a link, so a group's name can never be mistaken for a page. The section
    # holding the current page says so.
    for anchor, label in labels:
        menu = anchor.replace("label-", "menu-")
        assert f'<ul class="nav-menu" id="{menu}" aria-labelledby="{anchor}">' in nav
        assert re.search(rf'aria-expanded="false" aria-controls="{menu}">{label}[<]', nav)
    assert nav.count("(current section)") == 1
    assert "<li>Supporting analyses</li>" not in nav
    links = re.findall(r'href="([a-z-]+)\.html"', nav)
    assert links == [slug for _, pages in site.NAV_GROUPS for slug, _ in pages]
    # A page names its section and links to its neighbours in reading order.
    assert '<p class="eyebrow">Drivers and vehicles</p>' in text
    assert 'href="vehicles.html" rel="prev"' in text and 'href="severity.html" rel="next"' in text
    # Each group leads on to the next in reading order.
    for slug, before, after in (
        ("policy", "seasons", "drivers"),
        ("factors", "vehicles", "severity"),
        ("severity-models", "barcelona", "driver-risk"),
        ("crash-explorer", "driver-risk", "sources"),
    ):
        page = (built / f"{slug}.html").read_text(encoding="utf-8")
        pager = re.search(r'<nav class="pager"[^>]*>(.*?)</nav>', page, re.S).group(1)
        assert f'href="{before}.html" rel="prev"' in pager, slug
        assert f'href="{after}.html" rel="next"' in pager, slug


def test_drivers_page_chains_crashes_and_deaths_per_crash(built: Path) -> None:
    # Deaths per km, the two measures combined, are set out in the drivers page's technical notes.
    text, _, _ = _driver_notes(built)
    rates = pd.read_csv(TABLES_DIR / "risk_national_rates.csv")
    for _, row in rates.iterrows():
        # Involved per km x killed per involved = killed per km, in every profile.
        per_involved = row.killed / row.involved
        assert row.involved_per_bn_km * per_involved == pytest.approx(row.killed_per_bn_km)
    assert "km_total" not in rates.columns
    central = rates[rates.method == national.CENTRAL_METHOD].set_index("group")
    older = central.loc["65+"]
    assert f"{older.killed_ratio:.1f} times as often per kilometre" in text
    assert f"{older.killed_ratio_low:.1f}–{older.killed_ratio_high:.1f}" in text


def test_the_vehicles_page_opens_with_each_type_that_leads_a_ranking(built: Path) -> None:
    page = (built / "vehicles.html").read_text(encoding="utf-8")
    text = " ".join(components.html.unescape(_visible(page)).split())
    summary = pd.read_csv(TABLES_DIR / "q6_summary_2022.csv").set_index("group")
    by_year = pd.read_csv(TABLES_DIR / "q6_ratios_by_year.csv").astype({"period": str})
    fatal = by_year[by_year.measure == "fatal_involvement"].set_index(["group", "period"])

    def ends(group: str) -> str:
        row = fatal.loc[(group, "2022")]
        return f"{row.ratio_per_bn_km_low:.1f}–{row.ratio_per_bn_km_high:.1f}"

    def to_cars(group: str, column: str) -> float:
        return summary.loc[group, column] / summary.loc["car", column]

    # The summary names the type that leads each ranking: motorcycles per kilometre, buses and
    # heavy trucks per vehicle. The trucks' two ratios differ by the distance they are driven, and
    # they are said to be the highest of the years only as the crash counts say so both ways.
    per_vehicle = summary.fatal_involvement_per_100k_vehicles.sort_values(ascending=False)
    assert set(per_vehicle.index[:2]) == {"bus", "heavy_truck"}
    assert summary.fatal_involvement_per_bn_km.idxmax() == "motorcycle"
    truck_per_vehicle = to_cars("heavy_truck", "fatal_involvement_per_100k_vehicles")
    truck_per_km = to_cars("heavy_truck", "fatal_involvement_per_bn_km")
    distance = to_cars("heavy_truck", "km_per_vehicle")
    assert truck_per_vehicle == pytest.approx(truck_per_km * distance, rel=1e-3)
    assert (
        "Per kilometre in 2022, motorcycles were in fatal crashes "
        f"{to_cars('motorcycle', 'fatal_involvement_per_bn_km'):.1f} times as often as cars (95% "
        f"interval {ends('motorcycle')}), mostly because they are in more crashes. Heavy trucks "
        f"(over 3,500 kg) had {truck_per_km:.1f} times a car's rate ({ends('heavy_truck')}): they "
        "are in fewer crashes, but more of them are fatal, and most of those killed were outside "
        "the truck. Per vehicle, buses and heavy trucks had the highest rates, a truck's "
        f"{truck_per_vehicle:.1f} times a car's, partly because it is driven {distance:.1f} times "
        "as far. The trucks' ratios were their highest of 2020–2025."
    ) in text
    trucks = fatal.loc["heavy_truck"]
    for column in ("ratio_per_100k_vehicles", "ratio_per_bn_km"):
        assert trucks.loc[~trucks.pooled.astype(bool), column].idxmax() == "2022"
    # The first section cites the figure that shows both rankings.
    ranking = page[page.index('id="ranking"') : page.index('id="frequency-severity"')]
    assert (
        "Per vehicle on the road, buses and heavy trucks had the highest rates of involvement in "
        "fatal crashes in 2022 (Figure 1). Over 2020–2025 heavy trucks' ratios to cars were lower "
        "than in 2022:"
    ) in components.html.unescape(_visible(ranking))
    # The heading says in words what the two parts of the rate give: crashes per kilometre for
    # motorcycles, deaths per crash for heavy trucks, each against cars.
    assert (
        "Per kilometre, motorcycles crash more often than cars; heavy trucks' crashes are more "
        "often fatal"
    ) in text
    fatal_share = summary.fatal_involvement / summary.injury_involvement
    share = fatal_share["heavy_truck"] / fatal_share["car"]
    injury = by_year[by_year.measure == "injury_involvement"].set_index(["group", "period"])
    over_the_years = (
        fatal.loc[("heavy_truck", "2020-2025"), "ratio_per_bn_km"]
        / injury.loc[("heavy_truck", "2020-2025"), "ratio_per_bn_km"]
    )
    crashes = to_cars("motorcycle", "injury_involvement_per_bn_km")
    assert crashes > fatal_share["motorcycle"] / fatal_share["car"] > 1 and share > over_the_years
    assert (
        f"Motorcycles were in {crashes:.1f} times as many injury crashes per kilometre as cars"
    ) in text
    assert (
        f"the share that were fatal was {share:.1f} times a car's in 2022 and "
        f"{over_the_years:.1f} times over 2020–2025: their excess is in how often a crash is fatal"
    ) in text


def test_vehicles_page_quotes_per_km_rates_for_all_roads_only(built: Path) -> None:
    text = (built / "vehicles.html").read_text(encoding="utf-8")
    summary = pd.read_csv(TABLES_DIR / "q6_summary_2022.csv").set_index("group")
    truck, bike = summary.loc["heavy_truck"], summary.loc["motorcycle"]
    # The weight class of a vehicle label never breaks across lines.
    assert "3,500\u00a0kg" in text and "3,500 kg" not in text
    # The occupant shares are computed, not typed.
    assert f"{bike.occupant_deaths_per_fatal_involvement:.2f} for a motorcycle" in text
    assert f"A figure of {truck.occupant_deaths_per_fatal_involvement:.2f}" in text
    # The table has all-roads rows only, and the intervals are said to cover chance in the counts
    # only: not the clustering of vehicles in one crash, nor the error of the kilometres.
    rates = pd.read_csv(TABLES_DIR / "q6_rates_2022.csv")
    assert "zone" not in rates.columns and rates.per_billion_km.notna().all()
    assert (
        "The 95% intervals cover only the variation of the crash counts and take the modelled "
        "kilometres as exact. A year's intervals of involvement treat each vehicle as independent, "
        "although several vehicles of one type can be in the same crash; those of occupant deaths "
        "allow for several deaths in one crash"
    ) in text
    # The registration mismatch is named on both sides, and the fleet is defined.
    assert "kilometres include Spanish vehicles' driving abroad" in text
    assert "the direction of the net effect is unknown" in text
    assert "in the previous ten years" in text
    # 2022 is the highest year of the yearbook tables, so its ratios are given beside the ratios
    # over all the years, each from the table by year and with its interval.
    by_year = pd.read_csv(TABLES_DIR / "q6_ratios_by_year.csv").astype({"period": str})
    span = by_year.loc[by_year.pooled, "period"].iloc[0]

    def ratio(group: str, measure: str, period: str) -> pd.Series:
        rows = by_year[(by_year.group == group) & (by_year.measure == measure)]
        return rows.set_index("period").loc[period]

    def interval(row: pd.Series) -> str:
        return f"95% interval {row.ratio_per_bn_km_low:.1f}–{row.ratio_per_bn_km_high:.1f}"

    pooled = ratio("heavy_truck", "fatal_involvement", span)
    assert (
        f"{pooled.ratio_per_100k_vehicles:.1f} times per vehicle and "
        f"{pooled.ratio_per_bn_km:.1f} times per kilometre ({interval(pooled)})"
    ) in text
    # The buses' rate in the table of occupant deaths rests on few crashes, one of which killed
    # seven: the note under it gives the counts, the interval that allows for them and the ratio
    # over all the years, after saying whose kilometres these are.
    killed = rates[rates.measure == "occupant_deaths"].set_index("group")
    buses, buses_pooled = killed.loc["bus"], ratio("bus", "occupant_deaths", span)
    assert buses[["count", "crashes_with_occupant_killed"]].tolist() == [13, 6]
    assert buses.most_killed_in_one_crash == 7
    assert (
        "The kilometres are those driven by the vehicles, however many people they carried, so "
        "these rates are not an occupant's risk per kilometre travelled. "
        "The buses' rate rests on 13 deaths in six crashes, seven of them in one, so its 95% "
        f"interval runs from {buses.per_billion_km_low:.1f} to {buses.per_billion_km_high:.1f}. "
        f"Over {span.replace('-', '–')} it was {buses_pooled.ratio_per_bn_km:.1f} times a car's "
        f"({interval(buses_pooled)}), so their order is not established."
    ) in text
    assert buses_pooled.ratio_per_bn_km_low < 1 < buses_pooled.ratio_per_bn_km_high
    # Occupant deaths: the ratio of the two rates is tested, not the overlap of their intervals.
    occupants = ratio("heavy_truck", "occupant_deaths", span)
    occupants_2022 = ratio("heavy_truck", "occupant_deaths", "2022")
    assert f"{occupants.ratio_per_bn_km:.1f} times a car's over" in text
    assert f"({interval(occupants)})" in text
    assert f"a ratio of {occupants_2022.ratio_per_bn_km:.1f} ({interval(occupants_2022)})" in text
    assert occupants_2022.ratio_per_bn_km_low < 1 < occupants_2022.ratio_per_bn_km_high
    assert occupants.ratio_per_bn_km_high < 1
    assert "about the same" not in text and "intervals overlap" not in text
    # So is the order of mopeds and buses: by the ratio of their rates and its interval.
    fatal = rates[rates.measure == "fatal_involvement"].set_index("group")
    moped, bus = fatal.loc["moped"], fatal.loc["bus"]
    order = (moped["count"] / moped.vehicle_km) / (bus["count"] / bus.vehicle_km)
    half = 1.959964 * np.sqrt(1 / moped["count"] + 1 / bus["count"])
    assert (
        f"the rate for mopeds is {order:.1f} times that for buses (95% interval "
        f"{order * np.exp(-half):.1f}–{order * np.exp(half):.1f}), so their order is not "
        "established"
    ) in text
    assert order * np.exp(-half) < 1
    # The methodology page defines the fleet, names both sides of the registration mismatch,
    # shows how old the mopeds are, and says how the years are compared.
    notes = (built / "data.html").read_text(encoding="utf-8")
    notes = notes[notes.index('id="vehicle-kilometres"') :]
    notes = notes[: notes.index("<h2")]
    assert "re-registration or fine on record in the previous ten years" in notes
    assert "since those kilometres include their driving abroad" in notes
    by_age = pd.read_csv(TABLES_DIR / "q6_km_by_age_2022.csv")
    mopeds = by_age[by_age.group == "moped"]
    old = mopeds.age_band.isin(["15-19 years", "20 years and over"])
    share = mopeds.n_vehicles[old].sum() / mopeds.n_vehicles.sum()
    assert f"{share * 100:.0f}% of the mopeds in it were 15 or more years old" in notes
    assert 'href="tables/q6_ratios_by_year.csv"' in notes
    assert "it compares crash counts across years, not DGT's kilometre estimates" in notes
    # The intervals over the years rest on a dispersion estimated from those years: Student's t.
    n_years = by_year.loc[~by_year.pooled, "period"].nunique()
    assert int(pooled.df) == n_years - 1 == 5
    assert (
        "estimated from the six years alone, on five degrees of freedom, so these intervals use "
        "Student's t on those degrees of freedom rather than the normal quantile"
    ) in notes
    # A year's occupant deaths carry a factor for the crashes that killed several, given here.
    factors = killed.dispersion
    assert f"{factors['bus']:.1f}" == "4.4" and f"{factors.drop('bus').max():.1f}" == "1.3"
    assert "crash over the deaths, 4.4 for buses in 2022 and at most 1.3 for the other types" in (
        notes
    )
    assert "A year's interval of involvement treats each vehicle as independent" in notes
    # How DGT counts quadricycles, with the report that lists them; which crash counts leave them
    # out is in test_vehicles.py.
    assert (
        "DGT counts light quadricycles with mopeds and heavy ones with motorcycles in the "
        "kilometres (the list of vehicles by type in its 2022 report and in its "
        f'<a href="{risk_trends.KM_REPORT_2023_URL}">2023 report</a>, Annex 1, p. 21); its crash '
        "tables list quadricycles apart, so the crash counts of these rates leave them out."
    ) in notes
    # No section of its own interprets the numbers after the evidence.
    assert "Interpretation" not in text


def test_vehicles_page_sets_each_year_on_its_own_kilometres(built: Path) -> None:
    """Each year DGT estimated the kilometres for is set on its own kilometres, marked by its
    exercise's method; only the year made by the first exercise's approach is set against it, by
    the ratio of the two ratios, and the others are shown on their own."""
    page = (built / "vehicles.html").read_text(encoding="utf-8")
    text = " ".join(components.html.unescape(re.sub(r"<[^>]+>", " ", page)).split())
    table = pd.read_csv(TABLES_DIR / "q6_ratios_by_exercise.csv")
    fatal = table[table.measure == "fatal_involvement"]
    bike = fatal[fatal.group == "motorcycle"].set_index("year")
    truck = fatal[fatal.group == "heavy_truck"].set_index("year")
    assert list(bike.index) == [2022, 2023, 2024, 2025]
    assert bike.same_approach_as_base.tolist() == [True, True, False, False]
    # The heading gives the lowest and the highest ratio of all four years, and every year's
    # interval lies far above one.
    lowest, highest = bike.ratio_per_bn_km.min(), bike.ratio_per_bn_km.max()
    assert (
        "<h2 id=\"own-kilometres\">On each year's own kilometres, motorcycles' rate was "
        f"{lowest:.0f} to {highest:.0f} times a car's</h2>"
    ) in page
    assert (bike.ratio_per_bn_km_low > 5).all()
    assert 'href="tables/q6_ratios_by_exercise.csv"' in page
    # The table marks each year by its exercise's method, with the ratios and their intervals.
    for year, row in bike.iterrows():
        method = str(row.method)
        assert method[:1].upper() + method[1:] in text
        low, high = row.ratio_per_bn_km_low, row.ratio_per_bn_km_high
        cell = f"{row.ratio_per_bn_km:.1f} ({low:.1f}–{high:.1f})"
        assert cell in text, year
    # The method column gives 2022 and 2023 the same words, for the approach both followed; the
    # table's note says that the 2023 exercise refitted the models and changed some variables, as
    # DGT's 2023 report does (p. 11, note 4), so the two years are not read as one unchanged model.
    assert bike.loc[2022, "method"] == bike.loc[2023, "method"]
    assert (
        "The 2022 and 2023 exercises followed one approach, the 2023 one with its models refitted "
        "and some variables changed; the 2024 and 2025 exercises used another method, the 2025 one "
        "with other variables in the model of every vehicle type but cars."
    ) in text
    # The exercises of 2024 and 2025 share a method, so neither is said to have one of its own.
    assert "each made by another method" not in text
    assert "followed one approach; the others" not in text
    # Only 2023 is set against 2022, as a change with its interval. The intervals allow for each
    # ratio's ordinary variation from year to year on the 2022 kilometres, and neither change can
    # be told apart from it: motorcycles -4% (-21% to +17%), heavy trucks -21% (-43% to +11%),
    # whose 2022 ratio was their highest of 2020-2025.
    then = bike.loc[2023]
    assert (
        "Neither ratio's change from 2022 to 2023 can be told apart from its ordinary variation "
        "from year to year. On the 2023 kilometres, motorcycles were in fatal crashes "
        f"{then.ratio_per_bn_km:.1f} times as often as cars (95% interval "
        f"{then.ratio_per_bn_km_low:.1f}–{then.ratio_per_bn_km_high:.1f}), a change of "
        f"{components._change(then.change_from_base, 0)} (95% interval "
        f"{components._change(then.change_from_base_low, 0)} to "
        f"{components._change(then.change_from_base_high, 0)})."
    ) in text
    trucks = truck.loc[2023]
    fixed = pd.read_csv(TABLES_DIR / "q6_ratios_by_year.csv").astype({"period": str})
    fixed = fixed[(fixed.group == "heavy_truck") & (fixed.measure == "fatal_involvement")]
    fixed = fixed.set_index("period").ratio_per_bn_km
    assert (
        f"Heavy trucks' ratio was {trucks.ratio_per_bn_km:.1f} (95% interval "
        f"{trucks.ratio_per_bn_km_low:.1f}–{trucks.ratio_per_bn_km_high:.1f}), a change of "
        f"{components._change(trucks.change_from_base, 0)} (95% interval "
        f"{components._change(trucks.change_from_base_low, 0)} to "
        f"{components._change(trucks.change_from_base_high, 0)}); it starts from their highest "
        "year, and the 2023 crashes alone, on the 2022 kilometres, give "
        f"{components._change(fixed['2023'] / fixed['2022'], 0)}."
    ) in text
    assert (
        "The intervals of the two changes allow for each ratio's variation over 2020–2025 on the "
        "2022 kilometres."
    ) in text
    for row in (then, trucks):
        assert row.change_from_base_low < 1 < row.change_from_base_high
    assert fixed.drop("2020-2025").idxmax() == "2022"
    assert "most of the difference is in the crash counts" not in text
    assert "cannot tell from chance" not in text
    # The exercises made by another method are shown, not compared.
    share = bike.vehicle_km / bike.car_vehicle_km
    shift = share / share[2022] - 1
    assert (
        f"The 2024 and 2025 exercises give motorcycles {components._fmt_pct(shift[2024], 0)} and "
        f"{components._fmt_pct(shift[2025], 0)} more kilometres per car kilometre than the 2022 "
        "exercise does"
    ) in text
    assert (
        "The difference mixes any change in travel with DGT's change of method, so these ratios "
        "are not compared with 2022's or with each other"
    ) in text
    assert bike.loc[[2024, 2025], "change_from_base"].isna().all()
    # The limitation says whose kilometres the page uses: the first exercise's but in this table.
    assert (
        "The kilometres are DGT's modelled estimates for its circulating fleet, those for 2022 "
        "except in the table of each year on its own kilometres"
    ) in text
    # The section names the one year set against 2022; the table's note, pinned above, says that
    # its exercise changed the models.
    assert (
        "Only the 2023 exercise followed the approach of the 2022 one (kilometre estimates), so "
        "2023 is the only year set against 2022."
    ) in components.html.unescape(_visible(page))


def test_vehicles_page_cites_the_fuel_price_study_as_context_only(built: Path) -> None:
    page = (built / "vehicles.html").read_text(encoding="utf-8")
    text = " ".join(components.html.unescape(re.sub(r"<[^>]+>", " ", page)).split())
    ranking = page[page.index('id="ranking"') : page.index('id="frequency-severity"')]
    # Beside the motorcycle comparison across years, with a link to the paper; what the paper
    # finds is about crash counts, and the shift of travel is not established by it.
    assert (
        '<a href="https://doi.org/10.1016/j.aap.2026.108895">Moreno-González and Labeaga, 2027</a>'
    ) in ranking
    assert (
        "A study of Spain's provinces found higher fuel prices going with fewer car crashes and "
        "more motorcycle crashes, consistent with, though not proof of, a shift of travel between "
        "the two (Moreno-González and Labeaga, 2027), so a change in motorcycles' ratio to cars "
        "from one year to the next can reflect the mix of travel as well as risk."
    ) in components.html.unescape(_visible(ranking))
    # No figure is taken from it: its elasticities appear nowhere on the page.
    for figure in ("0.25", "0.68", "elasticit"):
        assert figure not in text


def _visible(html_text: str) -> str:
    """A page's text with its tags taken out and its spaces collapsed."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html_text))


# The pages that name rates per resident or per licence holder and print none: the downloads page
# describes their columns, and the sources page says what each source is used for. The methodology
# page is held to the clauses like the pages of the analyses: it defines both rates, and its notes
# give ratios of rates per licence holder.
NAMES_THE_RATES = {"downloads", "sources"}


def test_every_page_with_a_rate_per_resident_or_licence_holder_says_whom_it_counts(
    built: Path,
) -> None:
    """Rule 4 of the data contract: visitors are hurt on Spain's roads and are not among its
    residents, and drivers with a foreign licence or none are in the crash counts and not among
    the licence holders. The methodology page says that the page of each analysis says so."""
    rate = {
        "resident": re.compile(r"(?<!kilometres )per (?:[\d,]+ residents|resident)\b", re.I),
        "licence": re.compile(
            r"per (?:[\d,]+ |million )?(?:car-)?licen[cs]e(?:s| holders?)?\b", re.I
        ),
    }
    clause = {
        "resident": re.compile(r"\bvisitors\b"),
        "licence": re.compile(r"\bforeign licence or none\b"),
    }
    printed: dict[str, set[str]] = {kind: set() for kind in rate}
    for page in sorted(built.glob("*.html")):
        text = page.read_text(encoding="utf-8")
        main = _visible(text[text.index("<main") : text.index("</main>")])
        for kind, wording in rate.items():
            if wording.search(main) and page.stem not in NAMES_THE_RATES:
                printed[kind].add(page.stem)
                assert clause[kind].search(main), (page.stem, wording.search(main))
    assert printed == {
        "resident": {"catalonia", "data", "long-run"},
        "licence": {"data", "driver-risk", "drivers"},
    }
    rates = _visible((built / "data.html").read_text(encoding="utf-8"))
    assert (
        "Some rates do not fully meet the rule, and the page of each analysis says so: rates per "
        "resident count visitors' deaths, rates per licence holder count drivers with a foreign "
        "licence or none, rates by vehicle type count foreign vehicles" in rates
    )
    assert (
        "The drivers counted per licence holder include those with a foreign licence or none, who "
        "are not among the licence holders."
        in _visible((built / "driver-risk.html").read_text(encoding="utf-8"))
    )


# Words that can follow "per 100,000" without saying of what.
NO_UNIT = frozenset(
    "a after against among and are as at but by during for from in into is of on or over since "
    "than that the to was were when where while with within without".split()
)


def _rates_without_a_unit(text: str) -> list[str]:
    """The rates of a text per a round number of nothing named, as “per 100,000 in 2022” is."""
    rates = re.finditer(
        r"\bper\s(?:[\d,]*\d|hundred|thousand|million|billion)(?:\s(?:thousand|million|billion))?\b"
        r"(?:\s([^\W\d]\w*))?",
        text,
    )
    return [rate.group() for rate in rates if (rate[1] or "").lower() in NO_UNIT | {""}]


def test_every_rate_names_its_denominator(built: Path) -> None:
    """The README and the methods document say that every rate does. A rate per a round number says
    of what, on the pages, in their figures and the tools' data, in the findings and in the
    documents. The crash explorer's script is left out: its table heads a column “Fatal per 100”
    beside the injury crashes, under a chart whose axis names them."""
    drawn = [*built.glob("*.html"), *(built / "figures").rglob("*.svg")]
    written = [PROJECT_ROOT / "README.md", *PROJECT_ROOT.glob("[!.]*/*.md")]
    texts = {path: components.html.unescape(_visible(path.read_text("utf-8"))) for path in drawn}
    for path in [*(built / "tools").glob("*.json"), *written]:
        texts[path] = " ".join(path.read_text(encoding="utf-8").split())
    for document in ("README.md", "docs/methodology.md"):
        assert "Every rate names its denominator" in texts[PROJECT_ROOT / document], document
    for path, text in texts.items():
        assert not _rates_without_a_unit(text), path
    # The rule itself, on the sentence of the findings that broke it.
    assert _rates_without_a_unit("Vehicles in fatal crashes per 100,000 in 2022: buses 73.0")
    assert not _rates_without_a_unit("Vehicles in fatal crashes per 100,000 vehicles in 2022")


def test_no_interval_is_said_to_include_or_exclude_no_change(built: Path) -> None:
    """An interval that "includes no change" can be read as one that holds no change at all, the
    opposite of what is meant. The pages, with their figures, and the documents say which value it
    includes: zero, or one for a ratio."""
    ambiguous = re.compile(r"\b(?:in|ex)clud(?:es?|ed|ing) no change\b")
    drawn = [*built.glob("*.html"), *(built / "figures").rglob("*.svg")]
    texts = {path: components.html.unescape(_visible(path.read_text("utf-8"))) for path in drawn}
    for path in [PROJECT_ROOT / "README.md", *PROJECT_ROOT.glob("[!.]*/*.md")]:
        texts[path] = " ".join(path.read_text(encoding="utf-8").split())
    assert not [path for path, text in texts.items() if ambiguous.search(text)]
    assert ambiguous.search("and each interval includes no change.")


def test_the_pages_say_how_dgt_estimated_the_later_deaths_until_it_counted_them(
    built: Path,
) -> None:
    """The deaths between 24 hours and 30 days after a crash were a percentage of the people
    admitted to hospital, not of the deaths within 24 hours, and DGT revised the percentages
    twice. The years come from :mod:`dgt_stats.risk_trends`, which tests/test_risk_trends.py holds
    to the archived series."""
    first, counted = risk_trends.FIRST_YEAR, risk_trends.DEATHS_30D_COUNTED_FROM
    revised = " and ".join(str(year) for year in risk_trends.DEATHS_30D_FACTORS_REVISED)
    method = (
        f"For {first} to {counted - 1}, DGT estimated the deaths between 24 hours and 30 days "
        "after the crash as percentages of the people admitted to hospital, by zone and road user, "
        f"taken from follow-up studies of samples of them and revised in {revised}; since "
        f"{counted} it has counted them"
    )
    pages = {
        slug: _visible((built / f"{slug}.html").read_text(encoding="utf-8"))
        for slug in ("long-run", "policy", "data")
    }
    assert (
        f"{method}. Refitted on deaths within 24 hours, which the police count directly "
        "throughout, the trends turn in the same years."
    ) in pages["long-run"]
    assert f"{method} from the mortality records." in pages["data"]
    # Every month of the points licence's window rests on the estimates, which its page says and
    # its notes repeat.
    licence = policy.INTERVENTIONS["points_licence"]
    assert first <= licence.pre_start.year and licence.post_end.year < counted
    assert (
        f"In every month of the window, {licence.pre_start:%B %Y} to {licence.post_end:%B %Y}, "
        "DGT, Spain's traffic authority, estimated the deaths after the first 24 hours from the "
        f"people admitted to hospital; it has counted them only since {counted}."
    ) in pages["policy"]
    assert (
        "DGT estimated the deaths after the first 24 hours from the people admitted to hospital "
        f"until {counted - 1}, and every month of the fitted window rests on those estimates."
    ) in pages["data"]
    for page in sorted(built.glob("*.html")):
        assert "correction factor" not in page.read_text(encoding="utf-8"), page.name


def test_the_split_of_a_death_rate_does_not_say_that_every_death_was_counted(built: Path) -> None:
    """The death rate is the firmer measure because the count of deaths does not depend on how
    many slight injuries are recorded, not because every death was counted: until 2010 DGT
    estimated the deaths after the first 24 hours."""
    text = (built / "data.html").read_text(encoding="utf-8")
    start = text.index("<h3>How often crashes happen and how deadly they are</h3>")
    paragraph = _visible(text[start : text.index("</p>", start)].split("</h3>")[1])
    assert (
        "The count of deaths does not depend on that recording, so the death rate is the firmer "
        "measure and its split the more fragile reading, though until "
        f"{risk_trends.DEATHS_30D_COUNTED_FROM - 1} DGT estimated the deaths after the first 24 "
        "hours." in paragraph
    )
    assert len(paragraph.split()) <= 100
    assert "counted completely" not in _visible(text)


def test_since_2019_says_how_far_each_denominator_moved(built: Path) -> None:
    # Deaths fell per resident because the population grew more than they did, and rose per tonne
    # of fuel because fuel sold grew less: each change read from the annual panel.
    text = (built / "long-run.html").read_text(encoding="utf-8")
    since = text[text.index('id="since-2019"') :]
    since = _visible(since[: since.index("<h2", 1)])
    panel = pd.read_csv(TABLES_DIR / "risk_annual_panel.csv").set_index("year")
    last = int(panel.deaths_30d.dropna().index.max())
    residents = float(panel.loc[last, "residents"] / panel.loc[2019, "residents"]) - 1
    fuel = float(panel.loc[last, "road_fuel_tonnes"] / panel.loc[2019, "road_fuel_tonnes"]) - 1
    deaths = float(panel.loc[last, "deaths_30d"] / panel.loc[2019, "deaths_30d"]) - 1
    assert residents > deaths > fuel > 0
    assert (
        f"because the population grew {components._fmt_pct(residents)}, more than deaths, and "
        f"road fuel sold grew {components._fmt_pct(fuel)}, less than deaths" in since
    )
    assert "fuel sales fell" not in since
    # The growth in measured kilometres per tonne since 2019 is given to the last year and to the
    # year before it, both on partly estimated kilometres, each faster than the drift that would bring
    # the admissions rise per tonne within ordinary variation.
    per_tonne = pd.read_csv(TABLES_DIR / "longrun_km_panel.csv").set_index("year").km_per_tonne
    km_last = int(per_tonne.index.max())

    def growth(end: int) -> float:
        return float(per_tonne[end] / per_tonne[2019]) ** (1 / (end - 2019)) - 1

    assert km_last == last
    # The two print alike, so the page gives the figure once (test_site_guards.py has the other
    # case).
    assert components._fmt_pct(growth(km_last - 1)) == components._fmt_pct(growth(km_last))
    assert (
        "kilometres per tonne of fuel hardly changed over 2013–2019. From 2019 they grew "
        f"{components._fmt_pct(growth(km_last))} a year, both to {km_last - 1} and to {km_last}, "
        "on kilometres that are partly estimated in both years."
    ) in since
    # The rise the comparison would find four times in five is printed to the decimal that holds
    # that power: at the whole number below it the power is short of it.
    scatter = pd.read_csv(TABLES_DIR / "risk_dispersion.csv").set_index("outcome")
    deaths_row = pd.read_csv(TABLES_DIR / "risk_index.csv")
    deaths_row = deaths_row[
        (deaths_row.year == last)
        & (deaths_row.outcome == "deaths_30d")
        & (deaths_row.denominator == "count")
    ].iloc[0]
    df, quantile = scatter.loc["deaths_30d", ["df_resid", "t_quantile"]]
    error = np.log(deaths_row.ratio_high_yty / deaths_row.ratio_to_base) / quantile

    def power(rise: float) -> float:
        shift = np.log1p(rise) / error
        return stats.nct.sf(quantile, df, shift) + stats.nct.cdf(-quantile, df, shift)

    printed = re.search(r"a real rise of ([\d.]+)% would be found four times in five", since)
    rise = float(printed.group(1)) / 100
    assert power(rise) == pytest.approx(0.8, abs=0.005)
    assert power(round(rise, 2)) < 0.79
    index = pd.read_csv(TABLES_DIR / "risk_index.csv")
    hosp = index[
        (index.year == last)
        & (index.outcome == "hospitalised_30d")
        & (index.denominator == "road_fuel")
    ]
    threshold = float(hosp.ratio_low_yty.iloc[0]) ** (1 / (last - 2019)) - 1
    assert 0 < threshold < min(growth(km_last), growth(km_last - 1))


def test_an_ordinary_year_is_read_from_each_counts_own_scatter(built: Path) -> None:
    """Admissions and injury crashes vary around their trend more than chance allows; for deaths
    the interval of the estimate includes chance alone, and no page says that they do too. The
    intervals of the changes since 2019 are wider than chance alone would make them, and the notes
    say how."""
    table = pd.read_csv(TABLES_DIR / "risk_dispersion.csv").set_index("outcome")
    deaths, people = table.loc["deaths_30d"], table.loc["hospitalised_30d"]
    assert deaths.dispersion_low < 1 < deaths.dispersion
    assert table.loc[["hospitalised_30d", "crashes"], "dispersion_low"].min() > 1
    text = (built / "long-run.html").read_text(encoding="utf-8")
    since = _visible(_section(text, "since-2019"))
    assert (
        f"The variance of admissions was {people.dispersion:.1f} times what chance alone gives "
        f"(95% interval {people.dispersion_low:.1f}–{people.dispersion_high:.1f}). That of deaths "
        f"is an estimated {deaths.dispersion:.1f} times, but the interval of that estimate "
        f"({deaths.dispersion_low:.1f}–{deaths.dispersion_high:.1f}) includes chance alone."
    ) in since
    assert (
        "The table's intervals allow for each count's scatter and for how roughly seven years "
        "measure it, so they are wider than chance alone would make them (technical notes); they "
        "treat every denominator as exact."
    ) in since
    data = (built / "data.html").read_text(encoding="utf-8")
    assert (
        f"The intervals of the changes from 2019 to {int(risk_trends.annual_panel().year.max())} "
        "multiply the Poisson variance of each count by its scatter factor over 2013–2019, never "
        "taken below 1, and use Student's t with the trend fit's five residual degrees of freedom"
    ) in _visible(_section(data, "long-run-method"))
    assert set(table.df_resid) == {5}
    index = pd.read_csv(TABLES_DIR / "risk_index.csv")
    changes = index[index.year > 2019]
    assert (changes.ratio_low_yty < changes.ratio_poisson_low).all()
    assert (changes.ratio_high_yty > changes.ratio_poisson_high).all()
    assert (
        "The variance of deaths is an estimated "
        f"{deaths.dispersion:.1f} times what chance alone gives, but the 95% interval of that "
        f"estimate ({deaths.dispersion_low:.1f}–{deaths.dispersion_high:.1f}) includes chance "
        "alone. Changes against 2019 are read against intervals widened for each count's own "
        "scatter (Long-run trends)."
    ) in _visible(_section(data, "rates"))
    # The rise in admissions has a heading of its own, with the change in the table above it.
    row = index[
        (index.year == index.year.max())
        & (index.outcome == "hospitalised_30d")
        & (index.denominator == "road_fuel")
    ].iloc[0]
    heading = (
        "<h3>More people were admitted to hospital: "
        f"{components._fmt_pct(row.ratio_to_base - 1)} more per tonne of fuel than in 2019</h3>"
    )
    assert text.count(heading) == 1
    assert text.index(heading) < text.index("People admitted to hospital after a crash rose")


def test_since_2019_says_what_a_step_in_one_citys_records_does_to_the_admissions(
    built: Path,
) -> None:
    # In 2019 the people admitted per crash in Madrid city's records drop by more than a third
    # while its crashes hold. The page sets the trend and the variation as published beside those
    # of the admissions had the city kept its rate of 2018, both recomputed here.
    import statsmodels.api as sm

    long_run_page = (built / "long-run.html").read_text(encoding="utf-8")
    since = _visible(_section(long_run_page, "since-2019"))
    table = pd.read_csv(TABLES_DIR / "dgt_audit_town_admissions.csv")
    madrid = table[table.name.eq("Madrid")].set_index("year")
    assert madrid.crashes[2019] > 0.95 * madrid.crashes[2018]
    kept = madrid.admitted[2018] * madrid.crashes[2019] / madrid.crashes[2018]
    fall = 1 - madrid.admitted[2019] / kept
    panel = pd.read_csv(TABLES_DIR / "risk_annual_panel.csv").set_index("year")
    people = panel.hospitalised_30d
    published = people.loc[2013:2019].astype(float)
    without = published.copy()
    without[2019] += kept - madrid.admitted[2019]

    def trend(counts: pd.Series) -> tuple[float, float]:
        """The yearly change of a log-linear Poisson trend and the variance over chance's."""
        design = sm.add_constant(counts.index.to_numpy(dtype=float) - 2016)
        fit = sm.GLM(counts.to_numpy(), design, family=sm.families.Poisson()).fit()
        return float(np.exp(fit.params[1]) - 1), float(fit.pearson_chi2 / fit.df_resid)

    (change, spread), (change_without, spread_without) = trend(published), trend(without)
    assert change < change_without < 0 and spread_without < spread
    dispersion = pd.read_csv(TABLES_DIR / "risk_dispersion.csv").set_index("outcome")
    assert spread == pytest.approx(dispersion.loc["hospitalised_30d", "dispersion"], rel=1e-4)
    pct, last = components._fmt_pct, int(people.dropna().index.max())
    per_resident = (people[last] / panel.residents[last]) / (people[2019] / panel.residents[2019])
    half = stats.t.ppf(0.975, 5) * np.sqrt(spread_without * (1 / people[last] + 1 / people[2019]))
    low, high = per_resident * np.exp(-half), per_resident * np.exp(half)
    assert 1 <= low < 1.01
    assert (
        "Part of the fall over 2013–2019 is in how the records were made. In 2019 the people "
        "admitted per crash in Madrid city's records drop by "
        f"{pct(fall, 0)}, while the number of crashes holds "
        "(coding breaks); had the city kept its rate of 2018, Spain's admissions would have fallen "
        f"by {pct(-change_without)} a year rather than {pct(-change)}. The step widens an ordinary "
        f"year's variation too: without it the variance is {spread_without:.1f} times what chance "
        f"alone gives rather than {spread:.1f}, and the rise per resident since 2019 is at the "
        f"edge of ordinary variation (95% interval {components._change(low)} to "
        f"{components._change(high)})."
    ) in since
    # The municipalities the records hardly cover in either year, and the rise without them.
    towns = pd.read_csv(TABLES_DIR / "dgt_audit_town_coverage.csv")
    towns = towns[towns.year.isin((2019, last))]
    part = towns[towns.municipality.isin(towns.municipality[towns.low_year])]
    admitted = part.groupby("year").admitted.sum()
    rest = people.loc[[2019, last]] - admitted
    fuel = panel.road_fuel_tonnes
    ratio = rest[last] / rest[2019] / (fuel[last] / fuel[2019])
    half = stats.t.ppf(0.975, 5) * np.sqrt(spread * (1 / rest).sum())
    low, high = ratio * np.exp(-half), ratio * np.exp(half)
    assert 1 < low and part.municipality.nunique() == 13
    assert (
        f"The records also hold only part of some towns' crashes, in 2019 or in {last} (coding "
        "breaks). In the 13 municipalities concerned, the people admitted after crashes in towns "
        f"go from {admitted[2019]} to {admitted[last]}. Without them, admissions per tonne rose "
        f"{pct(ratio - 1)} (95% interval of the change {components._change(low)} to "
        f"{components._change(high)})."
    ) in since
    # The published figures keep the records as they are.
    index = pd.read_csv(TABLES_DIR / "risk_index.csv").set_index(["year", "outcome", "denominator"])
    row = index.loc[(last, "hospitalised_30d", "residents")]
    assert row.ratio_low_yty < 1 < row.ratio_to_base
    assert 'href="tables/dgt_audit_town_admissions.csv"' in long_run_page


def test_the_coverage_shift_is_read_by_road_name_and_holds_without_catalonia(
    built: Path,
) -> None:
    coverage = pd.read_csv(TABLES_DIR / "longrun_km_coverage.csv").set_index("year")
    last, fit_end = int(coverage.index.max()), 2019

    def shift(column: str) -> float:
        share = coverage[column]
        return (1 - float(share.loc[last])) / (1 - float(share.loc[fit_end])) - 1

    national_shift, rest_shift = shift("outside_share"), shift("outside_share_rest")
    assert abs(national_shift - rest_shift) < long_run.COVERAGE_TOLERANCE
    page = _visible((built / "long-run.html").read_text(encoding="utf-8"))
    assert (
        f"would move the {last} comparison {components._fmt_pct(abs(national_shift))} lower, "
        "still inside the range" in page
    )
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="long-run-method"') :]
    notes = _visible(notes[: notes.index("<h2", 1)])
    assert f"the shift is {components._fmt_pct(abs(rest_shift))}, within one percentage point" in (
        notes
    )
    # The records' placeholders are for the crash's circumstances, not the road: most of them name
    # no road, and the others a numbered one.
    placeholders = int(coverage.deaths_placeholder.sum())
    counts = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").set_index("year")
    unnamed = int(counts.placeholder_deaths_interurban_unnamed.sum())
    assert (
        counts.placeholder_deaths_interurban.reindex(coverage.index)
        .eq(coverage.deaths_placeholder)
        .all()
    )
    assert placeholders / 2 < unnamed < placeholders
    assert (
        f"leave out the {placeholders} deaths recorded in {last} with placeholders for the "
        f"crash's circumstances, {long_run.WORDS[unnamed]} of them naming no road" in notes
    )
    assert "placeholders for the road" not in notes
    # The Catalan deaths it counts outside the networks on roads the records do not name: were they
    # on numbered roads, the share would be lower and the comparison would move the other way,
    # still inside the trend's range.
    outside_unnamed = int(counts.loc[last, "catalan_deaths_outside_unnamed"])
    assert outside_unnamed == int(counts.loc[last, "catalan_deaths_outside"]) > 0
    covered = coverage.loc[last]
    bound = float(covered.deaths_outside - outside_unnamed) / float(
        covered.deaths_outside + covered.deaths_counted_network
    )
    bound_shift = (1 - bound) / (1 - float(coverage.outside_share.loc[fit_end])) - 1
    assert bound_shift > 0 > national_shift
    # The page gives the bound beside the study's reading, as the notes do.
    assert (
        f"In {last} all {outside_unnamed} Catalan deaths among them are on roads the records do "
        "not name; were those all numbered roads, the comparison would move "
        f"{components._fmt_pct(bound_shift)} higher, also inside the range." in page
    )
    assert (
        f"In {last} all {outside_unnamed} Catalan deaths the share counts outside the networks are "
        "on roads the records do not name: were they all on numbered roads, the share would be "
        f"{components._fmt_pct(bound)} rather than "
        f"{components._fmt_pct(float(coverage.outside_share.loc[last]))}, and counting only deaths "
        f"on the measured roads would move the comparison {components._fmt_pct(bound_shift)} "
        f"higher rather than {components._fmt_pct(abs(national_shift))} lower, still inside the "
        "trend's range." in notes
    )
    # The road types read the rondes coded as urban as interurban and say what no rule can mend:
    # the crashes on urban crossings the latest records may code as interurban.
    assert (
        f"that the {last} records name and code as urban as interurban, as the other years code "
        "nearly all of them; inside the city" in notes
    )
    assert (
        "no rule can tell which of the crashes they code as interurban were on one, so that "
        "year's conventional roads may include some" in notes
    )
    assert "many Catalan crashes on urban crossings" not in notes


def test_the_checks_name_the_files_checked_against_one_another(built: Path) -> None:
    from dgt_stats import dgt_places, validate

    validation = pd.read_csv(TABLES_DIR / "validation.csv")
    users = validation[validation.check == "series_road_users"]
    noted = sorted(
        {int(y) for y in users.year[users.note.fillna("").str.contains(validate.LEFT_OUT_NOTE)]}
    )
    assert noted == sorted({int(y) for y in users.year[users.expected != users.actual]})
    consistency = validation.check.isin(validate.CONSISTENCY_CHECKS)
    data = (built / "data.html").read_text(encoding="utf-8")
    checks = data[data.index('id="checks"') :]
    checks = _visible(checks[: checks.index("<h2", 1)])
    assert (
        f"{components._fmt_int((~consistency).sum())} checks compare DGT's crash records, "
        "yearbook tables and driver census with totals and codes that DGT publishes, and another "
        f"{components._fmt_int(consistency.sum())} ask whether the yearbook series adds up and "
        "the kilometre releases repeat one another. Every check passes." in checks
    )
    # Of the first group, some set one DGT table of drivers beside another.
    drivers = validation[validation.check.isin(validate.DRIVER_TABLE_CHECKS)]
    assert set(drivers.check) == {
        "driver_deaths",
        "table_6_1_drivers",
        "census_age",
        "census_2025",
    }
    assert (
        f"The other {len(drivers)} of the first group compare DGT's tables of drivers with one "
        "another: the yearly tables' driver deaths with the yearbook series, the totals of table "
        "6.1 with each other and with table 4.2, and the driver census's files with its published "
        "tables." in checks
    )
    # Whether every check passes is said first, and each paragraph after it has one subject; the
    # page does not say what stops its own build here, which the section on reproducing it does.
    first = checks.index("Every check passes.")
    assert first < checks.index("All but ") < checks.index("On the crash records the checks")
    assert "this page's statements stop the build" not in checks
    # The checks that do not find the two figures equal, with how far apart they are at most.
    apart = validation[~consistency & (validation.expected != validation.actual)]
    share = (apart.actual / apart.expected - 1).abs().groupby(apart.check).max()
    assert share.round(4).to_dict() == {
        "census_age": 0.0076,
        "table_2_3_vehicles": 0.0004,
        "table_6_1_drivers": 0.0108,
    }
    assert (
        f"All but {len(apart)} of the first group are exact; those {len(apart)} are within a "
        "set tolerance: the driver census by age in 2023 and 2025 (at most 0.8% apart in a band, "
        "totals equal), the drivers in table 6.1 (1.1%) and the vehicles involved in 2023 and "
        "2024 (0.04%)." in checks
    )
    # Every code is in DGT's dictionary but the one the study admits as undocumented, which the
    # coding breaks list.
    assert (
        "the checks confirm that every code is in DGT's dictionary, except the island code 0, "
        "which the study admits as undocumented" in checks
    )
    # Table 5's vehicle-kilometres are checked in the years whose own release the study holds.
    held = set(validation.year[validation.check == "km_table_5_release"].astype(int))
    exercises = set(pd.read_csv(TABLES_DIR / "risk_km_crosscheck.csv").year)
    assert exercises - held == {2023}
    assert (
        "The study holds no release of DGT's 2023 estimates, so that year's vehicle-kilometres "
        "rest on the 2025 release alone." in checks
    )
    assert "reconciliation checks" not in checks
    # Every coding break listed is classed once: found by a rule whose expected province-years stop
    # the build (one named for each rule of dgt_coding.detector_checks), by another rule read on
    # every region, town and year or by the scan of every code, by no rule, or, for the owner codes
    # set by the outcome or the year, by the rule for the State's roads only where it finds them.
    # The list's own introduction links this part of the section.
    assert 'href="#checks-coding"' in data[: data.index('id="checks"')]
    assert "Rules find some coding breaks and miss others" in checks
    assert (
        "Rules read on every province and year of the crash records find the junction flag the "
        "wrong way round, urban streets "
        "coded “other”, pedestrians struck counted among the vehicles, roads named A-, AP- or N- "
        "coded off the measured networks, a region's "
        "one-year recoding of its numbered roads' owner, the records with placeholders for a "
        "crash's circumstances, the visibility code for “other restrictions” given in place of "
        "“unknown”, the island code 0 outside the island provinces, Barcelona's rondes coded as "
        "urban roads and the Catalan crashes on numbered roads coded as on urban crossings "
        "(detectors by province and year). The build of this site stops where a year of records "
        "breaks the pattern such a rule is expected to find." in checks
    )
    # The rules named are those of the detectors' expected province-years: each claim of
    # dgt_coding.detector_checks holds the words of one of them, and each is held by one.
    from dgt_stats.site import data as data_page

    claims = dgt_coding.detector_checks(
        pd.read_csv(TABLES_DIR / "dgt_audit_detectors.csv"),
        pd.read_csv(TABLES_DIR / "dgt_audit_junction_coding.csv"),
        pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv"),
    )
    words = list(data_page.BUILD_STOPPING_RULES.values())
    assert all(claims.values())
    assert all(sum(w in claim for w in words) == 1 for claim in claims)
    assert all(any(w in claim for claim in claims) for w in words)
    # The other rules, and the scan with its thresholds, which is not said to find every change.
    assert (
        "Other rules, read on every region, town and year, find the towns whose crashes the "
        "records cover in some years only, the steps in the people admitted to hospital, the moves "
        "between road groups, the fog and strong-wind fields coded another way, the jumps in "
        "single cities' junction shares, the city-years with crashes at hour 0 in daylight or with "
        "fields filled in according to the outcome, and the Basque fall in crashes in towns. A "
        "scan of every code lists each jump of at least "
        f"{100 * dgt_places.JUMP_SHARE:.0f} points and {dgt_places.JUMP_CRASHES} crashes in its "
        "share of a province's or a municipality's crashes." in checks
    )
    assert (
        "No rule finds the Catalan records' narrower junction definition of 2021, the rise in 2025 "
        "in their crashes on roads they do not name, or the overturn code they give falls; the "
        "crash types that Barcelona city's and Madrid city's records code their own way, or the "
        "Basque records' changes in the codes for falls, obstacles, run-offs and overturns; "
        "Barcelona city's lighting codes; the urban-motorway zone in Madrid city's records; or the "
        "road types, road surface and lighting in the Servei Català de Trànsit's own file."
        in checks
    )
    # A change named as found by no rule is in none of their tables: the narrower junction
    # definition, the two cities' crash types, the lighting codes and the urban-motorway zone, and
    # the Catalan and Basque records' crash types (whose "other" the scan does list).
    jumps = pd.read_csv(TABLES_DIR / "dgt_audit_code_jumps.csv")
    for city, field, codes_moved in (
        ("Barcelona", "TIPO_ACCIDENTE", {"9", "19", "20"}),
        ("Madrid", "TIPO_ACCIDENTE", {"1", "3"}),
        ("Barcelona", "CONDICION_ILUMINACION", {"4", "5"}),
        ("Madrid", "ZONA_AGRUPADA", {"4"}),
    ):
        found = jumps[jumps.name.eq(city) & jumps.field.eq(field)]
        assert not codes_moved & set(found.code.astype(str)), (city, field)
    types = (
        jumps[jumps.field.eq("TIPO_ACCIDENTE")]
        .groupby("community")
        .code.agg(lambda codes: set(codes.astype(str)))
    )
    assert "Catalonia" not in types.index
    assert "20" in types["Basque Country"]
    assert not {"6", "9", "10", *map(str, range(11, 20))} & types["Basque Country"]
    # The rules that did not exist before this list named their changes are named with them.
    for once_unfound in ("dual-carriageway code until 2020", "jump in 2020", "missing values that"):
        assert once_unfound not in checks
    assert (
        "The rule for the State's roads finds only some of the owner codes that the Catalan "
        "records set by the outcome and the Basque records change from year to year: those that "
        "leave most crashes on roads named A-, AP- or N- off the measured networks, in the four "
        "Catalan provinces in 2025, and in Gipuzkoa from 2021 and Bizkaia from 2022, whose N- "
        "roads are coded to another body." in checks
    )
    # Below its factor the rule for a region's one-year owner recode leaves smaller rises
    # unflagged, which the source register describes: the largest of the latest year and of the
    # years before it, relative to the most of the years before, are named.
    rises = dgt_coding.owner_code_rises(pd.read_csv(TABLES_DIR / "dgt_audit_detectors.csv"))
    unflagged = rises[rises.ratio <= dgt_coding.OWNER_RECODE_FACTOR]
    latest = unflagged[unflagged.year == 2025].sort_values("ratio").iloc[-1]
    earlier = unflagged[unflagged.year < 2025].sort_values("ratio").iloc[-1]
    assert (latest.community, latest.coded_off, latest.before_max) == ("Murcia", 93, 47)
    assert (earlier.community, earlier.year, earlier.coded_off) == ("Extremadura", 2019, 23)
    assert (
        "The rule for a region's one-year owner recode leaves smaller rises unflagged. Relative "
        "to the three years before, the largest of 2025 is in Murcia's records, which code 93 of "
        "their 781 interurban crashes on numbered roads off the measured networks against at most "
        "47 a year before. The largest earlier one is in Extremadura's of 2019, 23 against at "
        "most 9 (source register)." in checks
    )
    assert "as each item says" not in checks and "find most of the coding breaks" not in checks
    assert f"add up to the total in every year but {' and '.join(map(str, noted))}" in checks
    assert "Table 6 of DGT's 2025 kilometre release repeats the 2024 release's" in checks
    findings = (PROJECT_ROOT / "docs" / "FINDINGS.md").read_text(encoding="utf-8")
    findings = re.sub(r"\s+", " ", findings)
    first, second = (
        f"{int(part.year.min())}–{int(part.year.max())}"
        for part in (validation[~consistency], validation[consistency])
    )
    assert (
        f"All {components._fmt_int((~consistency).sum())} checks against totals and codes DGT "
        f"publishes ({first}) pass, {len(apart)} to within 1.1% and the rest exactly, and so do "
        f"all {components._fmt_int(consistency.sum())} ({second}) that its yearbook series adds "
        f"up (but for some cyclists from {noted[0]}) and its kilometre releases repeat one "
        "another." in findings
    )


def test_the_sources_page_says_how_the_crash_records_match_dgt_s_totals(built: Path) -> None:
    """Crashes, victims and deaths are equal in every check; the vehicles involved fall short of
    DGT's table in two years, so the page does not say that every total matches."""
    from dgt_stats import validate

    validation = pd.read_csv(TABLES_DIR / "validation.csv")
    totals = validation[validation.check.isin(validate.CRASH_TOTAL_CHECKS)]
    assert set(totals.check) == set(validate.CRASH_TOTAL_CHECKS)
    assert (totals.expected == totals.actual).all()
    vehicles = validation[validation.check == "table_2_3_vehicles"].set_index("year")
    short = (vehicles.expected - vehicles.actual)[vehicles.expected != vehicles.actual]
    assert short.to_dict() == {2023: 48, 2024: 66}
    page = _visible((built / "sources.html").read_text(encoding="utf-8"))
    assert (
        "DGT's national crash file matches DGT's published crashes, victims and deaths exactly, "
        "and its published vehicles involved to within 0.04% (48 short in 2023 and 66 in 2024; "
        "checks on the data), which makes it the source for national counts and trends." in page
    )
    assert "every published total" not in page


def test_the_2025_changes_list_the_owner_zone_and_crossing_breaks(built: Path) -> None:
    from dgt_stats import dgt_places
    from dgt_stats.site import sources as sources_page

    pct, fmt = components._fmt_pct, components._fmt_int
    counts = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").set_index("year")
    year = int(counts.index.max())
    now, prior, before = counts.loc[year], counts.loc[year - 1], counts.loc[: year - 1]
    data = (built / "data.html").read_text(encoding="utf-8")
    block = data[data.index(f'id="coding-{year}"') :]
    block = _visible(components.html.unescape(block[: block.index("</ul>")]))
    # The list holds as many changes as the sentence above it says, and names the one that no rule
    # finds, whose item says the same.
    items = [item for item in _coding_items(built) if item in block]
    words = {5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    unruled = [item for item in items if "No rule finds this change" in item]
    assert len(unruled) == 1 and "name no road" in unruled[0]
    assert (
        f"DGT's records of {year} change {words[len(items)]} things more. Rules read on every year "
        f"of the records find {words[len(items) - 1]} of them, and no rule finds the rise in the "
        "Catalan crashes on roads the records do not name. The yearbook flags none of them."
    ) in block

    def span(values: pd.Series, decimals: int = 0) -> str:
        return f"{pct(values.min(), decimals)}–{pct(values.max(), decimals)}"

    # The island code 0, inside and outside the island provinces.
    island = _coding_item(built, "The island field carries the code 0")
    share = float(now.island_zero_mainland / now.mainland_crashes)
    zero = [int(y) for y in before.index[before.island_zero_mainland.eq(0)]]
    assert zero == list(range(2016, year - 1))
    assert (
        f"in {fmt(now.island_zero_mainland)} of the {fmt(now.mainland_crashes)} crashes outside the "
        f"Balearic and Canary provinces ({pct(share, 0)}), against "
        f"{fmt(prior.island_zero_mainland)} in {year - 1} and none in {zero[0]}–{zero[-1]}"
        in island
    )
    assert (
        f"({fmt(now.island_zero_islands)} and {fmt(now.island_empty_islands)} of their "
        f"{fmt(now.island_crashes)} crashes)" in island
    )
    # Road owners: the State's code by outcome, and the Generalitat's roads' deaths. The placeholder
    # records count as no crash there: 124 of 2,086, not 126 of 2,088.
    owner = _coding_item(built, "The Catalan records code 124 of their 2,086 interurban crashes on")
    state = counts.catalan_state_road_coded_state / counts.catalan_state_road_crashes
    severe = float(now.catalan_state_road_severe_coded_state / now.catalan_state_road_severe)
    others = float(
        (now.catalan_state_road_coded_state - now.catalan_state_road_severe_coded_state)
        / (now.catalan_state_road_crashes - now.catalan_state_road_severe)
    )
    assert (
        f"as on the State's roads, {pct(state[year], 0)}, against {span(state.loc[: year - 1])} in "
        f"every year before, and keep that code for {pct(severe, 0)} of those with a death or a "
        f"hospital admission within 30 days but {pct(others)} of the others" in owner
    )
    c_roads = counts.catalan_c_road_deaths_regional / counts.catalan_c_road_deaths
    assert (
        f"They code {fmt(now.catalan_c_road_deaths_regional)} of the "
        f"{fmt(now.catalan_c_road_deaths)} deaths on the Generalitat's C- roads as on the "
        f"autonomous community's roads, {pct(c_roads[year], 0)}, against "
        f"{span(c_roads.loc[: year - 1])} a year before" in owner
    )
    assert (
        "whatever its owner code (Long-run trends), so the change moves no crash on a numbered road "
        "the records name off those networks" in owner
    )
    # Barcelona's rondes, inside the city and outside it, and what no rule recovers.
    rondes = _coding_item(built, "They code 276 of the 281 crashes on Barcelona's rondes")
    assert (now.barcelona_rondes_urban_crossing, now.barcelona_rondes_crashes) == (276, 281)
    assert (
        f"{int(now.rondes_outside_urban)} of the {int(now.rondes_outside_crashes)} on their "
        "sections outside it as on urban crossings or urban motorways" in rondes
    )
    assert int(now.barcelona_rondes_last_month) == 10
    assert (
        "Inside the city they name the road until October and on no crash after it, so no rule "
        f"recovers the later ones: they name {fmt(now.barcelona_rondes_crashes)} crashes there, "
        f"against {fmt(prior.barcelona_rondes_crashes)} in {year - 1}, and hold "
        f"{fmt(now.barcelona_interurban_zone)} of the city's crashes in the interurban zone, "
        f"against {fmt(prior.barcelona_interurban_zone)}" in rondes
    )
    # The urban crossings, against the years since the records last coded none so, and elsewhere.
    crossings = _coding_item(built, "Outside Barcelona city, and the rondes aside, they code")
    crossing = counts.catalan_named_urban_crossing / counts.catalan_named_crashes
    rest = counts.rest_named_urban_crossing / counts.rest_named_crashes
    unused = [int(y) for y in counts.index[counts.catalan_named_urban_crossing.eq(0)]]
    assert unused == [2017, 2018, 2019]
    window = slice(unused[-1] + 1, year - 1)
    assert (
        f"{fmt(now.catalan_named_urban_crossing)} of their {fmt(now.catalan_named_crashes)} crashes "
        f"on numbered roads as on urban crossings, roads through a town, {pct(crossing[year])}, "
        f"against {span(crossing.loc[window], 1)} in each year from {unused[-1] + 1} to {year - 1} "
        f"(in {unused[0]}–{unused[-1]} they name no road on an urban crossing); in the rest of "
        f"Spain the share is {pct(rest[year])}, within its {span(rest.loc[window], 1)} of those "
        "years" in crossings
    )
    assert crossing[year] < crossing.loc[window].min()
    assert rest.loc[window].min() <= rest[year] <= rest.loc[window].max()
    assert (
        f"Deaths on those Catalan urban crossings fall from "
        f"{fmt(prior.catalan_named_crossing_deaths)} in {year - 1} to "
        f"{fmt(now.catalan_named_crossing_deaths)}" in crossings
    )
    assert (
        "no rule can tell which of them were on an urban crossing, so DGT's interurban counts for "
        f"{year}, and the study's, may include some" in crossings
    )
    # The unnamed roads: how far the share rose, and what it leaves uncertain.
    unnamed = unruled[0]
    share = counts.catalan_interurban_unnamed / counts.catalan_interurban_crashes
    assert (
        f"they name no road (“No inventariada”) for {fmt(now.catalan_interurban_unnamed)} of their "
        f"{fmt(now.catalan_interurban_crashes)} crashes on interurban roads, {pct(share[year])}, "
        f"against {span(share.loc[: year - 1], 1)} in each year from 2016 to {year - 1}" in unnamed
    )
    rise = 100 * share.diff()
    assert (
        f"because the share rose by {rise[year]:.1f} points in {year} but also by {rise[2020]:.1f} "
        f"in 2020 and {rise[2023]:.1f} in 2023" in unnamed
    )
    coverage = pd.read_csv(TABLES_DIR / "longrun_km_coverage.csv").set_index("year").loc[year]
    deaths = coverage.deaths_outside + coverage.deaths_counted_network
    outside = int(now.catalan_deaths_outside_unnamed)
    assert outside == int(now.catalan_deaths_outside)
    assert (
        f"all {outside} Catalan deaths counted outside the measured networks in {year} are on such "
        f"roads, against {before.catalan_deaths_outside_unnamed.min()}–"
        f"{before.catalan_deaths_outside_unnamed.max()} a year before: were they all on numbered "
        f"roads, {pct((coverage.deaths_outside - outside) / deaths)} of the year's interurban "
        f"deaths would be outside the networks rather than {pct(coverage.deaths_outside / deaths)}"
        in unnamed
    )
    # The placeholder records: what they hold, and how the study and DGT's totals count them.
    placeholders = _coding_item(built, "Of the Catalan records, 14 (11 in Barcelona and 3 in Gir")
    assert (
        "each hold one victim, who died after the first day and not within it, and one vehicle, "
        "and carry placeholders for the crash's circumstances" in placeholders
    )
    assert (
        "The study counts their deaths and does not count them as crashes, and the association "
        "analysis leaves them out, while DGT's totals, which the records are checked against, "
        "count them as crashes" in placeholders
    )
    assert f"finds none before {year} and none outside the Catalan provinces" in placeholders
    assert "describe no crash" not in data and "counted elsewhere" not in data
    # The rest of Spain's records that the crash-type breaks compare with are defined.
    assert (
        "The rest of Spain's records below are those outside the Catalan provinces, the Basque "
        "Country, Madrid city and Andalusia." in _visible(data)
    )
    # The sources page leaves the changes of the year and the 2019 owner recodes to the lists
    # here, which hold each of them (above, and in the tests of the Basque records and of the owner
    # recodes), and links both.
    page = (built / "sources.html").read_text(encoding="utf-8")
    sources = _visible(page)
    assert (
        "Other fields are coded differently in some provinces and years too; the known cases are "
        f"listed under coding breaks and changes of {year}." in sources
    )
    recording = page[page.index('id="uneven-recording"') : page.index('id="scope"')]
    assert '<a href="data.html#coding-breaks">coding breaks</a>' in recording
    assert f'<a href="data.html#coding-{year}">changes of {year}</a>' in recording
    assert "crashes elsewhere carries" not in sources and "caveated" not in sources
    # It opens with the three things that differ, the towns covered first, with the number of
    # regions they move read from the table by town and year.
    moves = dgt_places.region_moves(pd.read_csv(TABLES_DIR / "dgt_audit_town_coverage.csv"))
    regions_moved = sources_page._words(moves.community.nunique())
    assert (
        "Three things differ: the towns whose crashes the records cover change from year to year, "
        f"enough to move the crashes in towns of {regions_moved} regions by 10% or more in some "
        "years (coding breaks); provinces leave fields unrecorded at very different rates; and "
        "some records code some fields their own way, the four Catalan provinces' among them "
        "(below)." in sources
    )
    assert "two things differ" not in sources.lower()
    assert "many crashes on urban crossings as on interurban roads" not in sources
    assert "In 2019 alone" not in sources and "records of a death" not in sources


def test_the_2025_changes_say_what_the_basque_records_show(built: Path) -> None:
    # The fall is in the three capitals. What the records show of its recording is said of the
    # cities where it holds and of no other, and the fall is not read as a change in safety.
    fmt = components._fmt_int
    item = _coding_item(built, "The Basque provinces' records hold")
    counts = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").set_index("year")
    year = int(counts.index.max())
    now, prior = counts.loc[year], counts.loc[year - 1]
    fall = 1 - now.basque_urban_crashes / prior.basque_urban_crashes
    capitals = {
        "Vitoria-Gasteiz": "basque_urban_vitoria_gasteiz",
        "Donostia/San Sebastián": "basque_urban_donostia",
        "Bilbao": "basque_urban_bilbao",
    }
    pairs = {name: (int(prior[c]), int(now[c])) for name, c in capitals.items()}
    assert sum(a - b for a, b in pairs.values()) >= (
        prior.basque_urban_crashes - now.basque_urban_crashes
    )
    assert (
        f"The Basque provinces' records hold {fmt(now.basque_urban_crashes)} crashes in towns, "
        f"{components._fmt_pct(fall, 0)} fewer than in {year - 1}, the whole fall in the three "
        "capitals (" + components._join([f"{n} {a} to {b}" for n, (a, b) in pairs.items()]) + "), "
        f"while their interurban crashes number {fmt(now.basque_interurban_crashes)}, against "
        f"{fmt(prior.basque_interurban_crashes)}." in item
    )
    towns = pd.read_csv(TABLES_DIR / "dgt_audit_town_coverage.csv")
    towns = towns[towns.name.isin(pairs)].set_index(["name", "year"]).sort_index()
    months = [f"month_{month}" for month in range(1, 13)]
    # The one month of the year without a crash in one of them, against the same month before.
    empty = towns.xs(year, level="year")[months].eq(0)
    (name,) = empty.index[empty.any(axis=1)]
    (month,) = empty.columns[empty.loc[name]]
    assert (name, month) == ("Donostia/San Sebastián", "month_7")
    julys = towns.loc[name, month].loc[: year - 1]
    assert (
        f"Part of the fall is in the recording: {name}'s records hold no crash in towns in July "
        f"{year}, against {julys.min()} to {julys.max()} in the Julys of 2016–{year - 1}" in item
    )
    # The cities whose crashes with a death or an admission rise while the others fall by much.
    severe = towns.severe_crashes.unstack("year")
    others = towns.crashes.unstack("year") - severe
    rising = [n for n in pairs if severe.loc[n, year] >= severe.loc[n, year - 1]]
    assert rising == ["Vitoria-Gasteiz", "Donostia/San Sebastián"]
    sums = [int(table.loc[rising, y].sum()) for table in (severe, others) for y in (year - 1, year)]
    assert (
        "in Vitoria-Gasteiz and Donostia/San Sebastián, where the fall is largest, the crashes with "
        "a death or a hospital admission within 24 hours go from {} to {} while the others go from "
        "{} to {}.".format(*sums)
        in item
    )
    assert "Bilbao" not in item[item.index("Part of the fall") :]
    assert item.endswith("It is not read as a change in safety.")


def test_the_reuse_dates_of_dgts_2025_files_are_the_manifests(built: Path) -> None:
    data = (built / "data.html").read_text(encoding="utf-8")
    reuse = data[data.index('id="reuse"') :]
    reuse = _visible(reuse[: reuse.index("<h2", 1)])
    assert "the series and the statistical tables of 2025 on 3 December 2026" in reuse
    assert (
        "the kilometre release of 2025 on 10 December 2026, its tables being dated 2 December "
        "2026" in reuse
    )
    assert "DGT publishes no date of last update" not in reuse
    assert "DGT's pages state a date of last update for its earlier files too" in reuse


def test_the_street_counts_of_2025_are_those_the_regressions_read(built: Path) -> None:
    # The road-coding table counts the crashes the regressions read, without the placeholder
    # records, so the sentence in the association analysis's notes says so.
    road = pd.read_csv(TABLES_DIR / "q3_road_coding.csv").set_index(["region", "year"])
    after = road.loc[("Catalonia", 2025)]
    text = _visible((built / "data.html").read_text(encoding="utf-8"))
    assert (
        f"again coded {int(after.street_coded_urban_street):,} of {int(after.street_crashes):,} so "
        f"and the other {int(after.street_coded_other)} as 14" in text
    )
    # The regressions read those as coded: only the streets of 2024 are read another way.
    assert after.recoded == 0 < after.street_coded_other
    assert (
        "the regressions read the crashes of 2024 as urban streets and those "
        f"{int(after.street_coded_other)} as coded, on an “other road”" in text
    )


def _section(page: str, anchor: str) -> str:
    """The text of one h2 section of a built page, from its heading to the next."""
    start = page.index(f'id="{anchor}"')
    end = page.find("<h2", start + 1)
    return components.html.unescape(page[start : end if end > 0 else len(page)])


def test_long_run_page_reads_the_road_types_and_the_ranges_from_the_tables(built: Path) -> None:
    long_run = (built / "long-run.html").read_text(encoding="utf-8")
    # The road-type comparison is per vehicle-kilometre, in the heading and the contents too;
    # per kilometre of road it would run the other way. Its second class pools motorways with dual
    # carriageways, the names every page gives them, and each place says so.
    pooled = "motorways and dual carriageways"
    assert long_run.count(f"times the deaths per vehicle-kilometre of {pooled}<") == 3
    assert not re.search(r"vehicle-kilometre of motorways(?! and )", long_run)
    assert "deaths per kilometre of motorways" not in long_run
    notes = (built / "data.html").read_text(encoding="utf-8")
    assert f"the injury crashes per vehicle-kilometre of {pooled}," in notes
    assert not re.search(r"vehicle-kilometre of motorways(?! and )", notes)
    roads = pd.read_csv(TABLES_DIR / "road_class_risk.csv")
    last = roads[roads.year == roads.year.max()].set_index("road_class")
    conventional, motorway = last.loc["conventional"], last.loc["motorway"]
    ratio = conventional.deaths_per_bn_km / motorway.deaths_per_bn_km
    # The interval allows for crashes with several deaths: each count's variance is its sum of
    # squared deaths per crash.
    se = np.sqrt(
        conventional.deaths_squared_sum / conventional.deaths**2
        + motorway.deaths_squared_sum / motorway.deaths**2
    )
    low, high = ratio * np.exp(-1.959964 * se), ratio * np.exp(1.959964 * se)
    road_types = _section(long_run, "road-types")
    assert f"{ratio:.2f} times as many (95% interval {low:.2f}–{high:.2f}" in road_types
    assert "allows for crashes with several deaths but takes the kilometres as exact" in road_types
    assert f"those of {int(roads.year.max())} are partly estimated" in road_types
    # The last records code fewer Catalan crashes on numbered roads as on urban crossings than
    # those of the years named, and not than every year before: some coded none so.
    coded = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").set_index("year")
    crossings = coded.catalan_named_urban_crossing
    last_records = int(crossings.index.max())
    since = int(crossings.index[crossings == 0].max()) + 1
    assert crossings[last_records] < crossings.loc[since : last_records - 1].min()
    span = f"{since}–{last_records - 1}"
    assert (
        f"The {last_records} records code far fewer Catalan crashes on numbered roads as on a road "
        f"through a town (DGT's urban crossing) than those of {span}, so that year's conventional "
        "roads may" in road_types
    )
    assert (
        f"The {last_records} records also code far fewer Catalan crashes on numbered roads as on "
        f"urban crossings than those of {span}, and no rule" in notes
    )
    # The Catalan owner code depends on the outcome and the Basque one follows the year, so the
    # coverage reads the road's name there.
    interurban = _section(long_run, "interurban")
    # The last year's measured kilometres are partly estimated (table 1.2.15's notes), so its
    # comparison per measured kilometre says so, as the other sections do, and this one says what
    # was estimated.
    km_last = int(pd.read_csv(TABLES_DIR / "longrun_km_panel.csv").year.max())
    check = pd.read_csv(TABLES_DIR / "longrun_km_check.csv")
    per_km = check[(check.measure == "per_km") & (check.year == km_last)].iloc[0]
    assert (
        f"Per measured kilometre, interurban deaths in {km_last} were "
        f"{components._fmt_pct(per_km.ratio - 1, 0)} above the trend, inside its range of "
        f"±{components._fmt_pct(per_km.range_high - 1, 0)}. That year's kilometres are partly "
        "estimated: for the administrations that sent no traffic counts, and with the "
        f"{km_last - 1} lengths of regional and provincial roads."
    ) in " ".join(interurban.split())
    # The page's summary reads the same comparison over every projected year, the last
    # included, so it carries the same caveat.
    opening = re.search(r'<p class="summary">(.*?)</p>', long_run, re.S).group(1)
    assert (
        f"Per measured interurban kilometre, partly estimated for {km_last}, deaths stayed "
        "within their trend's range." in " ".join(opening.split())
    )
    assert "a numbered road's owner is read from its name" in interurban
    assert "on whether a crash was fatal (Catalan provinces) or on the year (Basque" in interurban
    coverage = pd.read_csv(TABLES_DIR / "longrun_km_coverage.csv")
    assert components._fmt_pct(float(coverage.outside_share.min())) in interurban
    # The per-fuel check is read by its ratios beside those per measured kilometre, not by its
    # range, which beyond one year ahead is too narrow to read: the page gives those of the last
    # year and of 2023, when the fuel ratio is highest, and furthest above the other. The notes add
    # that from 2021 the same deaths stand higher relative to their trend over national fuel, but in
    # 2021 both stand below it, so only from 2022 are both above.
    ratios = check[check.year >= 2020].pivot(index="year", columns="measure", values="ratio")
    assert (ratios.per_fuel > ratios.per_km).loc[2021:].all()
    assert ratios.per_fuel[2020] < ratios.per_km[2020]
    assert (ratios.loc[2021] < 1).all() and (ratios.loc[2022:] > 1).all().all()
    assert int(ratios.per_fuel.idxmax()) == 2023
    assert int((ratios.per_fuel - ratios.per_km).loc[2021:].idxmax()) == 2023
    road_fuel = _section(long_run, "road-fuel")

    def off(value: float) -> str:
        return components._fmt_pct(abs(float(value) - 1), 0)

    last_km = int(ratios.index.max())
    assert (
        "As a check on road fuel, the same interurban deaths were "
        f"{off(ratios.per_fuel[last_km])} above their trend per tonne of national road fuel in "
        f"{last_km} and {off(ratios.per_km[last_km])} above their trend per measured kilometre; "
        f"in 2023, {off(ratios.per_fuel[2023])} and {off(ratios.per_km[2023])}. The kilometres of "
        "both years are partly estimated."
    ) in road_fuel
    assert (
        "Over national road fuel the same deaths stand higher relative to their trend than per "
        "measured kilometre in every year from 2021, and both stand above their trends from 2022 "
        "(Figure "
    ) in notes
    # Every place that reads the last year per measured kilometre says that its kilometres are
    # partly estimated: the heading, and so its entry in the contents, as well as the text.
    estimated = f"their trend's range, with {last_km}'s kilometres partly estimated"
    assert long_run.count(f"deaths per measured kilometre stayed within {estimated}<") == 3
    # The faster growth in kilometres per tonne is set against the years its rate comes from.
    assert (
        "Measured kilometres per tonne of fuel grew 0.5% a year over 2011–2019. From 2019 they "
        "grew faster, by 0.6 percentage points a year to 2025 and by 0.7 points to 2024;"
        in road_fuel
    )
    assert "than before" not in road_fuel
    assert "further above their trend than per measured kilometre" not in road_fuel
    assert "just above it" not in road_fuel and "within its range" not in road_fuel
    # The faster drift is given to the year before the last as well, which is no freer of
    # estimates than the last: the 2024 edition estimated its own last year in the same way.
    assert "0.7 points to 2024; the kilometres of both years are partly estimated." in road_fuel
    assert "before the partly estimated" not in long_run
    assert (
        "Each recent year is partly estimated in the edition that first gives it: in 2025 the "
        "regional and provincial networks keep their 2024 lengths, the latest published, and the "
        "traffic of the administrations that sent no counts is estimated from the others' growth "
        "or counts; the editions of the three years before did the same for their own last year, "
        "and their totals for 2022, 2023 and 2024 are repeated here."
    ) in notes
    # The per-fuel range assumes the 2011-2019 decline went on; how such ranges fared before 2020,
    # as far ahead as the last two years lie from the end of the fit.
    backtest = pd.read_csv(TABLES_DIR / "longrun_projection_backtest.csv")
    horizon = int(backtest.horizon.max())
    fuel_backtest = backtest[backtest.measure == "road_fuel"]
    far = fuel_backtest[fuel_backtest.horizon >= horizon - 1]
    recent = _section(long_run, "recent-years")
    assert "does not allow for the trend changing course" in recent
    from dgt_stats.site.long_run import WORDS

    assert (
        f"per tonne of fuel {int(far.outside_interval.sum())} of the {len(far)} readings "
        f"{WORDS[horizon - 1]} and {WORDS[horizon]} years ahead" in recent
    )
    assert horizon == 6
    assert 'href="tables/longrun_projection_backtest.csv"' in long_run
    # A year either side of the per-fuel turning point, read from the sensitivity table.
    sensitivity = pd.read_csv(TABLES_DIR / "longrun_projection_sensitivity.csv")
    last = int(sensitivity.year.max())
    shifted = sensitivity[(sensitivity.measure == "road_fuel") & (sensitivity.year >= last - 1)]
    gaps = {
        variant: " and ".join(components._fmt_pct(value - 1, 0) for value in rows.ratio)
        for variant, rows in shifted.sort_values("year").groupby("variant")
    }
    assert (
        "The gaps per tonne of fuel depend on where the trend starts: from 2013, where the count "
        f"turned, they are {gaps['start_2013']} in {last - 1} and {last}, from 2012 "
        f"{gaps['start_2012']}, from 2010 {gaps['start_2010']}, against {gaps['main']} from 2011."
    ) in recent
    # Those years lie five and six years ahead, where the ranges did not hold before 2020, so the
    # page gives the gaps under each start and reads none of them against a range.
    assert "outside the range in both years" not in recent and "at the edge of" not in recent
    # The technical notes name the deaths in neither road class and the Catalan coverage rule.
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = _section(data, "long-run-method")
    other = roads[roads.road_class == "other"].deaths
    assert f"{int(other.min())} to {int(other.max())} a year" in notes
    # Neither road class counts the deaths where the measured networks run through a town, as the
    # Ministry does not say whether its kilometres include those stretches: the notes give the
    # deaths and what counting them would add to the ratio of the two.
    classes = roads[roads.road_class != "other"].pivot(index="year", columns="road_class")
    crossings = classes.deaths_urban_crossings.conventional
    counted = classes.deaths + classes.deaths_urban_crossings
    raised = (counted.conventional / counted.motorway) / (
        classes.deaths.conventional / classes.deaths.motorway
    ) - 1
    assert (
        "Deaths on urban crossings, where the roads of the measured networks run through a town, "
        f"are in none of the rates per measured kilometre: {crossings.min():.0f} to "
        f"{crossings.max():.0f} a year on conventional roads in {crossings.index.min()}–"
        f"{crossings.index.max()}. The Ministerio de Transportes does not say whether its "
        "kilometres include those stretches. If they do, the rates are too low, and counting those "
        "deaths would raise the ratio of conventional roads to motorways and dual carriageways by "
        f"{components._fmt_pct(raised.min())} to {components._fmt_pct(raised.max())} ("
    ) in _visible(notes)
    # The notes' ratio of injury crashes per vehicle-kilometre in the last year says, as the
    # road-type section does, that the Ministry estimates part of that year's kilometres.
    assert (
        f"On the measured networks in {int(roads.year.max())}, whose kilometres are partly "
        "estimated, conventional roads had"
    ) in notes
    # DGT's "other" is not called a minor kind of road: the notes say how many of its deaths were
    # on numbered roads, from the table that splits the row by kind of road and community.
    outside = next(block for block in notes.split("<p>") if "neither class" in block)
    assert "minor" not in outside
    assert 'href="tables/road_class_other_roads.csv"' in outside
    kinds = pd.read_csv(TABLES_DIR / "road_class_other_roads.csv")
    coded = kinds[kinds.year.isin(roads.year) & (kinds.road_type == 14)]
    basque = coded[coded.community == "Basque Country"]
    assert (
        f"Of the {int(coded.deaths.sum())} deaths coded “other” in those years, "
        f"{int(coded.deaths_numbered_road.sum())} were on numbered roads, "
        f"{int(basque.deaths_numbered_road.sum())} of them in the Basque Country." in outside
    )
    # The road's name puts deaths on the measured networks in the Catalan and the Basque records.
    named_basque = coverage.deaths_named_in_basque
    named_catalan = coverage.deaths_named_in - named_basque
    assert (
        f"adds {int(named_catalan.min())} to {int(named_catalan.max())} Catalan deaths a year"
        in notes
    )
    assert (
        f"adds {int(named_basque.min())} to {int(named_basque.max())} Basque deaths a year" in notes
    )


def test_coding_breaks_name_the_catalan_owner_code(built: Path) -> None:
    pct, fmt = components._fmt_pct, components._fmt_int
    item = _coding_item(built, "The road's owner in the Catalan records depends on whether")
    owners = pd.read_csv(TABLES_DIR / "road_class_owner_coding.csv")
    owners["catalan"] = owners.region.eq("Catalonia")
    pooled = owners.groupby(["catalan", "fatal"])[["crashes", "owner_municipal", "owner_other"]]
    pooled = pooled.sum()
    away = (pooled.owner_municipal + pooled.owner_other) / pooled.crashes
    assert away[True, False] - away[True, True] > 0.3
    assert pct(away[False, False], 0) == pct(away[False, True], 0)
    assert (
        f"over 2016–2025, {pct(away[True, False], 0)} of their non-fatal crashes on interurban "
        "roads are coded as on a road of a municipality or of another body, against "
        f"{pct(away[True, True], 0)} of fatal ones; elsewhere {pct(away[False, False], 0)} of both"
        in item
    )
    # The two codes take turns.
    yearly = owners[owners.catalan].groupby("year")[["owner_municipal", "owner_other"]].sum()
    municipal = yearly.index[yearly.owner_municipal > yearly.owner_other]
    assert list(municipal) == [2016, 2017, 2018, 2019, 2020, 2022]
    assert (
        "the municipal one in 2016–2020 and 2022 and that for another body in 2021 and 2023–2025"
        in item
    )
    # And in one year the owner of their urban streets is not specified.
    detectors = pd.read_csv(TABLES_DIR / "dgt_audit_detectors.csv")
    catalan = detectors.community.eq("Catalonia")
    streets = detectors[catalan].groupby("year")[["street_crashes", "street_owner_not_specified"]]
    streets = streets.sum()
    (year,) = streets.index[streets.street_owner_not_specified > 0]
    rest = detectors[~catalan].groupby("year").street_owner_not_specified.sum().max()
    assert (
        f"in {year} the owner is “not specified” on "
        f"{fmt(streets.street_owner_not_specified[year])} of their "
        f"{fmt(streets.street_crashes[year])} crashes on urban streets, against at most {fmt(rest)} "
        "such crashes a year in the rest of Spain" in item
    )
    assert "read the owner of a numbered Catalan road from its name" in item


def test_coding_breaks_name_the_one_year_owner_recodes(built: Path) -> None:
    pct = components._fmt_pct
    item = _coding_item(built, "In 2019 the records for the Balearic Islands, the Canary Islands")
    detectors = pd.read_csv(TABLES_DIR / "dgt_audit_detectors.csv")
    # Where no name rule reads the records, at least ten of a region's crashes on numbered roads off
    # the networks, more than four times as many as in any of the three years before.
    own = detectors[~detectors.name_rule.astype(bool)].groupby(["community", "year"])
    off = own.numbered_coded_off.sum().unstack("year")
    deaths = own.numbered_deaths_outside.sum().unstack("year")
    found = [
        (name, year)
        for name in off.index
        for year in off.columns[1:]
        if off.loc[name, year] >= 10
        and off.loc[name, year] > 4 * off.loc[name, year - 3 : year - 1].max()
    ]
    names = ["Balearic Islands", "Canary Islands", "Navarre"]
    assert found == [(name, 2019) for name in names]

    def listed(values: list) -> str:
        return components._join(["none" if v == 0 else str(int(v)) for v in values])

    assert (
        f"code {listed([off.loc[n, 2019] for n in names])} of their interurban crashes on numbered "
        "roads as off the measured networks, on a municipality's, another body's or no stated "
        f"owner's road, against at most {listed([off.loc[n, 2016:2018].max() for n in names])} a "
        f"year in the three years before and {listed([off.loc[n, 2020] for n in names])} the year "
        "after" in item
    )
    lost = [deaths.loc[n, 2019] for n in names]
    assert sum(lost) == 7
    assert f"it puts seven deaths of 2019 off the networks ({listed(lost)})" in item
    coverage = pd.read_csv(TABLES_DIR / "longrun_km_coverage.csv").set_index("year").loc[2019]
    total = coverage.deaths_outside + coverage.deaths_counted_network
    assert (
        f"Read as on them, {pct((coverage.deaths_outside - 7) / total)} of 2019's interurban deaths "
        f"would be outside the networks rather than {pct(coverage.deaths_outside / total)}, and "
        f"its deaths on them {pct(7 / coverage.deaths_counted_network)} more" in item
    )


def test_coding_breaks_say_the_basque_moves_are_of_the_road_type(built: Path) -> None:
    # The Basque records' interurban moves between road groups are moves of DGT's road type
    # "other" on the measured networks: the crashes so coded there change with the group, by at
    # least half of each move.
    item = _coding_item(built, "The records of five other regions move crashes from one road group")
    # The Balearic records' move is for good: the road recoded, and what they then hold none of.
    assert (
        "The Balearic Islands' records code the MA-20 as motorways from 2022 and no crash on dual "
        "carriageways from then on"
    ) in item
    assert (
        "the Basque interurban moves are of roads coded only as “other” (code 14), which stay out "
        "of both classes of the road-type comparison"
    ) in item
    moves = pd.read_csv(TABLES_DIR / "dgt_audit_road_breaks.csv")
    basque = moves[
        moves.community.eq("Basque Country")
        & moves.road_group.eq("other")
        & moves.zone.eq("interurban")
    ]
    other = pd.read_csv(TABLES_DIR / "road_class_other_roads.csv")
    coded = (
        other[(other.community == "Basque Country") & (other.road_type == 14)]
        .groupby("year")
        .injury_crashes.sum()
    )
    assert len(basque) == 2
    for row in basque.itertuples():
        change = float(coded.loc[row.year] - coded.loc[row.year - 1])
        assert change * (row.after - row.before) > 0
        assert abs(change) >= abs(row.after - row.before) / 2


def test_a_basque_move_the_road_type_does_not_follow_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import data as data_page

    def change(table: pd.DataFrame) -> pd.DataFrame:
        # The Basque crashes of DGT's road type "other" held at one count in every year.
        rows = (table.community == "Basque Country") & (table.road_type == 14)
        table.loc[rows, "injury_crashes"] = 50
        return table

    _mutated_table(monkeypatch, data_page, "road_class_other_roads", change)
    with pytest.raises(ValueError, match="moves into or out of DGT's road type 'other'"):
        data_page._coding_breaks()


def test_a_rule_finding_a_break_the_checks_call_unfound_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import data as data_page

    def change(table: pd.DataFrame) -> pd.DataFrame:
        # The rule for the State's roads finding Gipuzkoa in 2019, before its N- roads' change.
        rows = (table.province_name == "Gipuzkoa") & (table.year == 2019)
        table.loc[rows, "state_roads_coded_other"] = True
        return table

    _mutated_table(monkeypatch, data_page, "dgt_audit_detectors", change)
    with pytest.raises(ValueError, match="the rule for the State's roads finds only"):
        data_page._checks()


def test_a_build_stopping_rule_the_checks_do_not_name_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import data as data_page

    rules = dict(data_page.BUILD_STOPPING_RULES)
    rules.pop("Barcelona's rondes coded as urban roads")
    monkeypatch.setattr(data_page, "BUILD_STOPPING_RULES", rules)
    with pytest.raises(ValueError, match="the rules named as stopping the build"):
        data_page._checks()


@pytest.mark.parametrize("rule", ["junction_jump", "hour_filled"])
def test_a_rule_the_checks_name_that_finds_nothing_stops_the_build(
    monkeypatch: pytest.MonkeyPatch, rule: str
) -> None:
    from dgt_stats.site import data as data_page

    _mutated_table(
        monkeypatch, data_page, "q3_city_junction_hour", lambda table: table.assign(**{rule: False})
    )
    with pytest.raises(ValueError, match="each of the other rules named finds a coding break"):
        data_page._checks()


def _raise(table: pd.DataFrame, rows: pd.Series, column: str, value: object) -> pd.DataFrame:
    """The table with one column of the rows given set to a value."""
    assert rows.any()
    table.loc[rows, column] = value
    return table


@pytest.mark.parametrize(
    ("table", "change", "builder", "claim"),
    [
        (
            # No region's crashes in towns move through the towns covered.
            "dgt_audit_town_coverage",
            lambda t: t.assign(community_crashes=100 * t.community_crashes),
            "_covered_towns",
            "far fewer crashes in some years",
        ),
        (
            # The low years hold no larger share of severe crashes than the others.
            "dgt_audit_town_coverage",
            lambda t: t.assign(severe_crashes=(0.07 * t.crashes).round().astype(int)),
            "_covered_towns",
            "in those towns' low years a larger share",
        ),
        (
            # Spain's crashes in towns fall from the first year to the last.
            "dgt_audit_recodings",
            lambda t: _raise(t, t.year.eq(t.year.max()), "urban_crashes", 60_000),
            "_covered_towns",
            "Spain's crashes in towns rise",
        ),
        (
            # A city's fall in the people admitted comes in the second half of the year.
            "dgt_audit_town_admissions",
            lambda t: _raise(t, t.name.eq("Madrid") & t.year.eq(2019), "month_1", 400),
            "_admission_steps",
            "each from the first months of the year",
        ),
        (
            # A fall that chance could explain among the pairs compared.
            "dgt_audit_town_admissions",
            lambda t: _raise(t, t.name.eq("Madrid") & t.year.eq(2019), "p_value", 0.01),
            "_admission_steps",
            "chance does not explain any of those falls",
        ),
        (
            # A Catalan move that is not into or out of the "other" group.
            "dgt_audit_road_breaks",
            lambda t: _raise(
                t, t.community.eq("Catalonia") & t.zone.eq("interurban"), "road_group", "motorway"
            ),
            "_road_type_breaks",
            "the Catalan records' moves are into and out of the 'other' group",
        ),
        (
            # A second group that moves in a year the group named does not.
            "dgt_audit_road_breaks",
            lambda t: _raise(
                t, t.community.eq("Basque Country") & t.road_group.eq("conventional"), "year", 2019
            ),
            "_road_type_breaks",
            "are all into or out of one group",
        ),
        (
            # The Catalan records giving some visibility as unknown in a year said to give none.
            "dgt_audit_detectors",
            lambda t: _raise(
                t, t.community.eq("Catalonia") & t.year.eq(2021), "visibility_unknown", 5
            ),
            "_visibility_break",
            "in those years they give no crash the unknown code",
        ),
        (
            # The traffic level swapping its codes in one province only.
            "dgt_audit_code_jumps",
            lambda t: t[~(t.field.eq("CONDICION_NIVEL_CIRCULA") & t.name.eq("Lleida"))],
            "_visibility_break",
            "all four provinces' traffic level turns",
        ),
        (
            # The crashes outside the city with the code for lights not on rising too.
            "dgt_audit_city_coding",
            lambda t: _raise(t, t.year.eq(2018), "spain_dark_not_lit", 9_000),
            "_lighting_break",
            "while those outside it do not rise",
        ),
        (
            # Madrid city's visibility recorded in a year whose weather is not.
            "dgt_audit_place_coding",
            lambda t: _raise(
                t, t.place.eq("Madrid city") & t.year.eq(2017), "visibility_not_specified", 0
            ),
            "_regional_breaks",
            "Madrid city's weather, visibility and traffic level are not specified",
        ),
        (
            # Most jumps in fields the association analysis reads.
            "dgt_audit_code_jumps",
            lambda t: t.assign(field="CONDICION_METEO"),
            "_code_scan",
            "most of the jumps the scan lists are in fields",
        ),
        (
            # The crashes elsewhere with a pedestrian struck have more vehicles too.
            "dgt_audit_detectors",
            lambda t: t.assign(
                pedestrian_one_vehicle=t.pedestrian_one_vehicle.where(
                    t.year != 2019, t.pedestrian_crashes // 2
                )
            ),
            "_coding_breaks",
            "nearly all the crashes with a pedestrian struck have one vehicle",
        ),
        (
            # The vehicle count left unread in another number of crashes.
            "q3_recording_regime",
            lambda t: t.assign(crashes=t.crashes + 1),
            "_coding_breaks",
            "leaves the vehicle count unread in exactly the crashes with a pedestrian struck",
        ),
        (
            # A city with a jump that the page cannot name.
            "q3_city_junction_hour",
            lambda t: t.assign(city=t.city.where(t.city != "Sevilla")),
            "_regional_breaks",
            "each city one the page names",
        ),
        (
            # The crashes at hour 0 mostly in the dark.
            "q3_city_junction_hour",
            lambda t: t.assign(hour_zero=t.hour_zero * 2),
            "_regional_breaks",
            "most of those city-years' crashes at hour 0 are coded in daylight",
        ),
        (
            # The junction's refit outside the full model's interval.
            "q3_regime_sensitivity",
            lambda t: _raise(t, t.regime.eq("low_junction_years"), "within_full_interval", False),
            "_regional_breaks",
            "the junction's odds ratio stays inside the full model's interval and below 1",
        ),
        (
            # No refit without one of the sets of records the page names.
            "q3_regime_sensitivity",
            lambda t: t[t.regime.ne("andalusia_2016_2018")],
            "_regional_breaks",
            "the regressions are refitted without each set of records named",
        ),
    ],
)
def test_a_coding_break_the_tables_no_longer_show_stops_the_build(
    monkeypatch: pytest.MonkeyPatch, table: str, change, builder: str, claim: str
) -> None:
    from dgt_stats.site import data as data_page

    getattr(data_page, builder)()  # the committed tables pass
    _mutated_table(monkeypatch, data_page, table, change)
    with pytest.raises(ValueError, match=re.escape(claim)):
        getattr(data_page, builder)()


def test_the_evidence_on_the_basque_fall_follows_the_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import data as data_page

    # With a July like the others and fewer severe crashes than the year before, nothing in the
    # records says whether the fall is in crashes or in their recording, and the item says so.
    def change(table: pd.DataFrame) -> pd.DataFrame:
        last = table.year.eq(table.year.max())
        table.loc[last & table.name.eq("Donostia/San Sebastián"), "month_7"] = 60
        capitals = table.name.isin(["Vitoria-Gasteiz", "Donostia/San Sebastián"])
        table.loc[last & capitals, "severe_crashes"] = 15
        return table

    _mutated_table(monkeypatch, data_page, "dgt_audit_town_coverage", change)
    counts = data_page.read_table("dgt_audit_recodings").set_index("year")
    item = _visible(data_page._basque_town_fall(counts, int(counts.index.max())))
    assert "Part of the fall is in the recording" not in item
    assert item.endswith(
        "Nothing in the records says whether the fall is in crashes or in their recording, and it "
        "is not read as a change in safety."
    )


def test_the_urban_crossings_are_read_against_the_years_the_rule_leaves_unflagged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import data as data_page

    # With the year before coding as few Catalan crashes on numbered roads as on urban crossings,
    # the rule flags it too, and the item reads the latest year against the years before both.
    def change(table: pd.DataFrame) -> pd.DataFrame:
        before = table.year.eq(table.year.max() - 1)
        few = (0.05 * table.catalan_named_crashes).round().astype(int)
        table.loc[before, "catalan_named_urban_crossing"] = few[before]
        return table

    _mutated_table(monkeypatch, data_page, "dgt_audit_recodings", change)
    year, text = data_page._recodings()
    text = _visible(components.html.unescape(text))
    assert f"in each year of 2020–{year - 2} (in 2017–2019 they name no road" in text
    assert f"in each year from 2020 to {year - 1} (in" not in text


def test_coding_breaks_name_the_basque_owner_code(built: Path) -> None:
    basque = _coding_item(built, "In the records for the three Basque provinces")
    coding = pd.read_csv(TABLES_DIR / "road_class_basque_owner_coding.csv")
    n_roads = coding[coding.road_group == "N"].set_index("year")
    provincial = n_roads[n_roads.owner_provincial > n_roads.owner_other].owner_provincial
    other = n_roads[n_roads.owner_other > n_roads.owner_provincial].owner_other
    fmt, pct = components._fmt_int, components._fmt_pct
    # The table holds interurban crashes only, and the item says so: counting urban crossings
    # too, more crashes on numbered roads are coded municipal from 2021.
    assert (
        "the interurban crashes on N- roads are coded to a provincial council in "
        f"{int(provincial.index.min())}–{int(provincial.index.max())} "
        f"({fmt(provincial.min())} to {fmt(provincial.max())} a year)"
    ) in basque
    assert (
        f"another body in {int(other.index.min())}–{int(other.index.max())} "
        f"({fmt(other.min())} to {fmt(other.max())} a year)"
    ) in basque
    numbered = coding[coding.road_group != "unnumbered"].groupby("year").sum(numeric_only=True)
    municipal = numbered.owner_municipal / numbered.crashes
    years = municipal[municipal > 0.05]
    assert (
        f"in {int(years.index.min())}–{int(years.index.max())}, "
        f"{pct(years.min(), 0)}–{pct(years.max(), 0)} of the interurban crashes on numbered roads "
        f"are coded municipal, against at most {pct(municipal.drop(years.index).max())} in the "
        "other years"
    ) in basque
    assert "whatever its owner code" in basque


def _mutated_table(monkeypatch: pytest.MonkeyPatch, module, name: str, change) -> None:
    """Make ``module`` read table ``name`` through ``change``."""
    original = module.read_table

    def read(table: str) -> pd.DataFrame:
        frame = original(table)
        return change(frame.copy()) if table == name else frame

    monkeypatch.setattr(module, "read_table", read)


def test_a_calibration_miss_in_a_middle_tenth_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import severity

    severity._facts()  # the committed tables pass

    def change(table: pd.DataFrame) -> pd.DataFrame:
        # The fifth tenth of the regression for a death or a hospitalisation observed at 1.6
        # times its fitted share.
        row = (table.outcome == "serious") & (table.decile == 5)
        table.loc[row, "observed"] = table.loc[row, "predicted"] * 1.6
        return table

    _mutated_table(monkeypatch, severity, "q3_calibration", change)
    with pytest.raises(ValueError, match="within half of its fitted share"):
        severity._facts()


def test_every_table_1_row_from_one_set_of_records_carries_its_refit(built: Path) -> None:
    text = (built / "severity.html").read_text(encoding="utf-8")
    locations = pd.read_csv(TABLES_DIR / "q3_location_contrasts.csv")
    shown = locations[(locations.outcome == "fatal") & ~locations.is_reference.astype(bool)]
    refits = pd.read_csv(TABLES_DIR / "q3_regime_locations.csv")
    refits = refits[refits.outcome == "fatal"]
    held = refits[refits.crashes_in_regime / refits.crashes > 0.5]
    # A row with most of its crashes in one province has most of them in one set of records the
    # regressions are refitted without.
    one_province = shown[shown.largest_province_share > 0.5]
    assert set(zip(one_province.zone, one_province.road, strict=True)) <= set(
        zip(held.zone, held.road, strict=True)
    )
    # The tables keep DGT's Spanish name for a dual carriageway; the page gives the English one.
    assert ("urban motorway or dual carriageway", "autovía") in set(
        zip(held.zone, held.road, strict=True)
    )
    # The conventional road through a town, which the page quotes, has its share and its refit in
    # the paragraph on the fields left unread, once each; the others stand under the table.
    under = text[text.index("“Other road” holds") :]
    under = under[: under.index("</p>")]
    quoted = 0
    for row in held.itertuples():
        share = round(100 * row.crashes_in_regime / row.crashes)
        road = {"autovía": "dual carriageway"}.get(row.road, row.road)
        refit = _odds_text(row.odds_ratio_without, row.or_low_without, row.or_high_without)
        if (row.zone, row.road) == ("urban crossing", "conventional"):
            quoted += 1
            assert (
                "The odds ratio of a conventional road through a town depends on the Catalan "
                f"crashes, {share}% of those it rests on: without them it is {refit}." in text
            )
            assert text.count(refit) == 1 and f"({share}%)" not in under
            continue
        assert f"“{row.zone}, {road}” ({share}%)" in under, (row.zone, row.road)
        if not np.isnan(row.odds_ratio_without):
            assert refit in under, (row.zone, row.road)
    assert quoted == 1


def _odds_text(odds: float, low: float, high: float) -> str:
    """An odds ratio as the severity page prints it: with its interval, or saying it has none."""
    if np.isnan(low):
        return f"{odds:.2f} (no interval)"
    return f"{odds:.2f} ({low:.2f}–{high:.2f})"


def test_a_table_1_row_from_one_province_without_a_refit_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import severity

    def change(table: pd.DataFrame) -> pd.DataFrame:
        # The conventional interurban road, which no set of records holds most of, now with 80%
        # of its crashes in one province.
        row = (table.zone == "interurban road") & (table.road == "conventional")
        table.loc[row, "largest_province_share"] = 0.8
        return table

    _mutated_table(monkeypatch, severity, "q3_location_contrasts", change)
    with pytest.raises(ValueError, match="most of its crashes in one province"):
        severity._facts()


def test_table_1_reads_each_location_from_its_own_level(built: Path) -> None:
    from dgt_stats import models
    from dgt_stats.site import severity

    text = components.html.unescape((built / "severity.html").read_text(encoding="utf-8"))
    notes = components.html.unescape((built / "data.html").read_text(encoding="utf-8"))
    locations = pd.read_csv(TABLES_DIR / "q3_location_contrasts.csv")
    odds = pd.read_csv(TABLES_DIR / "q3_model_coefficients.csv").set_index(
        ["outcome", "predictor", "level"]
    )["odds_ratio"]
    shown = locations[~locations.is_reference.astype(bool)]
    assert set(shown.outcome) == set(features.OUTCOMES)
    # Each row is its own level's odds ratio, not the product of its zone's and its road type's
    # odds ratios in the model, which the table gives beside it.
    for row in shown.itertuples():
        product = odds[(row.outcome, "zone", row.zone)] * odds[(row.outcome, "road", row.road)]
        assert row.odds_ratio_terms == pytest.approx(product, rel=severity.SUM_MATCH), row
        assert row.odds_ratio != pytest.approx(product, rel=severity.SUM_MATCH), row
    assert "adds the two together" not in text
    assert (
        "and the table below reads them as one: the regressions are refitted with a level for each "
        "combination in place of the two, every other circumstance as before, so that each row "
        "rests on that location's own crashes" in text
    )
    # The zone's name in the table is explained where the text first needs it.
    first = text.index("conventional road through a town (DGT's urban crossing)")
    assert first < text.index("urban crossing, conventional")
    assert (
        "Odds ratio of a death by zone and road type together, against a crash on an urban street. "
        f"Combinations with at least {features.MIN_LEVEL_CRASHES:,} crashes; 95% intervals "
        "clustered by province." in text
    )
    fatal = shown[shown.outcome == "fatal"]
    # A row whose crashes with the outcome come from too few provinces has no interval in either
    # regression, nor has one whose standard error rests on too few effective degrees of freedom,
    # and every other row has one. The second rule alone takes the interval of one row, which a
    # count of provinces does not see.
    few_provinces = shown.provinces_with_events < models.MIN_EVENT_PROVINCES
    few_degrees = shown.effective_df < models.MIN_EFFECTIVE_DF
    assert (shown.or_low.isna() == (few_provinces | few_degrees)).all()
    by_degrees = shown[few_degrees & ~few_provinces]
    assert [(row.outcome, row.zone, row.road) for row in by_degrees.itertuples()] == [
        ("serious", "urban crossing", "other road")
    ]
    cells = re.sub(r"<(td|th) [^>]*>", r"<\1>", text)
    for row in fatal.itertuples():
        road = {"autovía": "dual carriageway"}.get(row.road, row.road)
        printed = _odds_text(row.odds_ratio, row.or_low, row.or_high)
        assert (
            f"<th>{row.zone.capitalize()}</th><td>{road.capitalize()}</td>"
            f"<td>{row.crashes:,}</td><td>{printed}</td>" in cells
        ), row
    # Those rows are named under the table, with their crashes with a death and the provinces.
    thin = fatal[fatal.or_low.isna()]
    assert len(thin) > 1
    note = text[text.index(f"{severity._count(len(thin)).capitalize()} rows have no interval") :]
    note = note[: note.index("</p>")]
    assert (
        "their crashes with a death come from too few provinces (fewer than "
        f"{models.MIN_EVENT_PROVINCES}) for one clustered by province to be reliable" in note
    )
    for i, row in enumerate(thin.itertuples()):
        road = {"autovía": "dual carriageway"}.get(row.road, row.road)
        deaths, places = (severity._count(int(v)) for v in (row.events, row.provinces_with_events))
        provinces = " provinces" if i == 0 else ""
        assert f"{deaths} in {places}{provinces} for “{row.zone}, {road}”" in note, row
    # The caption names the rows whose interval rests on a few provinces, those and no other, and
    # says by how much it is probably too narrow.
    few = fatal[fatal.or_low.notna() & (fatal.effective_df < severity.FEW_EFFECTIVE_DF)]
    sentence = re.search(
        r"A few provinces carry much of the weight in the estimates for (.+?), whose intervals are "
        r"probably about (.+?) too narrow\.",
        text,
    )
    assert re.findall(r"“([^”]+)”", sentence.group(1)) == [
        f"{row.zone}, { {'autovía': 'dual carriageway'}.get(row.road, row.road) }"
        for row in few.itertuples()
    ]
    assert sentence.group(2) == "a fifth"
    assert (1 - 1 / few.cr2_width_ratio).between(0.15, 0.25).all()
    # What the last road type holds is said beside the table, as the codes it pools are named.
    assert (
        "“Other road” holds service and slip roads, local tracks, enclosed areas, cycle paths and "
        "tracks, and roads recorded only as “other”." in text
    )
    # The notes say how the table reads the locations and name each row whose own odds ratio and
    # the sum of its two terms lie outside each other's interval, with both.
    assert (
        'The page\'s <a href="severity.html#type-and-location">table of zone and road type '
        "together</a> reads each location from the regressions refitted with the two as one factor"
    ) in notes
    own, terms = fatal.or_low.notna(), fatal.or_low_terms.notna()
    apart = fatal[
        (own & ~fatal.odds_ratio_terms.between(fatal.or_low, fatal.or_high))
        | (terms & ~fatal.odds_ratio.between(fatal.or_low_terms, fatal.or_high_terms))
    ]
    assert not apart.empty
    for row in apart.itertuples():
        road = {"autovía": "dual carriageway"}.get(row.road, row.road)
        summed = _odds_text(row.odds_ratio_terms, row.or_low_terms, row.or_high_terms)
        # The sum's interval rests on a few provinces, and the notes say beside it what that means.
        assert row.effective_df_terms < severity.FEW_EFFECTIVE_DF
        assert 0.15 < 1 - 1 / row.cr2_width_ratio_terms < 0.225
        summed = f"{summed.removesuffix(')')}, probably about a fifth too narrow)"
        assert (
            f"for “{row.zone}, {road}” it gives {summed}, where the location's own "
            f"{row.crashes:,} crashes, {severity._count(int(row.events))} of them with a death, "
            f"give {_odds_text(row.odds_ratio, row.or_low, row.or_high)}" in notes
        ), row
    assert (
        "Each of the two readings of every other row lies inside the other's interval where there "
        "is one" in notes
    )
    # A row with no interval on either side can be set against nothing, and the notes name it.
    neither = fatal[~own & ~terms]
    assert len(neither) == 1
    road = {"autovía": "dual carriageway"}.get(neither.iloc[0].road, neither.iloc[0].road)
    assert f"neither reading of “{neither.iloc[0].zone}, {road}” has an interval" in notes
    # The specifications and the refits without each set of records read the locations the same
    # way: their model rows are those of the page's table.
    specifications = pd.read_csv(TABLES_DIR / "q3_location_sensitivity.csv")
    used = specifications[specifications.used.astype(bool)].set_index(["outcome", "zone", "road"])
    regimes = pd.read_csv(TABLES_DIR / "q3_regime_locations.csv")
    for row in locations.itertuples():
        key = (row.outcome, row.zone, row.road)
        assert used.loc[key, "odds_ratio"] == pytest.approx(row.odds_ratio, rel=1e-6), key
        matched = regimes[
            (regimes.outcome == row.outcome)
            & (regimes.zone == row.zone)
            & (regimes.road == row.road)
        ]
        assert (matched.odds_ratio - row.odds_ratio).abs().max() <= 1e-5 * row.odds_ratio or (
            row.is_reference and matched.empty
        ), key
    # The urban crossing's Catalan share is that of the crashes its row rests on, not the zone's.
    crossing = regimes[
        (regimes.outcome == "fatal")
        & (regimes.regime == "catalonia")
        & (regimes.zone == "urban crossing")
        & (regimes.road == "conventional")
    ].iloc[0]
    share = components._fmt_pct(crossing.crashes_in_regime / crossing.crashes, 0)
    assert f"the Catalan crashes, {share} of those it rests on: without them" in text
    assert f"those are {share} of the crashes its row rests on." in notes
    assert "of those on urban crossings" not in text


def test_a_table_1_row_added_up_from_its_two_terms_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import severity

    severity._facts()  # the committed tables pass

    def change(table: pd.DataFrame) -> pd.DataFrame:
        # One location of the regression for a death read off the sum of its zone and road-type
        # terms, as the page's table used to be, in place of its own level.
        row = table.index[(table.outcome == "fatal") & ~table.is_reference.astype(bool)][-1]
        for own, summed in (
            ("odds_ratio", "odds_ratio_terms"),
            ("or_low", "or_low_terms"),
            ("or_high", "or_high_terms"),
        ):
            table.loc[row, own] = table.loc[row, summed]
        return table

    _mutated_table(monkeypatch, severity, "q3_location_contrasts", change)
    with pytest.raises(ValueError, match="not added up from the two terms"):
        severity._facts()


def _change_rows(where: dict[str, str], **values: object):
    """A change to the rows of a table that hold ``where``, for ``_mutated_table``."""

    def change(table: pd.DataFrame) -> pd.DataFrame:
        rows = np.logical_and.reduce([table[column].eq(value) for column, value in where.items()])
        assert rows.any(), where
        for column, value in values.items():
            table.loc[rows, column] = value
        return table

    return change


WITHOUT_ANDALUSIA = {"outcome": "fatal", "regime": "andalusia_2016_2018"}
WITHOUT_BASQUES = {"outcome": "fatal", "regime": "basque_country"}
NO_INTERVAL = {"or_low": np.nan, "or_high": np.nan}
# What each statement on an odds ratio's interval rests on, broken in one table at a time: the
# table, the change, and the check that must stop the build.
BROKEN_INTERVALS = {
    "a recorded circumstance leaves its interval without a set of records": (
        "q3_regime_sensitivity",
        _change_rows({**WITHOUT_ANDALUSIA, "level": "wet"}, within_full_interval=False),
        "the odds ratio of every recorded circumstance in the regression for a death stays inside",
    ),
    "a second recorded circumstance has no interval": (
        "q3_regime_sensitivity",
        _change_rows(
            {"outcome": "fatal", "level": "wet"}, within_full_interval=np.nan, **NO_INTERVAL
        ),
        "the urban-motorway zone alone has none",
    ),
    "a missing-value level leaves the interval it has": (
        "q3_regime_sensitivity",
        _change_rows(
            {**WITHOUT_BASQUES, "predictor": "weather", "level": "unknown"},
            within_full_interval=False,
        ),
        "the missing-value levels that have an interval in the regression for a death stay inside",
    ),
    "another missing-value level moves most": (
        "q3_regime_sensitivity",
        _change_rows(
            {**WITHOUT_BASQUES, "predictor": "crash_type", "level": "not read"},
            odds_ratio_without=9.0,
            ratio_without_to_full=9.0,
        ),
        "of the others the weather 'not specified' without Madrid city's early records moves most",
    ),
    "a location with deaths in many provinces has no interval": (
        "q3_location_contrasts",
        _change_rows(
            {"outcome": "serious", "zone": "interurban road", "road": "motorway"}, **NO_INTERVAL
        ),
        "the locations without an interval, in either regression, are those whose crashes with the",
    ),
    "a location with deaths in few provinces has an interval": (
        "q3_location_contrasts",
        _change_rows(
            {"outcome": "fatal", "zone": "urban crossing", "road": "urban street"},
            or_low=1.21,
            or_high=2.83,
        ),
        "the locations without an interval, in either regression, are those whose crashes with the",
    ),
    "the Catalan level has an interval": (
        "q3_model_coefficients",
        _change_rows(
            {"outcome": "fatal", "predictor": "lighting", "level": "not read"},
            or_low=0.51,
            or_high=0.90,
        ),
        "neither it nor the levels that mark Barcelona city's crash type and the unread vehicle "
        "count have an interval",
    ),
    "a level left out of a refit has no crashes there": (
        "q3_regime_sensitivity",
        _change_rows(
            {**WITHOUT_BASQUES, "predictor": "surface", "level": "not read (city-year)"},
            crashes_without=0,
        ),
        "a missing-value level that one of those refits gives no odds ratio has crashes there",
    ),
    "the lighting read as recorded has an interval": (
        "q3_city_year_sensitivity",
        _change_rows(
            {"outcome": "fatal", "predictor": "lighting", "level": "not specified"},
            or_low_as_recorded=0.13,
            or_high_as_recorded=1.36,
        ),
        "'not specified' are levels of the regressions without an interval",
    ),
    "the road surface read as recorded has an interval": (
        "q3_city_year_sensitivity",
        _change_rows(
            {"outcome": "serious", "predictor": "surface", "level": "not specified"},
            or_low_as_recorded=1.27,
            or_high_as_recorded=4.59,
        ),
        "'not specified' are levels of the regressions without an interval",
    ),
    "the road surface read as recorded has no odds ratio": (
        "q3_city_year_sensitivity",
        _change_rows(
            {"outcome": "serious", "predictor": "surface", "level": "not specified"},
            odds_ratio_as_recorded=np.nan,
        ),
        "'not specified' are levels of the regressions without an interval",
    ),
    "the flag as published is fitted on another period than the page's": (
        "q3_junction_sensitivity",
        _change_rows({"outcome": "fatal", "fit": "from break"}, first_year=2024),
        "the page sets it over every year beside its own period's",
    ),
    "a location on few effective degrees of freedom has an interval": (
        "q3_location_contrasts",
        _change_rows(
            {"outcome": "serious", "zone": "urban crossing", "road": "other road"},
            or_low=1.62,
            or_high=2.09,
        ),
        "the locations without an interval, in either regression, are those whose crashes with the",
    ),
    "a row of the table loses its interval to the effective degrees of freedom": (
        "q3_location_contrasts",
        _change_rows(
            {"outcome": "fatal", "zone": "urban crossing", "road": "urban street"},
            provinces_with_events=25,
            effective_df=3.0,
        ),
        "in the regression for a death the first of the two rules alone takes them",
    ),
    "a few provinces carry a head-on collision's estimate on urban streets too": (
        "q3_zone_strata",
        _change_rows(
            {"outcome": "fatal", "stratum": "street", "level": "head-on collision"},
            effective_df=9.0,
        ),
        "of the odds ratios the page gives for urban streets alone, a few provinces carry much of",
    ),
    "a few provinces carry an estimate of another model variant": (
        "q3_adverse_conditions",
        _change_rows({"outcome": "fatal", "variant": "full", "level": "wet"}, effective_df=9.0),
        "of the model variants, a few provinces carry every estimate on urban streets alone and",
    ),
    "a few provinces carry the urban crossing's estimate in other rows than the first": (
        "q3_location_sensitivity",
        _change_rows(
            {
                "outcome": "fatal",
                "specification": "province_terms",
                "zone": "urban crossing",
                "road": "conventional",
            },
            effective_df=15.0,
        ),
        "of the intervals under each specification, a few provinces carry the urban crossing's in",
    ),
    "a few provinces carry the conventional interurban road's estimate in one row": (
        "q3_location_sensitivity",
        _change_rows(
            {
                "outcome": "fatal",
                "specification": "as_recorded",
                "zone": "interurban road",
                "road": "conventional",
            },
            effective_df=9.0,
        ),
        "of the intervals under each specification, a few provinces carry the urban crossing's in",
    ),
    "a few provinces make the interval of a sum wide enough to hold the location's own": (
        "q3_location_contrasts",
        _change_rows(
            {"outcome": "fatal", "zone": "urban crossing", "road": "other road"},
            cr2_width_ratio_terms=5.0,
        ),
        "the locations whose two readings lie apart do so with intervals that allow for a few",
    ),
    "rain on interurban roads no longer clear of 1": (
        "q3_adverse_conditions",
        _change_rows({"outcome": "fatal", "variant": "interurban", "level": "rain"}, or_high=1.01),
        "the interval for rain lies below 1 in every variant that has it but the one fitted on",
    ),
    "rain on urban streets clear of 1": (
        "q3_adverse_conditions",
        _change_rows({"outcome": "fatal", "variant": "street", "level": "rain"}, or_high=0.99),
        "the interval for rain lies below 1 in every variant that has it but the one fitted on",
    ),
    "a pedestrian struck by one vehicle on urban streets no longer clear of 1": (
        "q3_one_vehicle_types",
        _change_rows(
            {"outcome": "fatal", "stratum": "street", "level": "pedestrian struck"}, or_low=0.99
        ),
        "with one vehicle each of the two goes with a death more strongly than a side or",
    ),
    "most run-offs have two vehicles": (
        "q3_one_vehicle_types",
        _change_rows(
            {"outcome": "fatal", "stratum": "street", "level": "run-off or overturn"},
            share_one_vehicle=0.4,
        ),
        "most crashes in which a pedestrian was struck and most run-offs have one vehicle",
    ),
    "a few provinces carry an odds ratio with one vehicle": (
        "q3_one_vehicle_types",
        _change_rows(
            {"outcome": "fatal", "stratum": "street", "level": "run-off or overturn"},
            effective_df=11.0,
        ),
        "of the odds ratios the page gives for urban streets alone, a few provinces carry much of",
    ),
    "the odds ratios with one vehicle come from another fit": (
        "q3_one_vehicle_types",
        _change_rows(
            {"outcome": "fatal", "stratum": "all zones", "level": "pedestrian struck"},
            odds_ratio_same_vehicles=6.0,
        ),
        "with one vehicle the two crash types' odds ratios rest on the terms of the same fits",
    ),
    "the profiles are fitted as recorded": (
        "q3_profiles",
        lambda t: t.assign(recorded_death_within_30_days=t.death_within_30_days),
        "the fitted share with a death of one crash profile lies far from the recorded one",
    ),
    "a street of the year after is coded neither as a street nor as other": (
        "q3_road_coding",
        _change_rows({"region": "Catalonia", "year": 2025}, street_coded_other=82),
        "again and the rest as other, which the regressions leave so",
    ),
    "a few provinces make an interval wide enough to hold 1": (
        "q3_location_contrasts",
        _change_rows(
            {"outcome": "fatal", "zone": "urban crossing", "road": "conventional"},
            cr2_width_ratio=5.0,
        ),
        "Table 1 row that rests on a few provinces, stays on its side of 1",
    ),
    "without Catalonia the urban crossing lies outside the wider interval too": (
        "q3_model_coefficients",
        _change_rows(
            {"outcome": "fatal", "predictor": "zone", "level": "urban crossing"},
            cr2_width_ratio=1.0,
        ),
        "without Catalonia no refit leaves its interval but the urban-crossing zone's",
    ),
    "the vehicle count is unread in another number of crashes": (
        "q3_recording_regime",
        _change_rows({"predictor": "vehicles", "level": "not read"}, crashes=2_305),
        "the regressions leave the vehicle count unread in the crashes with a pedestrian struck of",
    ),
    "the fit from the break gives another odds ratio than the period's": (
        "q3_junction_sensitivity",
        _change_rows(
            {"outcome": "fatal", "fit": "from break", "treatment": "flip"}, odds_ratio=0.71
        ),
        "the page sets it over every year beside its own period's",
    ),
}


@pytest.mark.parametrize("broken", BROKEN_INTERVALS)
def test_a_statement_on_an_interval_the_tables_no_longer_support_stops_the_build(
    monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    from dgt_stats.site import severity

    name, change, message = BROKEN_INTERVALS[broken]
    for module in (severity, site_numbers):
        _mutated_table(monkeypatch, module, name, change)
    with pytest.raises(ValueError, match=re.escape(message)):
        severity._facts()


def test_an_odds_ratio_is_never_quoted_with_an_empty_interval() -> None:
    from dgt_stats.site import severity

    assert severity._ci(2.0, 1.5, 2.5) == severity._ci_if_any(2.0, 1.5, 2.5) == "2.00 (1.50–2.50)"
    assert severity._ci_if_any(2.0, np.nan, np.nan) == "2.00 (no interval)"
    row = pd.Series({"odds_ratio": 2.0, "or_low": np.nan, "or_high": np.nan})
    ratio = pd.Series({"ratio": 2.0, "ratio_low": 1.5, "ratio_high": np.nan})
    for quoted in (
        lambda: severity._ci(2.0, np.nan, 2.5),
        lambda: severity._ci_of(row),
        lambda: severity._interval(row),
        lambda: severity._ratio_ci(ratio),
    ):
        with pytest.raises(ValueError, match="an interval it does not have"):
            quoted()


def test_an_end_of_the_range_of_the_other_circumstances_is_named_in_full() -> None:
    from dgt_stats.site import severity

    terms = pd.DataFrame(
        {
            "predictor": ["crash_type", "surface", "surface"],
            "level": ["run-off or overturn", "wet", "snow or ice"],
            "predictor_label": ["Crash type", "Road surface", "Road surface"],
            "odds_ratio": [2.17, 0.73, 0.6],
            "or_low": [1.85, 0.67, np.nan],
            "or_high": [2.56, 0.79, np.nan],
        }
    ).set_index(["predictor", "level"])
    # The sentence has just named two crash types; a term of another field needs the field's name.
    assert severity._range_end(terms.iloc[0]) == "“run-off or overturn” (2.17, 1.85–2.56)"
    assert severity._range_end(terms.iloc[1]) == "the road surface “wet” (0.73, 0.67–0.79)"
    with pytest.raises(ValueError, match="an interval it does not have"):
        severity._range_end(terms.iloc[2])


def test_an_empty_flag_is_not_an_odds_ratio_outside_its_interval(tmp_path: Path) -> None:
    from dgt_stats.site import severity

    # As the tables are read: a flag column with an empty cell holds True, False and a missing
    # value, which is neither.
    path = tmp_path / "flags.csv"
    path.write_text("level,within_full_interval\na,True\nb,False\nc,\n", encoding="utf-8")
    assert list(severity._leaves(pd.read_csv(path)).level) == ["b"]
    path.write_text("level,within_full_interval\na,True\nb,False\n", encoding="utf-8")
    assert list(severity._leaves(pd.read_csv(path)).level) == ["b"]


def test_the_note_on_the_rows_without_an_interval_follows_their_number() -> None:
    from dgt_stats import models
    from dgt_stats.site import severity

    rows = pd.DataFrame(
        {
            "zone": ["street", "urban crossing"],
            "road": ["other road", "autovía"],
            "events": [26, 1],
            "provinces_with_events": [10, 1],
        }
    )
    limit = f"too few provinces (fewer than {models.MIN_EVENT_PROVINCES}) for one clustered by"
    assert severity._thin_note(rows.iloc[:0]) == ""
    assert severity._thin_note(rows.iloc[1:]) == (
        f" One row has no interval: its crashes with a death come from {limit} province to be "
        "reliable, one in one province for “urban crossing, dual carriageway”."
    )
    assert severity._thin_note(rows) == (
        f" Two rows have no interval: their crashes with a death come from {limit} province to be "
        "reliable, 26 in 10 provinces for “street, other road” and one in one for “urban "
        "crossing, dual carriageway”."
    )


def test_the_note_on_the_rows_resting_on_a_few_provinces_follows_their_number() -> None:
    from dgt_stats.site import severity

    rows = pd.DataFrame(
        {
            "zone": ["interurban road", "urban crossing", "street"],
            "road": ["autovía", "conventional", "other road"],
            "or_low": [3.6, 3.2, np.nan],
            "effective_df": [9.8, severity.FEW_EFFECTIVE_DF, 3.0],
            "cr2_width_ratio": [1.23, 1.5, np.nan],
        }
    )
    # A row on as many degrees of freedom as the limit is not one of them, nor is one without an
    # interval.
    assert list(severity._on_few(rows).road) == ["autovía"]
    assert severity._few_note(rows.iloc[:0]) == ""
    assert severity._few_note(rows.iloc[:1]) == (
        " A few provinces carry much of the weight in the estimate for “interurban road, dual "
        "carriageway”, whose interval is probably about a fifth too narrow."
    )
    assert severity._few_note(rows.iloc[:2]) == (
        " A few provinces carry much of the weight in the estimates for “interurban road, dual "
        "carriageway” and “urban crossing, conventional”, whose intervals are probably about a "
        "fifth to a third too narrow."
    )
    assert severity._few_crossings_note(rows.iloc[:2]) == (
        " In the first two rows a few provinces carry much of the weight in the estimate for the "
        "urban crossing, so those intervals are probably about a fifth to a third too narrow."
    )


def test_how_much_too_narrow_an_interval_is_follows_its_width_ratio() -> None:
    from dgt_stats.site import severity

    # An interval that would be 1.25 times as wide is a fifth too narrow; the words are those of
    # the nearest share, and of the two ends where the rows differ.
    for ratio, words in (
        (1.12, "a tenth"),
        (1.25, "a fifth"),
        (1.36, "a quarter"),
        (1.5, "a third"),
    ):
        assert severity._too_narrow(pd.Series([ratio, ratio])) == f"about {words}"
    assert severity._too_narrow(pd.Series([1.5, 1.12, 1.25])) == "about a tenth to a third"
    # Beside an odds ratio it stands with the interval, where that rests on a few provinces.
    few = {"odds_ratio": 2.0, "or_low": 1.5, "or_high": 2.5, "cr2_width_ratio": 1.25}
    for degrees, quoted in (
        (11.9, "2.00 (1.50–2.50, probably about a fifth too narrow)"),
        (severity.FEW_EFFECTIVE_DF, "2.00 (1.50–2.50)"),
    ):
        assert severity._ci_on_few(pd.Series({**few, "effective_df": degrees})) == quoted
    none = {"or_low": np.nan, "or_high": np.nan, "cr2_width_ratio": np.nan, "effective_df": 3.0}
    assert severity._ci_on_few(pd.Series({**few, **none})) == "2.00 (no interval)"
    # Allowing for it widens the interval by that ratio on the log scale, about the estimate.
    row = pd.Series({"odds_ratio": 2.0, "or_low": 1.0, "or_high": 4.0, "cr2_width_ratio": 1.5})
    assert severity._allowing_for_few(row) == pytest.approx((2 / 2**1.5, 2 * 2**1.5))


def test_the_intervals_on_urban_streets_alone_are_said_to_rest_on_a_few_provinces(
    built: Path,
) -> None:
    # Fitted on urban streets alone, a few provinces carry much of the weight in two of the five
    # odds ratios the page gives, rain's and a wet surface's. It says so once beside them, and the
    # notes once under the table of the model variants, each with by how much the intervals are
    # probably too narrow. A run-off and a pedestrian struck are given with one vehicle, on enough
    # provinces.
    from dgt_stats import models
    from dgt_stats.site import severity

    text = _plain((built / "severity.html").read_text(encoding="utf-8"))
    notes = _plain((built / "data.html").read_text(encoding="utf-8"))
    strata = pd.read_csv(TABLES_DIR / "q3_zone_strata.csv")
    street = strata[(strata.outcome == "fatal") & (strata.stratum == "street")].set_index("level")
    named = ["rain", "wet"]
    assert (street.loc[named, "effective_df"] < severity.FEW_EFFECTIVE_DF).all()
    assert street.loc["head-on collision", "effective_df"] >= severity.FEW_EFFECTIVE_DF
    one = pd.read_csv(TABLES_DIR / "q3_one_vehicle_types.csv")
    assert (one.effective_df >= severity.FEW_EFFECTIVE_DF).all()
    assert (1 - 1 / street.loc[named, "cr2_width_ratio"]).between(0.15, 0.25).all()
    sentence = (
        "A few provinces carry much of the weight in the two estimates on urban streets, so their "
        "intervals are probably about a fifth too narrow."
    )
    assert text.count(sentence) == 1
    variants = pd.read_csv(TABLES_DIR / "q3_adverse_conditions.csv")
    few = variants.effective_df < severity.FEW_EFFECTIVE_DF
    assert (few == (variants.variant == "street")).all()
    assert (1 - 1 / variants.cr2_width_ratio[few]).between(0.08, 0.36).all()
    # Every variant has a row for each condition it does not leave out, rain on urban streets
    # among them, the one whose interval includes 1.
    for (_, key), rows in variants.groupby(["outcome", "variant"]):
        drop = models.ADVERSE_VARIANTS[key]["drop"]
        kept = [pair for pair in models.ADVERSE_LEVELS if pair[0] not in drop]
        assert list(zip(rows.predictor, rows.level, strict=True)) == kept, key
    rain = variants[(variants.outcome == "fatal") & (variants.level == "rain")]
    rain = rain.set_index("variant")
    assert list(rain.index[rain.or_high > 1]) == ["street"] and rain.or_low["street"] < 1
    on_streets = rain.loc["street"]
    assert (
        f"includes 1 on urban streets ({on_streets.odds_ratio:.2f}, {on_streets.or_low:.2f}–"
        f"{on_streets.or_high:.2f})" in text
    )
    assert (
        "A variant that leaves a condition out has no row for it. On urban streets alone a few "
        "provinces carry much of the weight in each estimate, so those intervals are probably about "
        "a tenth to a third too narrow." in notes
    )
    # The same numbers stand in every table that gives the odds ratio.
    keys = ["outcome", "variant", "predictor", "level"]
    by_stratum = strata.assign(
        variant=strata.stratum.map({"street": "street", "interurban road": "interurban"})
    ).set_index(keys)
    apart = variants[variants.variant.isin(["street", "interurban"])].set_index(keys)
    for name in ("odds_ratio", "effective_df", "cr2_width_ratio"):
        assert np.allclose(apart[name], by_stratum.loc[apart.index, name], rtol=1e-5), name


def test_the_specifications_resting_on_a_few_provinces_are_named_under_their_table(
    built: Path,
) -> None:
    # Whatever keeps the outcome out of the predictors, a few provinces carry much of the weight in
    # the urban crossing's estimate, but where the Catalan crashes are left out or read as
    # recorded. The notes say which rows of their table those are and by how much the intervals
    # are probably too narrow.
    from dgt_stats.site import severity

    table = pd.read_csv(TABLES_DIR / "q3_location_sensitivity.csv")
    table = table[(table.outcome == "fatal") & (table.road == "conventional")]
    crossing = table[table.zone == "urban crossing"]
    others = table[table.zone == "interurban road"]
    few = crossing.effective_df < severity.FEW_EFFECTIVE_DF
    assert list(crossing.specification[~few]) == ["without_catalonia", "as_recorded"]
    assert (others.effective_df >= severity.FEW_EFFECTIVE_DF).all()
    assert (1 - 1 / crossing.cr2_width_ratio[few]).between(0.15, 0.225).all()
    caption = (
        "Only the last specification lets the outcome in. In the first four rows a few provinces "
        "carry much of the weight in the estimate for the urban crossing, so those intervals are "
        "probably about a fifth too narrow."
    )
    page = (built / "data.html").read_text(encoding="utf-8")
    [printed] = [part for part in re.findall(r"<table>.*?</table>", page, re.S) if caption in part]
    rows = re.findall(r"<tr>.*?</tr>", printed.partition("<tbody>")[2], re.S)
    # Its rows are those of the table, in that order, so that the first four are the four.
    assert few.tolist() == [i < 4 for i in range(len(rows))]
    for row, own, other in zip(rows, crossing.itertuples(), others.itertuples(), strict=True):
        cells = [_plain(cell) for cell in re.findall(r"<td[^>]*>(.*?)</td>", row)]
        assert cells[0] == _odds_text(other.odds_ratio, other.or_low, other.or_high)
        assert cells[-1] == _odds_text(own.odds_ratio, own.or_low, own.or_high)


def test_the_forest_caption_notes_the_level_held_by_one_set_of_records(built: Path) -> None:
    captions = site.read_captions()
    refits = pd.read_csv(TABLES_DIR / "q3_regime_sensitivity.csv")
    fatal = refits[(refits.outcome == "fatal") & ~refits.is_nuisance.astype(bool)]
    held = fatal[1 - fatal.crashes_without / fatal.crashes > 0.5]
    assert ("madrid_city_2016_2018", "urban motorway or dual carriageway") in set(
        zip(held.regime, held.level, strict=True)
    )
    caption = captions["s1_forest_fatal"]
    # A circumstance without an interval is drawn as its marker alone, with a label that says so.
    # The caption gives the intervals where they are reliable, and the note under the page's table
    # of locations says what makes one so.
    drawn = pd.read_csv(TABLES_DIR / "q3_model_coefficients.csv")
    drawn = drawn[(drawn.outcome == "fatal") & (drawn.predictor != "year")]
    drawn = drawn[drawn.odds_ratio.notna() & ~drawn.is_nuisance.astype(bool)]
    alone = drawn[drawn.or_low.isna()]
    assert list(alone.level) == ["urban motorway or dual carriageway"]
    assert "against reference levels (hollow), with 95% intervals where reliable, Spain" in caption
    page = _visible((built / "severity.html").read_text(encoding="utf-8"))
    assert "from too few provinces (fewer than" in page
    assert "for one clustered by province to be reliable" in page
    # Zone and road type are drawn as two terms, whose sum does not describe every location: the
    # caption sends the reader to the page's table of locations, which reads each on its own
    # crashes.
    assert "; read zone and road type together in the location table;" in caption
    assert "zone and road type are read together" not in caption
    for row in held.itertuples():
        assert f"most “{row.level}”" in caption, row.level
    # The refits' numbers carry their noun, in the order the levels are named.
    values = " and ".join(f"{row.odds_ratio_without:.2f}" for row in held.itertuples())
    assert len(held) == 2
    assert f": without those records the two odds ratios are {values}." in caption
    # The fields left unread because they are recorded according to the outcome are named: the
    # Catalan records', Barcelona city's and the city-years'; and the one left unread without that
    # reason, the Catalan weather.
    cells = features.city_years_not_read(pd.read_csv(TABLES_DIR / "q3_city_year_recording.csv"))
    from dgt_stats.site import severity

    assert (
        "fields recorded according to the outcome are not read (the Catalan lighting, road "
        "surface and alignment, Barcelona city's crash type and fields of "
        f"{severity._count(len(cells))} city-years), nor the Catalan weather or some vehicle counts"
    ) in caption


def test_the_coding_breaks_name_the_records_outside_catalonia(built: Path) -> None:
    data = (built / "data.html").read_text(encoding="utf-8")
    breaks = data[data.index('id="coding-breaks"') :]
    breaks = breaks[: breaks.index("<h2", 1)]
    for place in ("Barcelona city", "Madrid city", "Basque Country", "Andalusia"):
        assert place in breaks, place
    assert 'href="tables/dgt_audit_place_coding.csv"' in breaks
    assert 'href="tables/dgt_audit_fall_coding.csv"' in breaks
    places = pd.read_csv(TABLES_DIR / "dgt_audit_place_coding.csv")
    madrid = places[places.place.eq("Madrid city")].set_index("year").zone_4
    last = dgt_coding.EARLY_LAST_YEAR
    early = madrid.loc[:last]
    share = float(early.sum()) / float(places.zone_4.sum())
    assert (
        "In the same years they give the urban-motorway zone to "
        + components._join([f"{int(v):,}" for v in early])
        + f" crashes, {components._fmt_pct(share, 0)} of all the crashes with that zone in "
        "2016–2025, and to eight after."
    ) in breaks
    assert int(madrid.loc[last + 1 :].sum()) == 8
    falls = pd.read_csv(TABLES_DIR / "dgt_audit_fall_coding.csv").dropna(subset=["cat_file_falls"])
    assert falls.falls_match.astype(bool).all()
    # Every crash type in the methodology's own words: the Catalan code read as a fall.
    assert "reads the overturn code of the Catalan records as a fall" in breaks
    # The Catalan records give falls that code except Barcelona city's of the first year, which
    # give it mostly to those with a death or a hospital admission within 24 hours, as the city
    # table shows: as many as the Catalan file's falls in the city, and the rest had neither.
    city = pd.read_csv(TABLES_DIR / "dgt_audit_city_coding.csv").set_index("year")
    first = int(city.index.min())
    text = " ".join(components.html.unescape(re.sub(r"<[^>]+>", " ", breaks)).split())
    assert (
        "They give falls the code for an overturn on the carriageway, except Barcelona city's "
        f"records of {first} (below)"
    ) in text
    severe, coded = int(city.loc[first, "severe_code_9"]), int(city.loc[first, "code_9"])
    assert (severe, coded) == (16, 25) and city.loc[first, "cat_file_falls"] == severe
    assert (
        f"In {first} they give most falls without such an outcome the code for other run-offs to "
        f"the right ({int(city.code_19[first]):,} crashes, against {int(city.code_19[first + 1])} "
        f"in {first + 1}) and the overturn code to only {coded} crashes, against "
        f"{int(city.code_9[first + 1])}, {severe} of them with such an outcome, as many as the "
        "Servei Català de Trànsit's file counts falls in the city."
    ) in text
    assert "give the overturn code only to the falls" not in text
    assert 'href="tables/dgt_audit_city_coding.csv"' in breaks


def test_madrid_citys_unrecorded_conditions_are_named_with_their_years(built: Path) -> None:
    # The weather, the visibility and the traffic level are not specified in most of the city's
    # crashes of the same three years, and in almost none after.
    pct = components._fmt_pct
    item = _coding_item(built, "Some records leave the weather and other conditions unrecorded")
    places = pd.read_csv(TABLES_DIR / "dgt_audit_place_coding.csv")
    madrid = places[places.place.eq("Madrid city")].set_index("year")
    fields = ["weather_not_specified", "visibility_not_specified", "traffic_level_not_specified"]
    shares = madrid[fields].div(madrid.crashes, axis=0)
    blank = shares.gt(0.5)
    assert blank.all(axis=1).equals(blank.any(axis=1))
    assert list(shares.index[blank.all(axis=1)]) == [2016, 2017, 2018]
    early, after = shares.loc[:2018], shares.loc[2019:]
    low, high = pct(early.min(axis=None), 0), pct(early.max(axis=None), 0)
    assert (
        "Madrid city's give the weather, the visibility and the traffic level “not specified” to "
        f"{low}–{high} of their crashes a year in 2016–2018 and to at most "
        f"{pct(after.max(axis=None))} after" in item
    )


def _coding_breaks_text(built: Path) -> str:
    breaks = _plain((built / "data.html").read_text(encoding="utf-8"))
    breaks = breaks[breaks.index("Coding breaks in the police records") :]
    return breaks[: breaks.index("Missing values and regional recording")]


def _shares(values: pd.Series) -> str:
    """The range of some shares as the pages print it, to the whole per cent."""
    low, high = (f"{100 * value:.0f}%" for value in (values.min(), values.max()))
    return low if low == high else f"{low}–{high}"


def test_the_coding_breaks_say_which_records_count_pedestrians_among_the_vehicles(
    built: Path,
) -> None:
    # The share of the crashes with a pedestrian struck that have one vehicle, province by province
    # and year by year from the detectors' counts: under half in the four Catalan provinces in one
    # year, and at least 70% in every other province-year.
    detectors = pd.read_csv(TABLES_DIR / "dgt_audit_detectors.csv")
    share = detectors.pedestrian_one_vehicle / detectors.pedestrian_crashes
    low = share < 0.5
    assert (low == detectors.pedestrians_among_vehicles.astype(bool)).all()
    counted = detectors[low]
    assert sorted(counted.province_name) == ["Barcelona", "Girona", "Lleida", "Tarragona"]
    (year,) = set(counted.year)
    assert share[~low].min() > 0.7
    catalan = detectors.province.astype(str).isin(features.CATALAN_PROVINCES)

    def yearly(rows: pd.DataFrame) -> pd.Series:
        sums = rows.groupby("year")[["pedestrian_one_vehicle", "pedestrian_crashes"]].sum()
        return sums.pedestrian_one_vehicle / sums.pedestrian_crashes

    breaks = _coding_breaks_text(built)
    assert (
        f"In {year} the Catalan records count the pedestrians struck among the vehicles: "
        f"{counted.pedestrian_one_vehicle.sum()} of their {counted.pedestrian_crashes.sum():,} "
        f"crashes with a pedestrian struck have one vehicle, against "
        f"{_shares(yearly(detectors[catalan]).drop(year))} in their other years and "
        f"{_shares(yearly(detectors[~catalan]))} a year elsewhere. A rule read on every province "
        "and year, fewer than 50% of those crashes with one vehicle, finds the four Catalan "
        "provinces that year and no other province-year" in breaks
    )
    assert "the association analysis leaves the vehicle count of those crashes unread." in breaks
    # It is an item of the first list, of the changes that move a count a reader could compare.
    items = _coding_items(built)
    (place,) = [i for i, item in enumerate(items) if "count the pedestrians struck among" in item]
    assert place < next(i for i, item in enumerate(items) if item.startswith("The island field"))


def _named_years(rows: pd.DataFrame, words) -> str:
    """Cities with their years, those in Catalonia last, as the coding breaks list them."""
    texts = {
        city: f"{city} in {words(part.sort_values('year'))}" for city, part in rows.groupby("city")
    }
    catalan = set(rows.city[rows.province.astype(str).isin(features.CATALAN_PROVINCES)])
    others = ", ".join(texts[city] for city in sorted(set(texts) - catalan))
    inside = components._join([texts[city] for city in sorted(catalan)])
    return f"{others} and, in Catalonia, {inside}"


def _refitted(level: str, regime: str) -> pd.DataFrame:
    refits = pd.read_csv(TABLES_DIR / "q3_regime_sensitivity.csv")
    return refits[refits.level.eq(level) & refits.regime.eq(regime)].set_index("outcome")


def test_the_coding_breaks_name_the_cities_whose_junction_share_jumps(built: Path) -> None:
    # Spain's yearly share hides jumps of fifteen points or more in single cities' records, found
    # here from the counts: at least 300 crashes in both years, and at least 100 of them moved.
    table = pd.read_csv(TABLES_DIR / "q3_city_junction_hour.csv")
    share = table.at_junction / table.crashes
    before = table.assign(share=share).set_index(["municipality", "year"])[["crashes", "share"]]
    last = before.reindex(pd.MultiIndex.from_arrays([table.municipality, table.year - 1]))
    change = share - last.share.to_numpy()
    smaller = np.minimum(table.crashes, last.crashes.to_numpy())
    jumps = change.abs().ge(0.15) & (smaller >= 300) & (change.abs() * smaller >= 100)
    assert (jumps == table.junction_jump.astype(bool)).all()
    rows = table.assign(share=share, last=share - change)[jumps]
    breaks = _coding_breaks_text(built)
    assert (
        "The share of a city's crashes coded at a junction changes by 15 points or more from one "
        "year to the next in the records of "
        + _named_years(
            rows,
            lambda part: components._join(
                [
                    f"{r.year} ({100 * r.last:.0f}% to {100 * r.share:.0f}%)"
                    for r in part.itertuples()
                ]
            ),
        )
        + ", counting cities with at least 300 crashes in both years and 100 crashes moved"
        in breaks
    )
    # The total of the junction item says that it hides them.
    assert "a total that hides jumps in single cities' records (below)" in breaks
    # The regressions are refitted without the years in which such a city's share lies that far
    # below its highest: the odds ratios are the table's, and lie inside the published intervals.
    refit = _refitted("at a junction", "low_junction_years")
    assert refit.within_full_interval.eq(True).all() and (refit.odds_ratio_without < 1).all()
    death, serious = refit.loc["fatal"], refit.loc["serious"]
    assert (
        "The association analysis reads the flag there as recorded: without the crashes of the "
        "years in which such a city's share lies that far below its highest, the junction's odds "
        f"ratio goes from {death.odds_ratio:.2f} to {death.odds_ratio_without:.2f} for a death and "
        f"from {serious.odds_ratio:.2f} to {serious.odds_ratio_without:.2f} for a death or a "
        "hospitalisation." in breaks
    )


def test_the_coding_breaks_name_the_records_that_give_hour_0_to_crashes_in_daylight(
    built: Path,
) -> None:
    from dgt_stats.site import data as data_page

    table = pd.read_csv(TABLES_DIR / "q3_city_junction_hour.csv")
    filled = table.hour_zero_daylight.ge(5) & (table.hour_zero_daylight >= 0.03 * table.crashes)
    assert (filled == table.hour_filled.astype(bool)).all()
    rows = table[filled]
    # A crash between midnight and 00:59 is not in daylight in Spain on any day of the year, and
    # most of those city-years' crashes at hour 0 are coded so.
    assert rows.hour_zero_daylight.sum() > 0.75 * rows.hour_zero.sum()
    breaks = _coding_breaks_text(built)
    refit = _refitted("00-06", "hour_zero_filled")
    assert refit.within_full_interval.eq(True).all() and (refit.odds_ratio_without > 1).all()
    assert (
        "The records of "
        + _named_years(rows, lambda part: data_page._runs(part.year))
        + " seem to give hour 0 to crashes whose hour was not recorded: "
        f"{rows.hour_zero_daylight.sum()} of their {rows.hour_zero.sum()} crashes at that hour are "
        "coded in daylight. The association analysis reads them as crashes between midnight and "
        "06:59; without them, the odds ratio of those hours " in breaks
    )
    moves = breaks[breaks.index("without them, the odds ratio of those hours ") :]
    for outcome, words in (("fatal", "for a death"), ("serious", "for a death or a hospital")):
        full, without = (
            f"{refit.loc[outcome, name]:.2f}" for name in ("odds_ratio", "odds_ratio_without")
        )
        expected = f"at {full} {words}" if full == without else f"from {full} to {without} {words}"
        assert expected in moves, outcome


def test_an_odds_ratio_that_does_not_move_is_said_to_stay() -> None:
    from dgt_stats.site import data as data_page

    def moves(death: tuple[float, float], serious: tuple[float, float]) -> str:
        rows = pd.DataFrame(
            [death, serious],
            columns=["odds_ratio", "odds_ratio_without"],
            index=["fatal", "serious"],
        )
        return data_page._refit_moves(rows)

    both = "for a death and {} for a death or a hospitalisation"
    assert moves((0.7, 0.69), (0.88, 0.86)) == f"goes from 0.70 to 0.69 {both}".format(
        "from 0.88 to 0.86"
    )
    assert moves((1.449, 1.453), (1.251, 1.25)) == f"stays at 1.45 {both}".format("at 1.25")
    assert moves((0.7, 0.69), (1.251, 1.25)) == f"goes from 0.70 to 0.69 {both}".format(
        "stays at 1.25"
    )


def test_the_explorer_reads_the_catalan_overturn_code_as_the_analysis_does(built: Path) -> None:
    # The explorer's notes say how it reads the Catalan overturn code and that a note names the
    # records coding the crash type their own way; the methodology says the same of the explorer.
    explorer = " ".join(
        components.html.unescape(
            re.sub(r"<[^>]+>", " ", (built / "crash-explorer.html").read_text(encoding="utf-8"))
        ).split()
    )
    # Barcelona city's records of the first year are left out of the Catalan coding of falls, and
    # what they do instead is said.
    first = int(pd.read_csv(TABLES_DIR / "dgt_audit_city_coding.csv").year.min())
    assert (
        "The four Catalan provinces' records never use DGT's code for a fall and give falls the "
        f"code for an overturn on the carriageway, except Barcelona city's records of {first}, "
        "which give it mostly to the falls with a death or a hospital admission within 24 hours, "
        "as many as the Servei Català de Trànsit's file counts in the city (16 of the 25 crashes "
        "they code so), and most other falls the code for other run-offs to the right, counted as "
        "a run-off. The overturn code counts as a fall in the Catalan records, as the analysis of "
        "crash circumstances reads it"
    ) in explorer
    assert "which give it only to the falls" not in explorer
    assert (
        "Some records also code the crash type their own way in some years, and Barcelona city's "
        "give it according to the outcome"
    ) in explorer
    data = (built / "data.html").read_text(encoding="utf-8")
    breaks = data[data.index('id="coding-breaks"') :]
    breaks = breaks[: breaks.index("<h2", 1)]
    assert "The crash explorer reads that code as a fall too" in breaks
    assert 'href="crash-explorer.html"' in breaks
    # The analysis is refitted without four of the sets of records listed there, named one by one:
    # Barcelona city's leave with Catalonia's, and the city-years never do.
    named = components._join(list(features.REGIME_RECORDS.values()))
    assert len(features.REGIME_RECORDS) == 4 and "Barcelona" not in named
    assert f"It is refitted without {named} in turn." in components.html.unescape(breaks)
    assert "without each of the sets of records below" not in breaks
    # Both read the same code in the same provinces.
    assert features.CATALAN_FALL_CODE == dgt_coding.OVERTURN_CODE


def test_the_explorer_counts_by_no_field_left_unread_in_some_city_years(built: Path) -> None:
    # The explorer counts crashes by none of the fields that the association analysis leaves unread
    # in some city-years, whose records fill them in by the outcome. So those records change none of
    # its figures, and its page names neither them nor their fields. The build checks the rule
    # (test_tool_guards.py); the page on crash circumstances and the methodology name the records.
    from dgt_stats import crash_cells

    city_years = pd.read_csv(TABLES_DIR / "q3_city_year_recording.csv", dtype={"municipality": str})
    cells = features.city_years_not_read(city_years)
    unread = {field for fields in cells.fields for field in fields}
    assert unread
    read = {*crash_cells.COLUMNS, *crash_cells.DIMENSIONS}
    assert not read & {str(features.PREDICTORS[name]["source"]) for name in unread}
    assert not read & unread
    explorer = _plain((built / "crash-explorer.html").read_text(encoding="utf-8"))
    for city in cells.city.unique():
        assert city not in explorer
    for name in unread:
        assert f"the {features.PREDICTOR_LABELS[name].lower()}" not in explorer
    sources = (PROJECT_ROOT / "docs" / "data_sources.md").read_text(encoding="utf-8")
    assert (
        "change none of the explorer's figures, which count crashes by none of those fields; the "
        "build stops if they ever do."
    ) in " ".join(sources.split())


def test_the_explorer_says_what_its_interval_covers(built: Path) -> None:
    # The interval beside a fatal share is a Wilson interval of the crashes selected: it takes each
    # crash as independent and one share for the whole selection, whatever years it pools. The page
    # says so and links the definition of such an interval.
    page = (built / "crash-explorer.html").read_text(encoding="utf-8")
    assert (
        '<p>The <a href="data.html#interval-95">95% interval</a> of a fatal share allows for '
        "chance only, taking each crash as independent; it does not cover ordinary differences "
        "between years or changes in how crashes are recorded.</p>"
    ) in page
    data = (built / "data.html").read_text(encoding="utf-8")
    assert '<dt id="interval-95">95% interval</dt>' in data


def test_the_catalan_falls_are_qualified_wherever_the_pages_name_them(built: Path) -> None:
    # Barcelona city's records of the first year give most falls without a death or a hospital
    # admission within 24 hours the code for other run-offs, so no page says that every Catalan
    # record gives falls the overturn code without saying so.
    from dgt_stats import regions, source_profile

    first = int(pd.read_csv(TABLES_DIR / "dgt_audit_city_coding.csv").year.min())
    data = " ".join(
        components.html.unescape(
            re.sub(r"<[^>]+>", " ", (built / "data.html").read_text(encoding="utf-8"))
        ).split()
    )
    assert (
        "give falls the code for an overturn on the carriageway, except Barcelona city's records "
        f"of {first}, which give the code for other run-offs to the right to most falls without a "
        "death or a hospital admission within 24 hours"
    ) in data
    # The page that lists them also names the regions whose records move crashes between road
    # groups, each with its item's figures; the sources page links the list.
    moves = pd.read_csv(TABLES_DIR / "dgt_audit_road_breaks.csv")
    movers = [regions.possessive(name) for name in sorted(set(moves.community) - {"Catalonia"})]
    counted = {4: "four", 5: "five"}[len(movers)]
    item = _coding_item(
        built, f"The records of {counted} other regions move crashes from one road group to another"
    )
    assert all(f"in {name}, " in item for name in movers)
    row = source_profile._dgt_artefacts()
    assert (
        f"the Catalan provinces code falls as overturns (Barcelona city's records of {first} code "
        "most of those without a death or a hospital admission within 24 hours as other "
        "run-offs)"
    ) in row


def test_the_sources_page_measures_the_national_outcome_recording(built: Path) -> None:
    from dgt_stats.site import sources as sources_page

    text = (built / "sources.html").read_text(encoding="utf-8")
    assert "not checked" not in text
    table = pd.read_csv(TABLES_DIR / "dgt_audit_outcome_recording.csv")
    dependent = dgt_coding.outcome_dependent_fields(table)
    rest = dgt_coding.outcome_dependent_fields(table, region="rest of Spain")
    within = set(
        dgt_coding.outcome_dependent_fields(table, "urban streets", "rest of Spain")
    ) | set(dgt_coding.outcome_dependent_fields(table, "interurban roads", "rest of Spain"))
    words = sources_page._words
    assert (
        f"In {words(len(dependent))} of its fields the unrecorded share differs by a factor of "
        f"{dgt_coding.OUTCOME_RATIO_LIMIT:.1f} or more" in text
    )
    assert f"{words(len(within))} of the {words(len(rest))} fields that pass the test" in text
    assert 'href="tables/dgt_audit_outcome_recording.csv"' in text
    # Outside Catalonia most of the weather and surface gap is where crashes happen.
    assert all(
        dgt_coding.zone_mix(table, field) for field in dgt_coding.OUTCOME_GAP_FIELDS.values()
    )
    assert "most of the gap in the weather and the road surface comes from that" in text
    # The records that code fields their own way are named in the coding breaks it links.
    breaks = " ".join(_coding_items(built))
    for place in ("Barcelona city", "Madrid city", "the Basque Country", "Andalusia"):
        assert place in breaks, place
    # It says what the national records are used for as the source register and the README do:
    # to compare provinces and years, but not to rank provinces by how they record a field.
    plain = _plain(text)
    assert (
        "and to compare provinces and years, but not to rank provinces by how they record a field"
        in plain
    )
    assert "not to compare provinces with one another" not in plain
    assert "how completely provinces record a field" not in plain
    register = pd.read_csv(TABLES_DIR / "source_comparison.csv")
    used_for = register[
        register.source.eq("DGT crash microdata") & register.question.eq("used for")
    ].answer
    assert len(used_for) == 1 and "province and year comparisons" in used_for.iloc[0]
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    national = next(line for line in readme.splitlines() if line.startswith("| **National**"))
    assert "province and year comparisons" in national


def test_the_register_counts_the_rows_of_the_national_file_as_records(built: Path) -> None:
    # Fourteen of the rows count as deaths and not as crashes (data.html, the changes of 2025), so
    # the register does not call the rows crashes, which the crash circumstances page counts.
    page = _visible(components.html.unescape((built / "sources.html").read_text(encoding="utf-8")))
    validation = pd.read_csv(TABLES_DIR / "validation.csv")
    rows = int(validation.actual[validation.check == "row_count"].sum())
    row = "One row per crash with at least one victim ("
    assert f"{row}{components._fmt_int(rows)} records)." in page
    assert page.count(row) == 1
    recodings = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv")
    circumstances = _visible((built / "severity.html").read_text(encoding="utf-8"))
    placeholders = int(recodings.placeholder_records.sum())
    assert placeholders == 14
    assert f"Of the {components._fmt_int(rows - placeholders)} injury crashes" in circumstances
    assert f"{components._fmt_int(rows)} crashes" not in page


def test_the_sources_page_says_why_the_catalan_model_is_tested_on_its_own_file(built: Path) -> None:
    # DGT's records hold the zone, the crash type and the light too, so the sentence names what
    # they lack.
    page = _visible(components.html.unescape((built / "sources.html").read_text(encoding="utf-8")))
    assert (
        "No other source records all the inputs of the Catalan severity model (DGT's records lack "
        "the posted limit and the kinds of vehicle involved), so it is tested only within the "
        "Catalan file"
    ) in page
    assert "recorded in no other source" not in page


def test_a_register_that_stops_comparing_provinces_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import sources as sources_page

    sources_page._audit()  # the committed tables pass

    def change(table: pd.DataFrame) -> pd.DataFrame:
        row = table.source.eq("DGT crash microdata") & table.question.eq("used for")
        table.loc[row, "answer"] = "national trends, shares by zone and road"
        return table

    _mutated_table(monkeypatch, sources_page, "source_comparison", change)
    with pytest.raises(ValueError, match="uses the national records to compare provinces"):
        sources_page._audit()


def _plain(text: str) -> str:
    """A page's text without tags, entities read and spaces collapsed."""
    return " ".join(components.html.unescape(re.sub(r"<[^>]+>", " ", text)).split())


def test_a_run_off_and_a_pedestrian_struck_are_set_apart_by_a_test_of_the_difference(
    built: Path,
) -> None:
    text = _plain((built / "severity.html").read_text(encoding="utf-8"))
    ratios = pd.read_csv(TABLES_DIR / "q3_level_ratios.csv")
    ratios = ratios[
        (ratios.outcome == "fatal")
        & (ratios.level == "run-off or overturn")
        & (ratios.against == "pedestrian struck")
    ].set_index("stratum")
    street, everywhere = ratios.loc["street"], ratios.loc["all zones"]
    # Overlapping intervals do not make two crash types alike: the page reads the ratio of their
    # odds ratios, with its interval from the fit's covariance. Over all zones it lies below 1, and
    # on urban streets alone above 1, so the order reverses there.
    assert everywhere.ratio_high < 1 < street.ratio_low
    assert "about as strongly" not in text
    assert "On urban streets alone the order reverses" in text
    for row in (everywhere, street):
        assert (
            f"the run-off's odds ratio is {row.ratio:.2f} times the pedestrian's, 95% interval "
            f"{row.ratio_low:.2f}–{row.ratio_high:.2f}"
        ) in text
    # The odds ratios set against each other are those of the full model and the street fit.
    strata = pd.read_csv(TABLES_DIR / "q3_zone_strata.csv")
    on_streets = strata[(strata.outcome == "fatal") & (strata.stratum == "street")]
    on_streets = on_streets.set_index("level").odds_ratio
    assert on_streets["run-off or overturn"] == pytest.approx(street.odds_ratio_level, rel=1e-5)
    assert 'href="tables/q3_level_ratios.csv"' in (built / "severity.html").read_text("utf-8")


def test_a_pedestrian_struck_and_a_run_off_are_read_with_their_one_vehicle(built: Path) -> None:
    # The regressions hold the number of vehicles equal, and the type of crash almost settles it:
    # a pedestrian struck by one vehicle on an urban street has more than twice the odds ratio of
    # its own term, which sets it against collisions of as many vehicles. The page says how seldom
    # the numbers match and gives both crash types with one vehicle against a collision of two.
    text = _plain((built / "severity.html").read_text(encoding="utf-8"))
    one = pd.read_csv(TABLES_DIR / "q3_one_vehicle_types.csv")
    one = one[one.outcome == "fatal"].set_index(["stratum", "level"])
    pedestrian, run_off = "pedestrian struck", "run-off or overturn"
    everywhere = one.loc["all zones"]
    assert (one.share_one_vehicle > 0.5).all() and (one.share_one_vehicle_against < 0.05).all()
    assert (
        f"{everywhere.share_one_vehicle[pedestrian]:.0%} of the crashes in which a pedestrian was "
        f"struck and {everywhere.share_one_vehicle[run_off]:.0%} of the run-offs have one vehicle, "
        f"against {everywhere.share_one_vehicle_against[pedestrian]:.1%} of the side or front-side "
        "collisions."
    ) in text
    quoted = {
        key: f"{row.odds_ratio:.2f} ({row.or_low:.2f}–{row.or_high:.2f})"
        for key, row in one.iterrows()
    }
    assert (
        "Against a side or front-side collision of two vehicles, a pedestrian struck by one has "
        f"{quoted['all zones', pedestrian]} times the odds of a death and a run-off of one "
        f"{quoted['all zones', run_off]}"
    ) in text
    assert (
        "There, against a side or front-side collision of two vehicles, a run-off of one has "
        f"{quoted['street', run_off]} times the odds of a death and a pedestrian struck by one "
        f"{quoted['street', pedestrian]}."
    ) in text
    # On urban streets the crash types' own terms would give less than half of either.
    assert (one.loc["street"].odds_ratio > 2 * one.loc["street"].odds_ratio_same_vehicles).all()
    assert f"{one.loc['street'].odds_ratio_same_vehicles[pedestrian]:.2f} (" not in text


def test_a_run_off_no_longer_above_a_pedestrian_on_streets_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import severity

    severity._facts()  # the committed tables pass

    def change(table: pd.DataFrame) -> pd.DataFrame:
        # The street ratio's interval reaching below 1: the data could not tell the two apart.
        row = (table.outcome == "fatal") & (table.stratum == "street")
        table.loc[row, "ratio_low"] = 0.95
        return table

    _mutated_table(monkeypatch, severity, "q3_level_ratios", change)
    with pytest.raises(ValueError, match="a run-off goes with a death more strongly than a"):
        severity._facts()


def _city_years() -> tuple[pd.DataFrame, pd.DataFrame]:
    table = pd.read_csv(TABLES_DIR / "q3_city_year_recording.csv")
    return table, features.city_years_not_read(table)


def test_the_city_years_that_fill_a_field_in_with_the_outcome_are_left_unread() -> None:
    table, cells = _city_years()
    flagged = table[table.not_read.astype(bool)]
    assert not flagged.empty
    # By the Catalan severity model's rule with the stated minimum sizes, outside Catalonia, each
    # on a named city's streets, and with the field unrecorded less often when the outcome is there.
    assert flagged.outcome_dependent.astype(bool).all()
    assert (flagged.severe_crashes >= features.MIN_CELL_SEVERE).all()
    assert (flagged.unrecorded >= features.MIN_CELL_UNRECORDED).all()
    assert (flagged.zone == "street").all() and flagged.city.notna().all()
    assert not flagged.province.astype(str).isin(features.CATALAN_PROVINCES).any()
    assert (flagged.ratio_severe_to_other < 1).all()
    # Each gap is too large to be chance: Fisher's exact test of the two shares, recomputed here
    # from the counts, gives a p-value below the stated level, and the table's p-values are its.
    from scipy import stats

    def p_value(row) -> float:
        return float(
            stats.fisher_exact(
                [
                    [row.severe_unrecorded, row.severe_crashes - row.severe_unrecorded],
                    [row.other_unrecorded, row.other_crashes - row.other_unrecorded],
                ]
            ).pvalue
        )

    recomputed = pd.Series([p_value(row) for row in table.itertuples()], index=table.index)
    assert np.allclose(table.p_value, recomputed, rtol=1e-5, atol=0)
    # The test is corrected by Holm's step-down method for every field of every cell the rule
    # could name (at least MIN_CELL_UNRECORDED crashes unrecorded), worked out here by hand: the
    # k-th smallest p-value times the number of rows from it on, the running maximum, at most 1.
    tested = table.unrecorded >= features.MIN_CELL_UNRECORDED
    ordered = recomputed[tested].sort_values()
    scaled = ordered * np.arange(len(ordered), 0, -1)
    holm = scaled.cummax().clip(upper=1).reindex(table.index)
    assert np.allclose(table.p_holm[tested], holm[tested], rtol=1e-5, atol=0)
    assert table.p_holm[~tested].isna().all()
    assert (holm[flagged.index] < features.CELL_ALPHA).all()
    # The table holds every cell with enough crashes with the outcome, and no other cell passes
    # the rule and the corrected test with as many crashes unrecorded.
    assert (table.severe_crashes >= features.MIN_CELL_SEVERE).all()
    by_factor = table.outcome_dependent.astype(bool) & tested
    passing = by_factor & (holm < features.CELL_ALPHA)
    assert passing.sum() == len(flagged)
    # A cell that passes the factor on a gap that could be chance is read as recorded: Málaga's
    # street crashes of 2019, whose road surface is unrecorded for 7.0% of the 86 crashes with the
    # outcome and 13.1% of the others, below the test's level uncorrected; and Madrid's of 2019,
    # whose weather is unrecorded for 0.2% of the 530 with the outcome and 1.8% of the others,
    # below it uncorrected but not once corrected.
    chance = table[by_factor & ~passing]
    assert len(chance) >= 1 and not chance.not_read.astype(bool).any()
    assert (holm[chance.index] >= features.CELL_ALPHA).all()
    # The regressions' level holds exactly those cells' crashes, field by field.
    regime = pd.read_csv(TABLES_DIR / "q3_recording_regime.csv")
    held = regime[regime.level == features.NOT_READ_CITY_YEAR].set_index("predictor")
    assert set(held.index) == set(flagged.field)
    for field in held.index:
        expected = int(cells[cells.fields.map(lambda names, f=field: f in names)].crashes.sum())
        assert int(held.loc[field, "crashes"]) == expected, field
        assert int(held.loc[field, "crashes_catalonia"]) == 0
    coefficients = pd.read_csv(TABLES_DIR / "q3_model_coefficients.csv")
    marked = coefficients[coefficients.level == features.NOT_READ_CITY_YEAR]
    assert marked.is_nuisance.astype(bool).all() and set(marked.predictor) == set(flagged.field)
    # Read as recorded there instead, no recorded circumstance moves by 1% or more.
    as_recorded = pd.read_csv(TABLES_DIR / "q3_city_year_sensitivity.csv")
    terms = as_recorded[~as_recorded.is_nuisance.astype(bool)]
    assert set(terms.outcome) == set(features.OUTCOMES)
    assert (terms.ratio_as_recorded_to_model - 1).abs().max() < 0.01


def test_every_page_that_tells_who_fills_fields_in_with_the_outcome_names_the_city_years(
    built: Path,
) -> None:
    from dgt_stats import source_profile

    table, cells = _city_years()
    with_fields = features.city_years_in_text(table)
    without_fields = features.city_years_in_text(table, with_fields=False)
    data = _plain((built / "data.html").read_text(encoding="utf-8"))
    sources = _plain((built / "sources.html").read_text(encoding="utf-8"))
    severity = _plain((built / "severity.html").read_text(encoding="utf-8"))
    findings = (PROJECT_ROOT / "docs" / "FINDINGS.md").read_text(encoding="utf-8")
    breaks = data[data.index("Coding breaks in the police records") :]
    missing = data[data.index("Missing values and regional recording") :]
    # The coding breaks and the technical notes name them with their fields; the sources page and
    # the source register name them; the main page, which links the notes, and FINDINGS count them.
    assert with_fields in breaks and with_fields in missing
    assert without_fields in sources
    assert without_fields in source_profile._dgt_artefacts()
    count = components_count(cells.city.nunique())
    assert f"some fields in the street records of {count} other cities" in severity
    assert (
        f"{count} cities' street records the junction, lighting, weather or road surface in a year "
        "or two" in " ".join(findings.split())
    )
    # No page says the Catalan records alone fill fields in according to the outcome.
    assert f"some fields would in {components_count(len(cells))} city-years elsewhere" in missing
    assert features.NOT_READ_CITY_YEAR in missing
    # The notes state the test, its correction and the number of fields of cells it allows for, and
    # name each cell that passes the factor but not the corrected test, which is read as recorded;
    # no page names one among the city-years left unread.
    tested = int((table.unrecorded >= features.MIN_CELL_UNRECORDED).sum())
    assert (
        "a gap too large to be chance (a Fisher exact test of the two shares, p below 1% once "
        f"corrected by Holm's method for the {tested} fields of cells with as many crashes"
        in missing
    )
    assert "p below 1% once corrected by Holm's method for every field of every cell" in breaks
    factor = table.outcome_dependent.astype(bool) & (
        table.unrecorded >= features.MIN_CELL_UNRECORDED
    )
    chance = table[factor & ~table.not_read.astype(bool)]
    assert len(chance) >= 1
    assert "but not the corrected test" in missing
    for row in chance.itertuples():
        assert f"{row.city}'s street crashes of {int(row.year)}, whose" in missing, row.city
        # Below the level uncorrected, the corrected p-value is given beside the uncorrected one.
        if row.p_value < features.CELL_ALPHA:
            assert f"{row.p_holm:.2f} once corrected" in missing, row.city
        named = re.compile(
            rf"{re.escape(str(row.city))}'s (?:records )?of [^']*?\b{int(row.year)}\b"
        )
        for page in (severity, sources, breaks[: breaks.index("Missing values and regional")]):
            assert not named.search(page), row.city
    assert 'href="tables/q3_city_year_recording.csv"' in (built / "data.html").read_text("utf-8")


def test_the_notes_give_the_levels_read_as_recorded_with_their_odds_ratios(built: Path) -> None:
    from dgt_stats.site import severity

    # Read as recorded, the city-years' unrecorded crashes make two levels that the regressions
    # lack: the lighting's has an odds ratio in both, the road surface's in one alone.
    table = pd.read_csv(TABLES_DIR / "q3_city_year_sensitivity.csv")
    table = table[(table.level == features.NOT_SPECIFIED) & (table.crashes == 0)]
    assert set(table.predictor) == {"lighting", "surface"} and table.odds_ratio.isna().all()
    assert table.or_low_as_recorded.isna().all()
    ratios = table.set_index(["predictor", "outcome"]).odds_ratio_as_recorded
    assert np.isnan(ratios["surface", "fatal"])
    assert (
        "read as recorded, the lighting “not specified” has an odds ratio of "
        f"{ratios['lighting', 'fatal']:.2f} for a death and {ratios['lighting', 'serious']:.2f} "
        "for a death or a hospitalisation, and the road surface “not specified” one of "
        f"{ratios['surface', 'serious']:.2f} for a death or a hospitalisation and none for a "
        "death. These odds ratios have no interval."
    ) in _plain((built / "data.html").read_text(encoding="utf-8"))
    assert severity._by_outcome(pd.Series({"serious": 2.0, "fatal": np.nan})) == (
        "2.00 for a death or a hospitalisation and none for a death"
    )


def components_count(value: int) -> str:
    from dgt_stats.site import severity

    return severity._count(value)


def test_the_city_year_notes_read_the_held_out_years_from_the_holdout(built: Path) -> None:
    # The rule reads every year's records, so the notes name the cells it decides on the outcomes
    # of the years the holdout scores, and those years, from the holdout itself
    # (models.HOLDOUT_YEARS), whichever years it scores.
    from dgt_stats import models

    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="severity-method"') :]
    notes = _visible(components.html.unescape(notes[: notes.index("<h2", 1)]))
    holdout = pd.read_csv(TABLES_DIR / "q3_holdout_summary.csv")
    first, last = int(holdout.first_test_year.min()), int(holdout.last_test_year.max())
    assert (first, last) == (min(models.HOLDOUT_YEARS), max(models.HOLDOUT_YEARS))
    cells = features.city_years_not_read(pd.read_csv(TABLES_DIR / "q3_city_year_recording.csv"))
    held = cells[cells.year >= first]
    if held.empty:
        assert "the years the holdout scores" not in notes
    else:
        assert f"on the outcomes of the years the holdout scores ({first}–{last})" in notes
        for city, rows in held.groupby("city"):
            years = " and ".join(str(int(year)) for year in sorted(rows.year))
            assert f"{city}'s cell" in notes and years in notes, city


def test_the_severity_notes_say_which_records_and_circumstances_the_regressions_read(
    built: Path,
) -> None:
    from dgt_stats import models

    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="severity-method"') :]
    notes = _visible(components.html.unescape(notes[: notes.index("<h2", 1)]))
    # A missing value is a level of its own. The one exception is the records whose circumstances
    # are placeholders, which the regressions leave out, as the list of coding breaks says.
    recodings = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv")
    left_out = recodings[recodings.placeholder_records > 0]
    assert list(left_out.year) == [2025]
    assert (
        "A missing value is kept as a level of its own, so no crash is dropped for one, except "
        f"the {left_out.placeholder_records.sum()} records of 2025 whose circumstances are "
        "placeholders. Levels with fewer than" in notes
    )
    # The pedestrian profile names its one vehicle, as most such crashes have: left out, the profile
    # would stand at the reference of two, and beside the recorded share of other crashes.
    struck = [
        profile
        for profile in models.PROFILES.values()
        if profile.get("crash_type") == "pedestrian struck"
    ]
    assert [profile["vehicles"] for profile in struck] == ["1 vehicle"]
    assert (
        "In the fitted probabilities every other circumstance is at its reference level; the "
        "recorded crashes have any." in notes
    )


def test_the_holdout_scores_every_year_from_the_junction_break(built: Path) -> None:
    # The holdout is split at the records' own first year with an inverted Catalan junction flag
    # (models.HOLDOUT_YEARS from models.JUNCTION_RECODING_YEAR), not at the last two years, so
    # the regressions scored never see a flag the analysis reads the other way round.
    from dgt_stats import models
    from dgt_stats.paths import MICRODATA_YEARS

    junctions = pd.read_csv(TABLES_DIR / "dgt_audit_junction_coding.csv")
    first_inverted = int(junctions[junctions.junction_flag_inverted.astype(bool)].year.min())
    assert models.JUNCTION_RECODING_YEAR == first_inverted
    assert models.HOLDOUT_YEARS == tuple(range(first_inverted, max(MICRODATA_YEARS) + 1))
    holdout = pd.read_csv(TABLES_DIR / "q3_holdout_summary.csv")
    assert set(holdout.first_test_year) == {first_inverted}
    assert set(holdout.last_train_year) == {first_inverted - 1}
    assert set(holdout.last_test_year) == {max(MICRODATA_YEARS)}
    first, last = min(MICRODATA_YEARS), max(MICRODATA_YEARS)
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="severity-method"') :]
    notes = _visible(components.html.unescape(notes[: notes.index("<h2", 1)]))
    assert f"holds out every year from {first_inverted}, the first whose Catalan junction" in notes
    assert (
        f"Fitted on {first}–{first_inverted - 1} without a year term and applied to the crashes "
        f"of {first_inverted}–{last}" in notes
    )
    # The ranking with the city-years' fields read as recorded is in the table, and the notes
    # give it, or say it is the same at the two decimals the scores are printed to.
    assert holdout.auc_city_years_read.notna().all()
    read = "Read as recorded in the city-years where the regressions leave them unread (described"
    assert read in notes
    if (holdout.auc.round(2) == holdout.auc_city_years_read.round(2)).all():
        assert "leave both regressions' scores unchanged at two decimals" in notes
    # The illustrative profiles are predicted in the latest year, which the notes and the
    # table's caption give from the table.
    profiles = pd.read_csv(TABLES_DIR / "q3_profiles.csv")
    assert set(profiles.year) == {last} == {int(models.PROFILE_YEAR)}
    assert f"illustrative crashes in {last}, with every" in notes
    assert (
        f"illustrative crash profiles in {last}, beside the share recorded in the crashes of "
        f"{first}–{last} with the circumstances each names." in notes
    )
    # The profile whose fitted probability lies furthest from the recorded share is named.
    fitted, recorded = profiles.death_within_30_days, profiles.recorded_death_within_30_days
    furthest = profiles.loc[np.log(fitted / recorded).abs().idxmax()]
    assert (
        f"of the {furthest.crashes:,} crashes recorded with the circumstances of one profile"
    ) in notes
    assert (
        f"{furthest.recorded_death_within_30_days:.1%} had a death, against "
        f"{furthest.death_within_30_days:.1%} fitted."
    ) in notes


def test_the_notes_give_the_odds_ratios_fitted_on_each_period(built: Path) -> None:
    from statsmodels.stats.multitest import multipletests

    from dgt_stats import models
    from dgt_stats.site import severity

    periods = pd.read_csv(TABLES_DIR / "q3_period_refits.csv")
    # Every term but the year's in both periods and both scopes, and the locations both periods
    # hold enough crashes of; the change between the periods on the later period's rows only.
    assert set(periods.period) == set(models.PERIODS)
    assert "year" not in set(periods.predictor)
    assert models.LOCATION in set(periods.predictor)
    assert models.OTHER_LOCATION not in set(periods.level)
    earlier = periods[periods.period == models.PERIODS[0]]
    assert earlier.ratio_to_before.isna().all()
    later = periods[(periods.period == models.PERIODS[1]) & ~periods.is_nuisance.astype(bool)]
    assert later.ratio_to_before.notna().all()
    # The change has an interval and a p-value where both periods' odds ratios have an interval.
    before = periods[periods.period == models.PERIODS[0]].set_index(
        ["outcome", "scope", "predictor", "level"]
    )
    before = before.reindex(pd.MultiIndex.from_frame(later[before.index.names]))
    both = later.or_low.notna() & before.or_low.notna().to_numpy()
    assert both.any() and not both.all()
    for column in ("ratio_to_before_low", "ratio_to_before_high", "p_value_change"):
        assert (later[column].notna() == both).all(), column
    assert (later.ratio_to_before_low < later.ratio_to_before)[both].all()
    assert (later.ratio_to_before < later.ratio_to_before_high)[both].all()
    # Each location comes from the periods refitted with zone and road type as one factor, so it
    # rests on its own crashes: none repeats a zone or road-type term of its period and scope, as
    # one on the reference zone or road type would if read off the main-effects fits, and each
    # has at least MIN_LEVEL_CRASHES crashes in each period of its scope.
    for _, part in periods.groupby(["outcome", "period", "scope"]):
        terms = part[part.predictor.isin(["zone", "road"])].odds_ratio.to_numpy()
        places = part[part.predictor == models.LOCATION].odds_ratio.to_numpy()
        assert len(places) and len(terms)
        assert not np.isclose(places[:, None], terms[None, :], rtol=1e-9, atol=0).any()
    locations = periods[periods.predictor == models.LOCATION]
    assert (locations.n_level >= features.MIN_LEVEL_CRASHES).all()
    fatal = periods[(periods.outcome == "fatal") & (periods.scope == "all provinces")]
    by_key = fatal.set_index(["period", "predictor", "level"]).odds_ratio
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="severity-method"') :]
    notes = _visible(components.html.unescape(notes[: notes.index("<h2", 1)]))
    assert 'href="tables/q3_period_refits.csv"' in data
    spans = {
        name: f"{int(rows.first_year.min())}–{int(rows.last_year.max())}"
        for name, rows in fatal.groupby("period")
    }
    assert (
        f"Fitted on {spans['before']} and on {spans['from']} apart, each with every predictor"
        in (notes)
    )
    keys = [
        ("crash_type", "pedestrian struck"),
        ("crash_type", "head-on collision"),
        (models.LOCATION, "interurban road, conventional"),
    ]
    for predictor, level in keys:
        row = fatal[
            (fatal.period == "from") & (fatal.predictor == predictor) & (fatal.level == level)
        ]
        row = row.iloc[0]
        before = by_key[("before", predictor, level)]
        assert f"{before:.2f} and {row.odds_ratio:.2f}" in notes, level
        assert (
            f"{row.ratio_to_before:.2f} ({row.ratio_to_before_low:.2f}–"
            f"{row.ratio_to_before_high:.2f})" in notes
        ), level
        assert row.ratio_to_before_low <= 1 <= row.ratio_to_before_high, level
    assert (
        "Refitted with zone and road type as one factor, so that each location rests on its own "
        "crashes" in notes
    )
    assert "the data cannot tell the two periods apart for any of the three" in notes
    # Holm's method over every recorded circumstance and location compared, from the table.
    moved = fatal[
        (fatal.period == "from")
        & ~fatal.is_nuisance.astype(bool)
        & ~fatal.predictor.isin(["zone", "road"])
        & fatal.p_value_change.notna()
    ].copy()
    moved["p_holm"] = multipletests(moved.p_value_change.to_numpy(), method="holm")[1]
    assert (
        f"Allowing for the {len(moved)} recorded circumstances and locations with an interval in "
        "both periods (Holm's method)" in notes
    )
    beyond = moved[moved.p_holm < severity.PERIOD_ALPHA]
    if beyond.empty:
        nearest = moved.sort_values("p_value_change").iloc[0]
        before = by_key[("before", nearest.predictor, nearest.level)]
        assert "none changes between the periods beyond chance" in notes
        assert (
            f"from {before:.2f} to {nearest.odds_ratio:.2f}, has p = "
            f"{nearest.p_value_change:.2g}, {nearest.p_holm:.2f} once corrected" in notes
        )
    else:
        for row in beyond.itertuples():
            before = by_key[("before", row.predictor, row.level)]
            assert f"from {before:.2f} to {row.odds_ratio:.2f}" in notes, row.level


def test_a_period_location_read_off_the_main_effects_fits_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats import models
    from dgt_stats.site import severity

    def change(table: pd.DataFrame) -> pd.DataFrame:
        # A location on the reference zone given its road type's term, as the sum of a zone term
        # and a road-type term from the main-effects fits would give it.
        for (outcome, period, scope), part in table.groupby(["outcome", "period", "scope"]):
            term = part[(part.predictor == "road") & (part.level == "other road")]
            place = (
                (table.outcome == outcome)
                & (table.period == period)
                & (table.scope == scope)
                & (table.predictor == models.LOCATION)
                & (table.level == "street, other road")
            )
            table.loc[place, "odds_ratio"] = float(term.odds_ratio.iloc[0])
        return table

    _mutated_table(monkeypatch, severity, "q3_period_refits", change)
    with pytest.raises(ValueError, match="no location row repeats a zone or road-type term"):
        severity._facts()


def test_a_holdout_that_starts_before_the_junction_break_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import severity

    def change(table: pd.DataFrame) -> pd.DataFrame:
        # The holdout of the last two years, which fits the first year with the inverted flag.
        table["first_test_year"] = table.last_test_year - 1
        table["last_train_year"] = table.last_test_year - 2
        return table

    _mutated_table(monkeypatch, site_numbers, "q3_holdout_summary", change)
    with pytest.raises(ValueError, match="the holdout is fitted on the years before the junction"):
        severity._facts()


def test_a_city_year_left_unread_on_a_gap_that_could_be_chance_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import severity

    def change(table: pd.DataFrame) -> pd.DataFrame:
        # The cells that pass the rule's factor with enough crashes unrecorded but not the test,
        # marked unread as if they had passed it.
        factor = table.outcome_dependent.astype(bool) & (
            table.unrecorded >= features.MIN_CELL_UNRECORDED
        )
        chance = factor & (table.p_value >= features.CELL_ALPHA)
        assert chance.any()
        table.loc[chance, "not_read"] = True
        table.loc[chance, "p_value"] = features.CELL_ALPHA / 2
        return table

    _mutated_table(monkeypatch, severity, "q3_city_year_recording", change)
    with pytest.raises(ValueError, match="each gap is too large to be chance"):
        severity._facts()


def test_a_city_year_left_unread_off_the_streets_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import severity

    def change(table: pd.DataFrame) -> pd.DataFrame:
        table.loc[table.not_read.astype(bool), "zone"] = "interurban road"
        return table

    _mutated_table(monkeypatch, severity, "q3_city_year_recording", change)
    with pytest.raises(ValueError, match="named city's urban streets"):
        severity._facts()


def test_the_basque_obstacle_and_run_off_swap_is_disclosed(built: Path) -> None:
    from dgt_stats import source_profile

    places = pd.read_csv(TABLES_DIR / "dgt_audit_place_coding.csv")
    falls = pd.read_csv(TABLES_DIR / "dgt_audit_fall_coding.csv")
    checks = dgt_coding.regional_break_checks(places, falls)
    swap = [claim for claim in checks if "obstacle code" in claim]
    chain = [claim for claim in checks if "chain-collision code to several times" in claim]
    madrid = [claim for claim in checks if "Madrid city's records give the run-off codes" in claim]
    assert len(swap) == len(chain) == len(madrid) == 1
    assert checks[swap[0]] and checks[chain[0]] and checks[madrid[0]]
    item = _coding_item(built, "The Basque Country's records give no crash the fall code in 2016")
    first, other_year = int(places.year.min()), dgt_coding.BASQUE_OTHER_YEAR
    basque = places[places.place.eq("Basque Country")].set_index("year")
    obstacle = basque[f"code_{dgt_coding.OBSTACLE_CODE}"] / basque.crashes
    run_off = dgt_coding.run_off_share(places, "Basque Country")
    pct = components._fmt_pct

    def span(values: pd.Series) -> str:
        low, high = pct(values.min(), 0), pct(values.max(), 0)
        return low if low == high else f"{low}–{high}"

    middle, after = slice(first + 1, other_year - 1), slice(other_year, None)
    assert (
        f"in {first + 1}–{other_year - 1} they give the code for a collision with an obstacle to "
        f"{span(obstacle.loc[middle])} of their crashes a year and the run-off codes to "
        f"{span(run_off.loc[middle])}, against {pct(obstacle[first], 0)} and "
        f"{pct(run_off[first], 0)} in {first} and {span(obstacle.loc[after])} and "
        f"{span(run_off.loc[after])} from {other_year}" in item
    )
    madrid_item = _coding_item(built, "Madrid city's records code almost no head-on or side")
    assert "and give the run-off codes (11 to 19) to" in madrid_item
    row = source_profile._dgt_artefacts()
    assert f"collisions with an obstacle where their other years code run-offs in {first + 1}" in (
        row
    )
    assert "differ in" not in row


def test_the_basque_peak_is_measured_without_its_city_year_in_count_and_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dgt_stats.site import data as data_page

    data_page._regional_breaks()  # the committed tables pass
    places = pd.read_csv(TABLES_DIR / "dgt_audit_place_coding.csv")
    basque = places[places.place.eq("Basque Country")].set_index("year")
    later = (basque.weather_unknown / basque.crashes).iloc[1:]
    cells = pd.read_csv(TABLES_DIR / "q3_city_year_recording.csv")
    peak = cells[
        cells.not_read.astype(bool)
        & cells.province.astype(str).isin(features.BASQUE_PROVINCES)
        & cells.field.eq("weather")
        & cells.year.eq(int(later.idxmax()))
    ]
    assert len(peak) == 1
    cell = peak.iloc[0]
    cell_crashes = int(cell.severe_crashes + cell.other_crashes)

    def change(table: pd.DataFrame) -> pd.DataFrame:
        # 19% of the Basque crashes of that year outside the city-year leave the weather unknown,
        # more than any other later year's share. Counted against every Basque crash of the year,
        # the city-year's included, the same count would read as 16%, below 2021's 19%.
        row = table.place.eq("Basque Country") & table.year.eq(int(cell.year))
        outside = int(table.loc[row, "crashes"].iloc[0]) - cell_crashes
        table.loc[row, "weather_unknown"] = int(cell.unrecorded) + round(0.19 * outside)
        return table

    _mutated_table(monkeypatch, data_page, "dgt_audit_place_coding", change)
    with pytest.raises(ValueError, match="without it, that year's shares are below another"):
        data_page._regional_breaks()


def test_the_basque_other_overturn_and_fall_codes_are_disclosed(built: Path) -> None:
    from dgt_stats import source_profile

    places = pd.read_csv(TABLES_DIR / "dgt_audit_place_coding.csv")
    falls = pd.read_csv(TABLES_DIR / "dgt_audit_fall_coding.csv")
    checks = dgt_coding.regional_break_checks(places, falls)
    first = int(places.year.min())
    other_year = dgt_coding.BASQUE_OTHER_YEAR
    overturn_until, fall_from = dgt_coding.BASQUE_OVERTURN_UNTIL, dgt_coding.BASQUE_FALL_FROM
    # Each break is a claim the build checks.
    claims = {
        "other": f"until {other_year - 1} they give 'other crash type' to more than four times",
        "overturn": f"until {overturn_until} they give the overturn code to more than four times",
        "fall": f"from {fall_from} they give the fall code to a fifth more of their crashes",
    }
    for key, start in claims.items():
        found = [claim for claim in checks if claim.startswith(start)]
        assert len(found) == 1 and checks[found[0]], key
    t = places.set_index(["place", "year"]).sort_index()

    def share(place: str, code: int) -> pd.Series:
        return t.loc[place, f"code_{code}"] / t.loc[place, "crashes"]

    def span(values: pd.Series, decimals: int = 0) -> str:
        low, high = (components._fmt_pct(v, decimals) for v in (values.min(), values.max()))
        return low if low == high else f"{low}–{high}"

    basque, rest = "Basque Country", "rest of Spain"
    other = share(basque, dgt_coding.OTHER_TYPE_CODE)
    overturn = share(basque, dgt_coding.OVERTURN_CODE)
    fall = t.loc[basque, f"code_{dgt_coding.FALL_CODE}"]
    item = _coding_item(built, "The Basque Country's records give no crash the fall code in 2016")
    assert int(fall[first]) == 0
    assert (
        f"no crash the fall code in {first}, against {int(fall.loc[first + 1 :].min())} to "
        f"{int(fall.loc[first + 1 :].max())} a year after" in item
    )
    # The pedestrian code almost halves in the year of 'other crash type'.
    struck = share(basque, dgt_coding.PEDESTRIAN_CODE)
    assert struck.loc[other_year] < 0.6 * struck.drop(other_year).min()
    assert (
        f"In {other_year} they give the code for a pedestrian struck to "
        f"{components._fmt_pct(struck.loc[other_year], 0)} of their crashes, against "
        f"{span(struck.drop(other_year))} in their other years."
    ) in item
    # 'Other crash type' is high in every year to 2020, not only in 2021, and falls from 2022.
    assert (
        f"They give “other crash type” to {span(other.loc[: other_year - 1])} of their crashes a "
        f"year in {first}–{other_year - 1}, {components._fmt_pct(other.loc[other_year], 0)} in "
        f"{other_year} and {span(other.loc[other_year + 1 :])} from {other_year + 1}, and the code "
        f"for an overturn on the carriageway to {span(overturn.loc[:overturn_until])} a year in "
        f"{first}–{overturn_until}, against "
        f"{span(share(rest, dgt_coding.OVERTURN_CODE).loc[:overturn_until], 1)} in the rest of "
        "Spain's records."
    ) in item
    refits = pd.read_csv(TABLES_DIR / "q3_regime_sensitivity.csv")
    refit = refits[
        refits.regime.eq("basque_country")
        & refits.predictor.eq("crash_type")
        & ~refits.is_nuisance.astype(bool)
    ]
    move = float((refit.ratio_without_to_full - 1).abs().max())
    # Every crash type has an interval in the full model, so every flag is True, none empty.
    assert 0 < move < 0.1 and refit.within_full_interval.eq(True).all()
    fatal = refit[refit.outcome.eq("fatal")].set_index("level")
    run_off, fell = fatal.loc["run-off or overturn"], fatal.loc["fall"]
    assert (
        "The association analysis reads that code as published, as a run-off or overturn; refitted "
        "without the Basque Country's records, no crash type's odds ratio moves by more than "
        f"{int(np.ceil(move * 100))}% (for a death, that of a run-off or overturn stays at "
        f"{run_off.odds_ratio:.2f} and that of a fall goes from {fell.odds_ratio:.2f} to "
        f"{fell.odds_ratio_without:.2f})."
    ) in item
    assert f"{run_off.odds_ratio:.2f}" == f"{run_off.odds_ratio_without:.2f}"
    # The source register names them, and the regimes whose fields the analysis leaves unread
    # because they are filled in according to the outcome.
    row = source_profile._dgt_artefacts()
    assert (
        f"several times the rest of Spain's share of crashes as other crash types until "
        f"{other_year} (most in {other_year}) and as overturns until {overturn_until}, more "
        f"crashes as falls from {fall_from}"
    ) in row
    assert (
        "the Catalan provinces' records fill the lighting, road surface and alignment in "
        "according to the outcome, and Barcelona city's records the crash type, so the "
        "association analysis leaves those fields unread there"
    ) in row
