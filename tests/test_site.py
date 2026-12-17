import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dgt_stats import dgt_coding, features, site, summaries
from dgt_stats.exposure_risk import national
from dgt_stats.paths import FIGURES_DIR, PROJECT_ROOT, TABLES_DIR
from dgt_stats.site import components
from dgt_stats.site import numbers as site_numbers
from dgt_stats.site.script import JS_FLAG

# The national analysis pages in navigation order; then the regional, model and sources pages.
ANALYSIS_PAGES = tuple(slug for slug, _ in components.SPAIN_PAGES)
REGIONAL_PAGES = ("catalonia", "barcelona", "severity-models", "sources")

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
    assert {slug for slug, _ in site.ALL_PAGES} == {p.stem for p in built.glob("*.html")}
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
    assert {slug for slug, _ in site.ALL_PAGES} == {p.stem for p in tmp_path.glob("*.html")}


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


def test_referenced_assets_exist(built: Path) -> None:
    for page in built.glob("*.html"):
        text = page.read_text(encoding="utf-8")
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
    assert f"<figcaption><p>{site.mark_spanish(site.esc(shown))}</p>" in text
    assert f'<p class="figure-source">{site.mark_spanish(site.esc(source))}</p>' in text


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


def test_severity_page_leads_with_the_adverse_finding(built: Path) -> None:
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
    # The Catalan records fill alignment, surface and lighting in according to the outcome: the
    # page says so, the notes give the evidence from its table, and the regressions read none of
    # them there, nor the weather. The four "not read" levels hold every Catalan crash and share
    # one coefficient.
    assert "in daylight at night, far more often than the others, so the three fields" in text
    assert "The regressions read none of them in those records, nor the weather" in text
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
    assert set(unread.index) == {"lighting", "weather", "surface", "alignment", "crash_type"}
    assert (unread.catalan_share_of_level == 1).all()
    catalan_unread = unread.drop(index="crash_type")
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
    unread_odds = coefficients[
        (coefficients.outcome == "fatal") & (coefficients.level == "not read")
    ].set_index("predictor")
    # One coefficient for the four Catalan levels, reported under lighting, and the city's own.
    assert set(unread_odds.odds_ratio.dropna().index) == {"lighting", "crash_type"}
    assert 'href="tables/q3_crash_type_recording.csv"' in notes
    # Read as recorded, the four fields would inflate the location contrasts; the page gives the
    # inflated values beside the model's and ranks no contrast as the largest.
    location_fits = pd.read_csv(TABLES_DIR / "q3_location_sensitivity.csv")
    recorded = location_fits[
        (location_fits.outcome == "fatal")
        & location_fits.catalan_fields_read.astype(bool)
        & (location_fits.zone == "interurban road")
        & (location_fits.road == "conventional")
    ].iloc[0]
    assert f"conventional interurban contrast to {recorded.odds_ratio:.2f}" in text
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
    sensitivity = pd.read_csv(TABLES_DIR / "q3_regime_sensitivity.csv")
    sensitivity = sensitivity[sensitivity.outcome == "fatal"]
    assert set(sensitivity.regime) == set(features.REGIME_RECORDS)
    catalonia = sensitivity[sensitivity.regime == "catalonia"]
    wet_row = catalonia[catalonia.level == "wet"].iloc[0]
    assert f"Without Catalonia the wet-surface odds ratio is {wet_row.odds_ratio_without:.2f}" in (
        notes
    )
    # The robustness statement compares in both directions: how many full-model estimates lie
    # inside the without-Catalonia interval, and the largest moves by name.
    kept = catalonia[~catalonia.is_nuisance.astype(bool)]
    inside = int(
        ((kept.odds_ratio >= kept.or_low_without) & (kept.odds_ratio <= kept.or_high_without)).sum()
    )
    assert (
        f"Without Catalonia the full model's odds ratio lies inside the interval of the refit "
        f"for {inside} of the {len(kept)} terms" in notes
    )
    moves = kept.loc[(kept.ratio_without_to_full - 1).abs().sort_values(ascending=False).index]
    biggest = moves.iloc[0]
    assert f"({biggest.odds_ratio:.2f} to {biggest.odds_ratio_without:.2f})" in notes
    # Without Catalonia one term leaves the full model's interval; without each of the other
    # sets none does, and the notes say so only of those.
    left = kept[~kept.within_full_interval.astype(bool)]
    assert len(left) == 1 and "the only one to leave the full model's interval" in notes
    others = sensitivity[
        (sensitivity.regime != "catalonia") & ~sensitivity.is_nuisance.astype(bool)
    ]
    assert others.within_full_interval.astype(bool).all()
    assert (
        "Without each of the other three sets the odds ratio of every recorded circumstance in "
        "the regression for a death stays inside the full model's interval" in notes
    )
    # The missing-value levels are not among them, so no refit claim covers every odds ratio.
    assert "keeps every odds ratio" not in text and "sets every odds ratio" not in notes
    # The missing-value levels do not all stay inside, and the notes say which do not.
    # The levels that mark a field not read leave with the refit's records and are not listed.
    nuisance = sensitivity[
        (sensitivity.regime != "catalonia")
        & sensitivity.is_nuisance.astype(bool)
        & ~sensitivity.level.isin(features.NOT_READ_LEVELS)
        & ~sensitivity.within_full_interval.astype(bool)
    ]
    assert not nuisance.empty
    assert (
        "The missing-value levels, which the regressions fit but never read as an effect, are "
        "less stable" in notes
    )
    assert "report but do not read" not in notes
    for row in nuisance.itertuples():
        named = f"the {row.predictor_label.lower()} “{row.level}”"
        if np.isnan(row.odds_ratio_without):
            assert f"{named} is not estimated" in notes, row
        else:
            assert f"{named} ({row.odds_ratio:.2f} to {row.odds_ratio_without:.2f})" in notes, row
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
        # Two decimals, so that the shares as printed agree with the gap given beside them.
        observed = re.escape(components._fmt_pct(float(row.observed), 2))
        predicted = re.escape(components._fmt_pct(float(row.predicted), 2))
        assert re.search(rf"{observed}( observed)? against {predicted}", notes), outcome
        printed = float(components._fmt_pct(float(row.observed), 2)[:-1]) / float(
            components._fmt_pct(float(row.predicted), 2)[:-1]
        )
        assert abs(printed - 1 - float(row.miss)) < 0.01, outcome
    assert "every tenth's observed share is within half of its fitted share" in notes
    assert "improve little" not in text + notes
    # The full coefficient table is linked, not printed, and the download list stays short.
    assert 'href="tables/q3_model_coefficients.csv"' in text
    assert text.count("<table>") <= 4
    downloads = re.search(r'<ul class="downloads">(.*?)</ul>', text, re.S)
    if downloads:
        assert downloads.group(1).count("<li>") <= 7
    # The summary names location beside crash type, from the joint zone and road-type contrast,
    # and gives the junction association with the inverted Catalan flag read the other way round.
    locations = pd.read_csv(TABLES_DIR / "q3_location_contrasts.csv")
    conventional = locations[
        (locations.outcome == "fatal")
        & (locations.zone == "interurban road")
        & (locations.road == "conventional")
    ].iloc[0]
    assert f"{conventional.odds_ratio:.2f} times the odds" in opening
    assert "side or front-side collision" in opening
    junction = coefficients[
        (coefficients.outcome == "fatal") & (coefficients.level == "at a junction")
    ].iloc[0]
    assert f"({junction.odds_ratio:.2f}, {junction.or_low:.2f}–{junction.or_high:.2f})" in opening
    assert "read the other way round" in opening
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
    recoded = int(pd.read_csv(TABLES_DIR / "q3_junction_coding.csv").recoded.sum())
    assert f"{recoded:,} crashes" in text and f"{recoded:,} crashes" in notes
    periods = pd.read_csv(TABLES_DIR / "q3_period_refits.csv")
    assert set(periods.level) == {"at a junction"}
    later = periods[
        (periods.outcome == "fatal")
        & (periods.scope == "all provinces")
        & (periods.period == "from")
    ].iloc[0]
    assert f"{later.odds_ratio:.2f} ({later.or_low:.2f}–{later.or_high:.2f})" in text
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


def _sections(body: str) -> dict[str, str]:
    """A page's sections by the id of their heading, each up to the next heading."""
    anchors = re.findall(r'<h2 id="([^"]+)"', body)
    return dict(zip(anchors, re.split(r"<h2[^>]*>", body)[1:], strict=True))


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
    # The opening states the results in the order of how firmly they are known: deaths once
    # involved at 75 and over, a count, with its interval; then involvement per km, an estimate,
    # each ratio to one decimal with its sampling interval and the range beside it.
    opening = re.search(r'<p class="summary">(.*?)</p>', body, re.S).group(1)
    old = severity.loc["75+"]
    assert f"die {old.killed_ratio_to_45_64:.1f} times as often as drivers aged 45–64" in opening
    assert f"(95% interval {old.killed_ratio_low:.1f}–{old.killed_ratio_high:.1f})" in opening
    for group in ("18-29", "30-44", "65-74", "75+"):
        row = involved.loc[group]
        assert f"{row.ratio:.1f} times" in opening, group
        assert f"{row.ratio_low:.1f}–{row.ratio_high:.1f}" in opening, group
        assert f"{row.range_min:.1f}–{row.range_max:.1f}" in opening, group
    assert "cannot be told apart" in opening and "is not established" in opening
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
        assert f"{row.ratio_low:.1f}–{row.ratio_high:.1f}" in per_km, group
        assert f"{row.range_min:.1f}–{row.range_max:.1f}" in per_km, group
    assert 'src="figures/dr1_involved_per_km.svg"' in per_km
    alt = re.search(r'src="figures/dr1_involved_per_km.svg" alt="([^"]*)"', body).group(1)
    for group in ("18-29", "30-44", "65-74", "75+"):
        row = involved.loc[group]
        assert f"{row.range_min:.1f}–{row.range_max:.1f}" in alt, group
    assert 'href="driver-risk.html"' in body
    # Deaths once involved: counted, with the ratio and what the rate cannot show.
    assert f"{severity.loc['75+', 'killed_per_1000_involved']:.1f}" in deaths
    assert f"{old.killed_ratio_to_45_64:.1f} times the 45–64 rate" in deaths
    assert "more dangerous to others" in deaths and "who caused a crash" in deaths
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
    assert f"(Figure {order['a3_sex_ratios']})" in sexes
    assert "[[figure:" not in body
    assert 'class="figure-narrow" src="figures/narrow/dr1_involved_per_km.svg"' in body
    # Sex: the ratio per driver involved with its interval, and the per-km ratios with ranges.
    sex = pd.read_csv(TABLES_DIR / "drivers_sex_ratios.csv").set_index(["scope", "band", "measure"])
    fatality_men = sex.loc[("car", "18+", "deaths_per_1000_involved")]
    assert f"{fatality_men.ratio:.2f}" in sexes
    assert f"({fatality_men.low:.2f}–{fatality_men.high:.2f})" in sexes
    per_km_sex = pd.read_csv(TABLES_DIR / "risk_sex_per_km.csv").set_index("measure")
    row = per_km_sex.loc["involved per km"]
    assert f"{row.ratio_men_to_women:.2f} times" in sexes
    assert f"range {row.range_low:.2f}–{row.range_high:.2f}" in sexes
    assert 'src="figures/a3_sex_ratios.svg"' in sexes
    # About ten tables are offered for download.
    links = set(re.findall(r'href="tables/([a-z0-9_]+)\.csv"', body))
    assert 8 <= len(links) <= 12 and "risk_national_ranges" in links


def test_drivers_technical_notes_hold_the_method_and_the_checks(built: Path) -> None:
    notes, per_km, section = _driver_notes(built)
    ranges = pd.read_csv(TABLES_DIR / "risk_national_ranges.csv")
    involved = ranges[ranges.measure == "involved per km"].set_index("group")
    # The method: the average of the two surveys' age profiles, with each one's shares.
    shares = pd.read_csv(TABLES_DIR / "risk_national_shares.csv")
    for method in (national.BARCELONA_METHOD, national.MADRID_METHOD, national.CENTRAL_METHOD):
        share = shares[(shares.method == method) & (shares.group == "65+")].share_of_km.iloc[0]
        assert components._fmt_pct(share) in per_km, method
    assert "average of the two shares" in per_km
    # The notes stay short: about ten kilobytes of text beside their three tables.
    assert len(re.sub(r"<[^>]+>", "", per_km)) < 12_000
    # The coverage of DGT's kilometres: the working days' share and the table of its parts.
    parts = pd.read_csv(TABLES_DIR / "risk_coverage.csv").set_index("component")
    assert components._fmt_pct(parts.loc["working days", "share_least_explained"], 0) in per_km
    assert "What DGT&#x27;s kilometres are made of" in per_km or "What DGT's kilometres" in per_km
    # The ranges: what they span, and what produces the ends at 18-29.
    assert "not a confidence interval and not a bound" in per_km
    assert involved.loc["18-29", "range_min_from"] in per_km
    assert involved.loc["18-29", "range_max_from"] in per_km
    # The employed share of the survey's older respondents is mentioned once.
    assert per_km.count("were in work more often") == 1
    # Deaths per km: the 65-and-over ratio with its range.
    killed = ranges[ranges.measure == "killed per km"].set_index("group").loc["65+"]
    assert f"{killed.ratio:.1f} times as often per kilometre" in per_km
    assert f"{killed.range_min:.1f}–{killed.range_max:.1f}" in per_km
    # Barcelona's working-day check, with the ratios for 65 and over from its table.
    city = pd.read_csv(TABLES_DIR / "risk_barcelona_rates.csv")
    city = city[city.numerator == city.numerator.iloc[0]]
    for value in city[city.age4 == "65+"].ratio_to_45_64:
        assert f"{value:.1f}" in per_km
    # Men and women, combined.
    assert "3.49 to 3.57" in per_km or "licence holders of any class" in per_km
    # Ages 75 and over: the conditional estimate, its two other splits and the range that
    # includes 1.
    row = involved.loc["75+"]
    assert f"({row.range_min:.1f}–{row.range_max:.1f}) includes 1" in section
    assert "conditional estimate" in section
    assert "equal kilometres per licence holder" in section
    assert 'href="drivers.html#deaths-once-a-crash-has-happened"' in section


def test_policy_page_reports_the_falsification_not_the_headline(built: Path) -> None:
    text = (built / "policy.html").read_text(encoding="utf-8")
    sensitivity = pd.read_csv(TABLES_DIR / "q8_points_sensitivity.csv").set_index("variant")
    main = float(sensitivity.loc["main", "level_change"])
    linear = float(sensitivity.loc["linear_trend", "level_change"])
    # Signed percentages are typeset with a real minus sign, not a hyphen.
    signed = lambda v: f"{v * 100:+.0f}%".replace("-", "\u2212")  # noqa: E731
    assert signed(main) in text and signed(linear) in text
    assert "-7%" not in text and "-12%" not in text
    assert main > linear  # the preferred specification gives the smaller drop
    calendar = pd.read_csv(TABLES_DIR / "q8_points_calendar_placebo.csv")
    true = calendar[calendar.is_true].iloc[0]
    assert int(true["rank"]) == 1 and f"largest of {int(true.n_fits)}" in text
    forecast = pd.read_csv(TABLES_DIR / "q8_points_forecast.csv")
    true_forecast = forecast[forecast.is_true].iloc[0]
    ordinal = components._ordinal(int(true_forecast["rank"]))
    assert f"{ordinal} largest of {int(true_forecast.n_fits)}" in text
    # The forecast shortfall is printed as the proportional change the rank orders.
    assert f"{abs(np.expm1(true_forecast.log_ratio)) * 100:.1f}% below their forecast" in text
    assert 'src="figures/p2_july_placebos.svg"' in text
    # The fall is not attributed to the licence.
    opening = re.search(r'<p class="summary">(.*?)</p>', text, re.S).group(1)
    assert "cannot show that the licence caused" in opening
    # The step is never quoted without what the slope change does to it: the summary gives the
    # average over the post-period with its interval, and says the intervals are too narrow.
    main_row = sensitivity.loc["main"]
    assert f"{abs(main_row.mean_change) * 100:.1f}% below the projection" in opening
    assert components._signed_pct(float(main_row.mean_high), 1) in opening
    calibration = pd.read_csv(TABLES_DIR / "q8_points_calibration.csv").iloc[0]
    assert f"at {int(calibration.n_excluding_zero)} of the {int(calibration.n_placebos)}" in opening
    assert "too narrow" in opening
    assert components._signed_pct(float(calibration.calibrated_low)) in text
    assert "strong evidence" not in text and "QAIC" in text
    # The model's notes are on the methodology page, without a speed-limit design.
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="policy-method"') :]
    notes = notes[: notes.index("<h2", 1)]
    assert 'href="data.html#policy-method"' in text


def test_factors_page_carries_speed_severity_and_reads_trends_within_comparable_runs(
    built: Path,
) -> None:
    text = (built / "factors.html").read_text(encoding="utf-8")
    pooled = pd.read_csv(TABLES_DIR / "speed_severity_pooled.csv").set_index("road_type")
    adjusted = pooled.loc["adjusted"]
    opening = re.search(r'<p class="summary">(.*?)</p>', text, re.S).group(1)
    assert f"{adjusted.rate_ratio:.2f} times" in opening
    assert f"{adjusted.ratio_low:.2f}–{adjusted.ratio_high:.2f}" in opening
    assert f"{adjusted.crude_ratio:.2f}" in opening  # the unadjusted ratio is shown beside it
    assert f"{pooled.loc['dual_carriageway', 'rate_ratio']:.2f} times on dual" in opening
    assert f"{pooled.loc['urban', 'rate_ratio']:.2f} times on urban streets" in opening
    assert "weighted summary" in opening
    home = (built / "index.html").read_text(encoding="utf-8")
    assert f"{pooled.loc['urban', 'rate_ratio']:.1f} times on urban streets" in home
    assert f"{adjusted.rate_ratio:.1f} times as many deaths per crash" in home
    assert 'href="factors.html#road-types"' in home
    assert "These are associations in police records, not estimates of what speed causes" in (
        opening
    )
    # Recorded speed is not called a steady decline, and a change in recording is not excluded.
    assert (
        "not in steady decline" in opening and "change in recording cannot be excluded" in opening
    )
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
    assert "break in comparability" in text
    assert "cannot say whether a break" in text and "from recording or from both" in text
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="factors-method"') :]
    notes = notes[: notes.index("<h2", 1)]
    assert 'href="data.html#factors-method"' in text
    assert "only through the interurban total" in notes
    for page in built.glob("*.html"):
        page_text = page.read_text(encoding="utf-8")
        assert "by the road's speed limit" not in page_text, page.name
        assert "licence class" not in page_text, page.name


def test_long_run_page_shows_the_trends_the_projection_and_the_last_year(built: Path) -> None:
    long_run = (built / "long-run.html").read_text(encoding="utf-8")
    index = pd.read_csv(TABLES_DIR / "risk_index.csv")
    # The last year against 2019: deaths as a count, per resident and per tonne of fuel, and
    # admissions per tonne, each with its change and its interval for an ordinary year.
    since = long_run[long_run.index('id="since-2019"') :]
    since = since[: since.index("<h2", 1)]
    latest = index[index.year == index.year.max()].set_index(["outcome", "denominator"])
    for outcome, key in (
        ("deaths_30d", "count"),
        ("deaths_30d", "residents"),
        ("deaths_30d", "road_fuel"),
        ("hospitalised_30d", "road_fuel"),
    ):
        row = latest.loc[(outcome, key)]
        assert components._change(float(row.ratio_to_base)) in since, (outcome, key)
        assert components._change(float(row.ratio_low_yty)) in since, (outcome, key)
        assert components._change(float(row.ratio_high_yty)) in since, (outcome, key)
    assert "licence holder" not in since and "registered vehicle" not in since
    dispersion = pd.read_csv(TABLES_DIR / "risk_dispersion.csv").set_index("outcome")
    assert components._fmt_dec(dispersion.loc["deaths_30d", "dispersion"]) in since
    # The projection under other choices is a technical note on the methodology page; the
    # measured-kilometre check, with its figure in the notes, is stated on the page itself.
    data = (built / "data.html").read_text(encoding="utf-8")
    notes = data[data.index('id="long-run-method"') :]
    notes = notes[: notes.index("<h2", 1)]
    assert 'src="figures/l4_km_against_fuel.svg"' in notes and "l4_km" not in long_run
    assert "l2_observed_over_trend" not in long_run + notes
    assert 'href="tables/longrun_segments.csv"' in notes
    assert 'href="data.html#long-run-method"' in long_run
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
    assert "check on road fuel as a measure of traffic" in long_run
    # The long-run fall split into crashes per tonne of fuel and deaths per crash is one
    # paragraph and a table; the road-type comparison per measured kilometre lives on this page.
    assert "l3_frequency_severity" not in long_run
    assert 'href="tables/risk_frequency_severity.csv"' in long_run
    assert 'href="tables/road_class_risk.csv"' in long_run
    # The split is shown both ways and not attributed to severity (the home page leaves it to this
    # page); the per-fuel excess is shown under another start of the trend.
    assert "admitted to hospital" in long_run
    for page in (long_run, (built / "index.html").read_text(encoding="utf-8")):
        assert "mostly because crashes became less deadly" not in page
    assert 'href="tables/longrun_projection_sensitivity.csv"' in long_run
    # The per-fuel excess is qualified by the extra growth in kilometres per tonne that would
    # bring each of the last two years inside the trend's range, read from the drift table.
    fit_end = int(series[series.period == "fitted"].year.max())
    drifts = pd.read_csv(TABLES_DIR / "longrun_efficiency.csv")
    at_pace = drifts[drifts.hypothetical_extra_annual_gain == 0].set_index("year")
    for year in (int(fuel.year.max()) - 1, int(fuel.year.max())):
        needed = float(at_pace.loc[year, "ratio_low"]) ** (1 / (year - fit_end)) - 1
        assert f"{needed * 100:.1f}" in long_run, year
    assert "deaths per tonne of fuel would be" not in long_run
    assert "dual carriageways" not in long_run
    # The page gives each year's count since the count's last turning point.
    base = latest.loc[("deaths_30d", "road_fuel")]
    assert f"{components._fmt_pct(float(base.ratio_to_base) - 1)} above 2019" in notes
    counts = pd.read_csv(TABLES_DIR / "risk_annual_panel.csv").set_index("year").deaths_30d
    plateau = int(
        pd.read_csv(TABLES_DIR / "longrun_segments.csv").query("measure == 'count'").start.max()
    )
    for year in range(plateau, int(fuel.year.max()) + 1):
        assert f'<td class="num">{components._fmt_int(counts.loc[year])}</td>' in long_run, year
    assert "cannot be joined" not in long_run and "different method" not in long_run
    seasons = (built / "seasons.html").read_text(encoding="utf-8")
    for name in ("m1_season_profile", "m2_month_effects", "m3_lockdown"):
        assert f'src="figures/{name}.svg"' in seasons
    # Deaths are divided only by road fuel; under it July and August stay above 1.
    effects = pd.read_csv(TABLES_DIR / "season_month_effects.csv")
    assert set(effects.exposure) == {"none", "road_fuel_tonnes"}
    fuel_effects = effects[effects.exposure == "road_fuel_tonnes"].set_index("month")
    for month in (7, 8):
        assert fuel_effects.loc[month, "low"] > 1
        assert f"{float(fuel_effects.loc[month, 'rate_ratio']):.2f} times" in seasons
    assert "per unit of petrol" not in seasons.lower()


def test_every_internal_link_and_anchor_resolves(built: Path) -> None:
    pages = {p.name for p in built.glob("*.html")}
    ids = {
        p.name: set(re.findall(r'\sid="([^"]+)"', p.read_text(encoding="utf-8")))
        for p in built.glob("*.html")
    }
    for page in sorted(built.glob("*.html")):
        text = page.read_text(encoding="utf-8")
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
        text = page.read_text(encoding="utf-8")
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
    # The two interactive tools are linked straight after the opening, before the findings.
    assert body.find(opening) < body.find('href="driver-risk.html"') < body.find("<h2")
    assert body.find(opening) < body.find('href="crash-explorer.html"') < body.find("<h2")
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
    assert (
        f"{components._fmt_int(counts.loc[first])} people died in {first}, "
        f"{components._fmt_int(counts.loc[steep_end])} in {steep_end}"
    ) in sections["Main findings"]
    heavy = (
        pd.read_csv(TABLES_DIR / "sev_contrasts.csv")
        .query("base == 'interurban'")
        .set_index(["input", "level"])
        .loc[("users", "heavy_vehicle")]
    )
    assert (
        f"{heavy.ratio:.1f} times as high with a lorry or bus involved (95% interval "
        f"{heavy.ratio_low:.1f}–{heavy.ratio_high:.1f})"
    ) in sections["Main findings"]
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
    ranges = pd.read_csv(TABLES_DIR / "risk_national_ranges.csv")
    young = ranges[(ranges.measure == "involved per km") & (ranges.group == "18-29")].iloc[0]
    # Involvement per km by the driver's age, the central estimate from the table to one decimal,
    # with its sampling interval and the range under other assumptions beside it; the caveat on
    # the older groups is said once, on the drivers page, not here.
    assert f"{young.ratio:.1f} times as often as drivers aged 45–64" in finding
    assert f"{young.ratio_low:.1f}–{young.ratio_high:.1f}" in finding
    assert f"{young.range_min:.1f}–{young.range_max:.1f}" in finding
    assert "Madrid" not in finding
    # The sampling interval and the range are linked to their definitions at first use.
    methodology = (built / "data.html").read_text(encoding="utf-8")
    for term in ("Sampling interval", "Sensitivity range"):
        anchor = components.DEFINITION_IDS[term]
        assert f'href="data.html#{anchor}"' in finding, anchor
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


def test_any_closing_synthesis_follows_the_evidence(built: Path) -> None:
    # A page keeps a closing synthesis only where it adds to the summary; where it has one, the
    # synthesis is the last thing in the argument, not a box in the middle of it.
    for slug in ANALYSIS_PAGES + ("severity", "policy") + REGIONAL_PAGES:
        text = (built / f"{slug}.html").read_text(encoding="utf-8")
        body = text[text.find("<main>") : text.find("</main>")]
        assert body.count('<div class="conclusion">') <= 1, slug
        if '<div class="conclusion">' in body:
            assert body.rfind('<div class="conclusion">') > body.rfind("<table>"), slug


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
    # The four changes and how the series are read, up to the fog and strong-wind fields.
    block = data[data.index('id="coding-breaks"') :]
    block = components.html.unescape(block[: block.index("<p>The fog and strong-wind fields")])
    assert "the junction flag the wrong way round" in block
    assert "changes how it marks a missing value" not in block
    matched = dgt_coding.catalan_junction_years(
        pd.read_csv(TABLES_DIR / "dgt_audit_junction_coding.csv")
    )
    first = matched[matched.junction_flag_inverted].iloc[0]
    assert components._fmt_pct(first.dgt_share_at_junction) in block
    assert components._fmt_pct(first.cat_share_between_junctions) in block
    # The "other" road group and code 14 are named apart.
    assert "“other” road group" in block and "code 14" in block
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
        f"the {int(road.recoded.sum()):,} Catalan crashes on urban streets coded “other”" in block
    )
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


def test_coding_breaks_name_the_fog_and_wind_fields_coded_another_way(built: Path) -> None:
    from dgt_stats import dgt_coding

    data = (built / "data.html").read_text(encoding="utf-8")
    start = data.index('id="coding-breaks"')
    block = components.html.unescape(data[start : data.index("<h2", start)])
    presence = pd.read_csv(TABLES_DIR / "dgt_audit_presence_coding.csv")
    breaks = dgt_coding.presence_breaks(presence)
    fog = breaks[breaks.field == "CONDICION_NIEBLA"].iloc[0]
    assert fog.province_name == "Barcelona"
    assert f"From {min(fog.years)} the records for the province of Barcelona code fog" in block
    assert (
        f"{components._fmt_pct(fog.share_low, 0)} to {components._fmt_pct(fog.share_high, 0)}"
        in block
    )
    assert "neither a value nor a blank says whether there was fog or strong wind" in block
    records = data[data.index('id="records"') : start]
    assert "apart from a few province-years that code them another way" in components.html.unescape(
        records
    )


def test_the_missing_values_figure_leaves_not_applicable_out(built: Path) -> None:
    """The records section's figure and its text judge each field where it applies, read a blank
    fog or wind field as the recorded "no", and leave the junction-only fields out."""
    data = (built / "data.html").read_text(encoding="utf-8")
    block = data[data.index('id="records"') : data.index('id="coding-breaks"')]
    block = components.html.unescape(block)
    assert "figure leaves “not applicable” out of each field's share" in block
    assert "In the figure an empty fog or strong-wind field counts as recorded" in block
    assert "so they are not drawn" in block
    captions = json.loads((FIGURES_DIR / "captions.json").read_text(encoding="utf-8"))
    caption = captions["d1_missingness"]
    assert "fog or strong wind field counts as recorded" in caption
    assert "and are not drawn" in caption
    assert "kilometre post field" in caption
    assert "the flag is read the other way round" not in caption
    assert "recorded less often" not in caption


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


def test_vehicles_page_quotes_per_km_rates_for_all_roads_only(built: Path) -> None:
    text = (built / "vehicles.html").read_text(encoding="utf-8")
    summary = pd.read_csv(TABLES_DIR / "q6_summary_2022.csv").set_index("group")
    truck, car, bike = summary.loc["heavy_truck"], summary.loc["car"], summary.loc["motorcycle"]
    per_vehicle = (
        truck.fatal_involvement_per_100k_vehicles / car.fatal_involvement_per_100k_vehicles
    )
    per_km = truck.fatal_involvement_per_bn_km / car.fatal_involvement_per_bn_km
    assert f"{per_vehicle:.1f} times" in text and f"{per_km:.1f} times" in text
    # The weight class of a vehicle label never breaks across lines.
    assert "3,500\u00a0kg" in text and "3,500 kg" not in text
    # The occupant shares are computed, not typed.
    assert f"{bike.occupant_deaths_per_fatal_involvement:.2f} for a motorcycle" in text
    assert f"A figure of {truck.occupant_deaths_per_fatal_involvement:.2f}" in text
    # The table has all-roads rows only, and the intervals are said to cover the counts only.
    rates = pd.read_csv(TABLES_DIR / "q6_rates_2022.csv")
    assert "zone" not in rates.columns and rates.per_billion_km.notna().all()
    assert "not the uncertainty of the modelled kilometres" in text
    # At most one closing synthesis, and only after the evidence; no generic heading.
    conclusions = text.count('<div class="conclusion">')
    assert conclusions <= 1
    if conclusions:
        assert text.rfind("</table>") < text.find('<div class="conclusion">')
    assert "Interpretation" not in text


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
    for row in held.itertuples():
        share = round(100 * row.crashes_in_regime / row.crashes)
        road = {"autovía": "dual carriageway"}.get(row.road, row.road)
        assert f"“{row.zone}, {road}” ({share}%)" in text, (row.zone, row.road)
        if not np.isnan(row.odds_ratio_without):
            assert (
                f"{row.odds_ratio_without:.2f} ({row.or_low_without:.2f}–"
                f"{row.or_high_without:.2f})" in text
            ), (row.zone, row.road)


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


def test_the_forest_caption_notes_the_level_held_by_one_set_of_records() -> None:
    captions = site.read_captions()
    refits = pd.read_csv(TABLES_DIR / "q3_regime_sensitivity.csv")
    fatal = refits[(refits.outcome == "fatal") & ~refits.is_nuisance.astype(bool)]
    held = fatal[1 - fatal.crashes_without / fatal.crashes > 0.5]
    assert ("madrid_city_2016_2018", "urban motorway or dual carriageway") in set(
        zip(held.regime, held.level, strict=True)
    )
    caption = captions["s1_forest_fatal"]
    for row in held.itertuples():
        assert f"most “{row.level}”" in caption, row.level
        assert f"without them, {row.odds_ratio_without:.2f}" in caption or (
            f"{row.odds_ratio_without:.2f}." in caption
        ), row.level
    # The fields left unread because they are recorded according to the outcome are named: the
    # Catalan records', Barcelona city's and the city-years'; and the one left unread without that
    # reason, the Catalan weather.
    cells = features.city_years_not_read(pd.read_csv(TABLES_DIR / "q3_city_year_recording.csv"))
    from dgt_stats.site import severity

    assert (
        "fields recorded according to the outcome are not read (the Catalan records' lighting, "
        "road surface and alignment, Barcelona city's crash type and some fields of "
        f"{severity._count(len(cells))} city-years), nor the Catalan weather"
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
    early = madrid.loc[: dgt_coding.EARLY_LAST_YEAR]
    assert (
        "they give the urban-motorway zone to "
        + components._join([f"{int(v):,}" for v in early])
        + " crashes"
    ) in breaks
    falls = pd.read_csv(TABLES_DIR / "dgt_audit_fall_coding.csv").dropna(subset=["cat_file_falls"])
    assert falls.falls_match.astype(bool).all()
    # Every crash type in the methodology's own words: the Catalan code read as a fall.
    assert "reads the overturn code of the Catalan records as a fall" in breaks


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
    # The page names the other records that code fields their own way.
    for place in ("Barcelona city", "Madrid city", "the Basque Country", "Andalusia"):
        assert place in text, place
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
    run_off = on_streets.set_index("level").loc["run-off or overturn"]
    assert run_off.odds_ratio == pytest.approx(street.odds_ratio_level, rel=1e-5)
    assert (
        f"There a run-off has {run_off.odds_ratio:.2f} ({run_off.or_low:.2f}–"
        f"{run_off.or_high:.2f}) times the odds"
    ) in text
    assert 'href="tables/q3_level_ratios.csv"' in (built / "severity.html").read_text("utf-8")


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
    assert (recomputed[flagged.index] < features.CELL_ALPHA).all()
    # The table holds every cell with enough crashes with the outcome, and no other cell passes
    # the rule and the test with as many crashes unrecorded.
    assert (table.severe_crashes >= features.MIN_CELL_SEVERE).all()
    by_factor = table.outcome_dependent.astype(bool) & (
        table.unrecorded >= features.MIN_CELL_UNRECORDED
    )
    passing = by_factor & (recomputed < features.CELL_ALPHA)
    assert passing.sum() == len(flagged)
    # A cell that passes the factor on a gap that could be chance is read as recorded: Málaga's
    # street crashes of 2019, whose road surface is unrecorded for 7.0% of the 86 crashes with the
    # outcome and 13.1% of the others.
    chance = table[by_factor & ~passing]
    assert len(chance) >= 1 and not chance.not_read.astype(bool).any()
    assert (recomputed[chance.index] >= features.CELL_ALPHA).all()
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
    breaks = data[data.index("Coding breaks in DGT's records") :]
    missing = data[data.index("Missing values and regional recording") :]
    # The coding breaks, the technical notes and the main page name them with their fields or
    # years; the sources page and the source register name them; FINDINGS counts them.
    assert with_fields in breaks and with_fields in missing
    assert without_fields in severity and without_fields in sources
    assert without_fields in source_profile._dgt_artefacts()
    count = components_count(cells.city.nunique())
    assert f"{count} cities' records the lighting, the weather or the road surface" in " ".join(
        findings.split()
    )
    # No page says the Catalan records alone fill fields in according to the outcome.
    assert f"some fields would in {components_count(len(cells))} city-years elsewhere" in missing
    assert features.NOT_READ_CITY_YEAR in missing
    # The notes state the test and name the cell that passes the factor but not the test, which is
    # read as recorded; no page names it among the city-years left unread.
    assert "a gap too large to be chance (a Fisher exact test of the two shares, p below 1%)" in (
        missing
    )
    factor = table.outcome_dependent.astype(bool) & (
        table.unrecorded >= features.MIN_CELL_UNRECORDED
    )
    chance = table[factor & ~table.not_read.astype(bool)]
    assert len(chance) == 1
    row = chance.iloc[0]
    assert "passes the rule with as many crashes unrecorded but not the test" in missing
    assert f"{row.city}'s street crashes of {int(row.year)}, whose" in missing
    named = re.compile(rf"{re.escape(str(row.city))}'s (?:records )?of [^']*?\b{int(row.year)}\b")
    for page in (severity, sources, breaks[: breaks.index("Missing values and regional")]):
        assert not named.search(page)
    assert 'href="tables/q3_city_year_recording.csv"' in (built / "data.html").read_text("utf-8")


def components_count(value: int) -> str:
    from dgt_stats.site import severity

    return severity._count(value)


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
    data = _plain((built / "data.html").read_text(encoding="utf-8"))
    breaks = data[data.index("Coding breaks in DGT's records") :]
    first, other_year = int(places.year.min()), dgt_coding.BASQUE_OTHER_YEAR
    assert (
        f"In {first + 1}–{other_year - 1} they give the code for a collision with an obstacle to"
        in breaks
    )
    assert "where the rest of Spain's records hold both shares steady" in breaks
    assert "give the chain-collision code to" in breaks
    assert "and give the run-off codes (11 to 19) to" in breaks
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
    fall_share = share(basque, dgt_coding.FALL_CODE)
    data = _plain((built / "data.html").read_text(encoding="utf-8"))
    breaks = data[data.index("Coding breaks in DGT's records") :]
    breaks = breaks[: breaks.index("Missing values and regional recording")]
    # 'Other crash type' is high in every year to 2020, not only in 2021, and near the rest of
    # Spain's share from 2022.
    assert (
        f"They give “other crash type” to {span(other.loc[: other_year - 1])} of their crashes a "
        f"year in {first}–{other_year - 1}, against "
        f"{span(share(rest, dgt_coding.OTHER_TYPE_CODE).loc[: other_year - 1])} in the rest of "
        f"Spain's records, then to {components._fmt_pct(other.loc[other_year], 0)} in "
        f"{other_year} and to {span(other.loc[other_year + 1 :])} from {other_year + 1}"
    ) in breaks
    assert f"against 14% in {other_year - 1}" not in breaks
    # The overturn code until 2022 and the fall code from 2022, and how the model reads them.
    assert (
        "They give the code for an overturn on the carriageway to "
        f"{span(overturn.loc[:overturn_until])} of their crashes a year in "
        f"{first}–{overturn_until}, against "
        f"{span(share(rest, dgt_coding.OVERTURN_CODE).loc[:overturn_until], 1)} in the rest of "
        f"Spain's, and to {span(overturn.loc[overturn_until + 1 :])} from {overturn_until + 1}, "
        f"while the fall code goes from {span(fall_share.loc[first + 1 : fall_from - 1])} of "
        f"their crashes a year in {first + 1}–{fall_from - 1} to "
        f"{span(fall_share.loc[fall_from:])} from {fall_from}"
    ) in breaks
    refits = pd.read_csv(TABLES_DIR / "q3_regime_sensitivity.csv")
    basque = refits[
        refits.regime.eq("basque_country")
        & refits.predictor.eq("crash_type")
        & ~refits.is_nuisance.astype(bool)
    ]
    move = float((basque.ratio_without_to_full - 1).abs().max())
    assert 0 < move < 0.1 and basque.within_full_interval.astype(bool).all()
    fatal = basque[basque.outcome.eq("fatal")].set_index("level")
    run_off, fall = fatal.loc["run-off or overturn"], fatal.loc["fall"]
    assert (
        "The association analysis reads their overturn code as published, as a run-off or "
        "overturn; refitted without the Basque Country's records, no crash type's odds ratio moves "
        f"by more than {int(np.ceil(move * 100))}% (for a death, a run-off or overturn "
        f"{run_off.odds_ratio:.2f} to {run_off.odds_ratio_without:.2f} and a fall "
        f"{fall.odds_ratio:.2f} to {fall.odds_ratio_without:.2f})"
    ) in breaks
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
