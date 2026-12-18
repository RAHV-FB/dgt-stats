"""The driver risk comparison in Chromium: they load, every control
changes the result, the numbers shown are the tables', and they fit a phone.

Needs the optional ``browser`` dependencies and a built site; with REQUIRE_BROWSER set (as in CI)
a missing library or an unbuilt site is an error rather than a reason to skip.
"""

from __future__ import annotations

import functools
import http.server
import os
import re
import threading
from pathlib import Path

import pandas as pd
import pytest

from dgt_stats.exposure_risk import national
from dgt_stats.exposure_risk.ranges import span_text
from dgt_stats.paths import PROJECT_ROOT, TABLES_DIR
from dgt_stats.site import tool_driver_risk

REQUIRED = bool(os.environ.get("REQUIRE_BROWSER"))
if REQUIRED:
    from playwright import sync_api
else:
    sync_api = pytest.importorskip("playwright.sync_api")

SITE = PROJECT_ROOT / "site"
PHONE = {"width": 390, "height": 844}
LAPTOP = {"width": 1280, "height": 900}
SMALL = {"width": 320, "height": 640}

# The pages are committed, but the figures and tables they show are copied into site/ by the
# build and are not, so without them the site has not been built here.
if not ((SITE / "figures").is_dir() and (SITE / "tables").is_dir()):
    if REQUIRED:
        raise RuntimeError("REQUIRE_BROWSER is set but the site is not built: run build_site.py")
    pytest.skip("run scripts/build_site.py first", allow_module_level=True)


def _executable() -> str | None:
    if os.environ.get("PLAYWRIGHT_CHROMIUM"):
        return os.environ["PLAYWRIGHT_CHROMIUM"]
    # A Chromium that Playwright installed for another release, in the older or the newer layout.
    root = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/opt/pw-browsers"))
    for pattern in (
        "chromium_headless_shell-*/chrome-linux/headless_shell",
        "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell",
        "chromium-*/chrome-linux/chrome",
        "chromium-*/chrome-linux64/chrome",
    ):
        found = sorted(root.glob(pattern))
        if found:
            return str(found[-1])
    return None


@pytest.fixture(scope="module")
def server():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE))
    handler.log_message = lambda *args: None  # type: ignore[method-assign]
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        try:
            launched = playwright.chromium.launch(
                executable_path=_executable(), args=["--no-sandbox"]
            )
        except Exception as error:
            if REQUIRED:
                raise
            pytest.skip(f"Chromium could not be launched: {error}")
        yield launched
        launched.close()


def _open(browser, server, slug: str, size=LAPTOP, scheme: str = "light"):
    page = browser.new_page(viewport=size, color_scheme=scheme)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "console", lambda message: errors.append(message.text) if message.type == "error" else None
    )
    page.goto(f"{server}/{slug}.html", wait_until="networkidle")
    page.wait_for_selector(f'[data-tool="{slug}"]:not([hidden])')
    return page, errors


def _text(page, selector: str) -> str:
    return re.sub(r"\s+", " ", page.text_content(selector) or "").strip()


def _pct(value: float) -> str:
    text = f"{abs(value) * 100:,.1f}%"
    sign = "+" if value > 0 and text.strip("0.%") else ("−" if value < 0 else "")
    return sign + text


# --------------------------------------------------------------------------- driver risk


def _per_km(data: dict, measure: str = "involved_per_km") -> dict:
    return next(m for m in data["age"] if m["id"] == measure)


def _value(page, name: str) -> str:
    return page.eval_on_selector(f"[name='{name}']", "e => e.value")


def test_the_driver_comparison_opens_on_the_18_29_estimate(browser, server) -> None:
    # It opens, and resets, on the established finding: drivers aged 18-29 against 45-64 per km,
    # with the sampling interval and the range under other assumptions.
    page, errors = _open(browser, server, "driver-risk")
    young = _per_km(tool_driver_risk.driver_data())["groups"]["18-29"]
    for step in ("open", "reset"):
        assert (_value(page, "a"), _value(page, "b")) == ("18-29", "45-64"), step
        assert _text(page, "[data-headline]") == young["sentence"], step
        detail = _text(page, "[data-detail]")
        assert f"95% sampling interval {young['interval']}" in detail, step
        assert f"range under other assumptions {young['range']}" in detail, step
        page.select_option("[name='a']", "75+")
        page.click("[data-reset]")
    # No choice of assumptions: the methodology page sets them out.
    for name in ("profile", "split"):
        assert page.locator(f"[name='{name}']").count() == 0, name
    assert not errors
    page.close()


def _conditional_rule(prose: str, rows: list[tuple[str, str]]) -> None:
    """The rule of test_site_editorial.test_the_conditional_75_plus_estimate_is_never_read_alone,
    on the comparison's text: ``prose`` is the result as read (headline and detail), ``rows``
    the figures table's rows, each with the table's caption."""
    split = pd.read_csv(TABLES_DIR / "risk_older_split.csv")
    madrid = split[
        (split.profile == national.CENTRAL_METHOD)
        & (split.assumption == national.REFERENCE_SPLIT)
        & (split.group == "75+")
    ].iloc[0]
    ranges = pd.read_csv(TABLES_DIR / "risk_national_ranges.csv")
    older = ranges[(ranges.measure == "involved per km") & (ranges.group == "75+")].iloc[0]
    span = span_text(older.range_min, older.range_max)
    shown = re.escape(f"{madrid.ratio_to_45_64:.1f}")
    value = re.compile(r"(?<![\d.–])(?<!to )(" + shown + r")(?![\d–]| to \d)")
    interval = span_text(madrid.ratio_low, madrid.ratio_high)
    quoted = False
    for sentence in re.split(r"(?<=[.;:])\s+(?=[A-Z])", prose):
        # A sentence about drivers aged 18-29 alone quotes another ratio, whatever its value (on
        # the EMEF 2023-2025 it prints as 2.6 too), as in the rule on the pages.
        if "18–29" in sentence and "75" not in sentence:
            continue
        if value.search(sentence):
            quoted = True
            # (a) a sentence that says it is not established, gives its range or names Madrid's
            # split, in a result that carries the full range and the condition.
            assert any(w in sentence for w in ("Madrid", "not established", "range")), sentence
    assert quoted, prose
    assert span in prose and "Madrid" in prose
    assert re.search(r"\bif\b", prose) or "conditional" in prose
    for match in value.finditer(prose):
        # (e) the word "reference" never stands near the conditional value.
        assert "reference" not in prose[max(0, match.start() - 40) : match.end() + 40]
    for match in re.finditer(re.escape(interval), prose):
        # (b) its interval is named an interval.
        assert "interval" in prose[max(0, match.start() - 60) : match.start()]
    for caption, row in rows:
        if value.search(row) and "75" in row:
            assert "Madrid" in row or "Madrid" in caption, row
            assert span in row or span in caption, row


def _figures(page) -> tuple[str, list[list[str]]]:
    """The caption and the rows of the table of the figures behind the chart."""
    caption = _text(page, "[data-figures] caption")
    rows = page.eval_on_selector_all(
        "[data-figures] tbody tr",
        "rows => rows.map(r => Array.from(r.cells).map(c => c.textContent.trim()))",
    )
    return caption, rows


def test_the_75_plus_estimate_is_never_read_alone(browser, server) -> None:
    # Whichever group it is set against, the figure for 75 and over is worded as only suggesting
    # a higher rate than 45-64's, by an amount not established (every alternative lies above 1,
    # but the lowest rests on one part of the Barcelona area alone, whose own sampling error
    # takes it to 1), with its range and the
    # Madrid split it rests on; 65-74 carries the same condition, and a difference from 45-64 is
    # not established for it.
    page, errors = _open(browser, server, "driver-risk")
    measure = _per_km(tool_driver_risk.driver_data())
    oldest = measure["groups"]["75+"]
    for other in ("45-64", "18-29", "65-74", "75+"):
        page.select_option("[name='a']", "75+")
        page.select_option("[name='b']", other)
        headline, detail = _text(page, "[data-headline]"), _text(page, "[data-detail]")
        assert oldest["sentence"] in headline, other
        assert "the data only suggest that" in headline, other
        assert "by an amount not established" in headline, other
        assert "one part of the Barcelona area alone" in detail, other
        assert oldest["detail"] in detail and measure["condition"] in detail, other
        caption, rows = _figures(page)
        assert measure["condition"] in caption, other
        _conditional_rule(f"{headline} {detail}", [(caption, " ".join(row)) for row in rows])
    page.select_option("[name='a']", "65-74")
    page.select_option("[name='b']", "45-64")
    assert measure["condition"] in _text(page, "[data-detail]")
    headline = _text(page, "[data-headline]")
    assert "is not established" in headline and "cannot be told apart" not in headline
    assert not errors
    page.close()


def test_the_30_44_direction_is_only_suggested(browser, server) -> None:
    # One rule for every age group: at 30-44 every alternative lies above the 45-64 rate, but the
    # lowest, the whole Madrid survey carried per licence holder, has a sampling interval of its
    # own that reaches 1, so the comparison says the direction is only suggested and names that
    # profile, with no condition beside it.
    page, errors = _open(browser, server, "driver-risk")
    measure = _per_km(tool_driver_risk.driver_data())
    thirties = measure["groups"]["30-44"]
    page.select_option("[name='a']", "30-44")
    page.select_option("[name='b']", "45-64")
    headline, detail = _text(page, "[data-headline]"), _text(page, "[data-detail]")
    assert headline == thirties["sentence"]
    assert "the data only suggest that drivers aged 30–44" in headline
    assert "the Madrid survey carried per licence holder" in detail
    assert measure["condition"] not in detail
    assert not errors
    page.close()


def test_every_age_group_shows_its_estimate_interval_and_range(browser, server) -> None:
    page, _ = _open(browser, server, "driver-risk")
    data = tool_driver_risk.driver_data()
    for measure_id in ("involved_per_km", "killed_per_km"):
        groups = _per_km(data, measure_id)["groups"]
        # The condition of the split at 75 stands beside the conditional figures only (the detail
        # of 30-44 names the Madrid survey too, as the profile of its lowest alternative).
        condition = _per_km(data, measure_id).get("condition")
        page.select_option("[name='measure']", measure_id)
        page.select_option("[name='b']", "45-64")
        for group, shown in groups.items():
            if group == "45-64":
                continue
            page.select_option("[name='a']", group)
            assert _text(page, "[data-headline]") == shown["sentence"], group
            detail = _text(page, "[data-detail]")
            assert shown["detail"] in detail, group
            assert (condition is not None and condition in detail) == shown["conditional"], group
        # Every group's figures, the reference's too, can be read as text beside the chart,
        # whose bands are the ranges.
        expected = [
            [shown["label"], shown["ratio"], shown["interval"], shown["range"]]
            if "ratio" in shown
            else [shown["label"], "1", "", ""]
            for group in data["ages"]
            if (shown := groups.get(group))
        ]
        assert _figures(page)[1] == expected, measure_id
        assert page.locator("[data-chart] svg rect.range").count() == len(groups) - 1
        assert "band: range under other assumptions" in _text(page, "[data-chart]")
    page.close()


def test_one_group_twice_or_two_ratios_per_km_are_not_compared(browser, server) -> None:
    page, _ = _open(browser, server, "driver-risk")
    groups = _per_km(tool_driver_risk.driver_data())["groups"]
    # The same group on both sides: its figures once, and no comparison.
    page.select_option("[name='a']", "75+")
    page.select_option("[name='b']", "75+")
    headline, detail = _text(page, "[data-headline]"), _text(page, "[data-detail]")
    assert headline == groups["75+"]["sentence"]
    assert detail.count(groups["75+"]["detail"]) == 1
    assert "Choose two different groups" in detail
    # Two groups other than the reference: each against 45-64, and no ratio of one to the other,
    # which would have no interval.
    page.select_option("[name='b']", "18-29")
    detail = _text(page, "[data-detail]")
    assert groups["75+"]["detail"] in detail and groups["18-29"]["detail"] in detail
    assert "times that for" not in detail
    assert "how they compare with each other is not estimated here" in detail
    page.close()


def test_a_group_and_its_part_are_compared_with_the_drivers_they_share(browser, server) -> None:
    page, _ = _open(browser, server, "driver-risk")
    data = tool_driver_risk.driver_data()
    killed = next(m for m in data["age"] if m["id"] == "killed_per_involved")
    page.select_option("[name='measure']", "killed_per_involved")
    page.select_option("[name='a']", "65+")
    page.select_option("[name='b']", "65-74")
    ratio = killed["pairs"]["65+|65-74"]
    detail = _text(page, "[data-detail]")
    assert f"{ratio[0]:.2f} times (95% interval {ratio[1]:.2f}–{ratio[2]:.2f})" in detail
    assert "65 and over includes the drivers aged 65–74" in detail
    # Separate groups say nothing of the kind.
    page.select_option("[name='b']", "45-64")
    assert "includes the drivers" not in _text(page, "[data-detail]")
    # The observed figures can be read as text too.
    caption, rows = _figures(page)
    assert caption.startswith(killed["label"])
    assert [row[0] for row in rows] == [killed["groups"][g]["label"] for g in data["ages"]]
    page.close()


def test_observed_measures_compare_two_groups_with_an_interval(browser, server) -> None:
    page, _ = _open(browser, server, "driver-risk")
    data = tool_driver_risk.driver_data()
    killed = next(m for m in data["age"] if m["id"] == "killed_per_involved")
    page.select_option("[name='measure']", "killed_per_involved")
    page.select_option("[name='a']", "75+")
    page.select_option("[name='b']", "45-64")
    ratio = killed["pairs"]["75+|45-64"]
    detail = _text(page, "[data-detail]")
    assert f"{ratio[0]:.2f} times (95% interval {ratio[1]:.2f}–{ratio[2]:.2f})" in detail
    assert "15.1 per 1,000 drivers involved" in _text(page, "[data-headline]")
    # The same group on both sides is not a comparison.
    page.select_option("[name='b']", "75+")
    assert "Choose two different groups" in _text(page, "[data-detail]")
    page.close()


def test_men_and_women_side_by_side(browser, server) -> None:
    page, _ = _open(browser, server, "driver-risk")
    data = tool_driver_risk.driver_data()
    page.select_option("[name='mode']", "sex")
    assert page.is_hidden("[data-field='a']") and page.is_hidden("[data-field='b']")
    km = data["sex"]["per_km"]["involved_per_km"]
    # The headline says what the ratio establishes.
    assert _text(page, "[data-headline]") == km["sentence"]
    assert "is not established" in km["sentence"]
    # The interval, the range across the regional profiles and the difference by age, with a
    # dot for 18 and over and one for each age group, each with its range drawn behind it.
    detail = _text(page, "[data-detail]")
    assert f"95% sampling interval {km['interval']}" in detail
    assert f"range across the regional profiles {km['range']}, which includes 1" in detail
    assert km["by_age"] in detail
    assert page.locator("[data-chart] circle.dot").count() == 1 + len(km["groups"])
    assert page.locator("[data-chart] rect.range").count() == 1 + len(km["groups"])
    page.select_option("[name='measure']", "killed_per_involved")
    assert page.is_visible("[data-field='band']")
    band = data["sex"]["observed"]["killed_per_involved"]["75+"]
    page.select_option("[name='band']", "75+")
    assert f"{band['ratio'][0]:.2f} times" in _text(page, "[data-detail]")
    # Per licence holder, the tool says which licence holders.
    page.select_option("[name='measure']", "involved_per_licence")
    assert "per 1,000 car-licence holders" in _text(page, "[data-headline]")
    page.close()


# --------------------------------------------------------------------------- both


@pytest.mark.parametrize("slug", ["driver-risk"])
@pytest.mark.parametrize("size", [SMALL, PHONE, LAPTOP])
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_the_tools_fit_their_page_and_load_cleanly(browser, server, slug, size, scheme) -> None:
    page, errors = _open(browser, server, slug, size, scheme)
    overflow = page.evaluate(
        "document.documentElement.scrollWidth - document.documentElement.clientWidth"
    )
    assert overflow <= 0, (slug, size, overflow)
    # The chart's text is drawn at its reading size: 13 px or more.
    sizes = page.eval_on_selector_all(
        "[data-chart] svg text", "nodes => nodes.map(n => parseFloat(getComputedStyle(n).fontSize))"
    )
    assert sizes and min(sizes) >= 13, (slug, size)
    assert not errors, (slug, errors)
    page.close()


@pytest.mark.parametrize("slug", ["driver-risk"])
def test_the_tools_work_from_the_keyboard(browser, server, slug) -> None:
    page, _ = _open(browser, server, slug, PHONE)
    before = _text(page, "[data-headline]")
    first = page.locator("[data-controls] select").first
    first.focus()
    # A select changes with the arrow keys, and the result follows at once.
    for _ in range(3):
        page.keyboard.press("ArrowDown")
        if _text(page, "[data-headline]") != before:
            break
    assert _text(page, "[data-headline]") != before, slug
    # Screen readers hear the new result once, from the polite status line.
    page.wait_for_function("document.querySelector('[data-status]').textContent.length > 0")
    page.close()


@pytest.mark.parametrize("slug", ["driver-risk"])
def test_a_tool_says_so_when_its_data_cannot_load(browser, server, slug) -> None:
    page = browser.new_page(viewport=PHONE)
    page.route(f"**/tools/{slug}.json", lambda route: route.fulfill(status=404, body=""))
    page.goto(f"{server}/{slug}.html", wait_until="networkidle")
    assert page.is_hidden(f'[data-tool="{slug}"]')
    assert "could not load its data" in _text(page, "[data-tool-fallback]")
    page.close()
