"""The driver risk comparison in Chromium: it loads, every control changes the result, the numbers
shown are the tables', and it fits a phone. The closed lists of both tools show every choice whole.

Needs the optional ``browser`` dependencies and a built site; with REQUIRE_BROWSER set (as in CI)
a missing library or an unbuilt site is an error rather than a reason to skip.
"""

from __future__ import annotations

import functools
import http.server
import itertools
import json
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
TABLET = {"width": 768, "height": 1024}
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


# Takes each case, a measure with two groups and the measure it is changed to, through the form's
# own change events, and returns the two groups then chosen and the detail line.
CHANGES_OF_MEASURE = """cases => {
  const field = (name) => document.querySelector(`[data-controls] [name="${name}"]`);
  const choose = (name, value) => {
    field(name).value = value;
    field(name).dispatchEvent(new Event("change", { bubbles: true }));
  };
  return cases.map(([start, a, b, measure]) => {
    choose("measure", start);
    choose("a", a);
    choose("b", b);
    const before = [field("a").value, field("b").value];
    choose("measure", measure);
    const detail = document.querySelector("[data-detail]").textContent;
    return [before, [field("a").value, field("b").value], detail];
  });
}"""


def test_a_change_of_measure_never_compares_a_group_with_itself(browser, server) -> None:
    # Every choice of two different groups, taken from every measure to every other: a group the
    # new measure offers is kept, and one it does not (65-74 and 75 and over have no deaths per
    # km of their own) goes back to a group that is not the other side's.
    page, errors = _open(browser, server, "driver-risk")
    data = tool_driver_risk.driver_data()
    offered = {m["id"]: [g for g in data["ages"] if g in m["groups"]] for m in data["age"]}
    assert set(data["ages"]) - set(offered["killed_per_km"]) == {"65-74", "75+"}
    cases = [
        [start, a, b, measure_id]
        for start, measure_id in itertools.permutations(offered, 2)
        for a, b in itertools.permutations(offered[start], 2)
    ]
    replaced = 0
    for case, (before, after, detail) in zip(cases, page.evaluate(CHANGES_OF_MEASURE, cases)):
        _, a, b, measure_id = case
        assert before == [a, b], case
        assert after[0] != after[1] and set(after) <= set(offered[measure_id]), (case, after)
        assert a not in offered[measure_id] or after[0] == a, (case, after)
        assert b not in offered[measure_id] or after[1] == b, (case, after)
        assert "Choose two different groups" not in detail, case
        replaced += after != before
    # Two groups of six are not offered: 18 of the 30 pairs from each of the four other measures.
    assert replaced == 4 * 18
    assert not errors
    page.close()


def test_men_and_women_per_km(browser, server) -> None:
    page, errors = _open(browser, server, "driver-risk")
    data = tool_driver_risk.driver_data()
    page.select_option("[name='mode']", "sex")
    # Men against women per km is at 18 and over: no group is left to choose, so neither the lists
    # nor the heading over them is shown or announced.
    assert _value(page, "measure") == "involved_per_km"
    assert page.is_hidden("[data-groups]") and page.is_hidden("[data-groups] legend")
    for name in ("a", "b", "band"):
        assert page.is_hidden(f"[data-field='{name}']"), name
    for measure_id, km in data["sex"]["per_km"].items():
        page.select_option("[name='measure']", measure_id)
        # The headline says what the ratio establishes; the detail gives its interval and range,
        # that it is crude, the ratio at equal age and, for involvement, the difference by age.
        assert _text(page, "[data-headline]") == km["sentence"], measure_id
        detail = _text(page, "[data-detail]")
        assert detail == " ".join(text for text in (km["detail"], km.get("by_age")) if text)
        assert "This ratio is crude" in detail and "At equal age it is" in detail, measure_id
        # The chart draws the ratios the text states and no other, each a dot with its range
        # behind it, and the same figures can be read as a table.
        rows = [[row[k] for k in ("label", "shown", "interval", "range")] for row in km["rows"]]
        for shape in ("circle.dot", "rect.range"):
            assert page.locator(f"[data-chart] {shape}").count() == len(rows), (measure_id, shape)
        caption, figures = _figures(page)
        assert figures == rows, measure_id
        assert "men against women, at 18 and over" in caption, measure_id
        for _, shown, interval, span in rows:
            assert shown in f"{km['sentence']} {detail}", (measure_id, shown)
            assert interval in detail and span in detail, (measure_id, interval, span)
        # The value a pointer shows is the value the text prints.
        titles = page.eval_on_selector_all(
            "[data-chart] svg title", "nodes => nodes.map(n => n.textContent)"
        )
        assert titles == [f"{label}: {shown}" for label, shown, _, _ in rows], measure_id
    assert "is not established" in data["sex"]["per_km"]["involved_per_km"]["sentence"]
    assert not errors
    page.close()


def test_men_and_women_side_by_side(browser, server) -> None:
    # The observed rates, by age group.
    page, errors = _open(browser, server, "driver-risk")
    data = tool_driver_risk.driver_data()
    measures = {m["id"]: m for m in data["age"]}
    page.select_option("[name='mode']", "sex")
    for measure_id, bands in data["sex"]["observed"].items():
        page.select_option("[name='measure']", measure_id)
        assert page.is_visible("[data-groups] legend"), measure_id
        assert page.is_visible("[data-field='band']"), measure_id
        assert page.is_hidden("[data-field='a']") and page.is_hidden("[data-field='b']")
        decimals = measures[measure_id]["decimals"]
        for group, band in bands.items():
            page.select_option("[name='band']", group)
            headline, detail = _text(page, "[data-headline]"), _text(page, "[data-detail]")
            ratio, low, high = band["ratio"]
            spread = band.get("years_apart", f"95% interval {low:.2f}–{high:.2f}")
            assert f"{ratio:.2f} times ({spread})" in detail
            # The measure is named in full, licence holders of which licence included.
            assert measures[measure_id]["scale"] in headline, (measure_id, group)
            # Only at 18 and over does the ratio mix ages, and there the tool says so and gives it
            # at equal age.
            assert ("This ratio is crude" in detail) == (group == "18+"), (measure_id, group)
            assert band.get("equal_age", "") in detail, (measure_id, group)
            # The rates the chart draws can be read as a table.
            caption, rows = _figures(page)
            assert caption.startswith(measures[measure_id]["label"]), (measure_id, group)
            assert band["label"] in caption, (measure_id, group)
            assert rows == [
                [who, f"{value:.{decimals}f}", f"{low:.{decimals}f}–{high:.{decimals}f}"]
                for who, (value, low, high) in (("Men", band["men"]), ("Women", band["women"]))
            ], (measure_id, group)
    # Involvement per licence holder differs between the pooled years by more than chance, so it is
    # given with the lowest and the highest year's, as on the drivers page, and with no interval.
    page.select_option("[name='measure']", "involved_per_licence")
    page.select_option("[name='band']", "18+")
    detail = _text(page, "[data-detail]")
    assert "1.44 times (1.41 to 1.47 in the three years)" in detail
    assert "95% interval" not in detail
    assert not errors
    page.close()


# The width a closed list needs to show an option whole, with its arrow and padding, is that of a
# copy of the list that holds this option alone and takes the width of its content.
NEEDED_WIDTHS = """() => {
  const found = [];
  document.querySelectorAll("[data-tool] select").forEach((select) => {
    if (!select.offsetParent) return;
    Array.from(select.options).forEach((option) => {
      const copy = select.cloneNode(false);
      copy.appendChild(option.cloneNode(true));
      copy.style.cssText = "position: absolute; width: max-content; min-width: 0; max-width: none;";
      select.parentNode.appendChild(copy);
      found.push([select.name, option.text, copy.offsetWidth, select.offsetWidth]);
      copy.remove();
    });
  });
  return found;
}"""


@pytest.mark.parametrize("size", [SMALL, PHONE, LAPTOP])
def test_a_closed_list_shows_every_choice_whole(browser, server, size) -> None:
    # The measures' full names are longer than the lists' boxes, so the menu gives short ones.
    page, _ = _open(browser, server, "driver-risk", size)
    data = tool_driver_risk.driver_data()
    seen = set()
    for mode, measure_id in (("age", "involved_per_km"), ("sex", "killed_per_involved")):
        page.select_option("[name='mode']", mode)
        page.select_option("[name='measure']", measure_id)
        for name, text, needed, given in page.evaluate(NEEDED_WIDTHS):
            assert 0 < needed <= given, (size, name, text, needed, given)
            seen.add((name, text))
    assert {text for name, text in seen if name == "measure"} == {m["menu"] for m in data["age"]}
    assert {name for name, _ in seen} == {"mode", "measure", "a", "b", "band"}
    page.close()


@pytest.mark.parametrize("size", [SMALL, PHONE, TABLET, LAPTOP])
def test_a_closed_list_of_the_crash_explorer_shows_every_choice_whole(
    browser, server, size
) -> None:
    # The full name of one crash type is wider than the list, so the menu gives a shorter one. The
    # road users are listed with their own outcome only, and the breakdown by a region, a road type
    # or a crash type puts a choice of its own in that list.
    page, errors = _open(browser, server, "crash-explorer", size)
    data = json.loads((SITE / "tools" / "crash-explorer.json").read_text(encoding="utf-8"))
    seen = set()
    for outcome, by in (
        ("crashes", "year"),
        ("user", "region"),
        ("user", "road"),
        ("user", "type"),
    ):
        page.select_option("[name='outcome']", outcome)
        page.select_option("[name='by']", by)
        for name, text, needed, given in page.evaluate(NEEDED_WIDTHS):
            assert 0 < needed <= given, (size, name, text, needed, given)
            seen.add((name, text))
    listed = {
        name: {text for other, text in seen if other == name} for name in {name for name, _ in seen}
    }
    assert set(listed) == {"from", "to", "region", "road", "type", "outcome", "user", "by"}
    assert listed["type"] >= set(data["typeMenu"]) and listed["user"] == set(data["users"])
    assert listed["region"] >= set(data["regions"]) and listed["road"] >= set(data["roads"])
    assert not errors
    page.close()


# Each label of the chart that a line of its scale crosses or comes within a pixel of, with what
# keeps the line off the words: whether the label is drawn later, and its outline.
CROSSED_LABELS = """() => {
  const marks = Array.from(document.querySelectorAll(".tool-svg .grid, .tool-svg .mark"));
  const page = getComputedStyle(document.body).backgroundColor;
  return Array.from(document.querySelectorAll(".tool-svg .label")).map((label) => {
    const box = label.getBoundingClientRect();
    const crossing = marks.filter((mark) => {
      const line = mark.getBoundingClientRect();
      return line.left <= box.right + 1 && line.right >= box.left - 1
        && line.top < box.bottom && line.bottom > box.top;
    });
    const drawn = getComputedStyle(label);
    return {
      text: label.textContent,
      crossed: crossing.length,
      above: crossing.every((mark) =>
        mark.compareDocumentPosition(label) & Node.DOCUMENT_POSITION_FOLLOWING),
      outlined: drawn.paintOrder.startsWith("stroke") && drawn.stroke === page
        && parseFloat(drawn.strokeWidth) >= 4,
    };
  });
}"""


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("slug", ["driver-risk", "crash-explorer"])
def test_no_line_of_the_scale_runs_through_a_label_on_a_phone(
    browser, server, slug, scheme
) -> None:
    page, errors = _open(browser, server, slug, PHONE, scheme)
    states = {
        "driver-risk": [("mode", "age"), ("mode", "sex")],
        "crash-explorer": [("by", "region"), ("by", "type")],
    }
    for control, value in states[slug]:
        page.select_option(f"[name='{control}']", value)
        labels = page.evaluate(CROSSED_LABELS)
        assert any(label["crossed"] for label in labels), (control, value)
        for label in labels:
            assert not label["crossed"] or (label["above"] and label["outlined"]), label
    assert not errors
    page.close()


def test_no_heading_of_the_controls_repeats_the_label_under_it(browser, server) -> None:
    # A screen reader reads a group's heading before its first control, so one that repeats the
    # control's label is heard twice.
    page, _ = _open(browser, server, "driver-risk")
    groups = page.eval_on_selector_all(
        "[data-controls] fieldset",
        "sets => sets.map(s => [s.querySelector('legend').textContent,"
        " ...Array.from(s.querySelectorAll('label'), l => l.textContent)].map(t => t.trim()))",
    )
    assert [group[0] for group in groups] == ["Comparison", "Groups"]
    for legend, *labels in groups:
        assert labels and legend not in labels, legend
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
