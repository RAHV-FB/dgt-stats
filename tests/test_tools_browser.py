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

import pytest

from dgt_stats.paths import PROJECT_ROOT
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

if not (SITE / "tools" / "driver-risk.json").exists():
    if REQUIRED:
        raise RuntimeError("REQUIRE_BROWSER is set but the site is not built: run build_site.py")
    pytest.skip("run scripts/build_site.py first", allow_module_level=True)


def _executable() -> str | None:
    if os.environ.get("PLAYWRIGHT_CHROMIUM"):
        return os.environ["PLAYWRIGHT_CHROMIUM"]
    root = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/opt/pw-browsers"))
    for pattern in (
        "chromium_headless_shell-*/chrome-linux/headless_shell",
        "chromium-*/chrome-linux/chrome",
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


def test_the_driver_comparison_opens_on_the_75_plus_estimate(browser, server) -> None:
    page, errors = _open(browser, server, "driver-risk")
    data = tool_driver_risk.driver_data()
    oldest = next(m for m in data["age"] if m["id"] == "involved_per_km")["groups"]["75+"]
    headline = _text(page, "[data-headline]")
    assert (
        "drivers aged 75 and over were involved in injury crashes "
        f"{oldest['value']:.2f} times as often" in headline
    )
    assert f"95% sampling interval {oldest['interval']}" in _text(page, "[data-detail]")
    # No choice of assumptions and no caveat in the tool: the drivers page says it once.
    for name in ("profile", "split"):
        assert page.locator(f"[name='{name}']").count() == 0, name
    assert page.locator("[data-condition]").count() == 0
    assert "Madrid" not in _text(page, '[data-tool="driver-risk"]')
    assert not errors
    page.close()


def test_every_age_group_shows_its_central_estimate(browser, server) -> None:
    page, _ = _open(browser, server, "driver-risk")
    data = tool_driver_risk.driver_data()
    groups = next(m for m in data["age"] if m["id"] == "involved_per_km")["groups"]
    page.select_option("[name='b']", "45-64")
    for group, shown in groups.items():
        if group == "45-64":
            continue
        page.select_option("[name='a']", group)
        assert f"{shown['value']:.2f} times as often" in _text(page, "[data-headline]"), group
        assert shown["interval"] in _text(page, "[data-detail]"), group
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
    assert "15.9 per 1,000 drivers involved" in _text(page, "[data-headline]")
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
