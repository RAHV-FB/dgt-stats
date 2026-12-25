"""The built site in a real browser: the explorers, the keyboard, a phone's width, no sideways scroll.

These tests serve ``site/`` (built by ``scripts/build_site.py``) over HTTP and drive it with
Playwright's Chromium. They need the optional browser dependency
(``pip install -e .[browser]``) and a Chromium build; they skip otherwise. Set
``PLAYWRIGHT_CHROMIUM`` to use a Chromium executable that Playwright did not install itself, and
``REQUIRE_BROWSER`` to fail rather than skip when no browser can be launched (as CI does).

What they check:

* the crash explorer shows what its table holds, names the caveats that apply, and every control
  is reachable and operable from the keyboard;
* an old address sends the reader on to where its content is now, and the not-found page works
  at any depth under the site's path;
* at a phone's width no page scrolls sideways;
* at a phone's width every figure loads the chart drawn for a phone, fits its column without
  scrolling and shows its smallest text at 11 px or more, while a desktop loads the full chart.
"""

from __future__ import annotations

import functools
import http.server
import io
import json
import os
import re
import threading
from pathlib import Path

import pytest

from dgt_stats.paths import PROJECT_ROOT, REPORTS_DIR
from dgt_stats.site import retired
from dgt_stats.site.components import FIGURE_SCALE

# With REQUIRE_BROWSER set (as in CI), a missing browser library or an unbuilt site is an error,
# not a reason to skip.
REQUIRED = bool(os.environ.get("REQUIRE_BROWSER"))
if REQUIRED:
    from playwright import sync_api
else:
    sync_api = pytest.importorskip("playwright.sync_api")

SITE = PROJECT_ROOT / "site"
PHONE = {"width": 390, "height": 844}
LAPTOP = {"width": 1280, "height": 760}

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
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        try:
            launched = playwright.chromium.launch(
                executable_path=_executable(), args=["--no-sandbox"]
            )
        except Exception as error:  # no Chromium build available
            if os.environ.get("REQUIRE_BROWSER"):
                raise
            pytest.skip(f"Chromium could not be launched: {error}")
        yield launched
        launched.close()


# Every page a reader stays on. An old address that sends the reader on, and the not-found page,
# which is served under the site's path, are checked on their own below.
PAGES = sorted(
    path.stem
    for path in SITE.glob("*.html")
    if path.stem != retired.NOT_FOUND
    and not (path.stem in retired.RETIRED and retired.RETIRED[path.stem].moved)
)
CONTRAST = """() => {
  const rgb = (value) => value.match(/[0-9.]+/g).slice(0, 3).map(Number);
  const luminance = ([r, g, b]) => {
    const f = (c) => { c /= 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
  };
  const body = getComputedStyle(document.body);
  let background = body.backgroundColor;
  if (background === "rgba(0, 0, 0, 0)") background = getComputedStyle(document.documentElement).backgroundColor;
  const a = luminance(rgb(body.color)), b = luminance(rgb(background));
  return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
}"""


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("slug", PAGES)
def test_every_page_loads_cleanly_on_a_phone(browser, server, slug: str, scheme: str) -> None:
    """No script error, no sideways scrolling at a phone's width, and body text that meets the
    WCAG AA contrast ratio, in the light and the dark theme."""
    page = browser.new_page(viewport=PHONE, color_scheme=scheme)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "console", lambda message: errors.append(message.text) if message.type == "error" else None
    )
    page.goto(f"{server}/{slug}.html", wait_until="networkidle")
    overflow = page.evaluate(
        "document.documentElement.scrollWidth - document.documentElement.clientWidth"
    )
    contrast = page.evaluate(CONTRAST)
    page.close()
    assert errors == [], (slug, scheme, errors)
    assert overflow <= 1, (slug, scheme, overflow)
    assert contrast >= 4.5, (slug, scheme, contrast)


FIGURE_PAGES = sorted(
    path.stem
    for path in SITE.glob("*.html")
    if 'class="figure-wide" src="figures/' in path.read_text(encoding="utf-8")
)
assert FIGURE_PAGES
# Every figure on the page, brought into view so that the drawing it shows loads, then measured:
# the drawing shown (wide or narrow), how many are shown, and every figure the page fetched.
FIGURES = r"""async () => {
  const out = [];
  for (const figure of document.querySelectorAll('main figure')) {
    const shown = [...figure.querySelectorAll('img')].filter(
      (img) => getComputedStyle(img).display !== 'none');
    const img = shown[0];
    const media = figure.querySelector('.figure-media');
    figure.scrollIntoView();
    if (!img.complete || !img.naturalWidth) {
      await Promise.race([
        new Promise((done) => {
          img.addEventListener('load', done, { once: true });
          img.addEventListener('error', done, { once: true });
        }),
        new Promise((done) => setTimeout(done, 5000)),
      ]);
    }
    const box = img.getBoundingClientRect();
    out.push({
      name: img.getAttribute('src').replace(/^figures\/(narrow\/)?/, '').replace('.svg', ''),
      shown: shown.length,
      source: img.currentSrc,
      loaded: img.complete && img.naturalWidth > 0,
      width: box.width,
      right: box.right,
      column: figure.getBoundingClientRect().width,
      columnRight: figure.getBoundingClientRect().right,
      scrolls: media.scrollWidth - media.clientWidth,
    });
  }
  const fetched = performance.getEntriesByType('resource').map((entry) => entry.name)
    .filter((url) => url.includes('/figures/'));
  return { figures: out, fetched };
}"""


def _svg_text(path: Path) -> tuple[float, float]:
    """A chart's viewBox width and its smallest text, in the same units."""
    text = path.read_text(encoding="utf-8")
    width = float(re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ', text).group(1))
    return width, min(float(size) for size in re.findall(r"font-size: ([\d.]+)px", text))


def _measure(browser, server, slug: str, size: dict, scheme: str = "light") -> list[dict]:
    """The figures of a page at one size, with the check that each shows one drawing and that
    the page fetched only the drawings it shows."""
    page = browser.new_page(viewport=size, color_scheme=scheme)
    # The page's load event is enough to start from: FIGURES waits for each drawing it shows.
    page.goto(f"{server}/{slug}.html", wait_until="load")
    measured = page.evaluate(FIGURES)
    page.close()
    figures = measured["figures"]
    assert figures, slug
    for figure in figures:
        assert figure["shown"] == 1 and figure["loaded"], (slug, size, scheme, figure)
    names = [re.sub(r"^.*/figures/(narrow/)?", "", url) for url in measured["fetched"]]
    assert len(names) == len(set(names)), (slug, size, scheme, sorted(names))
    return figures


def _legible(figure: dict, slug: str, size: dict, scheme: str) -> None:
    """No wider than its column, no sideways scrolling, and its smallest text at 11 px or more."""
    name = figure["name"]
    folder = SITE / "figures" / ("narrow" if "/figures/narrow/" in figure["source"] else "")
    width, smallest = _svg_text(folder / f"{name}.svg")
    assert figure["width"] <= figure["column"] + 0.5, (slug, size, scheme, figure)
    assert figure["right"] <= figure["columnRight"] + 0.5, (slug, size, scheme, figure)
    assert figure["scrolls"] <= 1, (slug, size, scheme, figure)
    assert smallest * figure["width"] / width >= 11, (slug, size, scheme, name, figure["width"])


@pytest.mark.parametrize("width", [320, 390])
@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("slug", FIGURE_PAGES)
def test_every_figure_fits_a_phone_column(browser, server, slug: str, scheme: str, width) -> None:
    """On the narrowest phone served and a common one, every figure shows the chart drawn for a
    phone's column, no wider than the column and without scrolling, its text at 11 px or more."""
    size = {"width": width, "height": 844}
    for figure in _measure(browser, server, slug, size, scheme):
        assert figure["source"].endswith(f"/figures/narrow/{figure['name']}.svg"), figure
        _legible(figure, slug, size, scheme)


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("slug", FIGURE_PAGES)
def test_every_figure_is_legible_on_tablets_and_laptops(
    browser, server, slug: str, scheme: str
) -> None:
    """Between a phone and a wide screen, each figure shows whichever drawing keeps its text at
    11 px or more in the column it has (the wide one where it fits), and nothing scrolls."""
    for width in (700, 820, 960, 1152):
        size = {"width": width, "height": 900}
        for figure in _measure(browser, server, slug, size, scheme):
            _legible(figure, slug, size, scheme)


@pytest.mark.parametrize("size", [{"width": 360, "height": 740}, {"width": 768, "height": 1024}])
@pytest.mark.parametrize("slug", FIGURE_PAGES)
def test_the_dark_frame_shrinks_no_figure(browser, server, slug: str, size: dict) -> None:
    """The dark frame costs no figure its fit: on a phone and a tablet, where it goes, every
    figure is as wide in dark as in light and scrolls sideways in dark only if it does in light."""
    shown = {}
    for scheme in ("light", "dark"):
        figures = _measure(browser, server, slug, size, scheme)
        shown[scheme] = {figure["name"]: figure for figure in figures}
    assert shown["light"].keys() == shown["dark"].keys(), slug
    for name, light in shown["light"].items():
        dark = shown["dark"][name]
        assert abs(dark["width"] - light["width"]) <= 0.5, (slug, size, name)
        assert dark["scrolls"] <= max(light["scrolls"], 1), (slug, size, name)


def test_a_desktop_loads_the_full_figures(browser, server) -> None:
    figures = _measure(browser, server, "seasons", {"width": 1280, "height": 900})
    for figure in figures:
        name = figure["name"]
        assert figure["source"].endswith(f"/figures/{name}.svg"), figure
        assert figure["scrolls"] <= 1 and figure["width"] <= figure["column"] + 0.5, figure
        # Shown at the site's fixed scale of the chart's own size, as before phones had their own.
        width, _ = _svg_text(SITE / "figures" / f"{name}.svg")
        assert abs(figure["width"] - round(width * FIGURE_SCALE)) <= 1, figure


def test_the_theme_switch_overrides_the_system_and_is_remembered(browser, server) -> None:
    page = browser.new_page(color_scheme="light")
    page.goto(f"{server}/index.html", wait_until="networkidle")
    switch = page.locator("[data-theme-toggle], button.theme-toggle").first
    switch.click()
    assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "dark"
    page.goto(f"{server}/drivers.html", wait_until="networkidle")
    assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "dark"
    page.close()


# ------------------------------------------------------------- the crash statistics explorer

EXPLORER = "crash-explorer.html"
CRASH_TABLE = REPORTS_DIR / "tables" / "explore_dgt_crashes.csv"
CRASH_COUNTS = [
    "injury_crashes",
    "fatal_crashes",
    "deaths_30d",
    "deaths_pedestrians",
    "deaths_cyclists",
    "deaths_moped_riders",
    "deaths_motorcyclists",
    "deaths_car_occupants",
    "deaths_van_light_truck",
    "deaths_heavy_vehicle",
    "deaths_other",
    "placeholder_deaths",
]


def _explorer_data() -> dict:
    return json.loads((SITE / "tools" / "crash-explorer.json").read_text(encoding="utf-8"))


def _open_explorer(browser, server, size: dict | None = None, scheme: str = "light"):
    page = browser.new_page(viewport=size or LAPTOP, color_scheme=scheme)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "console", lambda message: errors.append(message.text) if message.type == "error" else None
    )
    page.goto(f"{server}/{EXPLORER}", wait_until="networkidle")
    page.wait_for_selector('[data-tool="crash-explorer"]:not([hidden])')
    return page, errors


@pytest.fixture()
def explorer(browser, server):
    page, errors = _open_explorer(browser, server)
    yield page
    assert errors == []
    page.close()


def _explorer_result(page) -> str:
    return re.sub(r"\s+", " ", page.text_content(".tool-result"))


def _value(text: str) -> float | None:
    text = text.strip().replace(",", "").replace("−", "-")
    return None if text in ("", "–") else float(text)


def _explorer_rows(page) -> list[list[str]]:
    return [
        [cell.text_content() for cell in row.query_selector_all("th, td")]
        for row in page.query_selector_all("[data-table] tbody tr")
    ]


def test_the_crash_explorer_loads_and_every_control_changes_the_result(explorer) -> None:
    data = _explorer_data()
    changes = [
        ("from", "2"),
        ("to", str(len(data["years"]) - 2)),
        ("region", str(data["regions"].index("Catalonia"))),
        ("road", "0"),
        ("type", "0"),
        ("outcome", "fatal_share"),
        ("outcome", "user"),
        ("user", "3"),
        ("by", "type"),
    ]
    assert explorer.is_hidden('[data-field="user"]')
    for name, value in changes:
        before = _explorer_result(explorer)
        explorer.select_option(f'[name="{name}"]', value)
        assert _explorer_result(explorer) != before, name
    # The road-user menu shows only with the outcome that needs it, and the breakdown's own
    # filter shows every level instead of one.
    assert explorer.is_visible('[data-field="user"]')
    assert explorer.is_disabled('[name="type"]')
    assert explorer.input_value('[name="type"]') == "each"
    explorer.select_option('[name="by"]', "year")
    assert explorer.input_value('[name="type"]') == "0" and explorer.is_enabled('[name="type"]')
    # A start year after the end year moves the end year with it.
    explorer.select_option('[name="from"]', str(len(data["years"]) - 1))
    assert explorer.input_value('[name="to"]') == str(len(data["years"]) - 1)


def _listed(items: list[str]) -> str:
    """A list as the crash explorer writes it: "a", "a and b", "a, b and c"."""
    return items[0] if len(items) < 2 else ", ".join(items[:-1]) + " and " + items[-1]


def test_the_crash_explorer_names_the_caveats_that_apply(explorer) -> None:
    import pandas as pd

    from dgt_stats import crash_cells, regions

    def caveats() -> str:
        return re.sub(r"\s+", " ", explorer.text_content("[data-caveats]"))

    def involving(group: str) -> pd.DataFrame:
        return moves[(moves.road_group == group) | (moves.partner == group)]

    data = _explorer_data()
    moves = pd.read_csv(REPORTS_DIR / "tables" / "dgt_audit_road_breaks.csv")
    region = {name: str(index) for index, name in enumerate(data["regions"])}
    road = {name: str(index) for index, name in enumerate(data["roads"])}
    assert "recorded by the police" in caveats()
    # With no road type or crash type read, no coding of them is named: only the regions whose
    # records change the towns they cover.
    assert "30 days" not in caveats() and caveats().count("coding breaks") == 1
    assert "records change the towns whose crashes they cover" in caveats()
    explorer.select_option('[name="outcome"]', "fatal_share")
    assert "30 days" in caveats() and "not rates per person" in caveats()
    # Spain's urban streets: every region whose records move crashes to or from them is named.
    explorer.select_option('[name="road"]', road["Urban streets"])
    streets = involving("urban_street")
    assert "Some regions' records move crashes from one road type to another" in caveats()
    for community in set(streets.community):
        assert regions.possessive(community) in caveats(), community
    assert explorer.query_selector('[data-caveats] a[href="data.html#coding-breaks"]')
    # One region: its own moves and their years, and no other region's.
    explorer.select_option('[name="region"]', region["Madrid"])
    year = int(streets[streets.community == "Madrid"].year.iloc[0])
    assert (
        f"Madrid's records move crashes between urban streets and dual carriageways in {year}"
    ) in caveats()
    assert "Catalonia's" not in caveats()
    explorer.select_option('[name="region"]', region["Catalonia"])
    assert "when they record none on urban streets" in caveats()
    # The Balearic Islands' dual carriageways, emptied for good in 2022: a later year alone, whose
    # selection counts no crash, still says why, and the year before says nothing of it.
    explorer.select_option('[name="region"]', region["Balearic Islands"])
    explorer.select_option('[name="road"]', road["Dual carriageways"])
    last = str(max(data["years"]))
    for chosen, noted in (("2024", True), ("2021", False)):
        explorer.select_option('[name="from"]', chosen)
        explorer.select_option('[name="to"]', chosen)
        line = (
            "The Balearic Islands' records move crashes between dual carriageways and motorways "
            f"in 2022, and record none on dual carriageways in 2022–{last} ("
        )
        assert (line in caveats()) is noted, caveats()
    explorer.select_option('[name="from"]', str(min(data["years"])))
    explorer.select_option('[name="to"]', last)
    # The Basque Country's other roads, each of its years with the road types of that year's moves;
    # then Spain's, every region named.
    explorer.select_option('[name="region"]', region["Basque Country"])
    explorer.select_option('[name="road"]', road["Other roads"])
    basque = moves[moves.community == "Basque Country"]
    phrases = [
        "between "
        + _listed(
            [
                label.lower()
                for key, label in crash_cells.ROAD_TYPES.items()
                if key in {*rows.road_group, *rows.partner}
            ]
        )
        + f" in {year}"
        for year, rows in basque.groupby("year")
    ]
    assert len(set(phrases)) > 2
    assert f"The Basque Country's records move crashes {', and '.join(phrases)} (" in caveats()
    explorer.select_option('[name="region"]', "all")
    for group in ("other", "conventional"):
        explorer.select_option('[name="road"]', road[crash_cells.ROAD_TYPES[group]])
        years_by_region = involving(group).groupby("community").year.unique()
        named = [
            f"{regions.possessive(community)} in {_listed([str(y) for y in sorted(years)])}"
            for community, years in years_by_region.items()
        ]
        # A list whose items hold an "and" of their own takes a comma before its last "and".
        assert len(named) > 1 and any(" and " in item for item in named), group
        listed = ", ".join(named[:-1]) + ", and " + named[-1]
        assert f"to the next: {listed} (coding breaks)." in caveats(), group
    # A road type no region's records move crashes to or from carries no such line.
    still = [
        label
        for key, label in crash_cells.ROAD_TYPES.items()
        if key not in {*moves.road_group, *moves.partner}
    ]
    for label in still:
        explorer.select_option('[name="road"]', road[label])
        assert "coding breaks" not in caveats(), label
    # A region other than Catalonia and the Basque Country names neither's changes of the latest
    # records.
    explorer.select_option('[name="region"]', region["Madrid"])
    assert "Catalonia's records" not in caveats()
    assert "Basque Country's records" not in caveats()
    # The Basque Country names its fall in crashes in towns that is not read as a change in
    # safety, with a link to the data page's list of the year's changes.
    (fall,) = data["recodings"]["basque"]
    explorer.select_option('[name="region"]', region["Basque Country"])
    assert (
        f"The Basque Country's records hold {fall['fall']}% fewer crashes in towns in "
        f"{fall['year']} than the year before, {fall['where']}, while their interurban crashes "
        f"hold steady. Part of the fall is in the recording: {fall['recording']}. It is not read "
        f"as a change in safety (changes of {fall['year']})."
    ) in caveats()
    assert "Donostia/San Sebastián's records hold no crash in towns in July" in fall["recording"]
    assert fall["where"] == "all of it in Vitoria-Gasteiz, Donostia/San Sebastián and Bilbao"
    assert "Catalonia's records" not in caveats()
    assert explorer.query_selector(f'[data-caveats] a[href="data.html#coding-{fall["year"]}"]')
    # By region with no road type chosen: the Basque fall, and no change that moves crashes
    # between road types.
    explorer.select_option('[name="region"]', "all")
    explorer.select_option('[name="road"]', "all")
    explorer.select_option('[name="by"]', "region")
    assert "Basque Country's records" in caveats()
    for moved in ("move crashes", "ring roads"):
        assert moved not in caveats(), moved
    # Barcelona's ring roads coded as urban roads move crashes between road types, so they are
    # named where a road type is chosen and the Catalan records are in the selection.
    (rondes,) = data["recodings"]["rondes"]
    explorer.select_option('[name="by"]', "year")
    explorer.select_option('[name="road"]', road["Urban streets"])
    ring_roads = f"Catalonia's records code Barcelona's ring roads as urban roads in {rondes}"
    assert ring_roads in caveats()
    explorer.select_option('[name="region"]', region["Catalonia"])
    assert ring_roads in caveats()
    explorer.select_option('[name="region"]', region["Madrid"])
    assert ring_roads not in caveats()
    # Small cells are flagged in the table and named once below it.
    explorer.select_option('[name="region"]', region["Madrid"])
    explorer.select_option('[name="road"]', road["Urban streets"])
    explorer.select_option('[name="by"]', "type")
    flagged = [row for row in _explorer_rows(explorer) if "low support" in row[0]]
    assert flagged and all(0 < _value(row[1]) < _explorer_data()["minSupport"] for row in flagged)
    assert caveats().count("low support") == 1


def _regime_line(entry: dict, first: int, last: int) -> str:
    """The note for one set of records that codes the crash type its own way, as the page script
    writes it for one region and the years ``first`` to ``last``: a sentence for each part those
    years include, the first naming the records, each with the exceptions those years include."""

    def during(item: dict) -> bool:
        return any(first <= year <= last for year in item["years"])

    def clause(item: dict) -> str:
        exceptions = [e["text"] for e in item.get("exceptions", []) if during(e)]
        return ", ".join([item["text"], *exceptions]) + item.get("tail", "")

    sentences = []
    for index, part in enumerate(part for part in entry["parts"] if during(part)):
        subject = f"{entry['name']} records" if index == 0 else "they"
        opening = f"{part['lead']} {subject}" if part["lead"] else subject
        sentences.append(f"{opening[0].upper()}{opening[1:]} {clause(part)}")
    return ". ".join(sentences) + " (coding breaks)."


def _regime_reading(entry: dict, first: int, last: int) -> str:
    """A set of records' reading in the line for Spain or by region, for those years."""
    reading = entry["reading"]
    exceptions = [
        e["text"]
        for e in reading.get("exceptions", [])
        if any(first <= y <= last for y in e["years"])
    ]
    return ", ".join([reading["text"], *exceptions]) + reading.get("tail", "") + "."


def test_the_crash_explorer_warns_where_records_code_the_crash_type_their_own_way(
    explorer,
) -> None:
    import pandas as pd

    from dgt_stats import crash_cells, dgt_coding

    def caveats() -> str:
        return re.sub(r"\s+", " ", explorer.text_content("[data-caveats]"))

    def show(**choice: str) -> None:
        for name, value in choice.items():
            explorer.select_option(f'[name="{name}"]', value)

    def selected() -> tuple[int, int]:
        years = data["years"]
        return (
            years[int(explorer.input_value('[name="from"]'))],
            years[int(explorer.input_value('[name="to"]'))],
        )

    def own(key: str) -> str:
        """The line for one set of records, as a single region's selection shows it."""
        return _regime_line(entries[key], *selected())

    def rows() -> dict[str, list[str]]:
        return {row[0].replace(" low support", ""): row for row in _explorer_rows(explorer)}

    data = _explorer_data()
    position = {year: str(index) for index, year in enumerate(data["years"])}
    region = {name: str(index) for index, name in enumerate(data["regions"])}
    kind = {name: str(index) for index, name in enumerate(data["types"])}
    entries = {entry["key"]: entry for entry in data["typeRegimes"]}
    tables = REPORTS_DIR / "tables"
    places = pd.read_csv(tables / "dgt_audit_place_coding.csv")
    falls = pd.read_csv(tables / "dgt_audit_fall_coding.csv")
    regimes = dgt_coding.crash_type_regimes(places, falls)
    codings = dgt_coding.crash_type_codings(places, falls)
    assert {key: entry["years"] for key, entry in entries.items()} == regimes
    first, last = data["years"][0], data["years"][-1]
    spain = "Some records in this selection code the crash type their own way"
    fall = crash_cells.CRASH_TYPE_BY_CODE[dgt_coding.FALL_CODE]
    overturn = crash_cells.CRASH_TYPE_BY_CODE[dgt_coding.OVERTURN_CODE]

    # With every crash type together, how the crash type is coded does not change the figures.
    assert spain not in caveats()
    assert not any(entry["name"] in caveats() for entry in entries.values())
    # The Basque Country's "other crash type", year by year: its line, with each of its codings.
    show(region=region["Basque Country"], type=kind["Other crash type"])
    assert own("basque_country") in caveats()
    assert explorer.query_selector('[data-caveats] a[href="data.html#coding-breaks"]')
    basque = codings["basque_country"]
    for part in entries["basque_country"]["parts"]:
        assert part["text"] in caveats()
    # The years between its first year and its year of "other crash type", where its records give
    # the obstacle code in place of the run-off codes, carry the line too, with those years' parts.
    middle = basque["obstacles_for_run_offs"]
    show(**{"from": position[middle[0]], "to": position[middle[-1]]})
    line = own("basque_country")
    assert line in caveats()
    assert line.startswith(
        f"In {middle[0]}–{middle[-1]} the Basque Country's records give the code for a collision "
        "with an obstacle"
    )
    assert "give no crash the fall code" not in caveats()
    # Its overturns of the last year of their own share carry the line with that part; the later
    # years carry it with the falls part only, from the first year of more falls.
    show(type=kind[overturn])
    last_overturn = basque["overturns"][-1]
    show(**{"from": position[last_overturn], "to": position[last]})
    assert own("basque_country") in caveats()
    assert own("basque_country").startswith(
        f"In {first}–{last_overturn} the Basque Country's records give the code for an overturn"
    )
    show(**{"from": position[last_overturn + 1]})
    assert own("basque_country") in caveats()
    assert own("basque_country").startswith(
        f"From {basque['more_falls'][0]} the Basque Country's records give the fall code"
    )
    assert "code for an overturn to" not in caveats()
    # Madrid city's head-on collisions: none of its own years, no line; a span into them, its line,
    # with its run-off codes.
    early = dgt_coding.EARLY_LAST_YEAR
    show(region=region["Madrid"], type=kind["Head-on collision"], **{"from": position[early + 1]})
    assert entries["madrid_city"]["name"] not in caveats()
    show(**{"from": position[early]})
    assert own("madrid_city") in caveats() and "give the run-off codes to" in own("madrid_city")
    # Catalonia's crash types in the first year: the Catalan provinces' line leaves out Barcelona
    # city's records of that year, whose own line says what they do with the falls; later years
    # leave that out.
    show(region=region["Catalonia"], by="type")
    show(**{"from": position[first], "to": position[first]})
    exception = f"except Barcelona city's records of {first}"
    assert own("catalan_provinces") in caveats() and exception in own("catalan_provinces")
    assert own("barcelona_city") in caveats()
    assert f"In {first} they give the code for an overturn on the carriageway" in caveats()
    assert "the code for other run-offs to the right, which counts as a run-off here" in caveats()
    show(**{"from": position[first + 1], "to": position[last]})
    assert own("catalan_provinces") in caveats() and exception not in caveats()
    assert own("barcelona_city") in caveats()
    assert "give the crash type according to the outcome" in caveats()
    moved = codings["barcelona_city"]["rear_ends_as_other"]
    assert f"From {moved[0]} they give most falls" in caveats()
    # Falls by region in the first year: every set of records the years include is named with
    # its years, Barcelona city's among them, and the reading of the Catalan overturn code leaves
    # out Barcelona city's records of that year.
    show(by="year")
    show(region="all", type=kind[fall], by="region")
    show(**{"from": position[first], "to": position[first]})
    named = [f"{entry['name']} {entry['when']}" for entry in data["typeRegimes"]]
    serial = any(" and " in item for item in named)
    listed = ", ".join(named[:-1]) + (", and " if serial else " and ") + named[-1]
    readings = " ".join(
        _regime_reading(entry, first, first) for entry in data["typeRegimes"] if "reading" in entry
    )
    assert f"{spain}: {listed} (coding breaks). {readings}" in caveats()
    assert exception in caveats() and "Barcelona city's in every year" in caveats()
    # Over every year, Catalonia's row holds the crashes its records code as overturns or falls,
    # and it has no overturn.
    show(**{"to": position[last]})
    catalan = places[places.place.isin(["Barcelona city", "Catalonia outside Barcelona city"])]
    codes = [f"code_{dgt_coding.OVERTURN_CODE}", f"code_{dgt_coding.FALL_CODE}"]
    assert _value(rows()["Catalonia"][1]) == int(catalan[codes].sum().sum())
    show(type=kind[overturn])
    assert _value(rows()["Catalonia"][1]) == 0 and f"{spain}:" in caveats()
    # Overturns by region in the years between the Basque Country's breaks name its records, the
    # most overturns of any region, and leave the exception out of the reading; years after Madrid
    # city's own coding leave Madrid out.
    show(**{"from": position[middle[0]], "to": position[middle[-1]]})
    assert entries["basque_country"]["name"] in caveats()
    assert max(rows().items(), key=lambda item: _value(item[1][1]) or 0)[0] == "Basque Country"
    assert entries["catalan_provinces"]["name"] in caveats() and exception not in caveats()
    show(**{"from": position[early + 1]})
    assert entries["madrid_city"]["name"] not in caveats()
    assert entries["basque_country"]["name"] in caveats()
    # A region whose records code the crash type as DGT publishes it carries no such line.
    show(by="year")
    show(region=region["Andalusia"])
    assert spain not in caveats()
    assert not any(entry["name"] in caveats() for entry in entries.values())


NOTHING_COUNTED = "No injury crash is counted for this selection."


def _show(page, data: dict, **choice: str) -> None:
    """Select everything, year by year, and then what ``choice`` names, by the options' labels: a
    region, a road type, a crash type, the first and last year, an outcome, a road user or a
    breakdown."""
    page.select_option('[name="by"]', "year")
    selected = {
        "from": "0",
        "to": str(len(data["years"]) - 1),
        **{name: "all" for name in ("region", "road", "type")},
        "outcome": "crashes",
    }
    lists = {"region": "regions", "road": "roads", "type": "types", "user": "users"}
    for name, value in choice.items():
        if name in ("first", "last"):
            selected[{"first": "from", "last": "to"}[name]] = str(data["years"].index(int(value)))
        elif name in lists:
            selected[name] = str(data[lists[name]].index(value))
        else:
            selected[name] = value
    # The end year before the start year, so that neither moves the other.
    for name in ("to", "from", "region", "road", "type", "outcome", "user", "by"):
        if name in selected:
            page.select_option(f'[name="{name}"]', selected[name])


def _caveats(page) -> list[str]:
    return [
        re.sub(r"\s+", " ", item.text_content())
        for item in page.query_selector_all("[data-caveats] li")
    ]


def test_the_crash_explorer_says_when_no_crash_is_counted_and_which_coding_empties_it(
    explorer,
) -> None:
    import pandas as pd

    data = _explorer_data()
    first, last = data["years"][0], data["years"][-1]
    # No crash on a motorway in Ceuta: nothing in the records' coding explains it.
    _show(explorer, data, region="Ceuta", road="Motorways")
    text = _explorer_result(explorer)
    assert NOTHING_COUNTED in text and "No recorded crashes" not in text
    assert (
        f"The records cover {first}–{last}; none of their injury crashes is counted under Ceuta, "
        f"motorways, all crash types, {first}–{last}."
    ) in text
    assert _explorer_rows(explorer) == [] and explorer.query_selector("[data-chart] svg") is None
    assert _caveats(explorer) == []
    # A change of width draws no chart of zeros for it.
    explorer.set_viewport_size({"width": 1000, "height": 760})
    explorer.wait_for_timeout(400)
    assert explorer.query_selector("[data-chart] svg") is None
    explorer.set_viewport_size(LAPTOP)
    # The Catalan records' own codings leave three crash types with no crash: the overturns, read
    # as falls, the chain collisions, and the animals struck before the year they first use that
    # code. The note says so in each case.
    catalan = next(e for e in data["typeRegimes"] if e["key"] == "catalan_provinces")
    animals_from = int(re.search(r"animal struck only from (\d{4})", str(catalan)).group(1))
    for kind, until in (
        ("Overturn", last),
        ("Multiple or chain collision", last),
        ("Animal struck", animals_from - 1),
    ):
        _show(explorer, data, region="Catalonia", type=kind, last=str(until))
        assert NOTHING_COUNTED in _explorer_result(explorer), kind
        notes = _caveats(explorer)
        assert _regime_line(catalan, first, until) in notes, kind
        assert "never use DGT's codes for a fall or a chain collision" in notes[0]
        assert "the code for an overturn counts as a fall here" in notes[0]
        assert explorer.query_selector('[data-caveats] a[href="data.html#coding-breaks"]')
    _show(explorer, data, region="Catalonia", type="Animal struck")
    assert NOTHING_COUNTED not in _explorer_result(explorer)
    # And their urban streets of the year in which they code none.
    (none_move,) = [
        move
        for move in data["breaks"]
        if move["none"] and data["regions"][move["region"]] == "Catalonia"
    ]
    none_year = none_move["year"]
    _show(
        explorer,
        data,
        region="Catalonia",
        road="Urban streets",
        first=str(none_year),
        last=str(none_year),
    )
    assert NOTHING_COUNTED in _explorer_result(explorer)
    assert _caveats(explorer) == [
        "Catalonia's records move crashes between "
        + _listed([data["roads"][road].lower() for road in none_move["roads"]])
        + f" in {none_year}, when they record none on urban streets (coding breaks)."
    ]
    # By region, an empty selection is empty under any region: a year in which every crash has its
    # road type or its crash type recorded.
    table = pd.read_csv(CRASH_TABLE)
    neither = table[(table.road_type == "Not recorded") & (table.crash_type == "Not recorded")]
    year = min(set(data["years"]) - set(neither[neither.injury_crashes > 0].year))
    neither_recorded = dict(road="Not recorded", type="Not recorded", by="region")
    _show(explorer, data, first=str(year), last=str(year), **neither_recorded)
    assert (
        f"The records cover {first}–{last}; none of their injury crashes is counted under any "
        f"region, road type not recorded, crash type not recorded, {year}."
    ) in _explorer_result(explorer)


def test_the_crash_explorer_names_a_coding_only_in_the_years_selected(explorer) -> None:
    from dgt_stats import regions

    data = _explorer_data()
    first, last = data["years"][0], data["years"][-1]

    def moved(road: str, years: range) -> dict[str, list[int]]:
        """The regions whose records move crashes to or from ``road`` in ``years``."""
        out: dict[str, list[int]] = {}
        for move in data["breaks"]:
            if move["year"] in years and data["roads"].index(road) in move["roads"]:
                out.setdefault(data["regions"][move["region"]], []).append(move["year"])
        return out

    # A road type over four spans of years: a region is named with the years selected in which its
    # records move crashes, and with no other year.
    several = "Some regions' records move crashes from one road type to another"
    for road in ("Urban streets", "Motorways", "Other roads"):
        for start, end in ((first, last), (first, first + 1), (last - 1, last), (last, last)):
            _show(explorer, data, road=road, first=str(start), last=str(end))
            expected = moved(road, range(start, end + 1))
            notes = [
                note
                for note in _caveats(explorer)
                if "(coding breaks)" in note and TOWNS_COVERED not in note
            ]
            assert len(notes) == (1 if expected else 0), (road, start, end, notes)
            if len(expected) > 1:
                assert notes[0].startswith(several), (road, start, end)
                for community, years in expected.items():
                    listed = _listed([str(year) for year in years])
                    assert f"{regions.possessive(community)} in {listed}" in notes[0]
            elif expected:
                # One region's records alone: its own sentence, naming the road types.
                (community,) = expected
                name = regions.possessive(community)
                name = name[0].upper() + name[1:]
                assert notes[0].startswith(f"{name} records move crashes between "), notes
                assert several not in notes[0]
    # Madrid's motorways in the last year, for Spain and for Madrid alone: the same sentence.
    _show(explorer, data, road="Motorways", first=str(last), last=str(last))
    madrid = (
        "Madrid's records move crashes between dual carriageways and motorways in "
        f"{last} (coding breaks)."
    )
    assert madrid in _caveats(explorer)
    _show(explorer, data, road="Motorways", first=str(last), last=str(last), region="Madrid")
    assert madrid in _caveats(explorer)
    # The records move them out in one year and back in the next: both are named, and the first
    # alone in a selection that ends with it.
    _show(explorer, data, road="Motorways", region="Madrid")
    both = madrid.replace(f"in {last}", f"in {last - 1} and {last}")
    assert both in _caveats(explorer)
    _show(
        explorer, data, road="Motorways", first=str(last - 2), last=str(last - 1), region="Madrid"
    )
    assert madrid.replace(f"in {last}", f"in {last - 1}") in _caveats(explorer)
    # Barcelona's ring roads and the Basque fall in crashes in towns: only with their year.
    (rondes,), (fall,) = data["recodings"]["rondes"], data["recodings"]["basque"]
    for choice, text, year in (
        (dict(road="Urban streets"), "Barcelona's ring roads", rondes),
        (dict(region="Catalonia", road="Motorways"), "Barcelona's ring roads", rondes),
        (dict(region="Basque Country"), "fewer crashes in towns", fall["year"]),
        (dict(by="region"), "fewer crashes in towns", fall["year"]),
    ):
        _show(explorer, data, **choice)
        assert any(text in note for note in _caveats(explorer)), choice
        _show(explorer, data, last=str(year - 1), **choice)
        assert not any(text in note for note in _caveats(explorer)), choice
    # A crash with no road type or crash type recorded is in no coding of them.
    for choice in (dict(road="Not recorded"), dict(type="Not recorded")):
        _show(explorer, data, **choice)
        notes = [note for note in _caveats(explorer) if TOWNS_COVERED not in note]
        assert len(notes) == 1, choice


# What each note on the towns whose crashes the records cover holds.
TOWNS_COVERED = "records change the towns whose crashes they cover"


def test_the_crash_explorer_names_the_changes_in_the_towns_covered(explorer) -> None:
    import pandas as pd

    from dgt_stats import dgt_places, regions

    data = _explorer_data()
    moves = dgt_places.region_moves(
        pd.read_csv(REPORTS_DIR / "tables" / "dgt_audit_town_coverage.csv")
    )

    def notes() -> list[str]:
        return [note for note in _caveats(explorer) if TOWNS_COVERED in note]

    # Spain's crashes of every year: each region with its years, and no other region.
    _show(explorer, data)
    named = [
        f"{regions.possessive(name)} in {_listed([str(year) for year in rows.year])}"
        for name, rows in moves.groupby("community")
    ]
    assert len(named) > 2
    assert notes() == [
        f"Some regions' {TOWNS_COVERED} from one year to the next: {', '.join(named[:-1])}, and "
        f"{named[-1]}. Crashes in towns there, and in Spain as a whole, are not comparable across "
        "those years (coding breaks)."
    ]
    assert explorer.query_selector('[data-caveats] a[href="data.html#coding-breaks"]')
    # Each region alone: through which towns, by how much and against which year, and no note for
    # a region whose crashes in towns do not move by a tenth through the towns covered.
    for name in data["regions"]:
        _show(explorer, data, region=name)
        rows = list(moves[moves.community == name].itertuples())
        if not rows:
            assert notes() == [], name
            continue
        owner = regions.possessive(name)
        through = [
            f"through {_listed(row.towns)}, crashes in towns "
            f"{'rise' if row.moved > 0 else 'fall'} by {abs(row.moved):,} in {row.year}, "
            f"{100 * abs(row.share):.0f}% of those of {row.year - 1}"
            for row in rows
        ]
        years = "those years" if len(rows) > 1 else "that year"
        assert notes() == [
            f"{owner[0].upper()}{owner[1:]} {TOWNS_COVERED}: {'; and '.join(through)}. Crashes in "
            f"towns there are not comparable across {years} (coding breaks)."
        ]
    # A selection of one region in which the change plays no part names none: it holds neither the
    # change's year nor the one before, or a road type other than the towns' streets alone.
    (island,) = moves[moves.community == "Canary Islands"].itertuples()
    for first, last, shown in (
        (island.year - 1, island.year - 1, True),
        (island.year, island.year, True),
        (island.year - 3, island.year - 2, False),
        (island.year + 1, data["years"][-1], False),
    ):
        _show(explorer, data, region="Canary Islands", first=str(first), last=str(last))
        assert bool(notes()) == shown, (first, last)
    for road in data["roads"]:
        _show(explorer, data, region="Canary Islands", road=road)
        assert bool(notes()) == (road == "Urban streets"), road


def test_the_crash_explorer_gives_not_recorded_its_noun(explorer) -> None:
    data = _explorer_data()
    first, last = data["years"][0], data["years"][-1]
    _show(explorer, data, road="Not recorded")
    scope = explorer.text_content("[data-scope]")
    assert scope == f"Spain, road type not recorded, all crash types, {first}–{last}."
    _show(explorer, data, type="Not recorded", by="road")
    scope = explorer.text_content("[data-scope]")
    assert scope == f"Spain, each road type, crash type not recorded, {first}–{last}."


def test_the_crash_explorer_names_the_crash_type_in_full_beside_its_shorter_menu(explorer) -> None:
    # The menu shortens one type to fit its closed list; the result, its table and its chart keep
    # the name that every other page uses.
    data = _explorer_data()
    (full, short), *others = [
        (name, shown)
        for name, shown in zip(data["types"], data["typeMenu"], strict=True)
        if name != shown
    ]
    assert not others
    first, last = data["years"][0], data["years"][-1]
    _show(explorer, data, type=full)
    chosen = "e => e.options[e.selectedIndex].text"
    assert explorer.eval_on_selector('[name="type"]', chosen) == short
    scope = f"Spain, all road types, {full.lower()}, {first}–{last}"
    assert explorer.text_content("[data-scope]") == f"{scope}."
    assert explorer.text_content("[data-table] caption").endswith(scope)
    explorer.select_option('[name="by"]', "type")
    assert full in [row[0] for row in _explorer_rows(explorer)]
    drawn = explorer.text_content("[data-chart]")
    assert full in drawn and short not in drawn


def test_the_crash_explorer_gives_a_count_of_one_in_the_singular(explorer) -> None:
    import pandas as pd

    table = pd.read_csv(CRASH_TABLE, keep_default_na=False)
    data = _explorer_data()
    first, last = data["years"][0], data["years"][-1]
    counts = table.groupby(["community", "crash_type"])[CRASH_COUNTS].sum()
    users = dict(zip(CRASH_COUNTS[3:-1], data["users"], strict=True))
    one_user = next(column for column in users if (counts[column] == 1).any())
    cases = [
        ("crashes", "injury_crashes", "1 injury crash", {}),
        ("fatal", "fatal_crashes", "1 fatal crash", {}),
        ("deaths", "deaths_30d", "1 death within 30 days", {}),
        (
            "user",
            one_user,
            f"1 death within 30 days: {users[one_user].lower()}",
            {"user": users[one_user]},
        ),
    ]
    for outcome, column, headline, extra in cases:
        region, kind = counts.index[counts[column] == 1][0]
        _show(explorer, data, region=region, type=kind, outcome=outcome, **extra)
        assert explorer.text_content("[data-headline]") == headline, (outcome, region, kind)
        # Screen readers hear the same words from the status line.
        explorer.locator("[data-status]", has_text=f"{headline}. ").wait_for(state="attached")
        # The table under it lists many counts of the outcome, so its heading stays in the plural.
        caption = explorer.text_content("[data-table] caption")
        assert re.match(r"Injury crashes|Fatal crashes|Deaths within 30 days", caption), caption
    # The injury crashes a share is of are counted under it.
    region, kind = counts.index[counts.injury_crashes == 1][0]
    _show(explorer, data, region=region, type=kind, outcome="fatal_share")
    assert explorer.text_content("[data-scope]") == (
        f"{region}, all road types, {kind.lower()}, {first}–{last}; 1 injury crash."
        if kind != "Not recorded"
        else f"{region}, all road types, crash type not recorded, {first}–{last}; 1 injury crash."
    )
    assert "fatal crashes per 100 injury crashes" in explorer.text_content("[data-headline]")
    # A larger count keeps the plural.
    region, kind = counts.index[counts.fatal_crashes > 1][0]
    _show(explorer, data, region=region, type=kind, outcome="fatal")
    several = int(counts.fatal_crashes.loc[(region, kind)])
    assert explorer.text_content("[data-headline]") == f"{several:,} fatal crashes"


def test_the_crash_explorer_names_the_records_with_placeholders_it_counts(explorer) -> None:
    import pandas as pd

    table = pd.read_csv(CRASH_TABLE)
    data = _explorer_data()
    (year,) = data["recodings"]["placeholders"]["years"]
    held = table[table.placeholder_deaths > 0]
    assert set(held.year) == {year} and set(held.community) == {"Catalonia"}
    words = "one two three four five six seven eight nine".split()

    def note(count: int) -> str:
        shown = words[count - 1] if count < 10 else str(count)
        if count == 1:
            counts = (
                "with one death after the first day: the death counts, under the road-user group "
                "of the person killed, but the record counts as no crash and no fatal crash"
            )
        else:
            counts = (
                "each with one death after the first day: the deaths count, each under the "
                "road-user group of the person killed, but the records count as no crash and no "
                "fatal crash"
            )
        return (
            f"The selection holds {shown} of Catalonia's records of {year} that carry placeholders "
            f"for the crash's circumstances, {counts} (changes of {year})."
        )

    def shown() -> list[str]:
        return [text for text in _caveats(explorer) if "placeholders" in text]

    # Spain and Catalonia in their year hold them all, whatever is shown, one road user's deaths
    # included; the years before hold none, and nor does another region.
    total = int(held.placeholder_deaths.sum())
    for choice in (
        {},
        dict(region="Catalonia"),
        dict(first=str(year), outcome="deaths_rate"),
        dict(first=str(year), outcome="user", user="Moped riders"),
        dict(region="Catalonia", by="type"),
    ):
        _show(explorer, data, **choice)
        assert shown() == [note(total)], choice
    link = explorer.query_selector(f'[data-caveats] a[href="data.html#coding-{year}"]')
    assert link and link.text_content() == f"changes of {year}"
    for choice in (dict(last=str(year - 1)), dict(region="Madrid"), dict(road="Other roads")):
        _show(explorer, data, **choice)
        assert shown() == [], choice
    # Each road type and crash type that holds some, with the table's own count: one, or several.
    seen = set()
    for column, name in (("road_type", "road"), ("crash_type", "type")):
        for level, count in held.groupby(column).placeholder_deaths.sum().items():
            _show(explorer, data, **{name: level})
            assert shown() == [note(int(count))], (column, level)
            seen.add(count > 1)
    assert seen == {True, False}


def test_the_crash_explorer_s_table_has_a_keyboard_stop_only_while_it_overflows(
    browser, server
) -> None:
    data = _explorer_data()
    seen = set()
    for width in (320, 390, 1280):
        page, errors = _open_explorer(browser, server, size={"width": width, "height": 800})
        # By region and by road type, the share of crashes that were fatal has the widest table; one
        # that fits follows each, and the last selection counts no crash.
        for choice in (
            {},
            dict(by="region", outcome="fatal_share"),
            dict(by="type"),
            dict(by="road", outcome="fatal_share"),
            dict(region="Ceuta", road="Motorways"),
        ):
            _show(page, data, **choice)
            overflows, stop = page.evaluate(
                """() => {
                    const table = document.querySelector("[data-table]");
                    return [table.scrollWidth > table.clientWidth + 1, table.getAttribute("tabindex")];
                }"""
            )
            assert stop == ("0" if overflows else None), (width, choice, overflows, stop)
            seen.add((width, overflows))
        assert errors == []
        page.close()
    # Both cases occur on the narrowest screen, so a stop that is not recomputed fails there.
    assert seen == {(320, True), (320, False), (390, False), (1280, False)}


def _expected(table, data: dict, choice: dict):
    """The selection added up in pandas from the committed table, by the breakdown's level."""
    years = data["years"]
    rows = table[
        (table.year >= years[int(choice["from"])]) & (table.year <= years[int(choice["to"])])
    ]
    columns = {
        "region": ("community", "regions"),
        "road": ("road_type", "roads"),
        "type": ("crash_type", "types"),
    }
    for name, (column, labels) in columns.items():
        if choice[name] != "all" and choice["by"] != name:
            rows = rows[rows[column] == data[labels][int(choice[name])]]
    by = {"year": "year", **{name: column for name, (column, _) in columns.items()}}
    grouped = rows.groupby(by[choice["by"]])[CRASH_COUNTS].sum()
    if choice["by"] == "year":
        grouped.index = grouped.index.astype(str)
    return grouped, rows[CRASH_COUNTS].sum()


def _outcome(sums, choice: dict) -> tuple[float | None, tuple[float, float] | None]:
    from dgt_stats import rates

    crashes = sums["injury_crashes"]
    outcome = choice["outcome"]
    if outcome in ("crashes", "fatal", "deaths", "user"):
        column = {"crashes": "injury_crashes", "fatal": "fatal_crashes", "deaths": "deaths_30d"}
        name = column.get(outcome) or CRASH_COUNTS[3 + int(choice["user"])]
        return float(sums[name]), None
    if not crashes:
        return None, None
    if outcome == "deaths_rate":
        return 100 * sums["deaths_30d"] / crashes, None
    low, high = rates.wilson_interval(sums["fatal_crashes"] / crashes, crashes)
    return 100 * sums["fatal_crashes"] / crashes, (100 * low, 100 * high)


def _close(shown: float | None, expected: float | None) -> bool:
    if expected is None:
        return shown is None
    # Shares are shown to two decimals, counts exactly.
    return shown is not None and abs(shown - expected) <= 0.005 + 1e-9


def test_crash_explorer_selections_match_the_table(explorer) -> None:
    import numpy as np
    import pandas as pd

    table = pd.read_csv(CRASH_TABLE)
    data = _explorer_data()
    rng = np.random.default_rng(16)
    outcomes = ["crashes", "fatal", "deaths", "fatal_share", "deaths_rate", "user"]
    for _ in range(20):
        first = int(rng.integers(len(data["years"])))
        choice = {
            "from": str(first),
            "to": str(int(rng.integers(first, len(data["years"])))),
            "outcome": str(rng.choice(outcomes)),
            "user": str(int(rng.integers(len(data["users"])))),
            "by": str(rng.choice(["year", "region", "road", "type"])),
        }
        for name, labels in (("region", "regions"), ("road", "roads"), ("type", "types")):
            pick = int(rng.integers(-4, len(data[labels])))
            choice[name] = "all" if pick < 0 else str(pick)
        explorer.select_option('[name="by"]', "year")
        for name in ("from", "to", "region", "road", "type", "outcome", "user", "by"):
            if name != "user" or choice["outcome"] == "user":
                explorer.select_option(f'[name="{name}"]', choice[name])
        assert explorer.input_value('[name="from"]') == choice["from"], choice
        grouped, total = _expected(table, data, choice)
        if not total["injury_crashes"]:
            assert NOTHING_COUNTED in _explorer_result(explorer), choice
            continue
        value, interval = _outcome(total, choice)
        headline = explorer.text_content("[data-headline] strong")
        assert _close(_value(headline), value), (choice, headline, value)
        if interval:
            shown = re.search(r"95% interval ([\d.]+)–([\d.]+)", _explorer_result(explorer))
            assert _close(float(shown.group(1)), interval[0]), choice
            assert _close(float(shown.group(2)), interval[1]), choice
        rows = _explorer_rows(explorer)
        assert {row[0].replace(" low support", "") for row in rows} >= set(grouped.index), choice
        for row in rows:
            label = row[0].replace(" low support", "")
            sums = grouped.loc[label] if label in grouped.index else total * 0
            assert _value(row[1]) == sums["injury_crashes"], (choice, row)
            assert ("low support" in row[0]) == (0 < sums["injury_crashes"] < data["minSupport"])
            if choice["outcome"] != "crashes":
                value, interval = _outcome(sums, choice)
                assert _close(_value(row[2]), value), (choice, row, value)
                if interval:
                    low, high = (_value(part) for part in row[3].split("–"))
                    assert _close(low, interval[0]) and _close(high, interval[1]), (choice, row)


def test_crash_explorer_wilson_interval_equals_pythons(explorer) -> None:
    from dgt_stats import rates

    z = _explorer_data()["z"]
    for fatal, crashes in ((0, 1), (0, 19), (3, 19), (7, 244), (1435, 875013), (19, 19)):
        shown = explorer.evaluate("([k, n, z]) => Tools.wilson(k, n, z)", [fatal, crashes, z])
        low, high = rates.wilson_interval(fatal / crashes, crashes)
        assert shown["low"] == pytest.approx(low, abs=1e-12), (fatal, crashes)
        assert shown["high"] == pytest.approx(high, abs=1e-12), (fatal, crashes)


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("width", [320, 768, 1280])
def test_crash_explorer_fits_every_width(browser, server, width: int, scheme: str) -> None:
    page, errors = _open_explorer(browser, server, {"width": width, "height": 900}, scheme)
    for by, outcome in (("year", "crashes"), ("type", "fatal_share"), ("region", "user")):
        page.select_option('[name="outcome"]', outcome)
        page.select_option('[name="by"]', by)
        overflow = page.evaluate(
            "document.documentElement.scrollWidth - document.documentElement.clientWidth"
        )
        assert overflow <= 1, (width, scheme, by, overflow)
        chart = page.evaluate(
            "(() => { const c = document.querySelector('[data-chart]');"
            " const s = c.querySelector('svg'); return [c.clientWidth,"
            " s ? s.getBoundingClientRect().width : 0]; })()"
        )
        assert 0 < chart[1] <= chart[0] + 0.5, (width, scheme, by, chart)
        # The figures fit the column: no sideways scrolling inside the table either.
        table = page.evaluate(
            "(() => { const w = document.querySelector('[data-table]');"
            " return w.scrollWidth - w.clientWidth; })()"
        )
        assert table <= 1, (width, scheme, by, table)
    page.close()
    assert errors == []


def test_keyboard_alone_operates_the_crash_explorer(explorer) -> None:
    explorer.focus("#ce-from")
    order = []
    for _ in range(6):
        order.append(explorer.evaluate("document.activeElement.id"))
        explorer.keyboard.press("Tab")
    # The road-user menu is skipped while it is hidden.
    assert order == ["ce-from", "ce-to", "ce-region", "ce-road", "ce-type", "ce-outcome"]
    assert explorer.evaluate("document.activeElement.id") == "ce-by"
    explorer.focus("#ce-from")
    for keys in ("ArrowDown", "Tab ArrowUp", "Tab ArrowDown", "Tab ArrowDown", "Tab ArrowDown"):
        before = _explorer_result(explorer)
        for key in keys.split():
            explorer.keyboard.press(key)
        assert _explorer_result(explorer) != before, keys
    explorer.keyboard.press("Tab")
    explorer.keyboard.press("End")
    assert explorer.input_value("#ce-outcome") == "user"
    explorer.keyboard.press("Tab")
    assert explorer.evaluate("document.activeElement.id") == "ce-user"
    # The keys chosen above can leave a single death, which the headline counts in the singular.
    counted = re.compile(r"\d deaths? within 30 days: pedestrians")
    explorer.locator("[data-status]", has_text=counted).wait_for(state="attached")
    assert explorer.get_attribute("[data-status]", "aria-live") == "polite"
    for control in explorer.query_selector_all(".tool select"):
        label = explorer.evaluate(
            "(el) => document.querySelector(`label[for='${el.id}']`)?.textContent", control
        )
        assert label, control.get_attribute("id")


def test_the_crash_explorer_labels_only_the_years_it_shows(explorer) -> None:
    # A single year is drawn in the middle of a wider scale, but no year outside the records is
    # labelled on its axis.
    years = [str(year) for year in _explorer_data()["years"]]

    def year_labels() -> list[str]:
        ticks = explorer.query_selector_all("[data-chart] svg text.tick")
        return [t.text_content() for t in ticks if re.fullmatch(r"\d{4}", t.text_content())]

    assert year_labels() == years
    for index in (0, len(years) - 1):
        explorer.select_option('[name="from"]', str(index))
        explorer.select_option('[name="to"]', str(index))
        assert year_labels() == [years[index]], index


# ------------------------------------------------------- old addresses and the not-found page


def test_an_old_address_leads_to_where_its_content_is(browser, server) -> None:
    for slug, old in retired.RETIRED.items():
        page = browser.new_page()
        page.goto(f"{server}/{slug}.html")
        if old.moved:
            # Sent on at once, to the page and section that hold the content now.
            page.wait_for_url(f"{server}/{old.target}")
        else:
            # A withdrawn tool's notice stays, and links to where its subject is covered.
            page.wait_for_load_state("networkidle")
            assert page.url == f"{server}/{slug}.html"
            assert "was withdrawn" in page.text_content("h1")
            assert page.query_selector(f'main a[href="{old.target}"]')
        page.close()


class _Pages(http.server.SimpleHTTPRequestHandler):
    """The site as GitHub Pages serves it: under the site's path, with ``404.html`` and a 404
    status for any address there that holds no file."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=str(SITE), **kwargs)

    def log_message(self, *args) -> None:
        pass

    def send_head(self):
        path = self.path.split("?")[0].split("#")[0]
        if not path.startswith(retired.SITE_PATH):
            self.send_error(404)
            return None
        local = path.removeprefix(retired.SITE_PATH) or "index.html"
        if not (SITE / local).is_file():
            body = (SITE / f"{retired.NOT_FOUND}.html").read_bytes()
            self.send_response(404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return io.BytesIO(body)
        self.path = "/" + local
        return super().send_head()


@pytest.fixture(scope="module")
def pages_server():
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Pages)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}{retired.SITE_PATH}"
    httpd.shutdown()


@pytest.mark.parametrize(
    "address", ["no-such-page.html", "tables/a_table_no_longer_published.csv", "a/b/c/"]
)
def test_the_not_found_page_works_at_any_depth(browser, pages_server, address: str) -> None:
    page = browser.new_page(viewport=PHONE)
    failed: list[str] = []
    errors: list[str] = []
    page.on("response", lambda r: failed.append(r.url) if r.status >= 400 else None)
    page.on("pageerror", lambda error: errors.append(str(error)))
    response = page.goto(pages_server + address, wait_until="networkidle")
    assert response.status == 404 and page.text_content("h1") == "Page not found"
    # Its stylesheet, font and script load from the site's root wherever it is served.
    assert failed == [pages_server + address] and errors == []
    assert "Nunito Sans" in page.evaluate("getComputedStyle(document.body).fontFamily")
    assert page.evaluate("!document.querySelector('.theme-toggle').hidden")
    overflow = page.evaluate(
        "document.documentElement.scrollWidth - document.documentElement.clientWidth"
    )
    assert overflow <= 1
    # Its links lead into the site, and the skip link stays on the page.
    links = page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)")
    inside = [link for link in links if not link.startswith("https://")]
    assert inside and all(link.startswith(pages_server) for link in inside)
    assert pages_server + "index.html#the-pages" in inside
    page.focus(".skip-link")
    page.keyboard.press("Enter")
    # The key press does not wait for the jump to the fragment, which a loaded machine can delay.
    page.wait_for_url(pages_server + address + "#content")
    assert page.url == pages_server + address + "#content"
    page.close()
