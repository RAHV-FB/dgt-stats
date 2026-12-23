"""A page's title names what the page covers, as its entry in the navigation does.

The four pages on crash severity read different records, so the title of each says whose: Spain's,
Catalonia's or Barcelona's. A reader who lands on one from a search, a bookmark or a tab sees the
title before the navigation.
"""

from __future__ import annotations

import html
import re

import pytest

from dgt_stats import site, summaries
from dgt_stats.paths import FIGURES_DIR, TABLES_DIR
from dgt_stats.site import components

pytestmark = pytest.mark.skipif(
    not (FIGURES_DIR / "captions.json").exists()
    or not (TABLES_DIR / "cat_fatal_share.csv").exists()
    or not summaries.model_tables_present(),
    reason="run `python scripts/model.py` and `python scripts/analyse.py all` first",
)

# The place each page's navigation entry and title both name.
PLACES = {
    "severity": "Spain",
    "catalonia": "Catalonia",
    "barcelona": "Barcelona",
    "severity-models": "Catalan",
}


def _titles(slug: str) -> tuple[str, str]:
    """A built page's heading and its browser title."""
    page = site.PAGE_BUILDERS[slug](components.read_captions())
    h1 = re.search(r"<h1>(.*?)</h1>", page, re.S).group(1)
    title = re.search(r"<title>(.*?)</title>", page, re.S).group(1)
    return html.unescape(h1), html.unescape(title)


def test_the_severity_pages_are_the_ones_whose_records_differ() -> None:
    group = dict(site.NAV_GROUPS)[components.SEVERITY]
    assert {slug for slug, _ in group} == set(PLACES)


@pytest.mark.parametrize("slug", PLACES)
def test_a_severity_page_is_titled_with_the_place_its_entry_names(slug: str) -> None:
    h1, title = _titles(slug)
    assert PLACES[slug] in dict(site.ALL_PAGES)[slug]
    assert PLACES[slug] in h1, h1
    assert title == f"{h1} · {components.SITE_TITLE}"


def test_the_two_pages_the_navigation_tells_apart_by_place_do_so_in_their_titles() -> None:
    # Both are about the severity of a crash once it has happened: one reads Spain's records, the
    # other is a model fitted on Catalonia's.
    assert _titles("severity")[0] == "Crash circumstances and fatal outcomes in Spain"
    assert _titles("severity-models")[0] == "Catalan crash severity model"
