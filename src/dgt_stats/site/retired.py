"""The addresses the site published once and no longer does, and the page for any other missing one.

Six pages were folded into others or withdrawn when the site was rebuilt around its findings.
Each keeps its address, so that a bookmark, a citation or a search result still leads somewhere: a
page whose content moved sends the reader on at once to where it is now (``RETIRED``, ``moved``),
and a withdrawn tool says so and where its subject is covered. None of them is in the navigation,
no page links to them, and search engines are asked not to index them.

GitHub Pages serves ``404.html`` for any other address under the site, at whatever depth (an old
link to a table, for instance), so that page writes its links and files from the site's root
(:data:`SITE_PATH`) instead of relative to itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

from dgt_stats.risk_trends import BASE_YEAR
from dgt_stats.site.components import ALL_PAGES, SITE_URL, esc, render_page

TITLES = dict(ALL_PAGES)
# The path the site is served under, which the not-found page writes before each of its links.
SITE_PATH = urlparse(SITE_URL).path.rstrip("/") + "/"
NOT_FOUND = "404"
NOINDEX = '\n<meta name="robots" content="noindex">'


@dataclass(frozen=True)
class Retired:
    """A page the site published once.

    ``target`` is the page, and section, that holds its content now; ``title`` the heading of the
    notice; ``lead`` one sentence on what became of it; ``body`` the rest, links included (HTML).
    A moved page sends the reader on to ``target`` at once; a withdrawn one stays."""

    target: str
    title: str
    lead: str
    body: str
    moved: bool


def _link(href: str, text: str) -> str:
    return f'<a href="{href}">{esc(text)}</a>'


def _continue(slug: str, href: str | None = None) -> str:
    return f"<p>{_link(href or f'{slug}.html', f'Continue to {TITLES[slug]}')}.</p>"


MOVED = "This page has moved"
# The section of the long-run page that compares the latest year with the base year.
SINCE_BASE = f"long-run.html#since-{BASE_YEAR}"
RETIRED: dict[str, Retired] = {
    "trends": Retired(
        target=SINCE_BASE,
        title=MOVED,
        lead=f"The comparison of the latest year with {BASE_YEAR}, the last year before the "
        f"pandemic, is now a section of {TITLES['long-run']}.",
        body=_continue("long-run", SINCE_BASE),
        moved=True,
    ),
    "speed": Retired(
        target="factors.html",
        title=MOVED,
        lead="Deaths per crash with and without police-recorded inappropriate speed are now on "
        f"the page {TITLES['factors']}.",
        body=_continue("factors"),
        moved=True,
    ),
    "validation": Retired(
        target="severity-models.html",
        title=MOVED,
        lead="How the Catalan severity model was built and tested is now on the page "
        f"{TITLES['severity-models']}.",
        body=_continue("severity-models")
        + "<p>The technical notes on how it was built are on the "
        + _link("data.html#how-the-model-was-built", "methodology page")
        + ". The tests of the original Catalan model, which it replaced, were withdrawn with "
        "that model.</p>",
        moved=True,
    ),
    "explore": Retired(
        target="index.html#the-pages",
        title=MOVED,
        lead="The interactive tools are listed under Tools in the menu at the top of every page, "
        "and among the pages on the home page.",
        body=f"<p>{_link('index.html#the-pages', 'Continue to the list of pages')}.</p>",
        moved=True,
    ),
    "calculator": Retired(
        target="severity-models.html",
        title="The crash severity calculator was withdrawn",
        lead="It gave the model's estimated fatal share for a crash a reader described: a share "
        "among crashes with a death or serious injury in Catalonia, easily read as a personal "
        "risk.",
        body="<p>The model, what it can support and how well it holds up are on the page "
        + _link("severity-models.html", TITLES["severity-models"])
        + ".</p>",
        moved=False,
    ),
    "trends-explorer": Retired(
        target="long-run.html",
        title="The trends and rates explorer was withdrawn",
        lead="It only re-presented yearly series from the study's result tables: Spain's road "
        "deaths, hospital admissions and injury crashes, as counts or as rates, for the years a "
        "reader chose.",
        body="<p>Road deaths over the years, against road fuel sold and kilometres driven, are on "
        "the page "
        + _link("long-run.html", TITLES["long-run"])
        + ", and injury crashes and deaths by year, region, road type and crash type are in the "
        + _link("crash-explorer.html", TITLES["crash-explorer"].lower())
        + ".</p>",
        moved=False,
    ),
}


def page_retired(slug: str) -> str:
    """The notice at a retired address: a moved page also points search engines to its new
    address and sends the reader there at once."""
    page = RETIRED[slug]
    head = NOINDEX
    if page.moved:
        address = page.target.partition("#")[0]
        head += (
            f'\n<link rel="canonical" href="{SITE_URL}/{address}">'
            f'\n<meta http-equiv="refresh" content="0; url={page.target}">'
        )
    return render_page(slug, page.title, page.lead, page.body, head=head)


# A link or file named relative to the page: no scheme, not from the root, not within the page.
_RELATIVE = re.compile(r'\b(href|src)="(?![a-z][a-z0-9+.-]*:|/|#)([^"]*)"')


def page_not_found() -> str:
    """The page GitHub Pages serves for an address under the site that holds nothing, with its
    links and files written from the site's root so that it works at any depth."""
    body = (
        "<p>The address may come from an old link: the site no longer publishes some of the "
        "pages, tables and figures it once did. Its pages are listed on the "
        + _link("index.html#the-pages", "home page")
        + " and in the menu at the top, and each page links the result tables it draws on.</p>"
    )
    text = render_page(
        NOT_FOUND,
        "Page not found",
        "No page of the site is published at this address.",
        body,
        head=NOINDEX,
    )
    return _RELATIVE.sub(lambda match: f'{match.group(1)}="{SITE_PATH}{match.group(2)}"', text)


def pages() -> dict[str, str]:
    """Every retired address's notice and the not-found page, by slug."""
    return {**{slug: page_retired(slug) for slug in RETIRED}, NOT_FOUND: page_not_found()}
