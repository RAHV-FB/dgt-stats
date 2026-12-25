"""The language of every text on the committed pages: a Spanish or Catalan title, notice or term
inside an English sentence is marked as such (WCAG 2.1 SC 3.1.2), by one rule for every page
(``site.mark_languages``)."""

import html
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from dgt_stats import site
from dgt_stats.site.components import FOREIGN_RUNS

PAGES = sorted(site.SITE_DIR.glob("*.html"))
# Elements within a line of text; any other ends the phrase before it.
INLINE = {"a", "abbr", "b", "cite", "code", "em", "i", "q", "small", "span", "strong", "sub", "sup"}
VOID = {"br", "hr", "img", "input", "link", "meta", "wbr"}
CODE = {"script", "style"}
# Organisations, places and people, which the success criterion exempts, longest first where one
# name holds another.
NAMES = (
    "Consorci de l'Autoritat del Transport Metropolità de l'àrea de Barcelona",
    "Consorci de l'Autoritat del Transport Metropolità",
    "Autoritat del Transport Metropolità",
    "Corporación de Reservas Estratégicas de Productos Petrolíferos",
    "Consorcio Regional de Transportes de Madrid",
    "Ministerio de Transportes y Movilidad Sostenible",
    "Ministerio de Transportes",
    "Dirección General de Tráfico",
    "Instituto Nacional de Estadística",
    "Generalitat de Catalunya",
    "Departament d'Interior i Seguretat Pública",
    "Servei Català de Trànsit",
    "Ajuntament de Barcelona",
    "Guàrdia Urbana",
    "Institut d'Estadística de Catalunya",
    "Institut Metròpoli",
    "Observatori de la Mobilitat de Catalunya",
    "Àrea Metropolitana de Barcelona",
    "Diputació",
    "Comunidad de Madrid",
    "Cataluña",
    "País Vasco",
    "Araba/Álava",
    "Castile and León",
    "Donostia/San Sebastián",
    "El Puerto de Santa María",
    "Las Palmas de Gran Canaria",
    "Las Palmas",
    "Málaga",
    "Santa Cruz de Tenerife",
    "González",
)
# A word with a letter English does not have, or one of the small words that tie a Spanish or
# Catalan phrase together.
FOREIGN_WORD = re.compile(
    r"\w*[áàéèíïóòúüñç]\w*|\w+·\w+|\b(?:de|del|dels|las|los|els|les|por|para|con|amb)\b", re.I
)


class PageText(HTMLParser):
    """A page's phrases: runs of text no block element breaks, each with its language."""

    def __init__(self, page: str) -> None:
        super().__init__(convert_charrefs=True)
        self.open: list[tuple[str, str]] = []
        self.phrases: list[tuple[str, str]] = [("en", "")]
        self.attributes: list[str] = []
        self.feed(page)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.attributes += [value for _, value in attrs if value]
        if tag not in VOID:
            language = dict(attrs).get("lang") or (self.open[-1][1] if self.open else "")
            self.open.append((tag, language))
        if tag not in INLINE:
            self.phrases.append(("", ""))

    def handle_endtag(self, tag: str) -> None:
        assert self.open and self.open[-1][0] == tag, (tag, self.open)
        self.open.pop()
        if tag not in INLINE:
            self.phrases.append(("", ""))

    def handle_data(self, data: str) -> None:
        if any(tag in CODE for tag, _ in self.open):
            return
        language = self.open[-1][1] if self.open else ""
        last, text = self.phrases[-1]
        if last == language:
            self.phrases[-1] = (language, text + data)
        else:
            self.phrases.append((language, data))


def _phrases(page: str) -> list[tuple[str, str]]:
    """The page's phrases with their spaces and apostrophes written one way."""
    return [
        (language, " ".join(text.replace("’", "'").split()))
        for language, text in PageText(page).phrases
        if text.strip()
    ]


@pytest.mark.parametrize("path", PAGES, ids=lambda path: path.stem)
def test_every_foreign_title_and_term_is_marked_with_its_language(path: Path) -> None:
    phrases = _phrases(path.read_text("utf-8"))
    assert {language for language, _ in phrases} <= {"en", "es", "ca"}
    assert len(phrases) > 20
    for language, text in phrases:
        for run, its_language in FOREIGN_RUNS.items():
            if re.search(rf"(?<!\w){re.escape(run)}(?!\w)", text):
                assert language == its_language, (run, text)


@pytest.mark.parametrize("path", PAGES, ids=lambda path: path.stem)
def test_no_page_holds_spanish_or_catalan_the_rule_does_not_know(path: Path) -> None:
    """Add what this finds to ``components.SPANISH_RUNS`` or ``CATALAN_RUNS``, or, if it is the
    name of an organisation, a place or a person, to ``NAMES`` above."""
    for language, text in _phrases(path.read_text("utf-8")):
        if language != "en":
            continue
        for name in NAMES:
            text = text.replace(name, "")
        assert not FOREIGN_WORD.search(text), text


def test_the_scripts_write_no_foreign_text_into_the_pages() -> None:
    # What a script writes at run time passes no rule, so the scripts and their data hold none.
    tools = sorted((site.SITE_DIR / "tools").glob("*.js*"))
    assert tools
    for path in (site.SITE_DIR / "site.js", *tools):
        text = path.read_text("utf-8")
        assert not [run for run in FOREIGN_RUNS if run in text], path.name


def test_marks_go_round_text_and_nothing_else() -> None:
    marked = '<span lang="es">autovías</span>'
    for before, after in {
        "<p>The autovías, and autovías.</p>": f"<p>The {marked}, and {marked}.</p>",
        # Attributes, comments, scripts and the text of elements that cannot hold a mark stay.
        '<a href="#autovías" title="a > autovías">autovías</a>': (
            f'<a href="#autovías" title="a > autovías">{marked}</a>'
        ),
        "<!-- <p>autovías</p> -->autovías": f"<!-- <p>autovías</p> -->{marked}",
        "<script>if (a<b) say('autovías')</script>autovías": (
            f"<script>if (a<b) say('autovías')</script>{marked}"
        ),
        "<title>autovías</title><option>autovías</option>": (
            "<title>autovías</title><option>autovías</option>"
        ),
        # So does text whose language is given, to the end of the element that gives it.
        '<span lang="es">las <span>autovías</span> y autovías</span> autovías': (
            f'<span lang="es">las <span>autovías</span> y autovías</span> {marked}'
        ),
        '<p lang="en">autovías</p>': f'<p lang="en">{marked}</p>',
        # A run is made of whole words.
        "<p>subautovías autovíass</p>": "<p>subautovías autovíass</p>",
    }.items():
        assert site.mark_languages(before) == after
        assert site.mark_languages(after) == after


def test_each_mark_covers_a_whole_title_with_its_years() -> None:
    for text, language, run in (
        ("Censo de conductores 2014–2025; INE", "es", "Censo de conductores 2014–2025"),
        ("the Llicència oberta itself", "ca", "Llicència oberta"),
        ("under Llicència oberta d'ús d'informació - Catalunya.", "ca", None),
        ("in Caiguda en\nla via (code 9)", "ca", "Caiguda en\nla via"),
        ("tráfico en autopistas estatales de peaje", "es", None),
    ):
        run = run or max((r for r in FOREIGN_RUNS if r in text), key=len)
        for escaped in (text, html.escape(text)):
            shown = html.escape(run) if escaped != text else run
            mark = f'<span lang="{language}">{shown}</span>'
            assert site.mark_languages(escaped) == escaped.replace(shown, mark)


def test_a_page_is_marked_whole() -> None:
    body = '<h2 id="autovías">On autovías</h2><p>autovías</p>'
    page = site.components.render_page("downloads", "The autovías", "About autovías.", body)
    assert "<title>The autovías · Road safety in Spain</title>" in page
    assert '<meta name="description" content="About autovías.">' in page
    marked = '<span lang="es">autovías</span>'
    for part in ("<h1>The {}</h1>", '<h2 id="autovías">On {}</h2>', "<p>{}</p>"):
        assert part.format(marked) in page
