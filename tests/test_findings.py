"""The findings document is generated from the committed tables and matches the committed file."""

import re

from dgt_stats import findings

SECTIONS = 11


def test_the_committed_document_is_the_build() -> None:
    assert findings.DOCUMENT.read_text(encoding="utf-8") == findings.render()


def test_the_document_has_every_section_with_strength_and_limit() -> None:
    text = findings.render()
    headings = re.findall(r"^## (\d+)\. ", text, flags=re.M)
    assert headings == [str(number) for number in range(1, SECTIONS + 1)]
    assert text.count("Main limit:") == SECTIONS
    for section in re.split(r"^## ", text, flags=re.M)[1:]:
        assert re.search(r"\*\*(Strong|Moderate|Weak|Not established)\.\*\*", section)


def test_the_long_run_section_takes_its_years_and_steps_from_the_tables() -> None:
    from dgt_stats.site import components, long_run

    f = long_run._facts()
    text = findings.render()
    flat = " ".join(text.split())
    section = flat[flat.index("## 1. ") : flat.index("## 2. ")]
    first, last, end = int(f.panel.index.min()), int(f.panel.index.max()), int(f.steep.end)
    # The question, the answer and the opening carry the years of the tables, not typed ones.
    assert section.startswith(f"## 1. How have road deaths changed since {first}?")
    assert f"Deaths fell steeply to {end} and have not fallen since." in section
    assert f"in Spain from {first} to {last}," in flat
    # The split of the long-run fall names both recording steps of the injury-crash series.
    step = components._fmt_pct(f.step_all, 0)
    assert f"rose {step} from {f.step_year - 1} to {f.step_year}" in section
    assert f"{f.urban_from}–{f.urban_to}" in section and "cannot be told" in section
    # No claim labelled Strong rests on the absence of a clear result.
    for bullet in re.findall(r"^- (.*(?:\n  .*)*)", text, flags=re.M):
        if bullet.startswith("**Strong.**"):
            words = " ".join(bullet.split())
            assert "no clear" not in words and "not shown" not in words, words


def test_the_document_is_short_plain_markdown() -> None:
    text = findings.render()
    assert 120 <= len(text.splitlines()) <= 200
    assert text.startswith("# Findings\n")
    assert "<" not in text and "TODO" not in text
    assert all(len(line) <= 100 for line in text.splitlines() if not line.startswith("#"))


def test_the_document_is_deterministic() -> None:
    assert findings.render() == findings.render()
