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


def test_the_document_is_short_plain_markdown() -> None:
    text = findings.render()
    assert 120 <= len(text.splitlines()) <= 200
    assert text.startswith("# Findings\n")
    assert "<" not in text and "TODO" not in text
    assert all(len(line) <= 100 for line in text.splitlines() if not line.startswith("#"))


def test_the_document_is_deterministic() -> None:
    assert findings.render() == findings.render()


def test_every_driver_result_names_car_drivers() -> None:
    # Every number in the drivers section is for private-car drivers: per B-licence holder, men
    # among all motor-vehicle drivers (motorcyclists included) die far more often relative to
    # women than among car drivers, so a claim that drops the scope misleads.
    section = next(
        part for part in re.split(r"^## ", findings.render(), flags=re.M) if "drivers" in part[:40]
    )
    claims = section.split("\nMain limit:")[0].split("\n- ")[1:]
    assert len(claims) >= 4
    for claim in claims:
        assert "car drivers" in claim.lower() or "car-licence" in claim, claim
    assert "private-car drivers" in section.split("\nMain limit:")[1]
