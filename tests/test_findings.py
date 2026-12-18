"""The findings document is generated from the committed tables and matches the committed file."""

import os
import re
import subprocess
import sys

from dgt_stats import findings
from dgt_stats.paths import PROJECT_ROOT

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
    # How the long-run fall divides between crashes and deaths per crash is labelled as something
    # the data cannot tell, apart from the fall itself, and names both steps in the recorded
    # injury-crash series.
    step = components._fmt_pct(f.step_all, 0)
    assert f"rose {step} from {f.step_year - 1} to {f.step_year}" in section
    assert f"{f.urban_from}–{f.urban_to}" in section
    split = "**Not established.** How that fall divides between fewer crashes and less deadly ones."
    assert f"between {f.split_first} and {f.split_last}. - {split}" in section
    # Without personal mobility and other vehicles, admissions per tonne are within ordinary
    # variation of the base year but still above their own falling trend: both readings, as on
    # the page, so the subset is not read as explaining the excess.
    without, trend = f.without, f.without_trend
    assert without.ratio_low_yty < 1 < without.ratio_to_base and trend.ratio_to_trend_low > 1
    assert f"are {components._fmt_pct(without.ratio_to_base - 1, 1)} above {f.base_year}" in section
    assert f"{components._fmt_pct(trend.ratio_to_trend - 1, 0)} above their own trend" in section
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


def test_the_document_does_not_depend_on_the_process() -> None:
    # Another interpreter with another string-hash seed iterates sets of strings in another order,
    # so a document that depended on that order would differ from this process's.
    seed = "2" if os.environ.get("PYTHONHASHSEED") == "1" else "1"
    path = os.pathsep.join(filter(None, [str(PROJECT_ROOT / "src"), os.environ.get("PYTHONPATH")]))
    script = "import sys; from dgt_stats import findings; sys.stdout.write(findings.render())"
    rendered = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": path, "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout
    assert rendered == findings.render()


def test_every_link_in_the_document_resolves() -> None:
    """A link to a document beside it must find the file, and a link to the site the page and the
    section it names. The coding breaks are cited where they are listed, on the methodology page."""

    def page_and_anchor(link: str) -> tuple[str, str]:
        page, _, anchor = link.removeprefix(findings.SITE_URL).strip("/").partition("#")
        return (PROJECT_ROOT / "site" / (page or "index.html")).read_text(encoding="utf-8"), anchor

    text = findings.render()
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert links
    for link in links:
        if link.startswith(findings.SITE_URL):
            html, anchor = page_and_anchor(link)
            assert not anchor or f'id="{anchor}"' in html, link
        else:
            assert (findings.DOCUMENT.parent / link).is_file(), link
    cited = re.search(r"\]\(([^)\s]+)\)\s+lists\s+the\s+coding\s+breaks", text)
    assert cited and cited.group(1).startswith(findings.SITE_URL)
    html, anchor = page_and_anchor(cited.group(1))
    heading = re.search(rf'<h[2-4] id="{anchor}">([^<]*)<', html)
    assert heading and heading.group(1).lower().startswith("coding breaks"), cited.group(1)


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


def test_the_drivers_section_reads_every_age_group_by_one_rule() -> None:
    # Per kilometre, the direction holds at 18-29 alone; at 30-44 and 75 and over every
    # alternative lies above 1, but the lowest is within its own profile's sampling error of 1, so
    # the lead and the Weak claim say it is only suggested and why, and the Moderate claim names
    # 18-29 alone. 65-74's Not established claim rests on the same split as 75 and over.
    from dgt_stats.site import drivers

    f = drivers._facts()
    assert f.robust == ["18-29"] and f.suggested == ["30-44", "75+"]
    flat = " ".join(findings.render().split())
    section = flat[flat.index("## 5. ") : flat.index("## 6. ")]
    assert (
        "at 30–44 and 75 and over it is only suggested, the lowest alternative being within its "
        "own sampling error of 1." in section
    )
    moderate = section[section.index("**Moderate.**") : section.index("**Weak.**")]
    weak = section[section.index("**Weak.**") : section.index("**Not established.**")]
    assert "30–44" not in moderate and "modestly" not in section
    assert "car drivers aged 30–44" in weak and "75 and over" in weak
    assert "the lowest alternative is within its own sampling error of 1" in weak
    assert "times on the same split" in section[section.index("**Not established.**") :]
