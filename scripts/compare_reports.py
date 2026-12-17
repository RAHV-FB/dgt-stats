"""Check that the result tables and figures just rebuilt match the committed ones.

On one machine the pipeline reproduces every file byte for byte. Across machines the last digits
of some results move: the fitted models, the survey's distance model and its bootstraps run on
numerical libraries whose kernels depend on the processor (by up to 4 parts in 10,000 between two
CI machines so far). A rebuilt table or caption file therefore counts as reproduced when its text,
with the numbers set aside, is identical to the committed copy; every whole number (a count, a
year, a code) that is whole in both copies is identical; and every other number is within one part
in a thousand (``RELATIVE``) or ``ABSOLUTE``.

A figure counts as reproduced when it prints exactly the same text (labels, numbers, titles,
legends and the embedded font), draws the same elements in the same order with the same styles,
and places every one of them within ``POINTS`` of the committed copy. Across machines a figure's
coordinates move in their last digits, and so do the ids matplotlib hashes from them, so ids are
compared by their order of appearance. A file that is new, missing or different beyond that fails.

With ``--rebuilt-after FILE`` the check also fails for every tracked generated file under
``reports/`` (suffix ``.csv``, ``.svg`` or ``.json``; not ``README.md`` or ``.gitkeep``) whose
modification time is older than FILE's: such a file is committed but was not rewritten by the
pipeline, so the comparison above would pass on the committed copy alone. Touch FILE before the
pipeline starts.

Usage (in a git checkout, after the pipeline has rebuilt ``reports/``):
    python scripts/compare_reports.py [--rebuilt-after FILE]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
REPORTS = "reports"
RELATIVE = 1e-3
ABSOLUTE = 1e-6
# A point is 1/72 inch. Between machines a drawing moves by about a millionth of a point; moving
# every decimal of every table by 4 parts in 10,000 moves one by a third of a point at most.
POINTS = 1.0
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
# A count, a year or a code, written with or without a zero fraction ("2016", "2016.0").
WHOLE = re.compile(r"-?\d+(?:\.0+)?")
# The attributes that place what a figure draws. Every other attribute must match exactly.
GEOMETRY = frozenset({"d", "x", "y", "width", "height", "viewBox", "transform", "points"})
# A reference to an id in a style or a clip path; a link refers to one as "#id".
REFERENCE = re.compile(r"url\(#([^)]+)\)")
GENERATED_SUFFIXES = (".csv", ".svg", ".json")

Drawing = tuple[list[tuple[str, tuple[tuple[str, str], ...], str, str]], list[float]]


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, encoding="utf-8", check=True
    ).stdout


def _close(a: str, b: str) -> bool:
    if a == b:
        return True
    if WHOLE.fullmatch(a) and WHOLE.fullmatch(b):
        return False
    x, y = float(a), float(b)
    return abs(x - y) <= max(RELATIVE * max(abs(x), abs(y)), ABSOLUTE)


def _drawing(svg: str) -> Drawing:
    """A figure as the elements it draws, in document order, and the numbers that place them.

    Each element gives its tag, its attributes, its text and its tail. Ids, and the references to
    them, are renamed by their order of first appearance; the numbers of the placing attributes
    are replaced by ``#`` and returned, in order, as the second item.
    """
    names: dict[str, str] = {}

    def name(old: str) -> str:
        return names.setdefault(old, f"#{len(names)}")

    elements, numbers = [], []
    for element in ElementTree.fromstring(svg.encode("utf-8")).iter():
        attributes = []
        for key, value in element.attrib.items():
            if key == "id":
                value = name(value)
            elif key.endswith("href") and value.startswith("#"):
                value = name(value[1:])
            else:
                value = REFERENCE.sub(lambda match: f"url({name(match[1])})", value)
            if key in GEOMETRY:
                numbers += [float(number) for number in NUMBER.findall(value)]
                value = NUMBER.sub("#", value)
            attributes.append((key, value))
        elements.append((element.tag, tuple(attributes), element.text or "", element.tail or ""))
    return elements, numbers


def same_figure(committed: str, rebuilt: str) -> bool:
    if committed == rebuilt:
        return True
    try:
        (old, old_numbers), (new, new_numbers) = _drawing(committed), _drawing(rebuilt)
    except ElementTree.ParseError:
        return False
    return (
        old == new
        and len(old_numbers) == len(new_numbers)
        and all(abs(a - b) <= POINTS for a, b in zip(old_numbers, new_numbers, strict=True))
    )


def same_file(committed: str, rebuilt: str, figure: bool) -> bool:
    if committed == rebuilt:
        return True
    if figure:
        return same_figure(committed, rebuilt)
    if NUMBER.sub("#", committed) != NUMBER.sub("#", rebuilt):
        return False
    old, new = NUMBER.findall(committed), NUMBER.findall(rebuilt)
    return len(old) == len(new) and all(_close(a, b) for a, b in zip(old, new, strict=True))


def not_rebuilt(paths: set[str], marker: Path, root: Path = ROOT) -> list[str]:
    """The generated files among ``paths`` last modified before ``marker`` was."""
    started = marker.stat().st_mtime_ns
    return sorted(
        path
        for path in paths
        if path.endswith(GENERATED_SUFFIXES) and (root / path).stat().st_mtime_ns < started
    )


def compare(root: Path = ROOT, rebuilt_after: Path | None = None) -> tuple[int, list[str]]:
    """The number of files under ``reports/`` compared in the checkout at ``root``, and every
    problem found against its last commit."""
    tracked = set(_git(root, "ls-files", REPORTS).split())
    present = {
        str(path.relative_to(root)) for path in (root / REPORTS).rglob("*") if path.is_file()
    }
    problems = [f"rebuilt but not committed: {path}" for path in sorted(present - tracked)]
    problems += [f"committed but no longer built: {path}" for path in sorted(tracked - present)]
    for path in sorted(tracked & present):
        rebuilt = (root / path).read_text("utf-8")
        if not same_file(_git(root, "show", f"HEAD:{path}"), rebuilt, path.endswith(".svg")):
            problems.append(f"differs beyond tolerance: {path}")
    if rebuilt_after is not None:
        stale = not_rebuilt(tracked & present, rebuilt_after, root)
        problems += [f"committed but not rebuilt: {path}" for path in stale]
    return len(tracked & present), problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--rebuilt-after",
        type=Path,
        metavar="FILE",
        help="fail for every generated file under reports/ last modified before FILE",
    )
    args = parser.parse_args(argv)
    compared, problems = compare(ROOT, args.rebuilt_after)
    for problem in problems:
        print(problem)
    print(f"{compared} files compared, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
