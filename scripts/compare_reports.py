"""Check that the result tables and figures just rebuilt match the committed ones.

On one machine the pipeline reproduces every file byte for byte. On another processor the last
digits of a few results move, because OpenBLAS and numpy have other kernels for it, which add
numbers up in another order. Rebuilt with their kernels for AVX2 in place of the ones for AVX-512,
no number of a table moved by more than ``ABSOLUTE``, and no coordinate of a figure by as much as a
thousandth of a point. The limits below are wider. They were set while the survey's distance model
stopped short of its optimum, at a point that moved by up to one part in a thousand between two CI
machines. A rebuilt table or caption file counts as reproduced when its text, with the numbers set
aside, is identical to the committed copy, and when each number passes:

- a number written whole in both copies (a count, a year, a code) is identical;
- a number written whole in one copy only is within ``ABSOLUTE`` of the other, so a count cannot
  turn into a fraction, while rounding noise at zero (0 against 1.4e-17) passes;
- every other number is within one part in a thousand (``RELATIVE``) or ``ABSOLUTE``.

One exception: in a table, a number that fills its cell and is written whole in one copy only is
compared like the other numbers when another cell of its column holds a fraction in the committed
copy. Such a column holds fitted or averaged values, and one of them can be written whole on one
machine only because it rounded to a whole number at the digits written (``%.10g`` writes a
car-kilometre total of 20 million with two decimals, which come out as zeros about once in a
hundred). A number inside a cell with other text (a label such as "2016-2023", a note) is judged
on its own.

A figure counts as reproduced when it prints exactly the same text (labels, numbers, titles,
legends and the embedded font), draws the same elements in the same order with the same styles,
and places every one of them within ``POINTS`` of the committed copy. Across machines a figure's
coordinates can move in their last digits, and with them the ids matplotlib hashes from them, so
ids are compared by their order of appearance. A file that is new, missing or different beyond
that fails.

With ``--rebuilt-after FILE`` the check also fails for every tracked generated file under
``reports/`` (suffix ``.csv``, ``.svg`` or ``.json``; not ``README.md`` or ``.gitkeep``) whose
modification time is older than FILE's: such a file is committed but was not rewritten by the
pipeline, so the comparison above would pass on the committed copy alone. Touch FILE before the
pipeline starts.

Every problem names the first difference found. Every file rebuilt within tolerance but not byte
for byte is listed too, with its largest move, so the log records how far the machine moved it.

Usage (in a git checkout, after the pipeline has rebuilt ``reports/``):
    python scripts/compare_reports.py [--rebuilt-after FILE]
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
REPORTS = "reports"
RELATIVE = 1e-3
ABSOLUTE = 1e-6
# A point is 1/72 inch. Drawn from tables with every decimal moved by ``RELATIVE``, up or down at
# random, the figures move by up to 0.9 points and print the same text. (One does not: it orders its
# rows by ratios of counts, which no processor moves.)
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


def _close(a: str, b: str, column_has_fractions: bool = False) -> bool:
    """Whether a committed number ``a`` and its rebuilt copy ``b`` agree, by the rules above."""
    if a == b:
        return True
    whole_a, whole_b = WHOLE.fullmatch(a), WHOLE.fullmatch(b)
    if whole_a and whole_b:
        return False
    x, y = float(a), float(b)
    if (whole_a or whole_b) and not column_has_fractions:
        return abs(x - y) <= ABSOLUTE
    return abs(x - y) <= max(RELATIVE * max(abs(x), abs(y)), ABSOLUTE)


def _columns_with_fractions(table: str) -> list[bool]:
    """For each number in a CSV table, in order, whether it fills a cell of a column in which
    some other cell of the committed table holds a fraction.

    Only a cell that is a single number belongs to its column; a number inside a cell with other
    text (a label such as "2016-2023", a note, a column name) is judged on its own, and so is the
    header row. If the numbers cannot be placed in cells, every one is judged on its own.
    """
    placed = [
        ((row_number > 0 and NUMBER.fullmatch(cell) is not None, column), number)
        for row_number, row in enumerate(csv.reader(io.StringIO(table)))
        for column, cell in enumerate(row)
        for number in NUMBER.findall(cell)
    ]
    numbers = NUMBER.findall(table)
    if [number for _, number in placed] != numbers:
        return [False] * len(numbers)
    with_fractions = {
        column for (own_cell, column), number in placed if own_cell and not WHOLE.fullmatch(number)
    }
    return [own_cell and column in with_fractions for (own_cell, column), _ in placed]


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


def same_file(committed: str, rebuilt: str, suffix: str) -> bool:
    """Whether a rebuilt file reproduces the committed one; ``suffix`` is the file's (".svg")."""
    if committed == rebuilt:
        return True
    if suffix == ".svg":
        return same_figure(committed, rebuilt)
    if NUMBER.sub("#", committed) != NUMBER.sub("#", rebuilt):
        return False
    old, new = NUMBER.findall(committed), NUMBER.findall(rebuilt)
    if len(old) != len(new):
        return False
    fractions = _columns_with_fractions(committed) if suffix == ".csv" else [False] * len(old)
    return all(_close(a, b, f) for a, b, f in zip(old, new, fractions, strict=True))


def difference(committed: str, rebuilt: str, suffix: str) -> str:
    """How a rebuilt file that is not byte-identical differs from the committed one: the first
    difference the check fails it on, or else the largest move of a number or a coordinate."""
    if suffix == ".svg":
        try:
            (old, old_numbers), (new, new_numbers) = _drawing(committed), _drawing(rebuilt)
        except ElementTree.ParseError as error:
            return f"not readable as SVG: {error}"
        for index, (a, b) in enumerate(zip(old, new), start=1):
            if a != b:
                part = "tag" if a[0] != b[0] else "attributes" if a[1] != b[1] else "text"
                return f"element {index}, <{a[0].rsplit('}', 1)[-1]}>, differs in its {part}"
        if len(old) != len(new):
            return f"{len(old)} elements drawn, now {len(new)}"
        moves = [abs(a - b) for a, b in zip(old_numbers, new_numbers, strict=True)]
        return f"largest move {max(moves, default=0.0):.2g} pt"
    old_lines, new_lines = committed.split("\n"), rebuilt.split("\n")
    for line, (a, b) in enumerate(zip(old_lines, new_lines), start=1):
        if NUMBER.sub("#", a) != NUMBER.sub("#", b):
            return f"line {line} reads differently"
    if len(old_lines) != len(new_lines):
        return f"{len(old_lines)} lines, now {len(new_lines)}"
    old, new = NUMBER.findall(committed), NUMBER.findall(rebuilt)
    fractions = _columns_with_fractions(committed) if suffix == ".csv" else [False] * len(old)
    largest = 0.0
    for a, b, column_has_fractions in zip(old, new, fractions, strict=True):
        if not _close(a, b, column_has_fractions):
            return f"{a} is now {b}"
        x, y = float(a), float(b)
        if abs(x - y) > ABSOLUTE:
            largest = max(largest, abs(x - y) / max(abs(x), abs(y)))
    return f"largest relative move {largest:.2g}"


def not_rebuilt(paths: set[str], marker: Path, root: Path = ROOT) -> list[str]:
    """The generated files among ``paths`` last modified before ``marker`` was."""
    started = marker.stat().st_mtime_ns
    return sorted(
        path
        for path in paths
        if path.endswith(GENERATED_SUFFIXES) and (root / path).stat().st_mtime_ns < started
    )


def compare(
    root: Path = ROOT, rebuilt_after: Path | None = None
) -> tuple[int, list[str], list[str]]:
    """The number of files under ``reports/`` compared in the checkout at ``root``; every problem
    found against its last commit; and, for every file rebuilt within tolerance but not byte for
    byte, a note of its largest move, which records how far the machine moved the results."""
    tracked = set(_git(root, "ls-files", REPORTS).split())
    present = {
        str(path.relative_to(root)) for path in (root / REPORTS).rglob("*") if path.is_file()
    }
    problems = [f"rebuilt but not committed: {path}" for path in sorted(present - tracked)]
    problems += [f"committed but no longer built: {path}" for path in sorted(tracked - present)]
    notes = []
    for path in sorted(tracked & present):
        committed, rebuilt = _git(root, "show", f"HEAD:{path}"), (root / path).read_text("utf-8")
        if committed == rebuilt:
            continue
        how = difference(committed, rebuilt, Path(path).suffix)
        if same_file(committed, rebuilt, Path(path).suffix):
            notes.append(f"within tolerance: {path} ({how})")
        else:
            problems.append(f"differs beyond tolerance: {path} ({how})")
    if rebuilt_after is not None:
        stale = not_rebuilt(tracked & present, rebuilt_after, root)
        problems += [f"committed but not rebuilt: {path}" for path in stale]
    return len(tracked & present), problems, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--rebuilt-after",
        type=Path,
        metavar="FILE",
        help="fail for every generated file under reports/ last modified before FILE",
    )
    args = parser.parse_args(argv)
    compared, problems, notes = compare(ROOT, args.rebuilt_after)
    for line in notes + problems:
        print(line)
    print(f"{compared} files compared, {len(notes)} within tolerance, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
