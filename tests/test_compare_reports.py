"""scripts/compare_reports.py, the check CI runs on every table and figure it has rebuilt.

It must pass what moves between machines (the last digits of fitted results, the last digits of
a figure's coordinates and the ids matplotlib hashes from them) and fail any other change: a
relabelled year, a changed count, a count turned into a fraction, a series moved, rescaled or
dropped.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import os
import random
import re
import subprocess
from pathlib import Path

import pytest

from dgt_stats.paths import FIGURES_DIR, PROJECT_ROOT, REPORTS_DIR

_spec = importlib.util.spec_from_file_location(
    "compare_reports", PROJECT_ROOT / "scripts" / "compare_reports.py"
)
compare_reports = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_reports)
same_file = compare_reports.same_file

FIGURES = sorted(FIGURES_DIR.rglob("*.svg"))
TEXT_REPORTS = sorted(path for path in REPORTS_DIR.rglob("*") if path.suffix in (".csv", ".json"))
DECIMAL = re.compile(r"-?\d+\.\d+(?:e[-+]?\d+)?|-?\d+e[-+]?\d+")
HASHED_ID = re.compile(r"\b([a-z]+)([0-9a-f]{10})\b")
LINKS = re.compile(r'\b(id|clip-path|xlink:href)="([^"]*)"')
PLACING = re.compile(r' (d|x|y|transform)="([^"]*)"')
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# The first drawn path held in an axes' clip box: a series, a bar or a grid line.
CLIPPED_PATH = re.compile(r'<path d="([^"]+)" clip-path="[^"]+"[^>]*/>')


def _as_on_another_machine(svg: str) -> str:
    """The figure with every hashed id renamed and every coordinate moved by a millionth of a
    point, which is how a figure drawn on another machine differs."""

    def rehash(value: str) -> str:
        if value.startswith("data:"):
            return value
        return HASHED_ID.sub(lambda m: m[1] + m[2][::-1], value)

    def jitter(value: str) -> str:
        return NUMBER.sub(lambda m: f"{float(m[0]) + 1e-6:.6f}", value)

    svg = LINKS.sub(lambda m: f'{m[1]}="{rehash(m[2])}"', svg)
    return PLACING.sub(lambda m: f' {m[1]}="{jitter(m[2])}"', svg)


def _move_vertically(path_data: str, points: float) -> str:
    """Path data with every vertex moved down by ``points``."""
    return re.sub(
        r"(-?\d+(?:\.\d+)?) (-?\d+(?:\.\d+)?)",
        lambda m: f"{m[1]} {float(m[2]) + points}",
        path_data,
    )


# ----------------------------------------------------------------------------- tables


@pytest.mark.parametrize(
    ("committed", "rebuilt"),
    [
        # The last digits of a survey estimate, as they moved between two CI machines.
        ("years,share\n2022-2024,2.427233714\n", "years,share\n2022-2024,2.427273366\n"),
        # A move of 4 parts in 10,000, seen between two CI machines while the survey's distance
        # model stopped short of its optimum.
        ("x\n-0.03205548717\n", "x\n-0.03206821908\n"),
        # An interval end at zero, written as rounding noise on one machine.
        ("events,low\n0,1.38778e-17\n", "events,low\n0,0\n"),
        ("events,low\n0,0\n", "events,low\n0,1.38778e-17\n"),
        ("events,low\n0,1.38778e-17\n", "events,low\n0,-2.77556e-17\n"),
        # A sum of fractions that is whole on one machine and a hair short of it on another.
        ("r\n1806.0\n", "r\n1805.9999999999998\n"),
        # A fitted car-kilometre total, written with two decimals that come out as zeros on one
        # machine: its column holds fractions, so the whole number is compared like them.
        ("car_km\n20855244.71\n32016864.17\n", "car_km\n20855879\n32017215.47\n"),
        ("car_km\n20855879\n32016864.17\n", "car_km\n20855244.71\n32017215.47\n"),
    ],
)
def test_a_table_passes_with_the_drift_between_machines(committed: str, rebuilt: str) -> None:
    assert same_file(committed, rebuilt, ".csv")


@pytest.mark.parametrize(
    ("committed", "rebuilt"),
    [
        ("year,deaths\n2023,1145\n", "year,deaths\n2024,1145\n"),  # a year relabelled
        ("year,deaths\n2022,1145\n", "year,deaths\n2024,1145\n"),  # by two years
        ("year,deaths\n2023,1145\n", "year,deaths\n2023,1146\n"),  # a count by one
        ("crashes\n101077\n", "crashes\n101178\n"),  # a count by 0.1%
        ("year,crashes\n2016.0,102362.0\n", "year,crashes\n2016.0,102412.0\n"),  # stored as floats
        # A count, a float-stored count or a year turned into a nearby fraction.
        ("year,deaths\n2023,1145\n", "year,deaths\n2023,1145.4\n"),
        ("crashes\n102362.0\n", "crashes\n102362.5\n"),
        ("year,deaths\n2023,1145\n", "year,deaths\n2023.4,1145\n"),
        # The same in a column of counts next to a column of fractions, in a label and in a note.
        ("km,deaths\n9.07,1145\n12,1150\n", "km,deaths\n9.07,1145\n12,1150.4\n"),
        ("period,km\n2016-2023,9.07\n", "period,km\n2016.4-2023,9.07\n"),
        ("km,note\n9.07,from 1145\n", "km,note\n9.07,from 1145.4\n"),
        ("period,deaths\n2016-2023,3\n", "period,deaths\n2016-2024,3\n"),  # a period's last year
        ("odds_ratio\n0.498126\n", "odds_ratio\n0.499126\n"),  # a decimal by 0.2%
        ("log_odds\n0.5\n", "log_odds\n-0.5\n"),  # a sign
        ("label\nall roads\n", "label\nall streets\n"),  # the text
        ("year,deaths\n2023,1145\n", "year,deaths\n2023,1145\n2024,1150\n"),  # a row added
    ],
)
def test_a_table_fails_with_any_other_change(committed: str, rebuilt: str) -> None:
    assert not same_file(committed, rebuilt, ".csv")


@pytest.mark.parametrize("path", TEXT_REPORTS, ids=lambda path: path.name)
def test_every_committed_table_passes_drift_and_fails_a_changed_count(path: Path) -> None:
    committed = path.read_text("utf-8")
    draw = random.Random(path.name).uniform

    def drift(match: re.Match[str]) -> str:
        if compare_reports.WHOLE.fullmatch(match[0]):
            return match[0]
        return "%.10g" % (float(match[0]) * (1 + draw(-4e-4, 4e-4)))

    assert same_file(committed, DECIMAL.sub(drift, committed), path.suffix)
    count = re.search(r"(?<=[,\n])\d{4,}(?=[,\n])", committed)
    if count is not None:
        changed = committed[: count.start()] + str(int(count[0]) + 1) + committed[count.end() :]
        assert not same_file(committed, changed, path.suffix)
    # The first whole number of four digits or more that no fraction stands beside in its column.
    numbers = list(compare_reports.NUMBER.finditer(committed))
    if path.suffix == ".csv":
        fractions = compare_reports._columns_with_fractions(committed)
    else:
        fractions = [False] * len(numbers)
    whole = next(
        (n for n, f in zip(numbers, fractions) if not f and re.fullmatch(r"\d{4,}", n[0])), None
    )
    if whole is not None:
        fraction = committed[: whole.end()] + ".4" + committed[whole.end() :]
        assert not same_file(committed, fraction, path.suffix)


def _with_cell(table: str, row: int, column: str, value: str) -> str:
    """The table with one cell replaced; the header and that row must hold no quoted comma."""
    lines = table.split("\n")
    cells = lines[row].split(",")
    cells[lines[0].split(",").index(column)] = value
    lines[row] = ",".join(cells)
    return "\n".join(lines)


def test_a_fitted_total_written_whole_passes_and_a_count_turned_into_a_fraction_fails() -> None:
    """The survey's car-kilometre totals move by tens to hundreds of kilometres between machines
    (run 709 of the CI) and are written with two or three decimals, which come out as zeros about
    once in a hundred or a thousand. Their column holds fractions, so a total written whole on one
    machine passes. The survey's respondent counts, beside them, may not become fractions."""
    committed = (REPORTS_DIR / "tables" / "emef_exposure_contemporary.csv").read_text("utf-8")
    first = next(csv.DictReader(io.StringIO(committed)))
    car_km = first["car_km"]
    written_whole = str(round(float(car_km) * (1 + 3e-5)))
    assert not compare_reports.WHOLE.fullmatch(car_km)
    moved = _with_cell(committed, 1, "car_km", written_whole)
    assert moved != committed
    assert same_file(committed, moved, ".csv")
    assert same_file(moved, committed, ".csv")
    respondents = _with_cell(committed, 1, "respondents", first["respondents"] + ".4")
    assert respondents != committed
    assert not same_file(committed, respondents, ".csv")


def test_a_number_belongs_to_its_column_only_when_it_fills_its_cell() -> None:
    table = "years,km_16-29,deaths\n2022-2024,9.07,1145\n2023,12,1150\n"
    # 16, -29 (header); 2022, -2024 (a label), 9.07, 1145; 2023, 12, 1150.
    assert compare_reports._columns_with_fractions(table) == [
        *[False] * 4,
        *[True, False],
        *[False, True, False],
    ]


@pytest.mark.parametrize(
    "path", [path for path in TEXT_REPORTS if path.suffix == ".csv"], ids=lambda path: path.name
)
def test_every_committed_table_places_its_numbers_in_cells(path: Path) -> None:
    """Otherwise the check would judge every number on its own, as in a file that is no table."""
    committed = path.read_text("utf-8")
    placed = [
        number
        for row in csv.reader(io.StringIO(committed))
        for cell in row
        for number in compare_reports.NUMBER.findall(cell)
    ]
    assert placed == compare_reports.NUMBER.findall(committed)


# ----------------------------------------------------------------------------- figures


@pytest.mark.parametrize("path", FIGURES, ids=lambda path: path.relative_to(FIGURES_DIR).as_posix())
def test_every_committed_figure_passes_drift_and_fails_a_moved_or_dropped_drawing(
    path: Path,
) -> None:
    committed = path.read_text("utf-8")
    assert same_file(committed, _as_on_another_machine(committed), ".svg")
    drawn = CLIPPED_PATH.search(committed)
    assert drawn is not None
    within = committed.replace(drawn[1], _move_vertically(drawn[1], 0.5), 1)
    assert same_file(committed, within, ".svg")
    moved = committed.replace(drawn[1], _move_vertically(drawn[1], 3), 1)
    assert not same_file(committed, moved, ".svg")
    dropped = committed.replace(drawn[0], "", 1)
    assert not same_file(committed, dropped, ".svg")


def test_a_figure_fails_with_its_series_halved_or_its_markers_moved() -> None:
    committed = (FIGURES_DIR / "m1_season_profile.svg").read_text("utf-8")
    halved = re.sub(
        r' d="([^"]+)"',
        lambda m: ' d="' + NUMBER.sub(lambda n: f"{float(n[0]) / 2:.6f}", m[1]) + '"',
        committed,
    )
    assert not same_file(committed, halved, ".svg")
    markers = re.sub(
        r'(<use xlink:href="#[^"]+" x="[^"]+" y=")([^"]+)"',
        lambda m: f'{m[1]}{float(m[2]) * 0.3:.6f}"',
        committed,
    )
    assert markers != committed
    assert not same_file(committed, markers, ".svg")


def test_a_figure_fails_with_a_changed_style_or_label() -> None:
    committed = (FIGURES_DIR / "m1_season_profile.svg").read_text("utf-8")
    recoloured = committed.replace("stroke: #1a8eab", "stroke: #7d7d78", 1)
    assert recoloured != committed
    assert not same_file(committed, recoloured, ".svg")
    relabelled = committed.replace(">J</text>", ">j</text>", 1)
    assert relabelled != committed
    assert not same_file(committed, relabelled, ".svg")


# ----------------------------------------------------------------------------- the whole check


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.org", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


FIGURE = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M 0 0 L 10 {y}"/><text>J</text></svg>'


def test_the_check_reports_new_missing_changed_and_stale_files(tmp_path: Path) -> None:
    tables, figures = tmp_path / "reports" / "tables", tmp_path / "reports" / "figures"
    tables.mkdir(parents=True)
    figures.mkdir(parents=True)
    for name in ("kept", "changed", "stale", "deleted"):
        (tables / f"{name}.csv").write_text("year,deaths\n2023,1145\n", "utf-8")
    (tables / "fitted.csv").write_text("year,share\n2023,2.427233714\n", "utf-8")
    for name in ("redrawn", "moved"):
        (figures / f"{name}.svg").write_text(FIGURE.format(y=10), "utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "tables")
    marker = tmp_path / "pipeline-start"
    marker.touch()
    start = marker.stat().st_mtime_ns
    (tables / "kept.csv").write_text("year,deaths\n2023,1145\n", "utf-8")
    (tables / "changed.csv").write_text("year,deaths\n2024,1145\n", "utf-8")
    (tables / "new.csv").write_text("year,deaths\n2023,1145\n", "utf-8")
    (tables / "fitted.csv").write_text("year,share\n2023,2.427273366\n", "utf-8")
    (figures / "redrawn.svg").write_text(FIGURE.format(y=10.5), "utf-8")
    (figures / "moved.svg").write_text(FIGURE.format(y=13), "utf-8")
    (tables / "deleted.csv").unlink()
    rebuilt = [tables / f"{name}.csv" for name in ("kept", "changed", "new", "fitted")]
    for path in [*rebuilt, figures / "redrawn.svg", figures / "moved.svg"]:
        os.utime(path, ns=(start + 10**9, start + 10**9))
    os.utime(tables / "stale.csv", ns=(start - 10**9, start - 10**9))

    compared, problems, notes = compare_reports.compare(tmp_path, marker)

    assert compared == 6
    assert problems == [
        "rebuilt but not committed: reports/tables/new.csv",
        "committed but no longer built: reports/tables/deleted.csv",
        "differs beyond tolerance: reports/figures/moved.svg (largest move 3 pt)",
        "differs beyond tolerance: reports/tables/changed.csv (2023 is now 2024)",
        "committed but not rebuilt: reports/tables/stale.csv",
    ]
    assert notes == [
        "within tolerance: reports/figures/redrawn.svg (largest move 0.5 pt)",
        "within tolerance: reports/tables/fitted.csv (largest relative move 1.6e-05)",
    ]


@pytest.mark.parametrize(
    ("committed", "rebuilt", "suffix", "difference"),
    [
        ("year,deaths\n2023,1145\n", "year,deaths\n2023,1145.4\n", ".csv", "1145 is now 1145.4"),
        ("label\nall roads\n", "label\nall streets\n", ".csv", "line 2 reads differently"),
        ("year\n2023\n", "year\n2023\n2024\n", ".csv", "line 3 reads differently"),
        ("year\n2023", "year\n2023\n", ".csv", "2 lines, now 3"),
        ("x\n0,1.38778e-17\n", "x\n0,0\n", ".csv", "largest relative move 0"),
        (
            FIGURE.format(y=10),
            FIGURE.format(y=10).replace(">J<", ">j<"),
            ".svg",
            "element 3, <text>, differs in its text",
        ),
        (
            FIGURE.format(y=10),
            FIGURE.format(y=10).replace("<path", '<path fill="red"'),
            ".svg",
            "element 2, <path>, differs in its attributes",
        ),
        (
            FIGURE.format(y=10),
            FIGURE.format(y=10).replace("<text>J</text>", ""),
            ".svg",
            "3 elements drawn, now 2",
        ),
        (FIGURE.format(y=10), FIGURE.format(y=10)[:-6], ".svg", "not readable as SVG"),
    ],
)
def test_a_problem_names_the_first_difference(
    committed: str, rebuilt: str, suffix: str, difference: str
) -> None:
    assert compare_reports.difference(committed, rebuilt, suffix).startswith(difference)
