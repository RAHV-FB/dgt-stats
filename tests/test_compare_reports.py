"""scripts/compare_reports.py, the check CI runs on every table and figure it has rebuilt.

It must pass what moves between machines (the last digits of fitted results, the last digits of
a figure's coordinates and the ids matplotlib hashes from them) and fail any other change: a
relabelled year, a changed count, a series moved, rescaled or dropped.
"""

from __future__ import annotations

import importlib.util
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
        # The largest move seen between two CI machines: 4 parts in 10,000.
        ("x\n-0.03205548717\n", "x\n-0.03206821908\n"),
        # An interval end at zero, written as rounding noise on one machine.
        ("events,low\n0,1.38778e-17\n", "events,low\n0,0\n"),
        ("events,low\n0,1.38778e-17\n", "events,low\n0,-2.77556e-17\n"),
    ],
)
def test_a_table_passes_with_the_drift_between_machines(committed: str, rebuilt: str) -> None:
    assert same_file(committed, rebuilt, figure=False)


@pytest.mark.parametrize(
    ("committed", "rebuilt"),
    [
        ("year,deaths\n2023,1145\n", "year,deaths\n2024,1145\n"),  # a year relabelled
        ("year,deaths\n2022,1145\n", "year,deaths\n2024,1145\n"),  # by two years
        ("year,deaths\n2023,1145\n", "year,deaths\n2023,1146\n"),  # a count by one
        ("crashes\n101077\n", "crashes\n101178\n"),  # a count by 0.1%
        ("year,crashes\n2016.0,102362.0\n", "year,crashes\n2016.0,102412.0\n"),  # stored as floats
        ("period,deaths\n2016-2023,3\n", "period,deaths\n2016-2024,3\n"),  # a period's last year
        ("odds_ratio\n0.498126\n", "odds_ratio\n0.499126\n"),  # a decimal by 0.2%
        ("log_odds\n0.5\n", "log_odds\n-0.5\n"),  # a sign
        ("label\nall roads\n", "label\nall streets\n"),  # the text
        ("year,deaths\n2023,1145\n", "year,deaths\n2023,1145\n2024,1150\n"),  # a row added
    ],
)
def test_a_table_fails_with_any_other_change(committed: str, rebuilt: str) -> None:
    assert not same_file(committed, rebuilt, figure=False)


@pytest.mark.parametrize("path", TEXT_REPORTS, ids=lambda path: path.name)
def test_every_committed_table_passes_drift_and_fails_a_changed_count(path: Path) -> None:
    committed = path.read_text("utf-8")
    draw = random.Random(path.name).uniform

    def drift(match: re.Match[str]) -> str:
        if compare_reports.WHOLE.fullmatch(match[0]):
            return match[0]
        return "%.10g" % (float(match[0]) * (1 + draw(-4e-4, 4e-4)))

    assert same_file(committed, DECIMAL.sub(drift, committed), figure=False)
    count = re.search(r"(?<=[,\n])\d{4,}(?=[,\n])", committed)
    if count is not None:
        changed = committed[: count.start()] + str(int(count[0]) + 1) + committed[count.end() :]
        assert not same_file(committed, changed, figure=False)


# ----------------------------------------------------------------------------- figures


@pytest.mark.parametrize("path", FIGURES, ids=lambda path: path.relative_to(FIGURES_DIR).as_posix())
def test_every_committed_figure_passes_drift_and_fails_a_moved_or_dropped_drawing(
    path: Path,
) -> None:
    committed = path.read_text("utf-8")
    assert same_file(committed, _as_on_another_machine(committed), figure=True)
    drawn = CLIPPED_PATH.search(committed)
    assert drawn is not None
    within = committed.replace(drawn[1], _move_vertically(drawn[1], 0.5), 1)
    assert same_file(committed, within, figure=True)
    moved = committed.replace(drawn[1], _move_vertically(drawn[1], 3), 1)
    assert not same_file(committed, moved, figure=True)
    dropped = committed.replace(drawn[0], "", 1)
    assert not same_file(committed, dropped, figure=True)


def test_a_figure_fails_with_its_series_halved_or_its_markers_moved() -> None:
    committed = (FIGURES_DIR / "m1_season_profile.svg").read_text("utf-8")
    halved = re.sub(
        r' d="([^"]+)"',
        lambda m: ' d="' + NUMBER.sub(lambda n: f"{float(n[0]) / 2:.6f}", m[1]) + '"',
        committed,
    )
    assert not same_file(committed, halved, figure=True)
    markers = re.sub(
        r'(<use xlink:href="#[^"]+" x="[^"]+" y=")([^"]+)"',
        lambda m: f'{m[1]}{float(m[2]) * 0.3:.6f}"',
        committed,
    )
    assert markers != committed
    assert not same_file(committed, markers, figure=True)


def test_a_figure_fails_with_a_changed_style_or_label() -> None:
    committed = (FIGURES_DIR / "m1_season_profile.svg").read_text("utf-8")
    recoloured = committed.replace("stroke: #1a8eab", "stroke: #7d7d78", 1)
    assert recoloured != committed
    assert not same_file(committed, recoloured, figure=True)
    relabelled = committed.replace(">J</text>", ">j</text>", 1)
    assert relabelled != committed
    assert not same_file(committed, relabelled, figure=True)


# ----------------------------------------------------------------------------- the whole check


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.org", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def test_the_check_reports_new_missing_changed_and_stale_files(tmp_path: Path) -> None:
    tables = tmp_path / "reports" / "tables"
    tables.mkdir(parents=True)
    for name in ("kept", "changed", "stale", "deleted"):
        (tables / f"{name}.csv").write_text("year,deaths\n2023,1145\n", "utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "tables")
    marker = tmp_path / "pipeline-start"
    marker.touch()
    start = marker.stat().st_mtime_ns
    (tables / "kept.csv").write_text("year,deaths\n2023,1145\n", "utf-8")
    (tables / "changed.csv").write_text("year,deaths\n2024,1145\n", "utf-8")
    (tables / "new.csv").write_text("year,deaths\n2023,1145\n", "utf-8")
    (tables / "deleted.csv").unlink()
    for name in ("kept", "changed", "new"):
        os.utime(tables / f"{name}.csv", ns=(start + 10**9, start + 10**9))
    os.utime(tables / "stale.csv", ns=(start - 10**9, start - 10**9))

    compared, problems = compare_reports.compare(tmp_path, marker)

    assert compared == 3
    assert problems == [
        "rebuilt but not committed: reports/tables/new.csv",
        "committed but no longer built: reports/tables/deleted.csv",
        "differs beyond tolerance: reports/tables/changed.csv",
        "committed but not rebuilt: reports/tables/stale.csv",
    ]
