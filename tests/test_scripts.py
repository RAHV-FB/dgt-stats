"""The scripts' command lines: ``--help`` prints a script's usage and starts no work, and an
argument a script does not take, or a directory without the files it reads, stops it at once."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from dgt_stats.paths import PROJECT_ROOT

SCRIPTS = PROJECT_ROOT / "scripts"
NAMES = sorted(path.stem for path in SCRIPTS.glob("*.py"))


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch):
    """Load a script by name. Loading one sets environment variables and the import path; both
    are put back after the test."""

    def _load(name: str) -> ModuleType:
        monkeypatch.setattr(os, "environ", os.environ.copy())
        monkeypatch.setattr(sys, "path", sys.path.copy())
        spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return _load


@pytest.mark.parametrize("name", NAMES)
def test_help_prints_the_usage_as_the_script_states_it(name: str, load, capsys) -> None:
    script = load(name)
    with pytest.raises(SystemExit) as stop:
        script.main(["--help"])
    assert stop.value.code == 0
    printed = capsys.readouterr().out
    assert printed.startswith("usage: ")
    # The docstring keeps its lines, so each command of its usage is printed on its own line.
    commands = [line for line in script.__doc__.splitlines() if "python scripts/" in line]
    assert commands
    assert set(commands) <= set(printed.splitlines())


@pytest.mark.parametrize("name", NAMES)
def test_an_argument_a_script_does_not_take_stops_it(name: str, load, capsys) -> None:
    with pytest.raises(SystemExit) as stop:
        load(name).main(["--no-such-option"])
    assert stop.value.code == 2
    assert "error: " in capsys.readouterr().err


def test_the_madrid_survey_extracts_need_both_workbooks(load, tmp_path: Path, capsys) -> None:
    fetch_edm = load("fetch_edm")
    (tmp_path / "EDM2018INDIVIDUOS.xlsx").write_bytes(b"")
    with pytest.raises(SystemExit) as stop:
        fetch_edm.main(["--from-dir", str(tmp_path)])
    assert stop.value.code == 2
    message = capsys.readouterr().err
    assert "EDM2018VIAJES.xlsx" in message and "EDM2018INDIVIDUOS.xlsx" not in message


def test_the_madrid_survey_extracts_are_kept_when_a_workbook_cannot_be_read(
    load, tmp_path: Path
) -> None:
    fetch_edm = load("fetch_edm")
    target = tmp_path / "kept"
    for name in fetch_edm.ITEMS:
        (tmp_path / name).write_bytes(b"not a workbook")
    with pytest.raises(ValueError):
        fetch_edm.extract(tmp_path, target)
    assert not target.exists()


def test_the_font_subsets_need_every_source_font(load, tmp_path: Path, capsys) -> None:
    build_fonts = load("build_fonts")
    (tmp_path / "STIXTwoText[wght].ttf").write_bytes(b"")
    with pytest.raises(SystemExit) as stop:
        build_fonts.main([str(tmp_path)])
    assert stop.value.code == 2
    message = capsys.readouterr().err
    assert "NunitoSans[YTLC,opsz,wdth,wght].ttf" in message
    assert "NunitoSans-Italic[YTLC,opsz,wdth,wght].ttf" in message
    assert "STIXTwoText" not in message
