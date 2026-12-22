"""pyproject.toml declares every package the code imports, and the lock files pin them.

CI installs ``requirements.lock``, and its browser job ``requirements-browser.lock``, the same
packages with Playwright added. ``uv pip compile`` writes both from pyproject.toml (the command is
at the top of each file) and names pyproject.toml as the reason for each package it declares, so a
lock file left behind by a change to pyproject.toml shows.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

import pytest

from dgt_stats.paths import PROJECT_ROOT

LOCKS = {"requirements.lock": ("dev",), "requirements-browser.lock": ("dev", "browser")}


def _name(requirement: str) -> str:
    """The package a requirement names, as the lock files write it."""
    return re.sub(r"[-_.]+", "-", re.match(r"[\w.-]+", requirement)[0]).lower()


def _declared(*extras: str) -> set[str]:
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    groups = [project["dependencies"], *(project["optional-dependencies"][e] for e in extras)]
    return {_name(requirement) for group in groups for requirement in group}


def _locked(lock: str) -> dict[str, tuple[str, str]]:
    """Each package a lock file pins: its version, and the rest of its entry."""
    text = (PROJECT_ROOT / lock).read_text("utf-8")
    entries = re.findall(r"^([\w.-]+)==(\S+)(.*(?:\n[ ].*)*)", text, flags=re.M)
    return {name: (version, rest) for name, version, rest in entries}


@pytest.mark.parametrize("lock", LOCKS)
def test_a_lock_file_pins_and_hashes_what_pyproject_declares(lock: str) -> None:
    locked = _locked(lock)
    asked_for = {name for name, (_, rest) in locked.items() if "dgt-stats (pyproject.toml)" in rest}
    assert asked_for == _declared(*LOCKS[lock])
    assert all("--hash=sha256:" in rest for _, rest in locked.values())


def test_the_browser_job_installs_the_locked_versions() -> None:
    base, browser = _locked("requirements.lock"), _locked("requirements-browser.lock")
    assert {name: browser[name][0] for name in base} == {name: base[name][0] for name in base}
    assert _declared("browser") - _declared() == {"playwright"} <= set(browser) - set(base)


def _imported() -> dict[str, Path]:
    """Each package that is neither the standard library's nor this repository's and is imported
    by a file of the repository, with one such file."""
    files = [path for folder in ("src", "scripts", "tests") for path in _python_files(folder)]
    own = {"dgt_stats", *(path.stem for path in files)}
    found: dict[str, Path] = {}
    for path in files:
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top not in own and top not in sys.stdlib_module_names:
                    found.setdefault(top, path)
    return found


def _python_files(folder: str) -> list[Path]:
    return sorted((PROJECT_ROOT / folder).rglob("*.py"))


def test_every_package_the_code_imports_is_declared() -> None:
    distributions = packages_distributions()
    declared = _declared("dev", "browser")
    imported = _imported()
    assert {"fontTools", "pandas", "sklearn"} <= set(imported)
    for module, path in imported.items():
        # A package that is not installed, as Playwright is not outside the browser job, is taken
        # to have its module's name.
        packages = {_name(package) for package in distributions.get(module, [module])}
        assert packages & declared, f"{path.relative_to(PROJECT_ROOT)} imports {module}"
