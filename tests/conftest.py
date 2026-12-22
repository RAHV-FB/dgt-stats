"""What a skipped test means when the data are required, and the guard tests' shared fixture.

Many tests read the raw files, the data layers (``data/staging``, ``data/processed``,
``data/features``) or the result tables, and skip when these are missing, so that the suite also
runs in a fresh checkout. In CI the pipeline builds all of them before the tests run, so a skip
there means that a file the tests expect is no longer written, not that it has not been built yet.
With ``REQUIRE_DATA`` set, as the CI checks job sets it, every such skip fails instead.

The browser tests are left out: they skip in a job without a browser, and ``REQUIRE_BROWSER`` turns
their skips into failures where a browser is expected.

``mutate`` changes a result table in memory, for the tests that a page, a tool or a document stops
the build, or follows the table, when the table no longer supports what it says.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import pandas as pd

REQUIRE_DATA = bool(os.environ.get("REQUIRE_DATA"))
BROWSER_MODULES = frozenset({"test_site_browser.py", "test_tools_browser.py"})


def _required(path: Path) -> bool:
    return REQUIRE_DATA and path.name not in BROWSER_MODULES


def _reason(report: pytest.TestReport | pytest.CollectReport) -> str:
    """The message a skip was given."""
    if isinstance(report.longrepr, tuple):
        return str(report.longrepr[-1])
    return str(report.longrepr)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.skipped and not hasattr(report, "wasxfail") and _required(item.path):
        report.outcome = "failed"
        report.longrepr = f"REQUIRE_DATA is set, but the test skipped: {_reason(report)}"
    return report


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(
    collector: pytest.Collector,
) -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    report = yield
    if report.skipped and _required(collector.path):
        report.outcome = "failed"
        report.longrepr = f"REQUIRE_DATA is set, but the module skipped: {_reason(report)}"
    return report


@pytest.fixture
def mutate(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[str, Callable[[pd.DataFrame], pd.DataFrame]], None]:
    """``mutate(name, change)``: from now on in this test, every reader of ``name.csv`` gets
    ``change`` applied to a copy of the table. No file is written."""
    import pandas as pd

    original = pd.read_csv
    changes: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {}

    def read_csv(path: object, *args: object, **kwargs: object) -> pd.DataFrame:
        frame = original(path, *args, **kwargs)
        name = Path(path).stem if isinstance(path, (str, Path)) else ""
        return changes[name](frame.copy()) if name in changes else frame

    monkeypatch.setattr(pd, "read_csv", read_csv)
    return changes.__setitem__
