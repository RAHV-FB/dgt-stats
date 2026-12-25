"""Change result tables in memory and see what the build says: the guard tests' helpers.

A case is a section (the function that reads a page's facts, or writes a part of a page or of
``docs/FINDINGS.md``), the changes to the tables it reads, and the claim that then no longer
holds. :func:`why_stopped` applies the changes through the ``mutate`` fixture, which every reader
of a table sees and which writes no file, and returns the message the build stops with.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import pandas as pd
import pytest

#: A table's name and what changes in it.
TableChange = tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]
#: A section, the changes to its tables, and the claim that fails.
Case = tuple[Callable[[], object], list[TableChange], str]


def last(column: pd.Series) -> pd.Series:
    """The rows that hold a column's highest value: the last year, the top tenth."""
    return column == column.max()


def set_rows(table: str, rows: dict[str, object], column: str, value: object) -> TableChange:
    """``column`` takes ``value`` in the rows of ``table`` that hold the given values, each a value
    or a test of the column; ``value`` may be computed from those rows."""

    def change(frame: pd.DataFrame) -> pd.DataFrame:
        chosen = pd.Series(True, index=frame.index)
        for name, wanted in rows.items():
            chosen &= wanted(frame[name]) if callable(wanted) else frame[name].eq(wanted)
        assert chosen.any(), f"no row of {table} holds {rows}"
        frame.loc[chosen, column] = value(frame[chosen]) if callable(value) else value
        return frame

    return table, change


def why_stopped(mutate: Callable, section: Callable[[], object], changes: list[TableChange]) -> str:
    """What the build says when it reads or writes ``section`` from the changed tables."""
    by_table: dict[str, list[Callable[[pd.DataFrame], pd.DataFrame]]] = {}
    for table, change in changes:
        by_table.setdefault(table, []).append(change)
    for table, several in by_table.items():
        mutate(
            table,
            lambda frame, several=several: functools.reduce(
                lambda changed, change: change(changed), several, frame
            ),
        )
    with pytest.raises(ValueError, match="no longer") as stopped:
        section()
    return str(stopped.value)


def names(cases: list[Case]) -> list[str]:
    """A readable identifier for each case: the module, the function and the claim's start."""
    return [
        f"{section.__module__.split('.')[-1]}.{section.__name__.strip('_')}: {claim[:60]}"
        for section, _, claim in cases
    ]
