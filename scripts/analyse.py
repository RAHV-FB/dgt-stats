"""Produce the national result tables and every figure.

Usage:
    python scripts/analyse.py tables     # the national result tables (about a minute)
    python scripts/analyse.py figures    # reports/figures/*.svg and captions.json (under a minute)
    python scripts/analyse.py all

``tables`` needs the staging and processed layers (``scripts/ingest.py``,
``scripts/build_tables.py``). ``figures`` draws the national charts from the same layers and reads
the tables written by ``scripts/ingest.py`` (``missingness_by_year``), ``scripts/model.py``,
``scripts/microdata.py analyse``, ``scripts/severity_model.py`` and ``scripts/exposure_risk.py``,
so it runs after them.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

# One BLAS thread, set before numpy loads: the thread count sets the order in which the libraries
# add numbers up, and with it the last digits of a fit. With one thread a machine rebuilds every
# table byte for byte; scripts/compare_reports.py says what still differs between processors.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from dgt_stats import figures, summaries  # noqa: E402
from dgt_stats.paths import TABLES_DIR  # noqa: E402

log = logging.getLogger("analyse")


def run_tables(registry: dict | None = None) -> dict[str, pd.DataFrame]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    frames = {}
    for name, builder in (summaries.SUMMARIES if registry is None else registry).items():
        frame = builder()
        target = TABLES_DIR / f"{name}.csv"
        # Ten significant digits: enough for every number the pages print, and stable across
        # library versions, which differ in the last bits of the fitted coefficients.
        frame.to_csv(target, index=False, float_format="%.10g")
        frames[name] = frame
        log.info("table %-28s %6d rows -> %s", name, len(frame), target.name)
    return frames


def run_figures(frames: dict[str, pd.DataFrame] | None = None) -> None:
    captions = figures.build_all(frames=frames)
    for name in captions:
        log.info("figure %s.svg", name)
    log.info("wrote %d figures and captions.json", len(captions))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=("tables", "figures", "all"))
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    started = time.perf_counter()
    frames = None
    if args.step in ("tables", "all"):
        frames = run_tables()
    if args.step in ("figures", "all"):
        run_figures(frames)
    log.info("done in %.1f s", time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
