"""The EMEF working-day mobility survey: ingestion and car-driving exposure.

Usage:
    python scripts/emef.py build      # data/processed/emef_{persons,trips}.parquet, after every
                                     # check passes (an export: the estimates read the raw files)
    python scripts/emef.py exposure   # emef_exposure_contemporary, emef_sensitivity, the 65+
                                     # employment benchmark and the distance bands against the
                                     # distances themselves (emef_band_validation)
    python scripts/emef.py all

Every estimate runs the harmonisation checks of ``ingest.validate`` first and stops if one fails.
The checks themselves, the published figures of the 2024 and 2025 summaries, the distance
report's benchmarks and the duration-only distance check are asserted by ``tests/test_emef.py``
and write no tables. ``all`` takes under a minute.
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

from dgt_stats.emef import exposure, ingest  # noqa: E402
from dgt_stats.paths import TABLES_DIR  # noqa: E402

log = logging.getLogger("emef")


def write(frame: pd.DataFrame, name: str) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES_DIR / f"{name}.csv", index=False, float_format="%.10g")
    log.info("%s: %d rows", name, len(frame))


def run_build() -> None:
    people, trips = ingest.build()
    log.info("persons %d, trips %d", len(people), len(trips))


def run_exposure() -> None:
    write(exposure.contemporary(), "emef_exposure_contemporary")
    write(exposure.sensitivity(), "emef_sensitivity")
    write(exposure.employment_benchmark(), "emef_employment_benchmark")
    write(exposure.band_validation(), "emef_band_validation")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=("build", "exposure", "all"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start = time.time()
    if args.step in ("build", "all"):
        run_build()
    if args.step in ("exposure", "all"):
        run_exposure()
    log.info("done in %.1f s", time.time() - start)


if __name__ == "__main__":
    main()
