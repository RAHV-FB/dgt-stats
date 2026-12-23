"""Crash involvement per kilometre driven, by driver age.

Usage:
    python scripts/exposure_risk.py barcelona   # the working-day comparison in Barcelona city
    python scripts/exposure_risk.py national    # Spain: shares, rates, 65-74/75+, coverage, ranges
    python scripts/exposure_risk.py all

Reads the EMEF raw files through ``dgt_stats.emef``, which runs the survey's checks first and stops
if one fails, and needs the Barcelona crash layer (``scripts/microdata.py``) and the DGT table
layer (``scripts/ingest.py``). Writes ``reports/tables/risk_*.csv``; ``all`` takes about a minute.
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

from dgt_stats.exposure_risk import barcelona, coverage, national, ranges  # noqa: E402
from dgt_stats.paths import TABLES_DIR  # noqa: E402

log = logging.getLogger("exposure_risk")


# The youngest group pairs drivers aged 18-29 with the kilometres of residents aged 16-29, of whom
# those aged 16 and 17 drive no car; tables of drivers and rates name it by its drivers.
DRIVER_LABELS = {"16-29": "18-29"}


def write(frame: pd.DataFrame, name: str) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    labels = DRIVER_LABELS
    for column in frame.columns:
        if frame[column].dtype == object or pd.api.types.is_string_dtype(frame[column]):
            frame[column] = frame[column].replace(labels)
    frame.to_csv(TABLES_DIR / f"{name}.csv", index=False, float_format="%.10g")
    log.info("%s: %d rows", name, len(frame))


def run_barcelona() -> None:
    write(barcelona.rates(), "risk_barcelona_rates")
    write(barcelona.latest_survey_rates(), "risk_barcelona_latest_survey")


def run_national() -> None:
    write(national.shares(), "risk_national_shares")
    rates = national.rates()
    write(rates, "risk_national_rates")
    numerator = national.drivers_involved()
    numerator["unknown_share"] = numerator.attrs["unknown_share"]
    numerator["public_service_drivers_left_out"] = numerator.attrs[
        "public_service_drivers_left_out"
    ]
    write(numerator, "risk_national_numerator")
    write(national.fled_drivers(), "risk_fled_drivers")
    write(national.young_licence_prevalence(), "risk_licence_18_29")
    write(national.severity_and_licences(), "risk_severity_and_licences")
    older_split = national.older_split()
    write(older_split, "risk_older_split")
    write(national.older_per_licence_holder(), "risk_older_per_licence_holder")
    sex = national.sex_per_km()
    write(sex, "risk_sex_per_km")
    write(national.sex_per_km_by_age(), "risk_sex_per_km_by_age")
    write(coverage.components(), "risk_coverage")
    write(ranges.ranges(rates, older_split, sex), "risk_national_ranges")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=("barcelona", "national", "all"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start = time.time()
    if args.step in ("barcelona", "all"):
        run_barcelona()
    if args.step in ("national", "all"):
        run_national()
    log.info("done in %.1f s", time.time() - start)


if __name__ == "__main__":
    main()
