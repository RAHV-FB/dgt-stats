"""Fit the crash-severity models and write their result tables.

Usage:
    python scripts/model.py    # reports/tables/q3_*.csv (about four to five minutes in CI)

The site build never refits: scripts/analyse.py and scripts/build_site.py read these tables.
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

from dgt_stats import features, models  # noqa: E402
from dgt_stats.paths import TABLES_DIR  # noqa: E402

log = logging.getLogger("model")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    started = time.perf_counter()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    crashes = features.model_crashes(features.read_crashes(features.RECORDING_COLUMNS))
    log.info(
        "left out: %s Catalan crashes recorded with placeholders for their circumstances",
        f"{crashes.attrs['placeholder_records']:,}",
    )
    frame = features.model_frame(crashes)
    log.info("model frame: %s crashes, %d predictors", f"{len(frame):,}", len(features.PREDICTORS))
    log.info(
        "junction flag read the other way round in %s",
        features.province_years(frame.attrs["junction_inverted"]) or "no province-year",
    )
    # The period refits split at the junction break and the holdout scores the years from it
    # (models.HOLDOUT_YEARS): the break must be the records' own first year with an inverted flag.
    inverted_from = min((year for _, year in frame.attrs["junction_inverted"]), default=None)
    if inverted_from != models.JUNCTION_RECODING_YEAR or min(models.HOLDOUT_YEARS) != inverted_from:
        raise SystemExit(
            f"the junction flag is first inverted in {inverted_from}, not in "
            f"models.JUNCTION_RECODING_YEAR ({models.JUNCTION_RECODING_YEAR}), or the holdout "
            f"does not start there ({models.HOLDOUT_YEARS})"
        )
    log.info(
        "holdout: fitted on %d-%d, scored on %d-%d",
        min(features.MICRODATA_YEARS),
        min(models.HOLDOUT_YEARS) - 1,
        min(models.HOLDOUT_YEARS),
        max(models.HOLDOUT_YEARS),
    )
    log.info(
        "road type 14 read as an urban street for %s street crashes in %s",
        f"{frame.attrs['streets_recoded_crashes']:,}",
        features.province_years(frame.attrs["streets_recoded"]) or "no province-year",
    )
    log.info(
        "zone read as interurban road for %s crashes on Barcelona's rondes coded urban roads",
        f"{frame.attrs['rondes_recoded_crashes']:,}",
    )
    log.info(
        "not read in the Catalan records: %s (%s crashes)",
        ", ".join(frame.attrs["not_read"]),
        f"{int(frame.province.isin(features.CATALAN_PROVINCES).sum()):,}",
    )
    log.info(
        "not read in Barcelona city's records: %s (%s crashes)",
        ", ".join(frame.attrs["city_not_read"]),
        f"{frame.attrs['city_not_read_crashes']:,}",
    )
    log.info(
        "crash type 9 read as a fall in the Catalan records: %s crashes",
        f"{frame.attrs['falls_recoded_crashes']:,}",
    )
    log.info(
        "vehicle count not read where the records count the pedestrians struck in it: %s crashes "
        "in %s",
        f"{frame.attrs['vehicles_not_read_crashes']:,}",
        features.province_years(frame.attrs["vehicles_not_read"]) or "no province-year",
    )
    log.info(
        "read as recorded, and refitted without: %s crashes of the cities and years whose junction "
        "flag has fallen, %s at hour 0 where it stands for no hour",
        f"{int(frame[features.LOW_JUNCTION].sum()):,}",
        f"{int(frame[features.HOUR_FILLED].sum()):,}",
    )
    city_years = features.city_year_recording_table(crashes)
    log.info(
        "not read in the city-years that fill them in according to the outcome: %s",
        ", ".join(
            f"{name} ({count:,} crashes)"
            for name, count in frame.attrs["city_years_not_read"].items()
        )
        or "none",
    )
    log.info(
        "city-year rule: %d fields of cells tested (Holm), %d left unread",
        int(features.cell_tested(city_years).sum()),
        int(city_years.not_read.sum()),
    )
    # The same crashes with the city-years' fields read as recorded, for comparison only: the
    # holdout's ranking and every odds ratio are refitted on it.
    recorded = features.model_frame(crashes, city_years=False)

    fits: dict[str, models.Fit] = {}
    # The same models with zone and road type as one factor, from which every location is read.
    location_fits: dict[str, models.Fit] = {}
    coefficients, calibrations, summaries, periods, locations = [], [], [], [], []
    for outcome in features.OUTCOMES:
        fit = models.fit_severity(frame, outcome, name="the full model")
        fits[outcome] = fit
        log.info("%s: fitted on %s crashes, %s events", outcome, f"{fit.n:,}", f"{fit.events:,}")
        log.info(
            "%s: no interval, for crashes with the outcome in fewer than %d provinces or fewer "
            "than %d effective degrees of freedom: %s",
            outcome,
            models.MIN_EVENT_PROVINCES,
            models.MIN_EFFECTIVE_DF,
            ", ".join(fit.without_interval) or "no level",
        )
        coefficients.append(models.coefficient_table(frame, fit))
        located, location_fits[outcome] = models.fit_locations(
            frame, outcome, name="the full model"
        )
        locations.append(models.location_contrasts(located, location_fits[outcome], terms=fit))
        log.info(
            "%s: zone and road type as one factor, %d locations",
            outcome,
            len(locations[-1]),
        )
        period = models.period_refits(frame, outcome)
        periods.append(period)
        moved = period[(period.period == "from") & (period.p_value_change < 0.05)]
        log.info(
            "%s: %d of %d terms change between the periods at 5%% (both scopes)",
            outcome,
            len(moved),
            int((period.period == "from").sum()),
        )
        calibration, summary = models.holdout_check(frame, outcome, city_years_read=recorded)
        calibrations.append(calibration)
        summaries.append(summary)
        log.info(
            "%s: holdout AUC %.3f (city-years read %.3f), Brier %.4f",
            outcome,
            summary.auc.iloc[0],
            summary.auc_city_years_read.iloc[0],
            summary.brier.iloc[0],
        )

    adverse = pd.concat(
        [models.adverse_conditions(frame, outcome) for outcome in features.OUTCOMES],
        ignore_index=True,
    )
    log.info("adverse conditions: %d variant estimates", len(adverse))
    strata_parts, ratio_parts, one_vehicle_parts = [], [], []
    for outcome in features.OUTCOMES:
        stratum_fits = {models.ALL_ZONES: fits[outcome]}
        strata_parts.append(models.zone_strata(frame, outcome, stratum_fits))
        ratio_parts.append(models.level_ratios(stratum_fits))
        one_vehicle_parts.append(models.one_vehicle_types(frame, stratum_fits))
    strata = pd.concat(strata_parts, ignore_index=True)
    level_ratios = pd.concat(ratio_parts, ignore_index=True)
    one_vehicle = pd.concat(one_vehicle_parts, ignore_index=True)
    log.info("zone strata: urban streets and interurban roads fitted apart")
    city_year_fits = models.city_year_sensitivity(crashes, frame, fits, recorded)
    log.info("city-years: refitted with their unread fields read as recorded")
    location_specifications = models.location_sensitivity(crashes, frame, location_fits)
    log.info("locations: %d specifications", location_specifications.specification.nunique())
    regime = models.recording_regime(frame)
    regime_fits, regime_locations = models.regime_refits(frame, fits, location_fits=location_fits)
    # The two codings of single cities, for the odds ratios alone.
    city_fits, _ = models.regime_refits(frame, fits, models.CITY_REGIMES, location_fits={})
    regime_fits = pd.concat([regime_fits, city_fits], ignore_index=True)
    log.info(
        "recording regimes: refitted without %s", ", ".join([*models.REGIMES, *models.CITY_REGIMES])
    )
    junction = models.junction_sensitivity(crashes)
    log.info("junction: %d treatments refitted", junction.treatment.nunique())

    outputs = {
        "q3_model_coefficients": pd.concat(coefficients, ignore_index=True),
        "q3_calibration": pd.concat(calibrations, ignore_index=True),
        "q3_holdout_summary": pd.concat(summaries, ignore_index=True),
        "q3_period_refits": pd.concat(periods, ignore_index=True),
        "q3_location_contrasts": pd.concat(locations, ignore_index=True),
        "q3_location_sensitivity": location_specifications,
        "q3_zone_strata": strata,
        "q3_level_ratios": level_ratios,
        "q3_one_vehicle_types": one_vehicle,
        "q3_profiles": models.profiles(frame, fits),
        "q3_adverse_conditions": adverse,
        "q3_outcome_recording": features.outcome_recording_table(crashes),
        "q3_crash_type_recording": features.crash_type_recording_table(crashes),
        "q3_city_year_recording": city_years,
        "q3_city_year_sensitivity": city_year_fits,
        "q3_city_junction_hour": features.city_coding_table(crashes),
        "q3_recording_regime": regime,
        "q3_regime_sensitivity": regime_fits,
        "q3_regime_locations": regime_locations,
        "q3_junction_coding": features.junction_coding_table(crashes),
        "q3_road_coding": features.road_coding_table(crashes),
        "q3_junction_sensitivity": junction,
    }
    for name, table in outputs.items():
        target = TABLES_DIR / f"{name}.csv"
        models.label_outcomes(table).to_csv(target, index=False, float_format="%.6g")
        log.info("table %-24s %5d rows -> %s", name, len(table), target.name)
    log.info("done in %.1f s", time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
