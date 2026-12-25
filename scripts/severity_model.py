"""Fit the Catalan severity model, evaluate it and run its tests on held-out crashes.

Usage:
    python scripts/severity_model.py

Reads the Catalan feature table written by ``scripts/microdata.py features`` and writes
``reports/tables/sev_*.csv``. The nested choices refit the model a few hundred times, which takes
about three to four minutes in CI.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dgt_stats import metrics, severity_model, severity_tests  # noqa: E402
from dgt_stats.paths import TABLES_DIR  # noqa: E402

log = logging.getLogger("severity_model")


def write(frame: pd.DataFrame, name: str) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES_DIR / f"{name}.csv", index=False, float_format="%.10g")
    log.info("%s: %d rows", name, len(frame))


def _subsets(rolling: pd.DataFrame) -> dict[str, pd.Series]:
    """The pooled years, each year, each zone, Barcelona city, each province, and each zone of
    each province."""
    urban = rolling.zone == "urban"
    first, last = severity_model.ROLLING_TEST_YEARS[0], severity_model.ROLLING_TEST_YEARS[-1]
    subsets = {f"{first}-{last}": rolling.year > 0}
    subsets |= {str(year): rolling.year == year for year in severity_model.ROLLING_TEST_YEARS}
    subsets |= {f"zone: {zone}": rolling.zone == zone for zone in severity_model.ZONES}
    subsets["Barcelona city, urban streets"] = urban & rolling.barcelona_city
    subsets["urban streets outside Barcelona city"] = urban & ~rolling.barcelona_city
    subsets["urban streets in the province of Barcelona outside the city"] = (
        urban & (rolling.province == "Barcelona") & ~rolling.barcelona_city
    )
    subsets |= {
        f"province: {province}": rolling.province == province
        for province in severity_model.PROVINCES
    }
    subsets |= {
        f"province and zone: {province}|{zone}": (rolling.province == province)
        & (rolling.zone == zone)
        for province in severity_model.PROVINCES
        for zone in severity_model.ZONES
    }
    return subsets


def _scores(rolling: pd.DataFrame, estimators: list[str]) -> pd.DataFrame:
    rows = []
    for subset, mask in _subsets(rolling).items():
        part = rolling[mask]
        y = part.fatal.to_numpy()
        low, high = metrics.wilson(y.sum(), len(y))
        for name in estimators:
            rows.append(
                {"subset": subset, "estimator": name}
                | metrics.scores(y, part[name].to_numpy())
                | {"observed_low": low, "observed_high": high}
            )
    return pd.DataFrame(rows)


def _comparison(rolling: pd.DataFrame, estimators: list[str]) -> pd.DataFrame:
    """Each estimator's scores and their difference from the model's, with paired bootstrap
    intervals: every estimator over the test years, and the two tables in each zone, where the
    crashes may be too few to tell a table from the model."""
    subsets = _subsets(rolling)
    compared = {next(iter(subsets)): estimators}
    tables_too = ["model", "road_x_crash_table", "road_x_crash_x_heavy_table"]
    compared |= {f"zone: {zone}": tables_too for zone in severity_model.ZONES}
    tables = []
    for subset, names in compared.items():
        part = rolling[subsets[subset]]
        table = metrics.bootstrap_intervals(
            part.fatal.to_numpy(),
            {name: part[name].to_numpy() for name in names},
            reference="model",
        )
        table.insert(0, "subset", subset)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def _population(rec: severity_model.Records) -> pd.DataFrame:
    """The crashes the model describes against all the file's crashes: the excluded roads are
    those whose owner network is not named, and they change the fatal share. Every row covers
    all provinces and years, except the interurban rows by province and period, which show how
    the left-out crashes move each province's interurban fatal share."""
    everything = severity_model.load_all()
    roads = severity_model.road_of(everything)
    fatal = everything.fatal.to_numpy().astype(int)
    zone = roads.map({key: zone for key, (_, zone) in severity_model.ROADS.items()})
    zone = zone.fillna("interurban").to_numpy()
    province = everything.demarcation.astype(str).to_numpy()
    year = everything.year.astype(int).to_numpy()
    groups = {
        "fitted (named owner network or not a conventional road)": ~roads.isin(
            severity_model.EXCLUDED_ROADS
        ).to_numpy(),
        "excluded: owner recorded as other": (roads == "conventional_owner_other").to_numpy(),
        "excluded: owner blank": (roads == "conventional_owner_blank").to_numpy(),
        "excluded: both": roads.isin(severity_model.EXCLUDED_ROADS).to_numpy(),
        "all crashes in the file": np.ones(len(roads), dtype=bool),
    }
    interurban = zone == "interurban"
    # The years before the rolling test and the test years, between which the crashes left out
    # for their owner field became far commoner.
    first_test = severity_model.ROLLING_TEST_YEARS[0]
    periods = {
        f"{year.min()}-{first_test - 1}": year < first_test,
        f"{first_test}-{year.max()}": year >= first_test,
    }
    every = np.ones(len(roads), dtype=bool)
    scopes = [
        [("all zones", "all", "all", every), ("interurban roads", "all", "all", interurban)],
        [
            ("interurban roads", name, period, interurban & (province == name) & within)
            for name in severity_model.PROVINCES
            for period, within in periods.items()
        ],
    ]
    rows = []
    for part in scopes:
        for label, mask in groups.items():
            for scope, name, period, scoped in part:
                selected = mask & scoped
                n, k = int(selected.sum()), int(fatal[selected].sum())
                low, high = metrics.wilson(k, n)
                rows.append(
                    {
                        "population": label,
                        "zone": scope,
                        "province": name,
                        "period": period,
                        "crashes": n,
                        "fatal": k,
                        "fatal_share": k / n if n else np.nan,
                        "fatal_share_low": low,
                        "fatal_share_high": high,
                    }
                )
    out = pd.DataFrame(rows)
    fitted = out[out.population.str.startswith("fitted") & (out.province == "all")]
    assert int(fitted[fitted.zone == "all zones"].crashes.iloc[0]) == len(rec.y)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start = time.time()
    rec = severity_model.records()
    nested = severity_model.nested_rolling(rec)
    final, final_grid = severity_model.final_choice(rec)
    choices = pd.concat(
        [
            nested.choices,
            pd.DataFrame([severity_model.choice_row(final, final_grid, "published model")]),
        ],
        ignore_index=True,
    )
    write(choices, "sev_choices")

    rolling = nested.predictions
    estimators = ["model", "boosted_trees", "road_x_crash_table", "road_x_crash_x_heavy_table"]
    # Scored beside the others but not compared with them: the model chosen without the option of
    # province intercepts, a check on an option set after earlier results had been seen.
    write(_scores(rolling, [*estimators, "model_without_province_option"]), "sev_rolling_scores")
    # The same yearly fits scored on the crashes left out for their owner field as well, under
    # each rule for placing them on a network.
    left_out = nested.left_out
    with_left_out = [
        _scores(
            pd.concat(
                [rolling, left_out[left_out.network == network].drop(columns="network")],
                ignore_index=True,
            ),
            ["model"],
        ).assign(network=network)
        for network in severity_model.LEFT_OUT_NETWORKS
    ]
    with_left_out = pd.concat(with_left_out, ignore_index=True)
    write(with_left_out[["network", *with_left_out.columns[:-1]]], "sev_left_out_scores")
    write(_comparison(rolling, estimators), "sev_comparison")
    y = rolling.fatal.to_numpy()
    calibration = []
    for name in estimators:
        table = metrics.calibration_groups(y, rolling[name].to_numpy())
        table.insert(0, "estimator", name)
        calibration.append(table)
    write(pd.concat(calibration, ignore_index=True), "sev_calibration")
    write(severity_model.geography(rec), "sev_geography")
    write(_population(rec), "sev_population")
    write(severity_tests.held_out_tests(rec, nested), "sev_tests")

    fitted, x = severity_model.final_fit(final, rec)
    draws = severity_model.bootstrap_draws(x, rec.y, final.c, fitted.columns)
    covariance = np.cov(draws, rowvar=False)
    contrasts = pd.concat(
        [
            severity_model.scenario_contrasts(fitted, covariance, base, rec.scenarios).assign(
                base=label
            )
            for label, base in (
                ("interurban", severity_model.REFERENCE_SCENARIO),
                ("urban", severity_model.URBAN_REFERENCE),
            )
        ],
        ignore_index=True,
    )
    # A heavy vehicle involved against none, averaged over every fitted crash as recorded and over
    # those on each kind of road.
    averages = severity_model.average_contrasts(fitted, covariance, rec)
    write(pd.concat([contrasts, averages], ignore_index=True), "sev_contrasts")
    # What was recorded of the crashes nearest the reference and each worked example.
    estimates = severity_model.expit(x @ fitted.coef)
    write(severity_model.nearest_crashes(rec, estimates), "sev_nearest_crashes")
    # How often the worked examples' intervals hold the model's own values.
    write(severity_model.interval_coverage(rec, fitted), "sev_interval_coverage")
    write(severity_model.additivity(final, rec), "sev_additivity")
    best = final_grid[final_grid.best_for_specification].set_index("specification").c
    other = next(s for s in severity_model.SPECIFICATIONS if s != final.specification)
    write(severity_model.sensitivity(final, float(best[other]), rec), "sev_sensitivity")
    write(severity_model.stability(final, rec), "sev_stability")
    # The file codes motorways and dual carriageways as such almost only in 2013-2015: the road
    # levels by year, and the contrasts refitted with one coding for every year.
    write(severity_model.road_levels(rec), "sev_road_levels")
    write(severity_model.road_coding_check(final), "sev_road_coding")
    # The surface and the lighting, which it codes unreliably, and the values read as a reference
    # level because the field was not specified.
    write(severity_model.condition_coding(), "sev_condition_coding")
    write(severity_model.unspecified_values(rec), "sev_unspecified")
    coefficients = pd.DataFrame(
        {
            "column": fitted.columns,
            "group": [severity_model.column_group(col) for col in fitted.columns],
            "coefficient": fitted.coef,
            "bootstrap_se": np.sqrt(np.diag(covariance)),
        }
    )
    write(coefficients, "sev_coefficients")
    log.info("done in %.1f s", time.time() - start)


if __name__ == "__main__":
    main()
