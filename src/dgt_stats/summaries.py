"""Result tables for the site, and the registry that names them.

``SUMMARIES`` is the whole published set: the context series, the driver tables by sex
(``driver_risk``), the per-kilometre vehicle rates (``vehicles``), the interrupted time
series (``policy``) and the speed-status shares (``speed``). The severity models are written
separately by ``scripts/model.py`` and read back with :func:`read_model_table`.

Every function returns a tidy ``pandas.DataFrame`` built from the staging or processed layers. The
column names are stable because the site and the tests key on them.
"""

from __future__ import annotations

from functools import cache

import pandas as pd

from dgt_stats import (
    crash_cells,
    driver_risk,
    factors,
    features,
    labels,
    policy,
    risk_trends,
    road_class,
    seasonality,
    speed,
    vehicles,
)
from dgt_stats.paths import DGT_PROCESSED_CRASHES, TABLES_DIR

PROCESSED_CRASHES = DGT_PROCESSED_CRASHES

CRASH_COLUMNS = [
    "ANYO",
    "MES",
    "DIA_SEMANA",
    "HORA",
    "zone",
    "road_group",
    "hour_band",
    "night",
    "fatal",
    "serious",
    "n_deaths",
    "n_vulnerable_deaths",
    "TOTAL_MU30DF",
    *labels.ROAD_USER_TYPES,
]


def read_crashes(columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_CRASHES, columns=columns or CRASH_COLUMNS)


# --------------------------------------------------------------------------- context


def other_road_by_period() -> pd.DataFrame:
    """The "other" road group in the years whose records code urban streets as "other" and in the
    years around them.

    The records of the four Catalan provinces code their urban streets as road type 14, "other",
    in 2024 and as streets again in 2025; the years come from the data, as the years of the
    province-years ``features.streets_coded_other`` finds. One row per run of consecutive years
    with or without that coding (``2016-2023``, ``2024``, ``2025``; ``recoded`` says which):
    crashes, their share of the pooled row, the share on urban streets (``ZONA`` 3) and the fatal
    share. The data page's account of the coding breaks and the crash explorer's caveats read it
    (``site/data.py``, ``site/tool_crashes.py``).
    """
    crashes = read_crashes(["ANYO", "COD_PROVINCIA", "road_group", "ZONA", "TIPO_VIA", "fatal"])
    recoded_years = set(crashes.ANYO[features.streets_coded_other(crashes)].astype(int))
    years = sorted(int(year) for year in crashes.ANYO.unique())
    runs: list[list[int]] = []
    for year in years:
        if runs and (runs[-1][-1] in recoded_years) == (year in recoded_years):
            runs[-1].append(year)
        else:
            runs.append([year])
    period_of = {
        year: (f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        for run in runs
        for year in run
    }
    other = crashes[crashes.road_group == "other"].copy()
    other["period"] = other.ANYO.astype(int).map(period_of)
    out = (
        other.groupby("period")
        .agg(
            first_year=("ANYO", "min"),
            last_year=("ANYO", "max"),
            crashes=("fatal", "size"),
            fatal_crashes=("fatal", "sum"),
            street_crashes=("ZONA", lambda z: int((pd.to_numeric(z, errors="coerce") == 3).sum())),
        )
        .reset_index()
        .sort_values("first_year")
        .reset_index(drop=True)
    )
    out.insert(1, "recoded", out.first_year.isin(recoded_years))
    out["share_of_row"] = (out.crashes / out.crashes.sum()).round(4)
    out["street_share"] = (out.street_crashes / out.crashes).round(4)
    out["fatal_share"] = (out.fatal_crashes / out.crashes).round(4)
    return out


# Written by scripts/model.py (the fits take several minutes); analyse.py and the site only
# read them.
MODEL_TABLES = (
    "q3_model_coefficients",
    "q3_calibration",
    "q3_holdout_summary",
    "q3_period_refits",
    "q3_location_contrasts",
    "q3_location_sensitivity",
    "q3_zone_strata",
    "q3_level_ratios",
    "q3_one_vehicle_types",
    "q3_profiles",
    "q3_adverse_conditions",
    "q3_outcome_recording",
    "q3_crash_type_recording",
    "q3_city_year_recording",
    "q3_city_year_sensitivity",
    "q3_city_junction_hour",
    "q3_recording_regime",
    "q3_regime_sensitivity",
    "q3_regime_locations",
    "q3_junction_coding",
    "q3_junction_sensitivity",
    "q3_road_coding",
)


def model_tables_present() -> bool:
    return all((TABLES_DIR / f"{name}.csv").exists() for name in MODEL_TABLES)


def read_model_table(name: str) -> pd.DataFrame:
    """One of the Q3 result tables; a clear error when the models have not been fitted yet."""
    if name not in MODEL_TABLES:
        raise KeyError(f"not a model table: {name}")
    path = TABLES_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} missing: run `python scripts/model.py` first")
    return pd.read_csv(path)


# --------------------------------------------------------------------------- Q8 policy

_points_licence = cache(policy.points_licence_fits)


def _policy_table(name: str):
    return lambda: _points_licence()[name].copy()


# --------------------------------------------------------------------------- registry

SUMMARIES = {
    # 2019 to the latest year: counts against exposure
    "risk_annual_panel": risk_trends.annual_panel,
    "risk_index": risk_trends.risk_index,
    "risk_dispersion": risk_trends.year_to_year_dispersion,
    "risk_trend_reading": risk_trends.trend_reading,
    "risk_trend_reading_backtest": risk_trends.trend_reading_backtest,
    "risk_frequency_severity": risk_trends.frequency_severity,
    "risk_km_crosscheck": risk_trends.km_crosscheck,
    # The long run and the pandemic
    "longrun_series": risk_trends.long_run_series,
    "longrun_segments": risk_trends.long_run_segments,
    "longrun_projection_sensitivity": risk_trends.long_run_projection_sensitivity,
    "longrun_projection_backtest": risk_trends.long_run_projection_backtest,
    "longrun_efficiency": risk_trends.long_run_efficiency_sensitivity,
    "longrun_km_panel": risk_trends.interurban_km_panel,
    "longrun_km_check": risk_trends.km_trend_check,
    "longrun_km_coverage": risk_trends.interurban_network_coverage,
    # Casualties by road class, and deaths per measured vehicle-km on interurban roads
    "road_class_risk": road_class.class_risk,
    "road_class_other_roads": road_class.other_roads,
    "road_class_owner_coding": road_class.owner_coding,
    "road_class_basque_owner_coding": road_class.basque_owner_coding,
    # Seasonality and mobility
    "season_profile": seasonality.seasonal_profile,
    "season_month_effects": seasonality.month_effects,
    "season_month_windows": seasonality.month_effect_windows,
    "season_lockdown": seasonality.lockdown_months,
    "season_lockdown_baselines": seasonality.lockdown_baselines,
    # Drivers by sex
    "drivers_sex_rates": driver_risk.sex_age_rates,
    "drivers_sex_ratios": driver_risk.sex_ratios,
    "drivers_sex_licence_class": driver_risk.sex_licence_class,
    # Speed as a severity factor, and the other concurrent factors
    "speed_severity": factors.speed_severity,
    "speed_severity_pooled": factors.speed_severity_pooled,
    "speed_time_of_week": factors.speed_time_of_week,
    "speed_urban_parts": factors.urban_zone_parts,
    "factor_shares": factors.factor_shares_segmented,
    "factor_trends": factors.share_trends,
    # Context: the Catalan road-type recoding of 2024
    "q2_other_road_by_period": other_road_by_period,
    # The crash statistics explorer's counts by year, region, road type and crash type
    crash_cells.NAME: crash_cells.crash_cells,
    "q9_infraction_shares": speed.infraction_shares,
    # Vehicles per kilometre
    "q6_vehicle_km_2022": vehicles.vehicle_km,
    "q6_km_by_age_2022": vehicles.km_by_age,
    "q6_rates_2022": vehicles.rates_2022,
    "q6_summary_2022": vehicles.summary_2022,
    "q6_ratios_by_year": vehicles.ratios_by_year,
    "q6_ratios_by_exercise": vehicles.ratios_by_exercise,
    # Policy
    **{
        name: _policy_table(name)
        for name in (
            "q8_points_fit",
            "q8_points_series",
            "q8_points_pretrends",
            "q8_points_sensitivity",
            "q8_points_trend_choice",
            "q8_points_calendar_placebo",
            "q8_points_calibration",
            "q8_points_transitions",
            "q8_points_forecast",
        )
    },
    # The same estimate with the fitting window opened in other years (about a minute).
    "q8_points_window_starts": policy.window_start_fits,
}
