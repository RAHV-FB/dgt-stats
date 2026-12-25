"""``docs/FINDINGS.md`` is not written once a table no longer supports one of its claims.

Each case changes a result table in memory, as a revised source could change it, and expects the
section of the document that makes the claim to stop, naming the claim. ``OWN`` holds the claims
that the document checks itself. ``LEFT_TO_THE_PAGE`` holds those it leaves to the checks of its
page, which reading the page's facts runs first; the comments of :mod:`dgt_stats.findings` name
them, and one test holds the two lists together. The claims that only the pages make are in
``test_site_guards.py``.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from table_changes import Case, TableChange, last, names, set_rows, why_stopped

from dgt_stats import findings, policy
from dgt_stats.exposure_risk import national
from dgt_stats.paths import TABLES_DIR

NEEDED = [
    "bcn_person_severity_share",
    "cat_dgt_late_deaths",
    "cat_fatal_share",
    "cat_vs_dgt_province_year",
    "drivers_sex_ratios",
    "factor_shares",
    "longrun_km_check",
    "longrun_km_panel",
    "longrun_projection_backtest",
    "longrun_projection_sensitivity",
    "longrun_segments",
    "longrun_series",
    "q3_city_year_recording",
    "q3_crash_type_recording",
    "q3_location_contrasts",
    "q3_location_sensitivity",
    "q3_model_coefficients",
    "q3_outcome_recording",
    "q3_recording_regime",
    "q3_zone_strata",
    "q6_rates_2022",
    "q6_ratios_by_exercise",
    "q6_ratios_by_year",
    "q6_summary_2022",
    "q8_points_calendar_placebo",
    "q8_points_pretrends",
    "risk_annual_panel",
    "risk_dispersion",
    "risk_frequency_severity",
    "risk_index",
    "risk_km_crosscheck",
    "risk_licence_18_29",
    "risk_national_ranges",
    "risk_national_rates",
    "risk_older_split",
    "risk_severity_and_licences",
    "risk_sex_per_km_by_age",
    "risk_trend_reading",
    "risk_trend_reading_backtest",
    "road_class_risk",
    "season_lockdown",
    "season_month_effects",
    "season_month_windows",
    "season_profile",
    "sev_comparison",
    "sev_contrasts",
    "sev_nearest_crashes",
    "sev_stability",
    "speed_severity_pooled",
    "validation",
]
pytestmark = pytest.mark.skipif(
    not all((TABLES_DIR / f"{name}.csv").exists() for name in NEEDED),
    reason="result tables not generated",
)


def _projection(variant: str, year: int, column: str, value: float, measure: str = "count"):
    rows = {"measure": measure, "variant": variant, "year": year}
    return set_rows("longrun_projection_sensitivity", rows, column, value)


def _segment(start: int, column: str, value: float):
    return set_rows("longrun_segments", {"measure": "count", "start": start}, column, value)


def _without_the_last_reading(backtest: pd.DataFrame) -> pd.DataFrame:
    fuel = backtest[backtest.measure == "road_fuel"].sort_values(["origin", "horizon"])
    return backtest.drop(index=fuel.index[-1])


def _last_index(outcome: str, denominator: str, column: str, value: float):
    rows = {"year": last, "outcome": outcome, "denominator": denominator}
    return set_rows("risk_index", rows, column, value)


def _split(column: str, value: float):
    return set_rows("risk_frequency_severity", {"year": last}, column, value)


def _month(month: int, column: str, value: object):
    return set_rows("season_profile", {"month": month}, column, value)


def _june(table: str, rows: dict[str, object], column: str, value: float):
    return set_rows(table, {**rows, "month": 6}, column, value)


def _april(column: str, value: float):
    return set_rows("season_lockdown", {"month": 4}, column, value)


def _pretrend(form: str, column: str, value: object):
    return set_rows("q8_points_pretrends", {"form": form}, column, value)


def _bend_first(forms: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([forms[forms.form == "bend"], forms[forms.form != "bend"]])


def _july_2006(column: str, value: float):
    return set_rows(
        "q8_points_calendar_placebo", {"design": "weighted", "is_true": True}, column, value
    )


def _once_involved(group: str, column: str, value: float):
    return set_rows("risk_severity_and_licences", {"group": group}, column, value)


def _per_km(group: str, column: str, value: float):
    rows = {"method": national.CENTRAL_METHOD, "group": group}
    return set_rows("risk_national_rates", rows, column, value)


def _per_km_range(group: str, column: str, value: float):
    rows = {"measure": "involved per km", "group": group}
    return set_rows("risk_national_ranges", rows, column, value)


def _men_to_women(scope: str, column: str, value: float):
    rows = {"scope": scope, "band": "18+", "measure": "deaths_per_million_licences"}
    return set_rows("drivers_sex_ratios", rows, column, value)


def _men_to_women_per_km(measure: str, group: str, column: str, value: float):
    rows = {"profile": national.CENTRAL_METHOD, "measure": measure, "group": group}
    return set_rows("risk_sex_per_km_by_age", rows, column, value)


def _split_at_75(group: str, column: str, value: float):
    rows = {
        "profile": national.CENTRAL_METHOD,
        "assumption": national.REFERENCE_SPLIT,
        "group": group,
    }
    return set_rows("risk_older_split", rows, column, value)


def _vehicle(group: str, column: str, value: float):
    return set_rows("q6_summary_2022", {"group": group}, column, value)


def _to_cars(group: str, measure: str, period: str, value: float):
    rows = {"group": group, "measure": measure, "period": period}
    return set_rows("q6_ratios_by_year", rows, "ratio_per_bn_km", value)


def _motorcycles_in_2023(column: str, value: float):
    rows = {"group": "motorcycle", "measure": "fatal_involvement", "year": 2023}
    return set_rows("q6_ratios_by_exercise", rows, column, value)


def _motorcycles_by_another_method(column: str, value: float):
    rows = {
        "group": "motorcycle",
        "measure": "fatal_involvement",
        "same_approach_as_base": lambda same: ~same.astype(bool),
    }
    return set_rows("q6_ratios_by_exercise", rows, column, value)


def _speed(road_type: str, column: str, value: float):
    return set_rows("speed_severity_pooled", {"road_type": road_type}, column, value)


def _speed_recorded(zone: str, by_year: dict[int, float], column: str = "share"):
    rows = {"zone": zone, "factor": "Inappropriate speed", "year": lambda y: y.isin(by_year)}
    return set_rows("factor_shares", rows, column, lambda chosen: chosen.year.map(by_year))


def _odds(level: str, column: str, value: float, predictor: str = "crash_type"):
    rows = {"outcome": "fatal", "predictor": predictor, "level": level}
    return set_rows("q3_model_coefficients", rows, column, value)


def _conventional_road(column: str, value: float):
    rows = {"outcome": "fatal", "zone": "interurban road", "road": "conventional"}
    return set_rows("q3_location_contrasts", rows, column, value)


def _catalan_records(column: str, value: object):
    return set_rows("q3_outcome_recording", {"catalan": True}, column, value)


def _unread(predictor: str, level: str, column: str, value: float):
    rows = {"predictor": predictor, "level": level}
    return set_rows("q3_recording_regime", rows, column, value)


def _catalan_share(dimension: str, label: str, column: str, value: float):
    return set_rows("cat_fatal_share", {"dimension": dimension, "label": label}, column, value)


def _heavy_vehicle(base: str, column: str, value: float):
    rows = {"input": "users", "level": "heavy_vehicle", "base": base}
    return set_rows("sev_contrasts", rows, column, value)


def _against_the_model(estimator: str, column: str, value: float):
    rows = {"estimator": estimator, "metric": "roc_auc_minus_model"}
    return set_rows("sev_comparison", rows, column, value)


def _barcelona_share(dimension: str, level: str, column: str, value: object):
    rows = {"dimension": dimension, "level": level}
    return set_rows("bcn_person_severity_share", rows, column, value)


#: The document's own checks: the section, what changes, and the claim that no longer holds.
OWN: list[Case] = [
    (
        findings._long_run,
        [_projection("main", 2020, "annual_change_low", -0.2)],
        "the steep fall ended: the refitted last segment's interval lies wholly above",
    ),
    (
        findings._long_run,
        [set_rows("risk_annual_panel", {"year": 1998}, "crashes", 80000)],
        "both steps in the recorded injury-crash series lie inside the split's years",
    ),
    (
        findings._long_run,
        [
            set_rows(
                "longrun_projection_backtest",
                {"measure": "road_fuel", "horizon": 5},
                "outside_interval",
                False,
            )
        ],
        "the per-fuel projection's ranges missed most pre-pandemic readings",
    ),
    (
        findings._road_classes,
        [
            set_rows(
                "road_class_risk",
                {"year": 2017, "road_class": "conventional"},
                column,
                lambda row, column=column: row[column] / 2,
            )
            # Both of the year's rates: without and with the deaths on urban crossings.
            for column in ("deaths_per_bn_km", "deaths_per_bn_km_with_crossings")
        ],
        "conventional roads have at least three times the deaths per km of motorways",
    ),
    (
        findings._road_classes,
        [
            set_rows(
                "road_class_risk",
                {"year": last, "road_class": "conventional"},
                "deaths_squared_sum",
                lambda row: row.deaths**2,
            )
        ],
        "the last year's interval excludes equal rates",
    ),
    (
        findings._vehicles,
        [_motorcycles_in_2023("ratio_per_bn_km_low", 4.9)],
        "motorcycles still lead by far on the kilometres of the one later year",
    ),
    (
        findings._circumstances,
        [
            set_rows(
                "q3_location_sensitivity",
                {
                    "outcome": "fatal",
                    "specification": "province_terms",
                    "zone": "interurban road",
                    "road": "conventional",
                },
                "or_low",
                0.9,
            )
        ],
        "a conventional interurban road raises the odds in every other fit",
    ),
    (
        findings._circumstances,
        [
            set_rows(
                "q3_zone_strata",
                {
                    "outcome": "fatal",
                    "stratum": "street",
                    "predictor": "crash_type",
                    "level": "head-on collision",
                },
                "or_low",
                0.9,
            )
        ],
        "a head-on collision raises the odds on urban streets alone too",
    ),
    # The sentence compares with daylight and clear weather, so the fit must take its odds against
    # them.
    (
        findings._circumstances,
        [
            _odds("clear", "is_reference", False, "weather"),
            _odds("cloudy", "is_reference", True, "weather"),
        ],
        "the odds of light are taken against daylight's and those of weather against clear "
        "weather's",
    ),
    # The page checks the other three, so this case lowers the head-on collision's on urban streets.
    (
        findings._circumstances,
        [
            set_rows(
                "q3_zone_strata",
                {
                    "outcome": "fatal",
                    "stratum": "street",
                    "predictor": "crash_type",
                    "level": "head-on collision",
                },
                "or_low",
                1.2,
            )
        ],
        "every light and weather condition's interval ends nearer 1 than those of the crash types "
        "and the road named begin",
    ),
    (
        findings._data,
        [("validation", lambda table: table.assign(passed=table.index > 0))],
        "every check passes",
    ),
    (
        findings._data,
        [set_rows("validation", {"check": "row_count", "year": 2016}, "actual", 0)],
        "only the checks with a tolerance hold figures that differ",
    ),
    (
        findings._data,
        [set_rows("validation", {"check": "series_road_users", "year": 2023}, "actual", 0)],
        "the yearbook series falls short of its totals only by cyclists its bicycle column leaves "
        "out",
    ),
    (
        findings._data,
        [
            set_rows(
                "validation",
                {"check": "series_road_users", "year": last},
                "actual",
                lambda rows: rows.expected,
            )
        ],
        "the yearbook series falls short in every year from the first that it does",
    ),
    (
        # Above the car drivers' share, as the page's checks ask, but no longer above everyone
        # else's, which reaches 1.29%.
        findings._barcelona,
        [_barcelona_share("road user", "motorcycle driver", "ci_low", 0.012)],
        "pedestrians, motorcyclists and people aged 75 and over are each more often seriously hurt "
        "than everyone else in the crashes",
    ),
]

#: The checks of the pages that the document relies on, as its comments name them.
LEFT_TO_THE_PAGE: list[Case] = [
    # 1. The long run
    (
        findings._long_run,
        [set_rows("risk_annual_panel", {"year": 1993}, "deaths_30d", 5500)],
        "deaths fell by about three quarters from the first year to the count's last turning point",
    ),
    (
        findings._long_run,
        [_segment(2003, "end", 2012)],
        "each segment of the count's fall ends where the next starts",
    ),
    (
        findings._long_run,
        [_segment(2003, "annual_change", -0.06)],
        "the steep segment is the steepest and the count fell in it",
    ),
    (
        findings._long_run,
        [_projection("main", 2020, "annual_change_low", 0.002)],
        "the count refitted alone rises without a clear trend",
    ),
    (
        findings._long_run,
        [
            set_rows("risk_annual_panel", {"year": last}, "deaths_30d", 1600),
            set_rows("longrun_series", {"measure": "count", "year": last}, "observed", 1600),
        ],
        "outside the pandemic years no year since the count's last turning point has had fewer "
        "deaths",
    ),
    (
        findings._long_run,
        [_last_index("deaths_30d", "count", "ratio_low_yty", 1.01)],
        "no change in deaths lies beyond an ordinary year",
    ),
    (
        findings._long_run,
        [_last_index("deaths_30d", "count", "ratio_to_base", 0.99)],
        "deaths rose as a count",
    ),
    (
        findings._long_run,
        [set_rows("risk_dispersion", {"outcome": "deaths_30d"}, "df_resid", 2)],
        "a real rise of the size printed would be found as often as the page says",
    ),
    (
        findings._long_run,
        [_split("deaths_per_fuel_index", 35.0)],
        "deaths per tonne of fuel fell by about three quarters",
    ),
    (
        findings._long_run,
        [_split("severity_index", 100.0)],
        "by injury crashes most of the fall is severity",
    ),
    (
        findings._long_run,
        [_split("deaths_per_hospitalised_index", 95.0)],
        "by admissions all of the fall is frequency",
    ),
    (
        findings._long_run,
        [set_rows("longrun_series", {"measure": "road_fuel", "year": last}, "ratio", 0.99)],
        "per fuel inside its range in the pandemic years and above the trend every year from a "
        "later year to the last",
    ),
    (
        findings._long_run,
        [_projection("start_2013", 2025, "ratio", 1.2, "road_fuel")],
        "per fuel projected from the count's last turning point: smaller gaps above the trend",
    ),
    (
        findings._long_run,
        [("longrun_series", lambda table: table.assign(held_horizon=6))],
        "before the pandemic, ranges built this way held one year ahead and not two",
    ),
    (
        findings._long_run,
        [
            set_rows(
                "longrun_projection_backtest",
                {"measure": "road_fuel", "horizon": lambda years: years >= 5},
                "ratio",
                1.0,
            )
        ],
        "the rebuilt per-fuel projections were at least as far off as the last two years in most "
        "pre-pandemic readings",
    ),
    (
        findings._long_run,
        [("longrun_projection_backtest", _without_the_last_reading)],
        "each rebuilt per-fuel projection is read once at each of the last two years' horizons",
    ),
    (
        findings._long_run,
        [
            set_rows(
                "longrun_km_check",
                {"measure": "per_km", "year": last},
                "outside_interval",
                True,
            )
        ],
        "per km inside and above trend in the last year",
    ),
    (
        findings._long_run,
        [_last_index("hospitalised_30d", "road_fuel", "ratio_low_yty", 0.99)],
        "against the base year, admissions rise beyond ordinary variation",
    ),
    (
        findings._long_run,
        [_last_index("hospitalised_30d", "road_fuel", "p_value", 0.2)],
        "the admissions excess is just beyond ordinary variation",
    ),
    (
        findings._long_run,
        [_last_index("hospitalised_without_pmv_other", "road_fuel", "ratio_low_yty", 1.01)],
        "without personal mobility and other vehicles, admissions per tonne rose within ordinary "
        "variation",
    ),
    (
        findings._long_run,
        [
            set_rows(
                "risk_trend_reading",
                {"year": last, "outcome": "hospitalised_30d", "denominator": "road_fuel"},
                "trend_annual_change",
                0.01,
            )
        ],
        "admissions had been falling, and against that trend continued they are above it",
    ),
    (
        findings._long_run,
        [
            set_rows(
                "risk_trend_reading_backtest",
                {"denominator": "road_fuel", "horizon": last},
                "ratio_to_trend",
                1.0,
            )
        ],
        "in at least one in twenty stretches",
    ),
    (
        findings._long_run,
        [
            (
                "longrun_km_panel",
                lambda table: table.assign(
                    comparable=table.comparable & (table.year > table.year[table.comparable].min())
                ),
            )
        ],
        "kilometre trend starts at the first comparable year",
    ),
    # 2. The road types
    (
        findings._road_classes,
        [("road_class_risk", lambda table: table[table.year < table.year.max()])],
        "the road-type comparison uses the last year of measured kilometres",
    ),
    # 3. The seasons
    (
        findings._seasons,
        [_april("deaths_per_road_fuel_tonnes_change_high", -0.01)],
        "deaths per tonne fell in the April lockdown, with no change in the interval",
    ),
    (
        findings._seasons,
        [_month(8, "petrol_tonnes", 110.0)],
        "petrol sold and toll traffic disagree about August, toll traffic alone about July",
    ),
    (
        findings._seasons,
        [_month(7, "toll_intensity", 110.0)],
        "petrol sold and toll traffic disagree about August, toll traffic alone about July",
    ),
    (
        findings._seasons,
        [_month(3, "toll_intensity", lambda march: march.deaths_all / 1.01)],
        "another measure disagrees about each month that does not keep its side, also per day",
    ),
    (
        findings._seasons,
        [set_rows("season_month_effects", {"exposure": "none", "month": 9}, "low", 0.99)],
        "per day the months whose intervals lie above the average month are July, August and "
        "September, as per tonne of fuel",
    ),
    (
        findings._seasons,
        [
            # June per tonne clearly above the average month too, in every table that reads the months.
            _june("season_month_effects", {"exposure": "road_fuel_tonnes"}, "p_holm", 0.001),
            *(
                _june(table, rows, column, value)
                for table, rows in (
                    ("season_month_effects", {"exposure": "road_fuel_tonnes"}),
                    ("season_month_windows", {}),
                )
                for column, value in (("rate_ratio", 1.1), ("low", 1.05), ("high", 1.15))
            ),
            _june("season_profile", {}, "deaths_all", 113.0),
            _june("season_profile", {}, "deaths_per_road_fuel_tonnes", 109.4),
        ],
        "per day the months whose intervals lie above the average month are July, August and "
        "September, as per tonne of fuel",
    ),
    # 4. The points licence
    (
        findings._policy,
        [_pretrend("curve", "level_change", 0.01)],
        "every pre-trend gives a step down at the change",
    ),
    (
        findings._policy,
        [_pretrend("shift", "level_high", 0.01)],
        "the step's interval includes zero under the bend and the curve and under no other trend",
    ),
    (
        findings._policy,
        [_pretrend("weighted", "level_high", 0.01)],
        "the weighted step's interval lies below zero",
    ),
    (
        findings._policy,
        [_july_2006("rank", 2)],
        "the true July has the largest step of the July placebos",
    ),
    (
        findings._policy,
        [_pretrend("weighted", "mean_high", -0.01)],
        "the weighted 17-month interval includes no change",
    ),
    (
        findings._policy,
        [_pretrend("shift", "mean_high", 0.01)],
        "under the drop in level the fall lasts",
    ),
    (
        findings._policy,
        [_pretrend("bend", "end_change", -0.01)],
        "under the bend it wears off within the window",
    ),
    (
        findings._policy,
        [("q8_points_pretrends", _bend_first)],
        "the best two forms are a drop in level, with and without a change of slope",
    ),
    (
        findings._policy,
        [_pretrend("shift", "knot1", "2005-01-01")],
        "the best two forms drop in the same month",
    ),
    (
        findings._policy,
        [_pretrend("shift_bend", "level_shift", -0.3)],
        "the earlier drops in level lie within the range of the steps at the change",
    ),
    (
        findings._policy,
        [_july_2006("mean_change", -0.5)],
        "the July with the next largest step was followed by a larger 17-month fall",
    ),
    (
        findings._policy,
        [_july_2006("mean_rank", 3)],
        "the true July's 17-month fall is the second largest",
    ),
    (
        findings._policy,
        [_pretrend("shift", "knot1", "2005-01-01"), _pretrend("shift_bend", "knot1", "2005-01-01")],
        "the earlier drop falls in the year of the July with the next largest step",
    ),
    (
        findings._policy,
        [_pretrend("shift", "knot1", "2004-08-01"), _pretrend("shift_bend", "knot1", "2004-08-01")],
        "and in the months before that July in which its trends cannot place a change",
    ),
    # 5. The drivers
    (
        findings._drivers,
        [_once_involved("75+", "killed_ratio_low", 1.9)],
        "a crash is far more often fatal for drivers aged 75 and over than for those aged 45-64",
    ),
    (
        findings._drivers,
        [_once_involved("75+", "killed_ratio_same_sex_low", 1.9)],
        "between drivers of the same sex, 65-74 and 75 and over die more often once involved than "
        "45-64",
    ),
    (
        findings._drivers,
        [_once_involved("65-74", "killed_ratio_low", 0.99)],
        "drivers aged 65-74 and 75 and over die more often once involved than drivers aged 45-64, "
        "and 75 and over most often",
    ),
    (
        findings._drivers,
        [_men_to_women("car", "low", 0.99)],
        "men are higher than women per licence holder and once involved in every age band and at "
        "equal age",
    ),
    (
        findings._drivers,
        [_men_to_women("motor", "low", 1.0)],
        "across all motor-vehicle drivers the gaps between men and women per licence holder are "
        "wider than among car drivers",
    ),
    (
        findings._drivers,
        [_per_km("18-29", "involved_ratio_low", 1.9)],
        "drivers aged 18-29 are involved more often per km than 45-64, clearly",
    ),
    (
        findings._drivers,
        [_per_km("30-44", "involved_ratio_low", 0.99)],
        "at 30-44 the sampling interval and every alternative lie above 1",
    ),
    (
        findings._drivers,
        [_per_km_range("65+", "range_min", 1.01)],
        "the direction holds under every alternative at 18-29, above 45-64; at 30-44 and at 75 "
        "and over every alternative lies above 1 but the range's lower end comes from a profile "
        "whose own sampling interval takes it to 1",
    ),
    (
        findings._drivers,
        [_split_at_75("65-74", "ratio_low", 0.98)],
        "for drivers aged 65-74 a difference from 45-64 is not established",
    ),
    (
        findings._drivers,
        [_per_km_range("75+", "range_max", 2.0)],
        "for drivers aged 75 and over, conditional on the splits at 75",
    ),
    (
        findings._drivers,
        [set_rows("risk_licence_18_29", {"place": national.MADRID_PROVINCE}, "rank", 9)],
        "the two surveys' provinces are among Spain's two or three provinces with the lowest "
        "young licence holding relative to 45-64",
    ),
    (
        findings._drivers,
        [_men_to_women_per_km("involved per km", "18-29", "range_low", 1.01)],
        "at every age the range across the regional profiles includes 1",
    ),
    (
        findings._drivers,
        [_men_to_women_per_km("involved per km", "65+", "range_high", 0.95)],
        "at every age the range across the regional profiles includes 1",
    ),
    (
        findings._drivers,
        [
            set_rows(
                "risk_sex_per_km_by_age",
                {"measure": "killed per km", "group": "18+"},
                "ratio_low",
                0.5,
            )
        ],
        "men are killed more often per km under every regional profile, and the sampling error of "
        "the profile that gives the lowest ratio leaves it above 1",
    ),
    # 6. The vehicles
    (
        findings._vehicles,
        [
            set_rows(
                "q6_rates_2022",
                {"group": "motorcycle", "measure": "fatal_involvement"},
                "per_billion_km_low",
                10.0,
            )
        ],
        "motorcycles lead per kilometre, clear of every other type's interval",
    ),
    (
        findings._vehicles,
        [_to_cars("motorcycle", "fatal_involvement", "2021", 4.0)],
        "motorcycles are in fatal crashes far more often per kilometre than cars in every year",
    ),
    (
        findings._vehicles,
        [_vehicle("motorcycle", "injury_involvement_per_bn_km", 800.0)],
        "the motorcycle's excess is mostly frequency",
    ),
    (
        findings._vehicles,
        [_motorcycles_in_2023("change_from_base_high", 0.99)],
        "on the later year made by the same approach, motorcycles' ratio to cars cannot be told "
        "from the year compared here's",
    ),
    (
        findings._vehicles,
        [set_rows("risk_km_crosscheck", {}, "comparable_with_year_before", False)],
        "DGT's first kilometre exercise is the year compared here; of the later ones, the first "
        "followed the same approach and each one after it used another method",
    ),
    (
        findings._vehicles,
        [_vehicle("heavy_truck", "injury_involvement_per_bn_km", 900.0)],
        "the heavy truck's excess is severity, by a wide margin",
    ),
    (
        findings._vehicles,
        [_to_cars("heavy_truck", "injury_involvement", "2021", 0.1)],
        "the heavy truck's fatal share against a car's is highest in the year compared here and "
        "still a severity excess over the years",
    ),
    (
        findings._vehicles,
        [_vehicle("heavy_truck", "occupant_deaths_per_fatal_involvement", 0.9)],
        "most deaths in heavy-truck fatal crashes are outside the truck",
    ),
    (
        findings._vehicles,
        [_vehicle("moped", "fatal_involvement_per_100k_vehicles", 90.0)],
        "buses and heavy trucks lead per vehicle, and each ranks lower per kilometre",
    ),
    (
        findings._vehicles,
        [_motorcycles_by_another_method("ratio_per_bn_km_low", 4.9)],
        "on the kilometres of the exercises made by another method, motorcycles' ratio to cars is "
        "lower than in the year compared here, and still far above one",
    ),
    # 7. The recorded factors
    (
        findings._factors,
        [_speed("motorway", "rate_ratio", 0.95)],
        "every road type's ratio is above one",
    ),
    (
        findings._factors,
        [_speed("motorway", "ratio_low", 0.95)],
        "the intervals lie above one on every road type but dual carriageways, whose interval "
        "reaches below it",
    ),
    (
        findings._factors,
        [_speed("dual_carriageway", "rate_ratio", 9.0)],
        "dual carriageways carry the smallest ratio",
    ),
    (
        findings._factors,
        [_speed("other_interurban", "rate_ratio", 9.0)],
        "urban streets carry the largest ratio and the lowest ordinary death rate",
    ),
    (
        findings._factors,
        [_speed("adjusted", "rate_ratio", 9.0)],
        "the adjusted ratio lies between the road-type ratios",
    ),
    (
        findings._factors,
        [_speed_recorded("interurban", {2020: 0.199})],
        "interurban speed was flat for some years until the turning year",
    ),
    # Flat is said of every year of the run, not of its two ends alone.
    (
        findings._factors,
        [_speed_recorded("interurban", {2017: 0.225})],
        "interurban speed was flat for some years until the turning year",
    ),
    (
        findings._factors,
        [_speed_recorded("interurban", {2022: 0.16})],
        "interurban speed fell by a fifth or more over the two years after it",
    ),
    (
        findings._factors,
        [_speed_recorded("all", {2021: 0.09, 2022: 0.1, 2023: 0.11})],
        "recorded inappropriate speed fell on all roads",
    ),
    (
        findings._factors,
        [_speed_recorded("all", {2022: 0.075, 2023: 0.085})],
        "the all-roads fall is larger than the fall on either kind of road",
    ),
    (
        findings._factors,
        [_speed_recorded("interurban", {2023: 0.17})],
        "interurban speed fell the year after and did not recover by the last year",
    ),
    (
        findings._factors,
        [_speed_recorded("urban", {2015: 0.0395})],
        "about half of the urban speed fall came that year",
    ),
    (
        findings._factors,
        [_speed_recorded("urban", {2023: 0.034})],
        "urban speed fell again after the step",
    ),
    (
        findings._factors,
        [_speed_recorded("interurban", {2023: 40000}, "all_crashes")],
        "more of the crashes were on urban streets at the end",
    ),
    (
        findings._factors,
        [_speed_recorded("urban", {2020: 0.036, 2021: 0.043, 2022: 0.05, 2023: 0.055})],
        "speed is rarely recorded on urban streets",
    ),
    (
        findings._factors,
        [_speed_recorded("all", {2015: 47000}, "all_crashes")],
        "most of the move of crashes towards urban streets came that year",
    ),
    (
        findings._factors,
        [_speed_recorded("urban", {2015: 41000}, "all_crashes")],
        "recorded urban crashes rose by more than a tenth in the year after the first",
    ),
    (
        findings._factors,
        [_speed("motorway", "rate_ratio", 0.95)],
        "every ratio would need speed recorded more often in fatal crashes",
    ),
    (
        findings._factors,
        [_speed("urban", "rate_ratio", 2.2)],
        "the urban ratio would need at least twice the recording difference of any other",
    ),
    # 8. The circumstances
    (
        findings._circumstances,
        [_odds("head-on collision", "odds_ratio", 2.0)],
        "the two largest odds ratios are a head-on collision and a pedestrian struck",
    ),
    *(
        (
            findings._circumstances,
            [_odds(crash_type, "or_low", 0.9)],
            "the two crash types and the place in the lead go with a death far more strongly than "
            "any weather, road surface or light",
        )
        for crash_type in ("pedestrian struck", "head-on collision")
    ),
    (
        findings._circumstances,
        [_odds("at a junction", "odds_ratio", 0.2, "junction")],
        "no other single term outside zone and road type comes close",
    ),
    (
        findings._circumstances,
        [_conventional_road("or_low", 0.99)],
        "every interurban road type goes with higher odds than an urban street",
    ),
    (
        findings._circumstances,
        [_conventional_road("or_low", 2.5)],
        "besides those two crash types, no single term outside zone and road type has an interval "
        "that reaches as far from 1 as the conventional interurban contrast's begins",
    ),
    (
        findings._circumstances,
        [
            set_rows("q3_zone_strata", {"stratum": "street"}, "share_of_events", 0.6),
            set_rows("q3_zone_strata", {"stratum": "interurban road"}, "share_of_events", 0.3),
        ],
        "most crashes with a death are on interurban roads",
    ),
    # The limit: what the records fill in according to the outcome, and what is left unread there.
    (
        findings._circumstances,
        [
            _catalan_records(
                "other_off_street_alignment_unknown",
                lambda rows: rows.other_off_street_alignment_unknown // 2,
            )
        ],
        "the Catalan records give alignment unknown to almost every crash off urban streets "
        "without the outcome and to a minority of those with it",
    ),
    (
        findings._circumstances,
        [_catalan_records("severe_rain_dry", 0)],
        "in rain the Catalan records code most crashes with the outcome on a dry surface and "
        "almost all others on a wet one",
    ),
    (
        findings._circumstances,
        [_catalan_records("severe_dark_hours_daylight", 0)],
        "between 01:00 and 04:59 the Catalan records code crashes with the outcome in daylight "
        "several times as often as the others",
    ),
    (
        findings._circumstances,
        [
            set_rows(
                "q3_crash_type_recording",
                {"city": True, "catalan": True, "crash_type": "other crash type"},
                "severe",
                500,
            )
        ],
        "Barcelona city's records give 'other crash type' to a far smaller share of the crashes "
        "with a death or a hospital admission within 24 hours than of the others, as no other "
        "place's do",
    ),
    (
        findings._circumstances,
        [set_rows("q3_city_year_recording", {"not_read": True}, "city", "")],
        "outside Catalonia the cells whose records fill a field in according to the outcome, with "
        "enough crashes, are each one named city's urban streets in one year",
    ),
    (
        findings._circumstances,
        [_unread("weather", "not read", "crashes_catalonia", 0)],
        "the not-read levels hold every Catalan crash and no other",
    ),
    (
        findings._circumstances,
        [_unread("crash_type", "not read", "crashes", 0)],
        "the regressions leave crash type unread in Barcelona city's crashes and no others",
    ),
    (
        findings._circumstances,
        [_unread("lighting", "not read (city-year)", "crashes", 0)],
        "the regressions leave unread exactly those cells' fields, every crash of each cell",
    ),
    # 9. Catalonia
    (
        findings._catalonia,
        [set_rows("cat_vs_dgt_province_year", {"year": last}, "ratio_fatal_24h", 2)],
        "fatal counts equal DGT's 24-hour counts in every province-year",
    ),
    (
        findings._catalonia,
        [_catalan_share("zone", "interurban road", "ci_low", 0.01)],
        "crashes on interurban roads are more often fatal than on urban streets",
    ),
    (
        findings._catalonia,
        [_catalan_share("unit type involved", "heavy vehicle", "ci_low", 0.05)],
        "crashes involving a heavy vehicle are fatal more than twice as often as average",
    ),
    (
        findings._catalonia,
        [_catalan_share("crash subtype", "pedestrian struck", "share", 0.9)],
        "head-on collisions are the most often fatal type of crash, by a test against each other "
        "type",
    ),
    (
        findings._catalonia,
        [_heavy_vehicle("every fitted crash", "ratio", 1.7)],
        "averaged over every fitted crash, a heavy vehicle goes with about twice the estimate",
    ),
    (
        findings._catalonia,
        [
            set_rows(
                "sev_stability",
                {"subset": "2010-2016", "base": "every fitted crash", "level": "heavy_vehicle"},
                "ratio",
                1.6,
            )
        ],
        "in every variant and in both periods' refits a heavy vehicle goes with about twice the "
        "estimate, averaged over every crash fitted",
    ),
    (
        findings._catalonia,
        [set_rows("sev_nearest_crashes", {"level": "reference"}, "model_mean", 0.3)],
        "the model's mean lies outside the recorded interval for the crashes nearest the reference "
        "and the urban street, below it, and for no other row of the table",
    ),
    (
        findings._catalonia,
        [_against_the_model("road_x_crash_table", "high", 0.001)],
        "the model ranks crashes better than the table",
    ),
    (
        findings._catalonia,
        [_against_the_model("road_x_crash_x_heavy_table", "high", 0.001)],
        "the model ranks crashes better than the table that also splits by heavy vehicle, by less "
        "than it beats the two-way table",
    ),
    (
        findings._catalonia,
        [
            set_rows(
                "sev_comparison",
                {"subset": "zone: through_town", "metric": "roc_auc_minus_model"},
                "low",
                0.01,
            )
        ],
        "on roads through towns the crashes are too few to tell whether the model or the table "
        "ranks better",
    ),
    (
        findings._catalonia,
        [
            set_rows(
                "sev_comparison",
                {"subset": "zone: urban", "estimator": "road_x_crash_x_heavy_table"}
                | {"metric": "roc_auc_minus_model"},
                "high",
                -0.001,
            )
        ],
        "within a kind of road the model ranks crashes better than the table that also splits by "
        "heavy vehicle beyond chance on interurban roads alone",
    ),
    (
        findings._catalonia,
        [
            set_rows(
                "cat_dgt_late_deaths", {"level": "urban street"}, "share_fatal_within_24h", 0.95
            )
        ],
        "deaths after the first 24 hours are commoner after urban and pedestrian crashes, so a "
        "30-day count lowers the ratio of the interurban fatal share to the urban-street one",
    ),
    # 10. Barcelona
    (
        findings._barcelona,
        [_barcelona_share("road user", "motorcycle driver", "n", lambda row: row.n + 1)],
        "the person shares leave out only people with no recorded outcome and natural deaths",
    ),
    (
        findings._barcelona,
        [_barcelona_share("road user", "pedestrian", "ci_low", 0.0)],
        "pedestrians are more often seriously hurt than car drivers",
    ),
    (
        findings._barcelona,
        [_barcelona_share("road user", "motorcycle driver", "ci_low", 0.0)],
        "motorcyclists are more often seriously hurt than car drivers",
    ),
    (
        findings._barcelona,
        [_barcelona_share("road user", "motorcycle driver", "share", 0.005)],
        "pedestrians and motorcyclists are far more often seriously hurt than car drivers",
    ),
    (
        findings._barcelona,
        [_barcelona_share("age band", "0-15", "share", 0.9)],
        "people aged 75 and over are more often seriously hurt than any younger age band",
    ),
]


@pytest.mark.parametrize("section, changes, claim", OWN, ids=names(OWN))
def test_a_claim_the_document_checks_itself_stops_its_section(
    mutate, section: Callable[[], list[str]], changes: list[TableChange], claim: str
) -> None:
    why = why_stopped(mutate, section, changes)
    assert why.startswith("findings (") and claim in why, why


@pytest.mark.parametrize(
    ("dimension", "level", "ci_low"),
    [("road user", "pedestrian", 0.0149), ("age band", "75+", 0.017)],
)
def test_each_group_the_barcelona_answer_names_is_set_against_everyone_else(
    mutate, dimension: str, level: str, ci_low: float
) -> None:
    # Motorcyclists are the case above: the same check stops the section for the other two groups,
    # whose share still lies above that of car drivers or of any younger band.
    why = why_stopped(
        mutate, findings._barcelona, [_barcelona_share(dimension, level, "ci_low", ci_low)]
    )
    assert why.startswith("findings (") and "than everyone else in the crashes" in why, why


def test_the_julys_must_be_refitted_on_a_shorter_window(monkeypatch) -> None:
    # The document quotes the July refits' figures for July 2006 as their own, not the main
    # estimate's, because their window is shorter: the months come from the analysis module.
    monkeypatch.setattr(policy, "CALENDAR_PRE_MONTHS", 78)
    with pytest.raises(ValueError, match="findings.*a shorter window than the main estimate"):
        findings._policy()


@pytest.mark.parametrize("section, changes, claim", LEFT_TO_THE_PAGE, ids=names(LEFT_TO_THE_PAGE))
def test_a_claim_left_to_the_page_stops_the_section_too(
    mutate, section: Callable[[], list[str]], changes: list[TableChange], claim: str
) -> None:
    why = why_stopped(mutate, section, changes)
    assert " page: " in why and claim in why, why


def _checks_named_in_comments() -> set[str]:
    """The page checks that the comments of the document's module quote."""
    source = Path(findings.__file__).read_text(encoding="utf-8")
    comments = [
        token.string.lstrip("# ")
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    ]
    return set(re.findall(r'"([^"]+)"', " ".join(comments)))


def test_every_page_check_the_document_relies_on_is_changed_against() -> None:
    # A comment is the only trace of a claim left to its page, so it must not outlive the check:
    # each one it names is driven above, against the check itself.
    driven = {claim for _, _, claim in LEFT_TO_THE_PAGE}
    assert _checks_named_in_comments() == driven


def test_every_own_check_of_the_document_is_changed_against() -> None:
    tree = ast.parse(Path(findings.__file__).read_text(encoding="utf-8"))
    own = [
        key.value
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "_require"
        for key in call.args[1].keys
    ]
    driven = [claim for _, _, claim in OWN] + ["the July refits use a shorter window"]
    assert len(own) == len(driven)
    assert all(any(name.startswith(claim) for claim in driven) for name in own)
