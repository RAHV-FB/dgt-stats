import numpy as np
import pandas as pd
import pytest

from dgt_stats import io_tables, policy

pytestmark = pytest.mark.skipif(
    not io_tables.staging_path("series_monthly").exists(),
    reason="run `python scripts/ingest.py tables` first",
)


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    """The published tables of the case study, fitted once for the tests that read them."""
    return policy.points_licence_fits()


def test_monthly_series_is_complete_and_matches_the_yearbook() -> None:
    series = policy.monthly_series()
    assert len(series) == 396
    assert series.period.iloc[0] == pd.Timestamp("1993-01-01")
    assert series.period.iloc[-1] == pd.Timestamp("2025-12-01")
    year_2006 = series[series.period.dt.year == 2006].set_index(
        series.period.dt.month[series.period.dt.year == 2006]
    )
    assert year_2006.deaths.loc[7] == 380 and year_2006.deaths.loc[12] == 324
    assert series[series.period.dt.year == 2024].deaths.sum() == 1_785
    assert series[series.period.dt.year == 2025].deaths.sum() == 1_775
    interurban = policy.monthly_series(zone="interurban")
    urban = policy.monthly_series(zone="urban")
    gap = interurban.deaths + urban.deaths - series.deaths
    # The yearbook's zone sheets differ from its all-roads sheet by one death in four months of 1995.
    assert (gap.abs() <= 1).all() and (gap != 0).sum() == 4
    assert set(series.period[gap != 0].dt.year) == {1995}
    day = policy.monthly_series(metric="deaths_24h")
    assert (day.deaths <= series.deaths).all()


def test_intervention_windows() -> None:
    points = policy.INTERVENTIONS["points_licence"]
    assert points.post_months == 17
    assert points.second_break == pd.Timestamp("2007-12-01")
    series = policy.monthly_series()
    inside = policy.window(series, points.pre_start, points.post_end)
    assert len(inside) == 78 + 17


def _synthetic_series(
    level_change: float, break_date: str, seed: int = 3, slope_change: float = 0.0
) -> pd.DataFrame:
    """Poisson counts with a trend, a season, a known level change at ``break_date`` and an
    optional extra slope (per month, log scale) after it."""
    rng = np.random.default_rng(seed)
    periods = pd.date_range("2000-01-01", "2007-11-01", freq="MS")
    t = np.arange(len(periods))
    season = 0.12 * np.sin(2 * np.pi * (periods.month - 1) / 12)
    post = (periods >= pd.Timestamp(break_date)).astype(float)
    since = np.clip(t - int(np.argmax(post)), 0, None) * post
    mu = np.exp(
        np.log(380) - 0.004 * t + season + np.log1p(level_change) * post + slope_change * since
    )
    deaths = rng.poisson(mu).astype(float)
    return pd.DataFrame({"period": periods, "deaths": deaths})


def test_segmented_fit_recovers_a_known_level_change() -> None:
    it = policy.INTERVENTIONS["points_licence"]
    series = _synthetic_series(-0.15, "2006-07-01")
    fit = policy.segmented_fit(series, it)
    assert fit.n == 95 and fit.break_date == it.date
    assert fit.level_change == pytest.approx(-0.15, abs=0.04)
    assert fit.level_low < -0.15 < fit.level_high
    assert abs(fit.slope_change) < 0.15
    assert 0.5 < fit.dispersion < 2.0
    assert set(fit.series.columns) == {"period", "deaths", "fitted", "counterfactual", "post"}
    pre = fit.series[~fit.series.post]
    assert np.allclose(pre.fitted, pre.counterfactual)
    post = fit.series[fit.series.post]
    assert (post.fitted < post.counterfactual).all()
    trend = fit.coefficients.set_index("term").estimate["t"]
    assert trend == pytest.approx(-0.004, abs=0.001)
    no_slope = policy.segmented_fit(series, it, slope=False)
    assert np.isnan(no_slope.slope_change)
    nb = policy.segmented_fit(series, it, family="negative_binomial")
    assert nb.level_change == pytest.approx(fit.level_change, abs=0.02)
    sloped = policy.segmented_fit(_synthetic_series(0.0, "2006-07-01", slope_change=-0.01), it)
    assert sloped.slope_change == pytest.approx(np.expm1(-0.12), abs=0.06)  # annualised
    late = sloped.series[sloped.series.post].tail(6)
    assert (late.fitted < late.counterfactual).all()


def test_post_period_change_reads_the_step_with_its_slope() -> None:
    it = policy.INTERVENTIONS["points_licence"]
    # A step of -10% that a slope of +1% a month wears away in about ten and a half months.
    series = _synthetic_series(-0.10, "2006-07-01", slope_change=0.01, seed=11)
    fit = policy.segmented_fit(series, it)
    change = policy.post_period_change(fit, it.post_months)
    params = fit.coefficients.set_index("term").estimate
    assert change["mean_change"] == pytest.approx(np.expm1(params.post + 8 * params.post_t))
    assert change["end_change"] == pytest.approx(np.expm1(params.post + 16 * params.post_t))
    assert change["months_to_zero"] == pytest.approx(-params.post / params.post_t)
    assert 6 < change["months_to_zero"] < 16
    assert change["mean_low"] < change["mean_change"] < change["mean_high"]
    # The average log change equals the log of the fitted deaths over the projection's,
    # month by month, averaged.
    post = fit.series[fit.series.post]
    assert np.log1p(change["mean_change"]) == pytest.approx(
        np.mean(np.log(post.fitted / post.counterfactual))
    )
    flat = policy.segmented_fit(series, it, slope=False)
    level_only = policy.post_period_change(flat, it.post_months)
    assert level_only["mean_change"] == pytest.approx(flat.level_change)
    assert level_only["end_change"] == pytest.approx(flat.level_change)
    assert np.isnan(level_only["months_to_zero"])


def test_placebo_calibration_counts_misses_and_widens_the_interval() -> None:
    calendar = pd.DataFrame(
        {
            "year": [2000, 2001, 2002, 2003, 2006],
            "level_change": [0.05, -0.05, 0.02, -0.02, -0.10],
            "low": [0.01, -0.09, -0.01, -0.05, -0.14],
            "high": [0.09, -0.01, 0.05, 0.01, -0.06],
            "is_true": [False, False, False, False, True],
        }
    )
    row = policy.placebo_calibration(calendar).iloc[0]
    assert row.year == 2006 and row.n_placebos == 4
    assert row.n_excluding_zero == 2 and row.expected_excluding_zero == pytest.approx(0.2)
    steps = np.log1p([0.05, -0.05, 0.02, -0.02])
    assert row.placebo_sd == pytest.approx(np.std(steps, ddof=1))
    from scipy import stats

    t = stats.t.ppf(0.975, 3)
    assert row.calibrated_low == pytest.approx(np.expm1(np.log1p(-0.10) - t * row.placebo_sd))
    assert row.calibrated_high == pytest.approx(np.expm1(np.log1p(-0.10) + t * row.placebo_sd))
    assert row.se_ratio > 1


def test_segmented_fit_uses_quasi_poisson_errors() -> None:
    import statsmodels.api as sm

    it = policy.INTERVENTIONS["points_licence"]
    series = policy.monthly_series()
    fit = policy.segmented_fit(series, it)
    frame = policy.window(series, it.pre_start, it.post_end)
    design = policy._segmented_design(frame, it.date, True, None)
    poisson = sm.GLM(frame.deaths.to_numpy(), design.to_numpy(), family=sm.families.Poisson())
    plain = poisson.fit()
    # The Poisson standard errors scaled by the square root of the Pearson dispersion: no
    # correction for autocorrelation, which the residuals do not show.
    assert fit.dispersion > 1
    se = fit.coefficients.set_index("term").se
    assert np.allclose(se.to_numpy(), np.asarray(plain.bse) * np.sqrt(fit.dispersion))
    assert policy.residual_diagnostics(fit)["ljung_box_min_p"] > 0.05


def test_trend_basis_builds_each_form() -> None:
    t = np.arange(10, dtype=float)
    bend = policy._trend_basis(t, "piecewise", (4.0,))
    # A bend continues the trend and changes its slope; a change of level is a step.
    assert list(bend) == ["t", "t_hinge1"]
    assert bend["t_hinge1"].tolist() == [0.0] * 5 + [1.0, 2.0, 3.0, 4.0, 5.0]
    shift = policy._trend_basis(t, "shift", (4.0,))
    assert shift["t_shift1"].tolist() == [0.0] * 4 + [1.0] * 6
    both = policy._trend_basis(t, "shift_bend", (4.0,))
    assert list(both) == ["t", "t_shift1", "t_hinge1"]
    two = policy._trend_basis(t, "piecewise", (2.0, 6.0))
    assert list(two) == ["t", "t_hinge1", "t_hinge2"] and two["t_hinge2"][-1] == 3
    assert list(policy._trend_basis(t, "quadratic", ())) == ["t", "t2"]
    for trend, offsets in (("linear", (3.0,)), ("shift", ()), ("shift_bend", (2.0, 6.0))):
        with pytest.raises(ValueError):
            policy._trend_basis(t, trend, offsets)


def test_pretrend_candidates_respect_the_edges_and_the_gap() -> None:
    periods = pd.date_range("2000-01-01", periods=60, freq="MS")
    pre = pd.DataFrame({"period": periods, "deaths": 1.0})
    candidates = policy.pretrend_candidates(pre)
    forms = pd.Series([form for form, _ in candidates]).value_counts()
    positions = 60 - 2 * policy.EDGE_MONTHS
    assert forms["straight"] == forms["curve"] == 1
    assert forms["bend"] == forms["shift"] == forms["shift_bend"] == positions
    gap = policy.MIN_BEND_GAP
    assert forms["two_bends"] == (positions - gap) * (positions - gap + 1) // 2
    knots = [knot for _, ks in candidates for knot in ks]
    assert min(knots) == periods[policy.EDGE_MONTHS]
    assert max(knots) == periods[-policy.EDGE_MONTHS - 1]
    for form, ks in candidates:
        if form == "two_bends":
            assert policy._months_between(*ks) >= gap


def _shifted_series(drop: float, seed: int = 2) -> pd.DataFrame:
    """Poisson counts on a straight decline with a season and a one-off change of level."""
    rng = np.random.default_rng(seed)
    periods = pd.date_range("2000-01-01", "2006-06-01", freq="MS")
    t = np.arange(len(periods))
    season = 0.12 * np.sin(2 * np.pi * (periods.month - 1) / 12)
    level = np.log1p(drop) * (periods >= pd.Timestamp("2004-01-01"))
    mu = np.exp(np.log(450) - 0.002 * t + season + level)
    return pd.DataFrame({"period": periods, "deaths": rng.poisson(mu).astype(float)})


def test_pretrend_table_finds_a_known_change_of_level() -> None:
    table = policy.pretrend_table(_shifted_series(-0.12))
    best = table.loc[table.qaic.idxmin()]
    assert best.form in ("shift", "shift_bend") and best.knot1 == pd.Timestamp("2004-01-01")
    assert best.level_shift == pytest.approx(-0.12, abs=0.04)
    chosen = table[table.best_of_form]
    assert set(chosen.form) == set(policy.PRETREND_FORMS) and len(chosen) == 6
    assert (
        chosen.weight.sum() == pytest.approx(1) and (table[~table.best_of_form].weight == 0).all()
    )
    # One dispersion for every candidate, that of the best fit with most terms; a searched
    # position costs one parameter beyond its coefficient.
    largest = table[table.n_coefficients == table.n_coefficients.max()]
    dispersion = largest.loc[largest.deviance.idxmin(), "pearson_dispersion"]
    assert (table.dispersion == max(1.0, dispersion)).all()
    straight = table[table.form == "straight"].iloc[0]
    bend = table[table.best_of_form & (table.form == "bend")].iloc[0]
    assert bend.n_parameters == straight.n_parameters + 2
    assert bend.qaic - straight.qaic == pytest.approx(
        (bend.deviance - straight.deviance) / straight.dispersion + 4
    )
    # Without a change of level, the straight line is not beaten by a wide margin.
    flat = policy.pretrend_table(_shifted_series(0.0))
    assert flat[flat.form == "straight"].delta_qaic.iloc[0] < 4


def test_weighted_changes_add_the_spread_between_fits() -> None:
    it = policy.INTERVENTIONS["points_licence"]
    series = policy.monthly_series()
    bend = policy.segmented_fit(series, it, trend="piecewise", knots=(pd.Timestamp("2003-08-01"),))
    shift = policy.segmented_fit(series, it, trend="shift", knots=(pd.Timestamp("2004-01-01"),))
    months = it.post_months
    alone = policy.weighted_changes([bend], np.array([1.0]), months)
    assert alone["mean_change"] == pytest.approx(
        policy.post_period_change(bend, months)["mean_change"]
    )
    assert alone["level_low"] == pytest.approx(bend.level_low)
    both = policy.weighted_changes([bend, shift], np.array([0.5, 0.5]), months)
    changes = [policy.log_changes(fit, months)["mean"] for fit in (bend, shift)]
    theta = np.mean([c[0] for c in changes])
    assert np.log1p(both["mean_change"]) == pytest.approx(theta)
    spread = np.mean([c[1] ** 2 + (c[0] - theta) ** 2 for c in changes])
    assert np.log1p(both["mean_high"]) == pytest.approx(theta + policy.Z95 * np.sqrt(spread))
    # The interval is wider than either fit's own, because the fits disagree.
    width = np.log1p(both["mean_high"]) - np.log1p(both["mean_low"])
    assert all(width > 2 * policy.Z95 * c[1] for c in changes)
    with pytest.raises(ValueError):
        policy.weighted_changes([bend, shift], np.array([0.5, 0.6]), months)


def test_points_licence_fits_assembles_the_published_tables(tables) -> None:
    assert set(tables) == {
        "q8_points_fit",
        "q8_points_series",
        "q8_points_pretrends",
        "q8_points_sensitivity",
        "q8_points_trend_choice",
        "q8_points_calendar_placebo",
        "q8_points_calibration",
        "q8_points_transitions",
        "q8_points_forecast",
    }
    pretrends = tables["q8_points_pretrends"]
    chosen = pretrends[pretrends.form != "weighted"]
    weighted = pretrends[pretrends.form == "weighted"].iloc[0]
    assert set(chosen.form) == set(policy.PRETREND_FORMS) and pretrends.form.iloc[-1] == "weighted"
    assert chosen.delta_qaic.is_monotonic_increasing and chosen.delta_qaic.iloc[0] == 0
    assert chosen.weight.sum() == pytest.approx(1) and (chosen.post_months == 17).all()
    # The weighted estimate is the weighted mean of the forms' on the log scale.
    assert np.log1p(weighted.mean_change) == pytest.approx(
        float(chosen.weight @ np.log1p(chosen.mean_change))
    )
    forms = chosen.set_index("form")
    # The finding the page reports: a fall at the change under every pre-trend, but a fall that
    # lasts under the change of level and wears off under the bend, which fit the earlier months
    # within a few QAIC points of each other.
    assert (chosen.level_change < 0).all() and weighted.level_high < 0
    assert forms.loc["shift", "mean_high"] < 0 < forms.loc["bend", "end_change"]
    assert 0 < forms.loc["bend", "months_to_zero"] < 17
    assert weighted.mean_low < 0 < weighted.mean_high
    assert forms.loc["bend", "delta_qaic"] < 7 < 10 < forms.loc["straight", "delta_qaic"]
    assert (chosen.ljung_box_min_p > 0.05).all() and (chosen.residual_lag1.abs() < 0.2).all()
    sens = tables["q8_points_sensitivity"].set_index("variant")
    assert list(sens.index) == ["main", "every_position", "no_slope", "negative_binomial", "long"]
    assert sens.loc["main", "mean_change"] == pytest.approx(weighted.mean_change)
    assert np.isfinite(sens.loc["long", "second_break_change"])
    assert sens.drop(index="long").second_break_change.isna().all()
    assert sens.loc["long", "n_months"] > sens.loc["main", "n_months"]
    assert sens.loc["no_slope", "mean_change"] == pytest.approx(
        sens.loc["no_slope", "level_change"]
    )
    trend = tables["q8_points_trend_choice"]
    assert trend.qaic.is_monotonic_increasing and trend.best_of_form.sum() == 6
    assert trend.weight[trend.best_of_form].sum() == pytest.approx(1)
    series = tables["q8_points_series"]
    for form in policy.PRETREND_FORMS:
        assert {f"fitted_{form}", f"counterfactual_{form}"} <= set(series.columns)
    pre = series[~series.post]
    assert np.allclose(pre.fitted_bend, pre.counterfactual_bend)
    fit = tables["q8_points_fit"]
    assert set(fit.form) == set(policy.PRETREND_FORMS)
    calibration = tables["q8_points_calibration"].set_index(["design", "measure"])
    assert list(calibration.index) == [
        ("weighted", "step"),
        ("weighted", "mean"),
        ("straight", "step"),
        ("straight", "mean"),
    ]
    assert (calibration.n_placebos == 14).all()
    assert np.allclose(calibration.expected_excluding_zero, 0.7)
    # A straight line projected 17 months ahead misses by more than its intervals allow.
    assert calibration.loc[("straight", "mean"), "n_excluding_zero"] > 2 * 0.7
    assert not {"z", "rank_z", "dispersion"} & set(tables["q8_points_forecast"].columns)
    assert not {"deaths_after", "deaths_before"} & set(tables["q8_points_transitions"].columns)


def test_calendar_placebos_use_clean_windows_at_the_same_month(tables) -> None:
    it = policy.INTERVENTIONS["points_licence"]
    series = policy.monthly_series()
    dates = policy.calendar_placebo_years(series, it)
    assert dates and all(date.month == 7 for date in dates)
    assert it.date not in dates
    for date in dates:
        start = date - pd.DateOffset(months=policy.CALENDAR_PRE_MONTHS)
        end = date + pd.DateOffset(months=it.post_months - 1)
        assert start >= series.period.min() and end <= series.period.max()
        assert not (start <= it.date <= end)  # never contains the real intervention
        # Never a month of the pandemic, whose first and last months both count.
        assert end < policy.EXCLUDED_WINDOW[0] or start > policy.EXCLUDED_WINDOW[1]
    calendar = tables["q8_points_calendar_placebo"]
    assert list(calendar.design.unique()) == list(policy.PLACEBO_DESIGNS)
    for design, fits in calendar.groupby("design"):
        assert fits.is_true.sum() == 1 and len(fits) == len(dates) + 1, design
        assert (fits.n_fits == len(fits)).all()
        assert (fits["rank"] == fits.level_change.rank(method="min")).all()
        assert (fits.mean_rank == fits.mean_change.rank(method="min")).all()
        true = fits[fits.is_true].iloc[0]
        # July 2006 has the largest step, but not outside the distribution: the next July is
        # within a few points.
        assert int(true["rank"]) == 1, design
        runner_up = fits[~fits.is_true].level_change.min()
        assert runner_up < 0 and abs(runner_up - true.level_change) < 0.05, design
    # The straight-line design is one straight segmented fit in each window.
    straight = calendar[(calendar.design == "straight") & calendar.is_true].iloc[0]
    direct = policy.segmented_fit(
        series,
        it,
        start=it.date - pd.DateOffset(months=policy.CALENDAR_PRE_MONTHS),
        end=it.date + pd.DateOffset(months=it.post_months - 1),
    )
    assert straight.level_change == pytest.approx(direct.level_change)
    assert straight.low == pytest.approx(direct.level_low)


def test_the_pandemic_window_counts_its_first_and_last_months() -> None:
    first, last = policy.EXCLUDED_WINDOW
    month = pd.DateOffset(months=1)
    assert policy._overlaps_excluded(first - 12 * month, first)
    assert policy._overlaps_excluded(last, last + 12 * month)
    assert policy._overlaps_excluded(first - month, last + month)
    assert not policy._overlaps_excluded(first - 12 * month, first - month)
    assert not policy._overlaps_excluded(last + month, last + 12 * month)


def test_seasonal_transitions_cancel_seasonality_and_rank_2006() -> None:
    series = policy.monthly_series()
    transitions = policy.seasonal_transitions(series)
    assert set(transitions.year) == set(series.period.dt.year)
    # The first and last years cannot have a twelve-month ratio on both sides.
    assert transitions.twelve_month_ratio.isna().sum() == 2
    # A year is left out when its twenty-four months, July before to June after, hold a month of
    # the pandemic: 2022 reads July to December 2021.
    assert set(transitions[transitions.excluded].year) == {2019, 2020, 2021, 2022}
    for row in transitions.itertuples():
        first = pd.Timestamp(year=row.year - 1, month=7, day=1)
        last = pd.Timestamp(year=row.year + 1, month=6, day=1)
        touches = first <= policy.EXCLUDED_WINDOW[1] and last >= policy.EXCLUDED_WINDOW[0]
        assert row.excluded == touches, row.year
    assert transitions[transitions.excluded]["rank"].isna().all()
    # Every other year with twelve months on each side is ranked: 1994 to 2024 with the series
    # to December 2025, less the four.
    ranked = transitions[transitions["rank"].notna()]
    assert len(ranked) == int(transitions.n_ranked.iloc[0]) == 27
    assert ranked.year.min() == 1994 and ranked.year.max() == 2024
    row = transitions[transitions.year == 2006].iloc[0]
    values = series.set_index("period").deaths
    after = values["2006-07-01":"2007-06-01"].sum()
    before = values["2005-07-01":"2006-06-01"].sum()
    assert row.twelve_month_ratio == pytest.approx(float(np.log(after / before)))
    assert 1 < row["rank"] <= 6  # a large fall, but not the largest in the series
    # The deadliest month of each year: usually July or August, but not always.
    by_month = series.assign(year=series.period.dt.year, month=series.period.dt.month)
    peaks = by_month.loc[by_month.groupby("year").deaths.idxmax()].set_index("year").month
    assert (transitions.set_index("year").peak_month == peaks).all()
    assert len(transitions) // 2 < transitions.peak_month.isin((7, 8)).sum() < len(transitions)


def test_forecast_validation_compares_like_with_like(tables) -> None:
    it = policy.INTERVENTIONS["points_licence"]
    series = policy.monthly_series()
    forecast = tables["q8_points_forecast"]
    n = len(policy.calendar_placebo_years(series, it)) + 1
    assert list(forecast.design.unique()) == list(policy.PLACEBO_DESIGNS)
    for design, rows in forecast.groupby("design"):
        assert rows.is_true.sum() == 1 and len(rows) == n, design
        assert (rows.predicted > 0).all() and (rows.observed > 0).all()
        assert np.allclose(rows.log_ratio, np.log(rows.observed / rows.predicted))
        true = rows[rows.is_true].iloc[0]
        assert true.log_ratio < 0  # fewer deaths than the pre-July fit projects
        assert int(true["rank"]) > 1  # other Julys undershot their own forecast by more
        # The rank is the proportional shortfall the page describes.
        assert int(true["rank"]) == int((rows.log_ratio < true.log_ratio).sum()) + 1
    # The straight-line forecast is a straight line and month terms fitted on the 60 months
    # before the July alone.
    pre = policy._pre_period(
        series, it.date - pd.DateOffset(months=policy.CALENDAR_PRE_MONTHS), it.date
    )
    ahead = policy.window(series, it.date, it.post_end)
    predicted = policy._pre_forecast(pre, ahead, "straight", ())
    straight = forecast[(forecast.design == "straight") & forecast.is_true].iloc[0]
    assert straight.predicted == pytest.approx(predicted.sum())


def test_window_starts_repeat_the_procedure(tables) -> None:
    starts = policy.window_start_fits((2000, 2002))
    assert list(starts.start_year) == [2000, 2002]
    main = tables["q8_points_pretrends"].set_index("form").loc["weighted"]
    first = starts.iloc[0]
    assert first.mean_change == pytest.approx(main.mean_change)
    assert first.level_low == pytest.approx(main.level_low)
    assert starts.iloc[1].n_months == first.n_months - 24
    assert set(starts.best_form) <= set(policy.PRETREND_FORMS)
    # The best fit's knots are published with it: one for a change of level and bend.
    best = tables["q8_points_pretrends"].iloc[0]
    assert pd.Timestamp(first.best_knot1) == pd.Timestamp(best.knot1)
    assert pd.isna(first.best_knot2)


def test_window_starts_run_from_the_series_start_to_the_last_with_room_for_every_form() -> None:
    """Every January from the first of the series to the last whose months before the change can
    hold two bends a year apart, so no start is left out by choice."""
    series = policy.monthly_series()
    it = policy.INTERVENTIONS["points_licence"]
    starts = policy.WINDOW_STARTS
    assert starts == tuple(range(starts[0], starts[-1] + 1))
    assert starts[0] == series.period.dt.year.min()
    assert it.pre_start.year in starts

    def forms(year: int) -> set[str]:
        pre = policy._pre_period(series, pd.Timestamp(year=year, month=1, day=1), it.date)
        room = policy.leaves_room_for_every_form(len(pre))
        found = {form for form, _ in policy.pretrend_candidates(pre)}
        assert room == (found == set(policy.PRETREND_FORMS)), year
        return found

    assert forms(starts[-1]) == set(policy.PRETREND_FORMS)
    assert "two_bends" not in forms(starts[-1] + 1)
