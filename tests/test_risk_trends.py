from itertools import combinations, pairwise

import numpy as np
import pandas as pd
import pytest

from dgt_stats import dgt_coding, io_exposure, io_tables, risk_trends
from dgt_stats.paths import CORES_FUEL_PATH, DGT_PROCESSED_CRASHES, ROAD_TRAFFIC_PATH


def test_joinpoint_search_recovers_known_turning_points() -> None:
    # A series that falls 2 % a year, then 12 % a year from 2003, then is flat from 2013: the
    # search has to find both turning points, and not invent a third.
    rng = np.random.default_rng(7)
    years = np.arange(1993, 2020)
    log_mu = np.log(6000) - 0.02 * (years - 1993)
    log_mu -= 0.10 * np.clip(years - 2003, 0, None)
    log_mu += 0.12 * np.clip(years - 2013, 0, None)
    counts = rng.poisson(np.exp(log_mu)).astype(float)
    fit, table = risk_trends.joinpoint_search(years, counts)
    assert len(fit.breaks) == 2
    assert abs(fit.breaks[0] - 2003) <= 1 and abs(fit.breaks[1] - 2013) <= 1
    assert int(table[table.chosen].n_breaks.iloc[0]) == 2
    segments = risk_trends.segment_changes(fit)
    assert segments.annual_change.iloc[1] == pytest.approx(np.exp(-0.12) - 1, abs=0.02)
    assert segments.low.iloc[1] < segments.annual_change.iloc[1] < segments.high.iloc[1]


def test_a_straight_line_is_one_segment_from_its_first_year() -> None:
    # Seven years of a steady fall leave room for one turning point, and the search chooses none:
    # the last segment is then the whole window.
    rng = np.random.default_rng(5)
    years = np.arange(2008, 2015)
    counts = rng.poisson(1200 * np.exp(-0.02 * (years - 2008))).astype(float)
    fit, table = risk_trends.joinpoint_search(years, counts)
    assert fit.breaks == () and table.n_breaks.max() == 1
    assert risk_trends.last_segment_start(fit) == 2008
    with_break = risk_trends._fit(years, counts, None, (2011,))
    assert risk_trends.last_segment_start(with_break) == 2011


def test_projection_interval_widens_away_from_the_fitted_years() -> None:
    rng = np.random.default_rng(3)
    years = np.arange(2000, 2020)
    counts = rng.poisson(1000 * np.exp(-0.03 * (years - 2000))).astype(float)
    fit, _ = risk_trends.joinpoint_search(years, counts)
    out = risk_trends.project(fit, np.arange(2020, 2030))
    # Relative to the expected count, the interval grows as the projection runs on, because the
    # uncertainty of the fitted slope compounds with distance.
    relative = ((out.high - out.low) / out.expected).to_numpy()
    assert (np.diff(relative) > 0).all()
    assert (out.low < out.expected).all() and (out.expected < out.high).all()


pytestmark_data = pytest.mark.skipif(
    not (io_tables.staging_path("series_annual").exists() and CORES_FUEL_PATH.exists()),
    reason="run `python scripts/ingest.py all` first",
)


@pytestmark_data
def test_annual_panel_has_every_denominator_where_its_source_runs() -> None:
    panel = risk_trends.annual_panel().set_index("year")
    assert panel.index.min() == 1993
    assert (
        panel.loc[2002:, "residents"].notna().all() and panel.loc[:2001, "residents"].isna().all()
    )
    assert panel.loc[1996:, "road_fuel_tonnes"].notna().all()
    # Plausibility of the magnitudes, so a unit slip cannot pass silently.
    assert 45e6 < panel.loc[2024, "residents"] < 52e6
    assert 20e6 < panel.loc[2024, "road_fuel_tonnes"] < 40e6


@pytestmark_data
def test_the_deaths_dgt_estimated_change_with_the_admissions_where_it_revised_its_factors() -> None:
    """Until 2010 DGT added to the deaths within 24 hours a percentage of the people admitted to
    hospital, by zone. In its own series the deaths added are, per person admitted, all but level
    between the two years in which the study says DGT revised the percentages, and no other two
    years split the estimated ones as well; from the year it counts them the share moves freely."""
    monthly = io_tables.read_table("series_monthly")
    yearly = monthly.groupby(["zone", "metric", "year"]).value.sum(min_count=12).unstack("metric")
    added = yearly.deaths_30d - yearly.deaths_24h
    first, counted = risk_trends.FIRST_YEAR, risk_trends.DEATHS_30D_COUNTED_FROM

    def stretches(share: pd.Series, revised: tuple[int, ...]) -> list[pd.Series]:
        return [share.loc[a : b - 1] for a, b in pairwise((first, *revised, counted))]

    def scatter(share: pd.Series, revised: tuple[int, ...]) -> float:
        return sum(((part - part.mean()) ** 2).sum() for part in stretches(share, revised))

    for zone in ("interurban", "urban"):
        share = (added / yearly.hospitalised_30d).loc[zone]
        pairs = combinations(range(first + 1, counted), 2)
        best = min(pairs, key=lambda revised: scatter(share, revised))
        assert best == risk_trends.DEATHS_30D_FACTORS_REVISED, zone
        assert share.loc[counted:].max() > 1.5 * share.loc[counted:].min(), zone

    def widest(share: pd.Series) -> float:
        parts = stretches(share, risk_trends.DEATHS_30D_FACTORS_REVISED)
        return max(part.max() / part.min() - 1 for part in parts)

    # Outside towns the deaths added are level per person admitted within each stretch, the last to
    # 2010 although DGT's yearbook of 2001 gave its percentages for use until 2004. Set against the
    # deaths within 24 hours they are far from level: they were not estimated from those.
    outside_towns = added.loc["interurban"]
    assert widest(outside_towns / yearly.hospitalised_30d.loc["interurban"]) < 0.02
    assert widest(outside_towns / yearly.deaths_24h.loc["interurban"]) > 0.2


@pytestmark_data
def test_every_outcome_is_paired_with_every_denominator() -> None:
    index = risk_trends.risk_index()
    pairs = set(zip(index.outcome, index.denominator))
    assert pairs == {(o, d) for o in risk_trends.OUTCOMES for d in risk_trends.DENOMINATORS}
    # Every outcome carries its own year-to-year dispersion.
    dispersion = risk_trends.year_to_year_dispersion()
    assert set(index.outcome) == set(dispersion.outcome)


@pytestmark_data
def test_risk_index_is_relative_to_the_base_year_under_every_denominator() -> None:
    index = risk_trends.risk_index()
    base = index[index.year == risk_trends.BASE_YEAR]
    assert (base.ratio_to_base == 1.0).all() and (base["index"] == 100).all()
    # The year against itself is 1 whatever its count, so neither interval has a width.
    intervals = ["ratio_poisson_low", "ratio_poisson_high", "ratio_low_yty", "ratio_high_yty"]
    assert (base[intervals] == 1.0).all(axis=None) and (base.p_value == 1.0).all()
    assert set(index.denominator) == set(risk_trends.DENOMINATORS)
    last = index[index.year == index.year.max()].set_index(["outcome", "denominator"])
    # The count's ratio is the ratio of counts; the others divide by the exposure ratio.
    count = last.loc[("deaths_30d", "count")]
    fuel = last.loc[("deaths_30d", "road_fuel")]
    panel = risk_trends.annual_panel().set_index("year")
    final, base_year = index.year.max(), risk_trends.BASE_YEAR

    def ratio(column: str) -> float:
        return panel.loc[final, column] / panel.loc[base_year, column]

    assert fuel.ratio_to_base == pytest.approx(count.ratio_to_base / ratio("road_fuel_tonnes"))
    residents = last.loc[("deaths_30d", "residents")]
    assert residents.ratio_to_base == pytest.approx(count.ratio_to_base / ratio("residents"))
    # Both intervals hold the ratio; the one allowing for an ordinary year's variation, which the
    # pages read, holds the chance-only one, which is named for what it allows for.
    poisson = index.ratio_poisson_low, index.ratio_poisson_high
    yearly = index.ratio_low_yty, index.ratio_high_yty
    assert ((poisson[0] <= index.ratio_to_base) & (index.ratio_to_base <= poisson[1])).all()
    assert ((yearly[0] <= poisson[0] + 1e-12) & (poisson[1] <= yearly[1] + 1e-12)).all()
    assert not {"ratio_low", "ratio_high", "rate_low", "rate_high"} & set(index.columns)


@pytestmark_data
def test_long_run_measures_agree_on_the_history_and_the_pandemic() -> None:
    segments = risk_trends.long_run_segments()
    for _, group in segments.groupby("measure"):
        # Each measure finds the steep decade: the fastest-falling segment is the middle one.
        assert len(group) == 3
        assert group.annual_change.idxmin() == group.index[1]
        assert group.annual_change.iloc[1] < -0.08
    series = risk_trends.long_run_series().set_index(["measure", "year"])
    # As a count 2020 is far below trend; per tonne of fuel it is within the interval.
    assert bool(series.loc[("count", 2020), "outside_interval"])
    assert series.loc[("count", 2020), "ratio"] < 0.85
    assert not bool(series.loc[("road_fuel", 2020), "outside_interval"])


@pytestmark_data
def test_the_fuel_drift_grid_is_labelled_hypothetical_and_zero_reproduces_the_trend_ratio() -> None:
    grid = risk_trends.long_run_efficiency_sensitivity()
    assert tuple(sorted(grid.hypothetical_extra_annual_gain.unique())) == (
        risk_trends.HYPOTHETICAL_GAINS
    )
    series = risk_trends.long_run_series()
    fuel = series[(series.measure == "road_fuel") & (series.period == "projected")]
    at_zero = grid[grid.hypothetical_extra_annual_gain == 0]
    assert at_zero.ratio.to_numpy() == pytest.approx(fuel.ratio.to_numpy())


@pytest.mark.skipif(
    not (DGT_PROCESSED_CRASHES.exists() and io_tables.staging_path("series_monthly").exists()),
    reason="run `python scripts/ingest.py` and `python scripts/build_tables.py` first",
)
def test_network_coverage_reproduces_the_series_and_measures_the_gap() -> None:
    coverage = risk_trends.interurban_network_coverage().set_index("year")
    # The microdata's interurban deaths are the yearbook's, year by year.
    assert (coverage.deaths_microdata == coverage.deaths_series).all()
    # Every death read as interurban (DGT's zone, and the crashes on Barcelona's rondes that the
    # 2025 records put in an urban zone, by the rule the road-type comparison reads) is inside the
    # networks, outside them or in a placeholder record, which is in neither group; there are such
    # records, and such rondes, in 2025 alone.
    parts = coverage.deaths_counted_network + coverage.deaths_outside + coverage.deaths_placeholder
    assert (parts == coverage.deaths_microdata + coverage.deaths_read_interurban).all()
    assert [int(y) for y in coverage.index[coverage.deaths_placeholder > 0]] == [2025]
    assert coverage.deaths_read_interurban.to_dict() == {
        year: (1 if year == 2025 else 0) for year in coverage.index
    }
    assert coverage.loc[2025, "deaths_placeholder"] == 10
    assert (
        coverage.deaths_municipal + coverage.deaths_other_owner <= coverage.deaths_outside
    ).all()
    # Roads outside the networks table 1.2.14 counts carry a real but minority share, in Spain
    # and without the Catalan and Basque provinces, whose owner codes the name rules read.
    for share in (coverage.outside_share, coverage.outside_share_rest):
        assert ((share > 0.02) & (share < 0.25)).all()
    # Read by the road's name, the Catalan and Basque records do not move the share by more than a
    # point.
    assert (abs(coverage.outside_share - coverage.outside_share_rest) < 0.01).all()
    # Inside: the owners the kilometres cover, and the deaths on numbered roads that the road's
    # name puts there against an owner code that depends on the outcome (in the Catalan records) or
    # follows the year (in the Basque records). The placeholder records are in neither group.
    crashes = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=risk_trends.COVERAGE_COLUMNS)
    interurban = crashes[crashes.zone == "interurban"]
    interurban = interurban[~dgt_coding.placeholder_records(interurban).to_numpy(dtype=bool)]
    measured_owner = interurban.TITULARIDAD_VIA.isin([1, 2, 3])
    by_owner = interurban[measured_owner].groupby("ANYO").n_deaths.sum()
    named = coverage.deaths_counted_network - coverage.deaths_named_in
    assert (named == by_owner.reindex(coverage.index)).all()
    assert (coverage.deaths_named_in > coverage.deaths_named_in_basque).all()
    assert (coverage.deaths_named_in_basque > 0).all()
    # The Basque part: deaths on numbered Basque roads coded to none of the measured owners.
    road = interurban.CARRETERA.astype("string").str.strip().str.upper()
    basque_numbered = interurban.COD_PROVINCIA.isin([1, 20, 48]) & road.str.match(
        r"^(?:A|AP|N|BI|GI)-[0-9IVX]"
    ).fillna(False).astype(bool)
    basque = interurban[basque_numbered & ~measured_owner].groupby("ANYO").n_deaths.sum()
    assert (coverage.deaths_named_in_basque == basque.reindex(coverage.index, fill_value=0)).all()
    # The per-fuel arm of the kilometre check is labelled as a diagnostic, not a rate.
    assert "diagnostic" in risk_trends.KM_MEASURES["per_fuel"][1]


def test_a_refitted_segment_recovers_its_slope_and_widens_with_t() -> None:
    rng = np.random.default_rng(11)
    years = np.arange(2011, 2020)
    counts = rng.poisson(1800 * np.exp(-0.02 * (years - 2011))).astype(float)
    trend = risk_trends.fit_segment(years, counts, None)
    change, low, high = trend.slope()
    assert low < np.exp(-0.02) - 1 < high and low < change < high
    assert trend.df == len(years) - 2 and trend.dispersion >= 1
    with_t = risk_trends.project_segment(trend, np.arange(2020, 2025))
    with_z = risk_trends.project_segment(
        trend, np.arange(2020, 2025), quantile=risk_trends.NORMAL_QUANTILE
    )
    # Same trend, wider interval: the t quantile for seven degrees of freedom exceeds the normal.
    assert with_t.expected.to_numpy() == pytest.approx(with_z.expected.to_numpy())
    ratio = (with_t.high - with_t.expected) / (with_z.high - with_z.expected)
    assert ratio.to_numpy() == pytest.approx(
        risk_trends.t_quantile(trend.df) / risk_trends.NORMAL_QUANTILE
    )


@pytestmark_data
def test_ordinary_variation_uses_t_with_the_scatter_fits_degrees_of_freedom() -> None:
    scatter = risk_trends.year_to_year_dispersion().set_index("outcome")
    years = risk_trends.SCATTER_YEARS[1] - risk_trends.SCATTER_YEARS[0] + 1
    assert (scatter.df_resid == years - 2).all()
    assert (scatter.dispersion_low < scatter.pearson_dispersion).all()
    assert (scatter.pearson_dispersion < scatter.dispersion_high).all()
    assert (scatter.dispersion == scatter.pearson_dispersion.clip(lower=1)).all()
    index = risk_trends.risk_index()
    row = index[(index.year == index.year.max()) & (index.denominator == "count")].iloc[0]
    base = index[
        (index.year == risk_trends.BASE_YEAR)
        & (index.denominator == "count")
        & (index.outcome == row.outcome)
    ].iloc[0]
    phi = scatter.loc[row.outcome, "dispersion"]
    spread = risk_trends.t_quantile(years - 2) * np.sqrt(
        phi * (1 / row["count"] + 1 / base["count"])
    )
    assert np.log(row.ratio_high_yty / row.ratio_to_base) == pytest.approx(spread)
    # The p-value is the same t test: below 5% exactly when the interval leaves out no change.
    later = index[index.year > risk_trends.BASE_YEAR]
    excludes = (later.ratio_low_yty > 1) | (later.ratio_high_yty < 1)
    assert ((later.p_value < 0.05) == excludes).all()


def test_a_rate_on_its_trend_reads_on_it_and_a_step_reads_above() -> None:
    # A rate falling 4% a year against an exposure growing 1% a year: continued, the later years
    # lie on the trend; with a 30% step after the fitted years they lie 30% above it, beyond its
    # range, which widens as the trend runs on.
    years = np.arange(2013, 2025)
    exposure = 1e6 * 1.01 ** (years - 2013)
    counts = np.round(9000 * 0.96 ** (years - 2013) * exposure / 1e6)
    frame = pd.DataFrame({"count": counts, "exposure": exposure}, index=years)
    window, later = frame.loc[:2019], frame.loc[2020:]
    on = risk_trends.against_trend(window, later, "count", "exposure", 4.0, 5)
    assert on.ratio_to_trend.to_numpy() == pytest.approx(1.0, abs=1e-3)
    assert on.trend_annual_change.iloc[0] == pytest.approx(-0.04, abs=1e-3)
    assert ((on.range_low < 1) & (1 < on.range_high)).all()
    assert (np.diff(on.range_high.to_numpy()) > 0).all()
    stepped = later.assign(count=later["count"] * 1.3)
    above = risk_trends.against_trend(window, stepped, "count", "exposure", 4.0, 5)
    assert above.ratio_to_trend.to_numpy() == pytest.approx(1.3, abs=2e-3)
    assert (above.ratio_to_trend_low > 1).all()
    assert (above.ratio_to_trend_low / above.ratio_to_trend).to_numpy() == pytest.approx(
        above.range_low.to_numpy()
    )


def test_holm_and_the_detectable_change() -> None:
    assert risk_trends.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    # With many degrees of freedom the change found four times in five approaches the normal
    # value, (1.96 + 0.84) standard errors; with few it is larger.
    normal = np.exp((1.959964 + 0.841621) * 0.04)
    assert risk_trends.detectable_change(0.04, 2000) == pytest.approx(normal, rel=1e-3)
    assert risk_trends.detectable_change(0.04, 5) > normal


@pytestmark_data
def test_admissions_split_by_zone_and_by_vehicle_add_up() -> None:
    panel = risk_trends.annual_panel().set_index("year")
    zones = panel.hospitalised_interurban + panel.hospitalised_urban
    assert (zones == panel.hospitalised_30d).all()
    # Personal mobility vehicles have a column only from 2020; they and the other vehicles are
    # left out together, and the rest of the admitted are everyone else.
    pmv = panel.hospitalised_pmv
    assert pmv.loc[:2019].isna().all() and pmv.loc[2020:].notna().all()
    assert (panel.hospitalised_pmv_other >= pmv.fillna(0)).all()
    parts = panel.hospitalised_without_pmv_other + panel.hospitalised_pmv_other
    assert (parts == panel.hospitalised_30d).all()
    assert (panel.hospitalised_motorcycle < panel.hospitalised_without_pmv_other).all()


@pytestmark_data
def test_the_trend_reading_continues_the_scatter_windows_trend() -> None:
    reading = risk_trends.trend_reading()
    # Deaths and admissions under every denominator. Injury crashes are left out: over the
    # scatter window their count rose mainly through a step in recorded urban crashes, while
    # interurban ones fell, which their trend would carry on into later years.
    assert set(zip(reading.outcome, reading.denominator)) == {
        (o, d) for o in risk_trends.TREND_OUTCOMES for d in risk_trends.DENOMINATORS
    }
    assert "crashes" in risk_trends.OUTCOMES and "crashes" not in risk_trends.TREND_OUTCOMES
    panel = risk_trends.annual_panel().set_index("year")
    first = risk_trends.SCATTER_YEARS[0]
    crashes = panel.loc[[first, first + 3], ["crashes_urban", "crashes_interurban"]]
    urban, interurban = (crashes.iloc[1] / crashes.iloc[0] - 1).to_numpy()
    assert urban > 0.2 and interurban < 0
    assert (reading.year > risk_trends.SCATTER_YEARS[1]).all()
    assert (reading.ratio_to_trend == reading["count"] / reading.expected).all()
    # Each count carries its own scatter, as in the comparison with the base year.
    scatter = risk_trends.year_to_year_dispersion().set_index("outcome").dispersion
    assert (reading.dispersion == reading.outcome.map(scatter)).all()


@pytestmark_data
def test_the_trend_reading_backtest_rebuilds_the_reading_over_earlier_stretches() -> None:
    backtest = risk_trends.trend_reading_backtest()
    reading = risk_trends.trend_reading()
    horizon = risk_trends.backtest_horizon()
    span = risk_trends.SCATTER_YEARS[1] - risk_trends.SCATTER_YEARS[0]
    panel = risk_trends.annual_panel().set_index("year")
    # Every stretch as long as the scatter window whose projected years all fall before 2020,
    # each read one to ``horizon`` years ahead; a denominator from its own first year.
    assert list(backtest.columns) == [*reading.columns[:9], "horizon", *reading.columns[9:]] + [
        "outside_interval"
    ]
    assert ((backtest.last_year - backtest.first_year) == span).all()
    assert (backtest.year == backtest.last_year + backtest.horizon).all()
    assert set(backtest.horizon) == set(range(1, horizon + 1))
    assert backtest.year.max() == risk_trends.BASE_YEAR
    for key, (column, _, _) in risk_trends.DENOMINATORS.items():
        rows = backtest[backtest.denominator == key]
        first = int(panel.index.min()) if column is None else int(panel[column].first_valid_index())
        ends = range(first + span, risk_trends.BASE_YEAR - horizon + 1)
        assert sorted(rows.last_year.unique()) == list(ends), key
        assert len(rows) == len(ends) * horizon * len(risk_trends.TREND_OUTCOMES), key
    outside = (backtest.ratio_to_trend < backtest.range_low) | (
        backtest.ratio_to_trend > backtest.range_high
    )
    assert (outside == backtest.outside_interval).all()
    # Each stretch is read exactly as the published reading is built over its own years.
    end = int(backtest.last_year.max())
    rebuilt = backtest[backtest.last_year == end].drop(columns=["horizon", "outside_interval"])
    pd.testing.assert_frame_equal(
        rebuilt.reset_index(drop=True),
        risk_trends.trend_reading((end - span, end), ahead=horizon),
    )
    # Limited to the years ahead, the published reading is unchanged.
    pd.testing.assert_frame_equal(
        risk_trends.trend_reading(ahead=horizon),
        reading[reading.year <= risk_trends.SCATTER_YEARS[1] + horizon].reset_index(drop=True),
    )
    # Admissions per tonne of fuel, the readings the long-run page gives: their rebuilt ranges
    # missed few years, but each stretch carries its own scatter, at least twice the published
    # reading's, so those ranges were wider than the published ones at every horizon; read
    # against the published ranges instead, the same years miss more than chance allows from
    # two years ahead. The published gaps are read by how many rebuilt readings were at least as
    # far off as far ahead.
    coverage = risk_trends.projection_coverage(backtest, by=("outcome", "denominator"))
    fuel = backtest[backtest.denominator == "road_fuel"]
    for outcome in ("hospitalised_30d", "hospitalised_without_pmv_other"):
        rows = fuel[fuel.outcome == outcome]
        published = reading[(reading.outcome == outcome) & (reading.denominator == "road_fuel")]
        published = published.set_index(published.year - risk_trends.SCATTER_YEARS[1])
        own = coverage[(coverage.outcome == outcome) & (coverage.denominator == "road_fuel")]
        assert int(own.outside.max()) <= 2, outcome
        assert (rows.dispersion > 2 * published.dispersion.iloc[0]).all(), outcome
        assert (rows.range_high > rows.horizon.map(published.range_high)).all(), outcome
        narrow = risk_trends.projection_coverage(
            rows.assign(
                outside_interval=risk_trends.outside_ranges(rows, published, "ratio_to_trend")
            ),
            by=("outcome",),
        )
        assert risk_trends.held_horizon(narrow) == 1, outcome
        assert not narrow.held.iloc[1:].any(), outcome
        gap = float(published.loc[horizon, "ratio_to_trend"])
        far, years = risk_trends.as_far_off(
            fuel, outcome, horizon, gap, key="outcome", column="ratio_to_trend"
        )
        assert years == 12 and 0 < far < years / 2, outcome
    rows = coverage[(coverage.outcome == "deaths_30d") & (coverage.denominator == "road_fuel")]
    assert risk_trends.held_horizon(rows) == 1
    # Deaths as a count missed more than chance allows already one year ahead.
    rows = coverage[(coverage.outcome == "deaths_30d") & (coverage.denominator == "count")]
    assert risk_trends.held_horizon(rows) == 0


@pytestmark_data
def test_both_splits_of_deaths_per_tonne_multiply_to_it() -> None:
    split = risk_trends.frequency_severity()
    assert (split.frequency_index * split.severity_index / 100).to_numpy() == pytest.approx(
        split.deaths_per_fuel_index.to_numpy()
    )
    assert (
        split.hospitalised_per_fuel_index * split.deaths_per_hospitalised_index / 100
    ).to_numpy() == pytest.approx(split.deaths_per_fuel_index.to_numpy())


@pytestmark_data
def test_the_projection_continues_the_last_segment_refitted_on_its_own_years() -> None:
    series = risk_trends.long_run_series()
    segments = risk_trends.long_run_segments()
    panel = risk_trends.annual_panel().set_index("year")
    for measure, block in series.groupby("measure"):
        projected = block[block.period == "projected"]
        start = int(segments[segments.measure == measure].start.iloc[-1])
        assert (projected.projection_start == start).all()
        column, _, _, numerator, _ = risk_trends.LONG_RUN_MEASURES[measure]
        window = panel.loc[start : risk_trends.BASE_YEAR]
        offset = None if column is None else np.log(window[column].to_numpy(dtype=float))
        trend = risk_trends.fit_segment(
            window.index.to_numpy(), window[numerator].to_numpy(dtype=float), offset
        )
        assert projected.projection_dispersion.iloc[0] == pytest.approx(trend.dispersion)
        # A year lies outside its range exactly when its ratio leaves range_low..range_high.
        outside = (projected.ratio < projected.range_low) | (projected.ratio > projected.range_high)
        assert (outside == projected.outside_interval).all()
    sensitivity = risk_trends.long_run_projection_sensitivity()
    main = sensitivity[sensitivity.variant == "main"].set_index(["measure", "year"])
    shown = series[series.period == "projected"].set_index(["measure", "year"])
    assert main.ratio.to_numpy() == pytest.approx(shown.loc[main.index].ratio.to_numpy())
    within_day = sensitivity[sensitivity.variant == "deaths_24h"]
    assert set(within_day.measure) == {"count", "road_fuel"}
    # Each measure's last segment also starts where the other measure turns, and a year either
    # side of its own turning point.
    for measure, block in sensitivity.groupby("measure"):
        own = int(segments[segments.measure == measure].start.iloc[-1])
        other = {int(s) for s in segments[segments.measure != measure].start.iloc[-1:]}
        starts = {int(v.removeprefix("start_")) for v in block.variant if v.startswith("start_")}
        assert starts == ({own - 1, own + 1} | other) - {own}
        for variant, rows in block[block.variant.str.startswith("start_")].groupby("variant"):
            assert (rows.segment_start == int(variant.removeprefix("start_"))).all()
    assert set(sensitivity.variant) == {
        "main",
        "start_2010",
        "start_2011",
        "start_2012",
        "start_2013",
        "start_2014",
        "deaths_24h",
    }


@pytestmark_data
def test_the_backtest_rebuilds_each_projection_from_each_earlier_year() -> None:
    every = risk_trends.long_run_projection_backtest()
    assert set(every.measure) == set(risk_trends.LONG_RUN_MEASURES)
    backtest = every[every.measure == "road_fuel"].reset_index(drop=True)
    pd.testing.assert_frame_equal(backtest, risk_trends.long_run_projection_backtest("road_fuel"))
    first = risk_trends.LONG_RUN_MEASURES["road_fuel"][2]
    # As far ahead as the last year with deaths lies from the end of the fit.
    horizon = risk_trends.backtest_horizon()
    panel = risk_trends.annual_panel()
    assert horizon == int(panel.year.max()) - risk_trends.BASE_YEAR
    # From the first window with room for a turning point to the last whose projected years all
    # fall before 2020, each origin projected one to ``horizon`` years ahead, for each measure from
    # its own first year.
    for measure, rows in every.groupby("measure"):
        start = risk_trends.LONG_RUN_MEASURES[measure][2]
        origins = range(start + 2 * (risk_trends.MIN_SEGMENT_YEARS - 1), 2019 - horizon + 1)
        assert sorted(rows.origin.unique()) == list(origins), measure
        assert len(rows) == len(origins) * horizon, measure
    origins = range(first + 2 * (risk_trends.MIN_SEGMENT_YEARS - 1), 2019 - horizon + 1)
    assert (every.year == every.origin + every.horizon).all()
    assert set(every.horizon) == set(range(1, horizon + 1))
    assert every.year.max() == risk_trends.BASE_YEAR
    outside = (every.ratio < every.range_low) | (every.ratio > every.range_high)
    assert (outside == every.outside_interval).all()
    # Each origin runs the joinpoint search on the years up to it alone: the last one, 2013, finds
    # 2003 and 2009, not the full fit's 2002 and 2011, whose last segment its window is too short
    # to hold. An origin whose window has no turning point projects the whole window.
    last = backtest[backtest.origin == origins[-1]].iloc[0]
    column, _, start, numerator, _ = risk_trends.LONG_RUN_MEASURES["road_fuel"]
    window = panel.set_index("year").loc[start : origins[-1]]
    fit, _ = risk_trends.joinpoint_search(
        window.index.to_numpy(),
        window[numerator].to_numpy(dtype=float),
        np.log(window[column].to_numpy(dtype=float)),
    )
    assert last.breaks == " ".join(str(b) for b in fit.breaks)
    assert last.segment_start == risk_trends.last_segment_start(fit)
    assert origins[-1] == 2013 and last.breaks == "2003 2009" and last.segment_start == 2009
    straight = backtest[backtest.breaks.isna() | (backtest.breaks.astype(str) == "")]
    assert (straight.segment_start == first).all()
    # Before the pandemic these ranges missed most years at the two farthest horizons, those of
    # the long-run page's last two years, against the one in twenty a 95% range allows; they held
    # one year ahead, for both measures, and no further.
    far = backtest[backtest.horizon >= horizon - 1]
    assert far.outside_interval.mean() > 0.5
    coverage = risk_trends.projection_coverage(every)
    for measure in risk_trends.LONG_RUN_MEASURES:
        assert risk_trends.held_horizon(coverage, measure) == 1, measure
    # The per-measure backtests are computed once; computed again, they are the same.
    risk_trends._projection_backtest.cache_clear()
    pd.testing.assert_frame_equal(every, risk_trends.long_run_projection_backtest())


def test_ranges_hold_where_they_miss_no_more_years_than_chance_allows() -> None:
    """A horizon's ranges hold when a 95% range would miss at least as many of its years with a
    chance of 5% or more (an exact binomial test), and the held horizon is the last of an unbroken
    run of held horizons from one year ahead."""
    rows = []
    # Twelve origins: one year ahead 1 miss, two years ahead 2, three years ahead 4, four 0.
    for horizon, misses in ((1, 1), (2, 2), (3, 4), (4, 0)):
        for origin in range(12):
            rows.append(
                {
                    "measure": "road_fuel",
                    "origin": origin,
                    "horizon": horizon,
                    "outside_interval": origin < misses,
                    "ratio": 1.0 + 0.01 * (origin + 1) * (1 if origin % 2 else -1),
                }
            )
    backtest = pd.DataFrame(rows)
    coverage = risk_trends.projection_coverage(backtest).set_index("horizon")
    assert list(coverage.outside) == [1, 2, 4, 0] and (coverage.years == 12).all()
    assert coverage.expected_outside.iloc[0] == pytest.approx(0.6)
    # P(at least 2 of 12) = 1 - 0.95**12 - 12 * 0.05 * 0.95**11, about 0.118; at least 4, 0.002.
    assert coverage.loc[2, "p_value"] == pytest.approx(1 - 0.95**12 - 12 * 0.05 * 0.95**11)
    assert coverage.loc[4, "p_value"] == 1.0
    assert list(coverage.held) == [True, True, False, True]
    # Held one and two years ahead, not three: the fourth horizon's hold does not extend the run.
    assert risk_trends.held_horizon(coverage.reset_index(), "road_fuel") == 2
    none = coverage.reset_index().assign(held=False)
    assert risk_trends.held_horizon(none, "road_fuel") == 0
    # How many years at a horizon lay at least as far from their projection, either way on the
    # logarithmic scale: one year ahead the gaps are 1% to 12%, alternately below and above.
    assert risk_trends.as_far_off(backtest, "road_fuel", 1, 1.10) == (3, 12)
    assert risk_trends.as_far_off(backtest, "road_fuel", 1, 1 / 1.10) == (3, 12)
    with pytest.raises(ValueError):
        risk_trends.as_far_off(backtest, "count", 1, 1.1)
    # The trend reading's backtest names its rows by outcome and holds its ratios in another
    # column; the count is the same.
    reading = backtest.rename(columns={"measure": "outcome", "ratio": "ratio_to_trend"})
    assert risk_trends.as_far_off(
        reading, "road_fuel", 1, 1.10, key="outcome", column="ratio_to_trend"
    ) == (3, 12)


def test_a_backtest_can_be_read_against_the_published_ranges() -> None:
    """Each rebuilt year's ratio is set against the published range at its own horizon, so that a
    backtest whose own ranges were wider shows how ranges as narrow would have fared."""
    backtest = pd.DataFrame(
        {
            "horizon": [1, 1, 2, 2],
            "ratio": [1.05, 0.85, 1.15, 0.95],
            "range_low": [0.8, 0.8, 0.7, 0.7],
            "range_high": [1.25, 1.25, 1.4, 1.4],
        }
    )
    published = pd.DataFrame(
        {"range_low": [0.9, 0.88], "range_high": [1.1, 1.12]},
        index=pd.Index([1, 2], name="horizon"),
    )
    outside = risk_trends.outside_ranges(backtest, published)
    assert list(outside) == [False, True, True, False]
    # Read against their own, wider ranges, none of these years was outside.
    own = (backtest.ratio < backtest.range_low) | (backtest.ratio > backtest.range_high)
    assert not own.any()
    coverage = risk_trends.projection_coverage(
        backtest.assign(measure="count", outside_interval=outside)
    )
    assert list(coverage.outside) == [1, 1]
    # A horizon the published ranges do not reach cannot be read.
    with pytest.raises(ValueError, match="no published range"):
        risk_trends.outside_ranges(backtest.assign(horizon=[1, 1, 2, 3]), published)


@pytestmark_data
def test_the_long_run_series_says_how_far_ahead_its_ranges_held() -> None:
    series = risk_trends.long_run_series()
    coverage = risk_trends.projection_coverage(risk_trends.long_run_projection_backtest())
    for measure, block in series.groupby("measure"):
        assert (block.horizon == block.year - risk_trends.BASE_YEAR).all()
        assert (block[block.period == "projected"].horizon >= 1).all()
        assert (block[block.period == "fitted"].horizon <= 0).all()
        assert set(block.held_horizon) == {risk_trends.held_horizon(coverage, measure)}


@pytest.mark.skipif(
    not (ROAD_TRAFFIC_PATH.exists() and io_tables.staging_path("series_monthly").exists()),
    reason="run `python scripts/ingest.py all` first",
)
@pytestmark_data
def test_the_kilometre_check_runs_when_the_search_finds_no_turning_point() -> None:
    # Fitted to 2008-2014 alone, neither measure has a turning point: the projection continues
    # the whole window.
    check = risk_trends.km_trend_check(last_pre_year=2014)
    assert set(check.measure) == {"per_km", "per_fuel"}
    assert (check.breaks == "").all()
    assert (check.projection_start == risk_trends.KM_FIRST_YEAR).all()
    assert check.projected.any() and check.year.max() > 2014


@pytest.mark.skipif(
    not io_exposure.staging_path("km_medios_serie").exists(),
    reason="run `python scripts/ingest.py exposure` first",
)
@pytestmark_data
def test_dgts_kilometre_exercises_are_compared_only_within_one_method() -> None:
    series = io_exposure.read_exposure("km_medios_serie")
    latest = series[series.release == series.release.max()]
    assert sorted(latest.year.unique()) == [2022, 2023, 2024, 2025]
    assert series.vehicle_group.notna().all()
    check = risk_trends.km_crosscheck().set_index("year")
    # The car mean of the first year is the 2022 release's fleet-weighted mean, to the kilometre:
    # where the row comes from, not whether the years compare.
    assert check.loc[2022, "car_mean_km"] == 13_073
    # Light trucks are left out of that check, for what the archived files show: the 2022 workbook
    # gives them about 53 million vehicle-km more than table 5's 2022 row and its heavy trucks and
    # tractor units (one type in the workbook) as many fewer, within table 5's rounding, so the two
    # class some vehicles differently, and the workbook's light-truck mean is about 20 km above
    # table 6's.
    assert "Camión hasta 3.500Kg" not in risk_trends.KM_SERIES_SAME_TYPES
    workbook = io_exposure.read_exposure("km_medios_2022").groupby("vehicle_type")
    workbook = workbook[["n_vehicles", "vehicle_km"]].sum()
    table_5 = io_exposure.read_exposure("km_vehiculos_km")
    table_5 = table_5[(table_5.release == table_5.release.max()) & (table_5.year == 2022)]
    table_5 = table_5.set_index("vehicle_group").vehicle_km
    light = workbook.loc["Camión hasta 3.500Kg"]
    light_gap = float(light.vehicle_km - table_5["light_truck"])
    heavy_gap = float(
        table_5[["heavy_truck", "tractor_unit"]].sum()
        - workbook.loc["Camión más de 3.500Kg", "vehicle_km"]
    )
    assert light_gap == pytest.approx(53e6, abs=1e6)
    assert abs(heavy_gap - light_gap) <= 3 * risk_trends.KM_TOTAL_TOLERANCE
    table_6 = latest[latest.year == 2022].set_index("vehicle_group").mean_km
    light_mean = float(light.vehicle_km / light.n_vehicles)
    assert light_mean - float(table_6["light_truck"]) == pytest.approx(20, abs=1)
    # 2022 and 2023 followed one approach, 2024 another method and 2025 an exercise of its own, so
    # only one step is like for like.
    assert check.comparable_with_year_before.tolist() == [False, True, False, False]
    assert check.loc[2022, "method"] == check.loc[2023, "method"]
    assert (
        len({check.loc[2023, "method"], check.loc[2024, "method"], check.loc[2025, "method"]}) == 3
    )
    # No change is taken over the span: every change is from the year before.
    assert not [c for c in check.columns if c.endswith("_ratio") or "per_bn_km" in c]
    assert check.loc[2023, "car_mean_change"] == pytest.approx(12_950 / 13_073 - 1)
    assert check.loc[2025, "car_mean_change"] == pytest.approx(11_806 / 12_295 - 1)
    # Table 5 of the 2025 release gives every exercise's vehicle-km, 2023's among them, and each
    # release's own figure for its own year within table 5's rounding.
    assert check.billion_km.notna().all()
    assert check.loc[2023, "billion_km"] == pytest.approx(409.717, abs=1e-3)
    detail = io_exposure.read_exposure("km_medios_tipo").groupby("year").total_km.sum() / 1e9
    for year in (2024, 2025):
        assert check.loc[year, "billion_km"] == pytest.approx(detail[year], abs=4e-3)
    fuel = check.road_fuel_tonnes
    km = check.billion_km
    for year in (2023, 2024, 2025):
        step = (km[year] / km[year - 1]) / (fuel[year] / fuel[year - 1]) - 1
        assert check.loc[year, "km_per_tonne_change"] == pytest.approx(step)
