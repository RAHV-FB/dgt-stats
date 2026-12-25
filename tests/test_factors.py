from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from dgt_stats import factors, io_reports, rates, risk_trends
from dgt_stats.paths import DGT_PROCESSED_CRASHES, TABLES_DIR


def _shares(values: dict[int, tuple[float, float]]) -> pd.DataFrame:
    rows = [
        {"year": y, "zone": "urban", "factor": "Alcohol", "crashes": c, "all_crashes": t}
        for y, (c, t) in values.items()
    ]
    frame = pd.DataFrame(rows)
    frame["share"] = frame.crashes / frame.all_crashes
    frame["zone_label"] = "Urban streets"
    return frame


def test_break_rule_splits_runs_at_jumps_and_at_untestable_changes(monkeypatch) -> None:
    # A smooth series with one 60 % jump in 2016, then counts that fall below the testable minimum.
    values = {
        2014: (1000, 40000),
        2015: (1020, 40000),
        2016: (1640, 40000),
        2017: (1660, 40000),
        2018: (150, 40000),
        2019: (160, 40000),
    }
    monkeypatch.setattr(factors, "factor_shares", lambda: _shares(values))
    changes = factors.factor_consistency().set_index("to_year")
    assert not changes.loc[2015, "is_break"]
    assert changes.loc[2016, "is_break"] and changes.loc[2016, "jump"]
    assert changes.loc[2018, "is_break"] and changes.loc[2018, "too_few"]
    windows = factors.comparable_windows()
    runs = list(zip(windows.first_year, windows.last_year))
    assert runs == [(2014, 2015), (2016, 2017), (2018, 2018), (2019, 2019)]
    assert windows.set_index("first_year").loc[2018, "too_few"]


def test_severity_row_splits_speed_from_the_rest() -> None:
    row = factors._severity_row(2020, "urban", 1000, 50, 21000, 150, "test")
    assert row["other_crashes"] == 20000 and row["other_deaths"] == 100
    assert row["speed_deaths_per_100"] == pytest.approx(5.0)
    assert row["other_deaths_per_100"] == pytest.approx(0.5)
    assert row["rate_ratio"] == pytest.approx(10.0)
    assert row["ratio_low"] < 10.0 < row["ratio_high"]


def test_a_crash_of_no_known_road_type_is_not_counted_as_another() -> None:
    zone = pd.Series(["urban", "interurban", "interurban"], dtype="string")
    codes = pd.Series([pd.NA, 3, 6], dtype="Int64")
    road_types = factors.report_road_type(zone, codes)
    assert road_types.tolist() == ["urban", "dual_carriageway", "other_interurban"]
    for changed_zone, changed_codes in (
        (zone.where([True, False, True]), codes),  # a crash without a zone
        (zone.where([True, False, True], "rural"), codes),  # or in one the report does not have
        (zone, codes.where([True, True, False])),  # an interurban crash without a road type
    ):
        with pytest.raises(ValueError, match="1 crashes have no known road type"):
            factors.report_road_type(changed_zone, changed_codes)


def test_a_crash_without_a_province_is_not_taken_into_the_report_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "crashes.parquet"
    crashes = pd.DataFrame({"COD_PROVINCIA": [8, 28, 48, 50], "ANYO": 2020})
    monkeypatch.setattr(factors, "PROCESSED_CRASHES", path)
    crashes.to_parquet(path)
    assert factors._scoped_crashes(["ANYO"]).COD_PROVINCIA.tolist() == [28, 50]
    crashes.assign(COD_PROVINCIA=[8, None, 48, 50]).to_parquet(path)
    with pytest.raises(ValueError, match="1 crashes have no province"):
        factors._scoped_crashes(["ANYO"])


def test_a_crash_without_a_zone_is_not_left_out_of_the_urban_parts(monkeypatch) -> None:
    codes = [*factors.URBAN_PARTS, 1, 2]
    zones = [*["urban"] * len(factors.URBAN_PARTS), "interurban", "urban"]
    crashes = pd.DataFrame({"ANYO": 2020, "zone": zones, "ZONA": codes, "n_deaths": 0})
    monkeypatch.setattr(factors, "pooled_years", lambda: (2020, 2020))
    monkeypatch.setattr(factors, "_scoped_crashes", lambda columns: crashes)
    assert factors.urban_zone_parts().crashes.sum() == len(crashes) - 1
    crashes.loc[len(crashes) - 1, "zone"] = None
    with pytest.raises(ValueError, match="1 crashes have no zone"):
        factors.urban_zone_parts()


def test_the_turning_year_is_the_last_before_a_fall_that_lasts() -> None:
    def series(*values: float) -> pd.Series:
        return pd.Series(values, index=range(2014, 2014 + len(values)))

    # Up and down within a band, then lower in every later year than in any year before.
    assert factors.turning_year(series(18.6, 17.7, 19.3, 17.5, 18.5, 16.5, 14.4)) == 2018
    # One low year at the end is not a fall yet, and a fall that recovers is not one either.
    for values in ((18.6, 17.7, 19.3, 18.5, 14.4), (17.7, 18.6, 14.4, 14.3, 17.8)):
        with pytest.raises(ValueError, match="no year after which every share is lower"):
            factors.turning_year(series(*values))


pytestmark_data = pytest.mark.skipif(
    not (io_reports.SPEED_REPORT_STAGING.exists() and DGT_PROCESSED_CRASHES.exists()),
    reason="run `python scripts/ingest.py all` and `python scripts/build_tables.py` first",
)


@pytestmark_data
def test_scoped_microdata_reproduce_the_report_totals() -> None:
    micro = factors.scoped_microdata_totals()
    report = factors.report_totals().set_index(["year", "zone"])
    by_year = micro.groupby("year")[["crashes", "deaths"]].sum()
    for year in sorted(set(micro.year) & set(report.index.get_level_values("year"))):
        assert by_year.loc[year, "crashes"] == report.loc[(year, "all"), "crashes"]
        assert by_year.loc[year, "deaths"] == report.loc[(year, "all"), "deaths"]


@pytestmark_data
def test_the_report_records_the_five_factors_the_pages_count(monkeypatch) -> None:
    report = factors._report()
    shares = factors.factor_shares()
    assert set(shares.factor) == set(factors.FACTOR_LABELS.values())
    assert len(factors.FACTOR_LABELS) + len(factors.OMITTED_FACTORS) == 5
    factor_rows = report.breakdown == "factors"
    # A report without the drug series, or with a factor the pages do not know, stops the build.
    dropped = report[~(factor_rows & report.category.isin(factors.OMITTED_FACTORS))]
    added = pd.concat(
        [report, report[factor_rows & (report.category == "Alcohol")].assign(category="Sueño")]
    )
    for changed in (dropped, added):
        monkeypatch.setattr(factors, "_report", lambda changed=changed: changed)
        with pytest.raises(ValueError, match="speed report: factor labels"):
            factors.factor_shares()


@pytestmark_data
def test_the_road_type_ratios_cover_every_year_both_sources_do(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, last = factors.pooled_years()
    micro = factors.scoped_microdata_totals()
    assert (first, last) == (micro.year.min(), factors.report_totals().year.max()) == (2016, 2023)
    table = factors.speed_severity()
    by_type = table[table.totals_source == "microdata"].groupby("road_type").year
    assert len(by_type) == 3
    assert all(list(years) == list(range(first, last + 1)) for _, years in by_type)
    assert set(factors.speed_severity_pooled().year) == {f"{first}-{last}"}
    # A road type without records in one of those years stops the build; it is not left out.
    gap = micro[~((micro.year == 2019) & (micro.road_type == "motorway"))]
    monkeypatch.setattr(factors, "scoped_microdata_totals", lambda: gap)
    with pytest.raises(KeyError):
        factors.speed_severity()


@pytestmark_data
def test_speed_severity_is_higher_everywhere_and_adjustment_shrinks_it() -> None:
    pooled = factors.speed_severity_pooled().set_index("road_type")
    detail = pooled.drop(index="adjusted")
    assert (detail.rate_ratio > 1).all()
    adjusted = pooled.loc["adjusted"]
    # Speed crashes concentrate on deadlier roads, so allowing for road type lowers the ratio.
    assert adjusted.rate_ratio < adjusted.crude_ratio
    assert adjusted.ratio_low > 1
    # The road-type intervals allow for year-to-year variation: the Poisson interval widened by
    # the square root of each road type's dispersion, around the same pooled ratio. The
    # dispersion is estimated from the same eight years, so the quantile is Student's t on its
    # 7 degrees of freedom, not the normal one.
    z = stats.norm.ppf(0.975)
    for road_type, row in detail.iterrows():
        poisson = rates.rate_ratio(
            row.speed_deaths, row.speed_crashes, row.other_deaths, row.other_crashes
        )
        assert row.rate_ratio == pytest.approx(poisson[0])
        assert row.dispersion >= 1 and row.df == 7
        widening = np.log(row.ratio_high / row.rate_ratio) / np.log(poisson[2] / poisson[0])
        expected = np.sqrt(row.dispersion) * risk_trends.t_quantile(row.df) / z
        assert widening == pytest.approx(expected), road_type
    # With it the dual-carriageway ratio is above one but not clearly so.
    dual = detail.loc["dual_carriageway"]
    assert dual.ratio_low < 1 < dual.rate_ratio
    assert (detail.drop(index="dual_carriageway").ratio_low > 1).all()
    # One ratio for every road type does not fit: the ratios differ by more than chance, and
    # letting them differ removes most of the extra variation. Under quasi-likelihood the
    # likelihood-ratio statistic is scaled by the dispersion of the model in which they differ.
    assert adjusted.heterogeneity_df == 3 and adjusted.heterogeneity_p < 0.001
    f_statistic = (
        adjusted.heterogeneity_lr / adjusted.heterogeneity_df / adjusted.dispersion_by_road_type
    )
    assert adjusted.heterogeneity_f == pytest.approx(f_statistic)
    assert adjusted.heterogeneity_p == pytest.approx(
        stats.f.sf(f_statistic, adjusted.heterogeneity_df, adjusted.heterogeneity_df_resid)
    )
    assert adjusted.dispersion_by_road_type < adjusted.dispersion / 2
    assert detail.rate_ratio.min() < adjusted.rate_ratio < detail.rate_ratio.max()


def test_mantel_haenszel_compares_only_within_strata() -> None:
    # Two strata with the same ratio, 3, but different mixes: the crude ratio is pulled away from
    # it by the mix, the Mantel-Haenszel ratio is not.
    events_1 = pd.Series([30.0, 6.0])
    exposure_1 = pd.Series([1000.0, 1000.0])
    events_0 = pd.Series([10.0, 20.0])
    exposure_0 = pd.Series([1000.0, 10000.0])
    crude = (events_1.sum() / exposure_1.sum()) / (events_0.sum() / exposure_0.sum())
    assert crude == pytest.approx(6.6)
    adjusted = factors.mantel_haenszel_rate_ratio(events_1, exposure_1, events_0, exposure_0)
    assert adjusted == pytest.approx(3.0)


def test_threshold_robustness_is_read_from_the_changes_and_counts() -> None:
    # Interurban: rises of 10% and 22%; urban: a 60% jump. Every run stays the same between
    # the largest change that is not a break and the smallest that is one.
    rows = []
    for zone, values in {
        "interurban": [(1000, 40000), (1100, 40000), (1342, 40000)],
        "urban": [(700, 40000), (720, 40000), (1152, 40000)],
    }.items():
        for year, (crashes, total) in zip((2014, 2015, 2016), values):
            rows.append(
                {
                    "year": year,
                    "zone": zone,
                    "factor": "Alcohol",
                    "crashes": crashes,
                    "all_crashes": total,
                }
            )
    shares = pd.DataFrame(rows)
    shares["share"] = shares.crashes / shares.all_crashes
    shares["zone_label"] = shares.zone
    robust = factors.threshold_robustness(shares)
    assert robust["ratio_low"] == pytest.approx(1.22)
    assert (robust["low"].zone, int(robust["low"].to_year)) == ("interurban", 2016)
    assert robust["ratio_high"] == pytest.approx(1.6)
    assert (robust["high"].zone, int(robust["high"].to_year)) == ("urban", 2016)
    assert robust["min_crashes_high"] == 700

    def runs(ratio: float) -> list[tuple[str, int, int]]:
        windows = factors.comparable_windows(break_ratio=ratio, shares=shares)
        return list(zip(windows.zone, windows.first_year, windows.last_year))

    assert runs(robust["ratio_low"]) == runs(robust["ratio_high"] - 1e-9) == runs(1.25)
    assert runs(robust["ratio_low"] - 1e-9) != runs(1.25)
    assert runs(robust["ratio_high"]) != runs(1.25)


def test_share_trends_fit_a_steady_change_within_each_run() -> None:
    # A share that grows by exactly 5% a year: the trend is the change between the end years,
    # and the dispersion, below chance, is floored at 1.
    values = {year: (round(1000 * 1.05 ** (year - 2014)), 40000) for year in range(2014, 2020)}
    trends = factors.share_trends(_shares(values))
    assert len(trends) == 1
    row = trends.iloc[0]
    assert (row.first_year, row.last_year, row.df) == (2014, 2019, 4)
    assert row.trend_change == pytest.approx(1.05**5 - 1, abs=1e-3)
    assert row.change_in_share == pytest.approx(1.05**5 - 1, abs=1e-3)
    assert row.dispersion == 1 and row.pearson_dispersion < 1
    assert row.trend_low < row.trend_change < row.trend_high


def test_neighbouring_years_that_go_together_show_in_the_trend_s_residuals() -> None:
    """A share that moves in one step keeps neighbouring years on the same side of the line, and
    one that alternates does not; both have a trend, and only the second has years that can be
    taken as independent."""

    def lag1(counts: list[int]) -> float:
        shares = _shares({2014 + i: (count, 40000) for i, count in enumerate(counts)})
        row = factors.share_trends(shares).iloc[0]
        assert row.trend_change > 0 and row.df == len(counts) - 2
        fit = np.polyfit(range(len(counts)), np.log(counts), 1)
        rough = np.log(counts) - np.polyval(fit, range(len(counts)))
        # A log-linear line's residuals, found another way, give about the same correlation.
        assert row.residual_lag1 == pytest.approx(
            (rough[1:] * rough[:-1]).sum() / (rough**2).sum(), abs=0.05
        )
        return row.residual_lag1

    step = [1000, 1010, 990, 1200, 1210, 1190, 1205, 1195, 1200, 1210]
    alternating = [1000, 1080, 1010, 1100, 1040, 1130, 1060, 1150, 1090, 1170]
    assert lag1(alternating) < -0.2 < factors.MAX_RESIDUAL_LAG1 < lag1(step)


def test_independent_years_seldom_pass_the_limit_on_the_residuals_correlation() -> None:
    """The limit's own reason: a straight line fitted to independent years leaves residuals whose
    lag-one correlation is negative on average, −2/n, and above the limit less than one time in
    twenty, for every length of run a trend can be fitted to."""
    rng = np.random.default_rng(2023)
    for years in range(3, 11):
        line = np.column_stack([np.ones(years), np.arange(years)])
        hat = line @ np.linalg.solve(line.T @ line, line.T)
        residuals = rng.standard_normal((100_000, years)) @ (np.eye(years) - hat)
        lag1 = (residuals[:, 1:] * residuals[:, :-1]).sum(axis=1) / (residuals**2).sum(axis=1)
        assert lag1.mean() == pytest.approx(-2 / years, abs=0.01)
        assert (lag1 > factors.MAX_RESIDUAL_LAG1).mean() < 0.05


def test_staying_below_the_limit_does_not_show_that_the_years_are_independent() -> None:
    """What the notes and the comment on the limit say: over three to five years no data can exceed
    it, and years with a true correlation of 0.5 stay below it about nine times in ten over eight
    years and three in four over ten."""
    rng = np.random.default_rng(2023)

    def left_by_a_line(years: int) -> np.ndarray:
        line = np.column_stack([np.ones(years), np.arange(years)])
        return np.eye(years) - line @ np.linalg.solve(line.T @ line, line.T)

    # The largest correlation any data can leave: the largest eigenvalue of the lag-one form on
    # the space of the residuals.
    for years in range(3, 7):
        values, vectors = np.linalg.eigh(left_by_a_line(years))
        space = vectors[:, values > 0.5]
        lag = (np.eye(years, k=1) + np.eye(years, k=-1)) / 2
        largest = np.linalg.eigvalsh(space.T @ lag @ space).max()
        assert (largest < factors.MAX_RESIDUAL_LAG1) == (years <= 5), years
    for years, below in ((8, 0.88), (10, 0.77)):
        together = 0.5 ** np.abs(np.subtract.outer(range(years), range(years)))
        shares = rng.standard_normal((100_000, years)) @ np.linalg.cholesky(together).T
        residuals = shares @ left_by_a_line(years)
        lag1 = (residuals[:, 1:] * residuals[:, :-1]).sum(axis=1) / (residuals**2).sum(axis=1)
        assert (lag1 <= factors.MAX_RESIDUAL_LAG1).mean() == pytest.approx(below, abs=0.01)


@pytestmark_data
def test_the_known_breaks_are_found() -> None:
    changes = factors.factor_consistency()
    breaks = changes[changes.jump]
    urban_distraction = breaks[
        (breaks.zone == "urban") & (breaks.factor == "Distraction or inattention")
    ]
    assert set(urban_distraction.to_year) == {2016, 2019}
    interurban_alcohol = changes[(changes.zone == "interurban") & (changes.factor == "Alcohol")]
    assert not interurban_alcohol.is_break.any()


@pytestmark_data
def test_day_and_hour_cells_add_up_to_the_report_and_give_its_ratio_when_collapsed() -> None:
    cells = factors.time_of_week_cells()
    assert len(cells) == 2 * 7 * 24
    totals = factors.report_totals()
    totals = totals[totals.zone != "all"].groupby("zone")[["crashes", "deaths"]].sum()
    speed = factors.speed_crashes()
    urban = speed.road_type == "urban"
    speed_by_zone = {
        "urban": speed[urban][["speed_crashes", "speed_deaths"]].sum(),
        "interurban": speed[~urban][["speed_crashes", "speed_deaths"]].sum(),
    }
    summary = factors.speed_time_of_week().set_index("zone")
    for zone, group in cells.groupby("zone"):
        # The report's own cells hold every crash and death with speed recorded in the zone, and
        # the scaled counts of all crashes add up to the report's totals.
        assert group.speed_crashes.sum() == speed_by_zone[zone].speed_crashes
        assert group.speed_deaths.sum() == speed_by_zone[zone].speed_deaths
        assert group.all_crashes.sum() == pytest.approx(totals.loc[zone, "crashes"])
        assert group.all_deaths.sum() == pytest.approx(totals.loc[zone, "deaths"])
        crude = (group.speed_deaths.sum() / group.speed_crashes.sum()) / (
            group.other_deaths.sum() / group.other_crashes.sum()
        )
        report = (speed_by_zone[zone].speed_deaths / speed_by_zone[zone].speed_crashes) / (
            (totals.loc[zone, "deaths"] - speed_by_zone[zone].speed_deaths)
            / (totals.loc[zone, "crashes"] - speed_by_zone[zone].speed_crashes)
        )
        assert crude == pytest.approx(report)
        assert summary.loc[zone, "crude_ratio"] == pytest.approx(report)
    # Comparing within the same hour and day lowers both ratios; the urban one stays far higher.
    assert (summary.adjusted_ratio < summary.crude_ratio).all()
    assert summary.loc["urban", "adjusted_ratio"] > 2 * summary.loc["interurban", "adjusted_ratio"]


@pytestmark_data
def test_a_crash_outside_the_day_and_hour_cells_stops_the_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = factors._scoped_crashes(["ANYO", "zone", "DIA_SEMANA", "HORA", "n_deaths"])
    one = records.index == records.index[0]
    for hour, message in ((pd.NA, "without a zone"), (24, "the speed report does not give")):
        changed = records.assign(HORA=records.HORA.mask(one, hour))
        monkeypatch.setattr(factors, "_scoped_crashes", lambda columns, changed=changed: changed)
        with pytest.raises(ValueError, match=message):
            factors.time_of_week_cells()


@pytestmark_data
def test_only_the_speed_report_s_years_enter_the_day_and_hour_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = factors._scoped_crashes(["ANYO", "zone", "DIA_SEMANA", "HORA", "n_deaths"])
    cells = factors.time_of_week_cells()
    years = factors.report_totals().year
    # Records of a year before the report's first and of one after its last change no cell.
    outside = [
        records[records.HORA == 3].assign(ANYO=y) for y in (years.min() - 1, years.max() + 1)
    ]
    changed = pd.concat([records, *outside], ignore_index=True)
    monkeypatch.setattr(factors, "_scoped_crashes", lambda columns: changed)
    pd.testing.assert_frame_equal(factors.time_of_week_cells(), cells)


@pytestmark_data
def test_urban_zone_parts_add_up_to_the_pooled_urban_row() -> None:
    parts = factors.urban_zone_parts().set_index("code")
    assert set(parts.index) == set(factors.URBAN_PARTS)
    pooled = factors.speed_severity_pooled().set_index("road_type").loc["urban"]
    assert parts.crashes.sum() == pooled.speed_crashes + pooled.other_crashes
    assert parts.deaths.sum() == pooled.speed_deaths + pooled.other_deaths
    # Through-town stretches are a small part of the zone's crashes but a larger one of its deaths.
    assert parts.loc[2, "share_of_deaths"] > 3 * parts.loc[2, "share_of_crashes"]


def test_recorded_speed_on_interurban_roads_turned_in_2020() -> None:
    shares = pd.read_csv(TABLES_DIR / "factor_shares.csv")
    rows = shares[(shares.zone == "interurban") & (shares.factor == "Inappropriate speed")]
    assert factors.turning_year(rows.set_index("year").share) == 2020


@pytest.mark.skipif(
    not (TABLES_DIR / "factor_shares.csv").exists(),
    reason="run `python scripts/analyse.py tables` first",
)
def test_the_runs_hold_down_to_the_interurban_manoeuvres_rise_of_2017() -> None:
    shares = pd.read_csv(TABLES_DIR / "factor_shares.csv")
    changes = factors.factor_consistency(shares=shares).set_index(["zone", "factor", "to_year"])
    robust = factors.threshold_robustness(shares)
    assert (
        robust["ratio_low"]
        == changes.loc[("interurban", "Illegal manoeuvres", 2017), "share_ratio"]
    )
    assert robust["ratio_low"] <= factors.BREAK_RATIO < robust["ratio_high"]
    assert robust["min_crashes_high"] >= factors.MIN_CRASHES
