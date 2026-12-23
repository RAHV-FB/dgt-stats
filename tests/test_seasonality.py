import calendar

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from dgt_stats import io_tables, risk_trends, seasonality
from dgt_stats.paths import CORES_FUEL_PATH, SERIES_YEAR, TOLL_TRAFFIC_PATH

pytestmark = pytest.mark.skipif(
    not (
        io_tables.staging_path("series_monthly").exists()
        and CORES_FUEL_PATH.exists()
        and TOLL_TRAFFIC_PATH.exists()
    ),
    reason="run `python scripts/ingest.py tables` first",
)


def test_monthly_panel_lines_up_deaths_and_traffic() -> None:
    panel = seasonality.monthly_panel()
    recent = panel[panel.year.isin(seasonality.PROFILE_YEARS)]
    assert len(recent) == 12 * len(seasonality.PROFILE_YEARS)
    columns = ["deaths_all", *seasonality.TRAFFIC_SERIES]
    assert recent[columns].notna().all().all()
    # Zones add up to the national series.
    assert (recent.deaths_interurban + recent.deaths_urban == recent.deaths_all).all()
    # The pooled years run from 2014 to the year of the series' edition, which is the last year
    # the series holds in full, and leave out the pandemic years alone.
    full = panel.groupby("year").deaths_all.count()
    assert max(seasonality.PROFILE_YEARS) == SERIES_YEAR == int(full[full == 12].index.max())
    span = range(seasonality.PROFILE_FIRST_YEAR, SERIES_YEAR + 1)
    assert set(span) - set(seasonality.PROFILE_YEARS) == set(seasonality.PANDEMIC_YEARS)


def test_a_pooled_year_must_hold_all_twelve_months(monkeypatch) -> None:
    # The pooled years are derived from the series' edition, so a year that the deaths or a
    # traffic series does not cover in full stops the analysis rather than entering as part of a
    # year; each function asks only for the series it reads.
    rng = np.random.default_rng(5)
    years = np.repeat([2017, 2018, 2019], 12)
    months = np.tile(np.arange(1, 13), 3)
    panel = pd.DataFrame(
        {
            "year": years,
            "month": months,
            **{
                column: rng.poisson(100, len(years)).astype(float)
                for column in (*seasonality.OUTCOMES, *seasonality.TRAFFIC_SERIES)
            },
        }
    )
    panel.loc[(panel.year == 2019) & (panel.month == 12), "toll_intensity"] = np.nan
    monkeypatch.setattr(seasonality, "monthly_panel", lambda: panel)
    with pytest.raises(ValueError, match="2019: .*toll_intensity 11"):
        seasonality.seasonal_profile(years=(2017, 2018, 2019))
    # The month model reads deaths and road fuel alone, which are complete.
    assert len(seasonality.month_effects(years=(2017, 2018, 2019))) == 24
    with pytest.raises(ValueError, match="2020: deaths_all 0"):
        seasonality.month_effects(years=(2018, 2019, 2020))


def test_seasonal_indices_average_to_one_hundred() -> None:
    profile = seasonality.seasonal_profile()
    for column in ["deaths_all", *seasonality.TRAFFIC_SERIES]:
        assert profile[column].mean() == pytest.approx(100.0, abs=1e-9)
    # Deaths are divided only by the series whose scope matches them: road fuel.
    assert [c for c in profile.columns if c.startswith("deaths_per_")] == [
        "deaths_per_road_fuel_tonnes"
    ]
    # The raw summer peak is there to be explained.
    assert profile.set_index("month").deaths_all.loc[[7, 8]].min() > 110


def test_an_offset_equal_to_the_outcome_removes_all_seasonality(monkeypatch) -> None:
    # If deaths were exactly proportional to traffic, every month effect per unit of traffic
    # would be 1: the model has to find that, and find the raw season without the offset.
    rng = np.random.default_rng(11)
    months = np.tile(np.arange(1, 13), 4)
    years = np.repeat([2016, 2017, 2018, 2019], 12)
    traffic = 10_000 * (1 + 0.3 * np.sin((months - 4) / 12 * 2 * np.pi))
    panel = pd.DataFrame(
        {
            "year": years,
            "month": months,
            "deaths_all": rng.poisson(traffic).astype(float),
            "road_fuel_tonnes": traffic,
            "petrol_tonnes": traffic,
            "toll_intensity": traffic,
        }
    )
    monkeypatch.setattr(seasonality, "monthly_panel", lambda: panel)
    effects = seasonality.month_effects(years=(2016, 2017, 2018, 2019))
    assert set(effects.exposure) == {"none", "road_fuel_tonnes"}
    per_traffic = effects[effects.exposure == "road_fuel_tonnes"]
    assert per_traffic.rate_ratio.to_numpy() == pytest.approx(np.ones(12), abs=0.03)
    raw = effects[effects.exposure == "none"].set_index("month").rate_ratio
    assert raw.loc[7] > 1.2 and raw.loc[1] < 0.8


def test_lockdown_compares_each_month_with_the_same_month_before() -> None:
    lockdown = seasonality.lockdown_months().set_index("month")
    assert lockdown.loc[4, "deaths_change"] < -0.5  # April 2020
    assert lockdown.loc[4, "road_fuel_tonnes_change"] < -0.5
    change = (1 + lockdown.deaths_change) / (1 + lockdown.road_fuel_tonnes_change) - 1
    assert change.to_numpy() == pytest.approx(
        lockdown.deaths_per_road_fuel_tonnes_change.to_numpy()
    )
    assert (lockdown.deaths / lockdown.deaths_baseline - 1).to_numpy() == pytest.approx(
        lockdown.deaths_change.to_numpy()
    )
    # Road fuel is the only series that divides deaths in the lockdown months; petrol and diesel
    # sold describe the mix of the fuel, and toll traffic is not there at all.
    assert [c for c in lockdown.columns if c.startswith("deaths_per_")] == [
        "deaths_per_road_fuel_tonnes_change",
        "deaths_per_road_fuel_tonnes_change_low",
        "deaths_per_road_fuel_tonnes_change_high",
    ]
    assert {"petrol_tonnes_change", "diesel_tonnes_change"} <= set(lockdown.columns)
    assert not [c for c in lockdown.columns if "toll" in c]
    # Road fuel is petrol plus diesel, so its change lies between theirs.
    low = np.minimum(lockdown.petrol_tonnes_change, lockdown.diesel_tonnes_change)
    high = np.maximum(lockdown.petrol_tonnes_change, lockdown.diesel_tonnes_change)
    assert (
        (low <= lockdown.road_fuel_tonnes_change) & (lockdown.road_fuel_tonnes_change <= high)
    ).all()


# The panel has no scatter, so that the comparison can be exact, and the month model fits it
# exactly, which statsmodels reports as perfect separation.
@pytest.mark.filterwarnings("ignore:Perfect separation or prediction detected")
def test_lockdown_compares_per_day_so_the_leap_day_is_no_rise(monkeypatch) -> None:
    # Deaths and fuel proportional to the days in the month: per day nothing changes, and February
    # 2020, which had 29 days, is not a twenty-eighth above the Februaries of 2017-2019. The panel
    # runs over every pooled year, whose month model gives the intervals their dispersion.
    span = np.arange(min(seasonality.PROFILE_YEARS), max(seasonality.PROFILE_YEARS) + 1)
    years = np.repeat(span, 12)
    months = np.tile(np.arange(1, 13), len(span))
    days = np.array([calendar.monthrange(y, m)[1] for y, m in zip(years, months)], dtype=float)
    panel = pd.DataFrame(
        {
            "year": years,
            "month": months,
            "deaths_all": 10 * days,
            "road_fuel_tonnes": 1e6 * days,
            "petrol_tonnes": 2e5 * days,
            "diesel_tonnes": 8e5 * days,
        }
    )
    monkeypatch.setattr(seasonality, "monthly_panel", lambda: panel)
    lockdown = seasonality.lockdown_months().set_index("month")
    assert list(lockdown.index[lockdown.days == 29]) == [2]
    assert lockdown.loc[2, "deaths_baseline"] == pytest.approx(290)
    for column in (
        "deaths_change",
        "road_fuel_tonnes_change",
        "petrol_tonnes_change",
        "diesel_tonnes_change",
        "deaths_per_road_fuel_tonnes_change",
    ):
        assert lockdown[column].to_numpy() == pytest.approx(np.zeros(12), abs=1e-12), column


def test_lockdown_intervals_allow_for_chance_in_the_death_counts() -> None:
    lockdown = seasonality.lockdown_months().set_index("month")
    scatter = seasonality.month_scatter()
    panel = seasonality.monthly_panel()
    for month in (2, 4):
        row = lockdown.loc[month]
        before = panel[panel.year.isin(seasonality.LOCKDOWN_BASELINE) & (panel.month == month)]
        # The baseline months have equal lengths, so the variance of the log ratio reduces to the
        # two counts' reciprocals, scaled by the dispersion of the month model, whose residual
        # degrees of freedom give the quantile.
        assert before.year.map(lambda y: calendar.monthrange(y, month)[1]).nunique() == 1
        variance = 1 / row.deaths + 1 / before.deaths_all.sum()
        for name, key in (
            ("deaths_change", "none"),
            ("deaths_per_road_fuel_tonnes_change", "road_fuel_tonnes"),
        ):
            ratio, low, high = (1 + row[name], 1 + row[f"{name}_low"], 1 + row[f"{name}_high"])
            assert low < ratio < high
            dispersion, df = scatter.loc[key]
            half = stats.t.ppf(0.975, df) * np.sqrt(dispersion * variance)
            assert np.log(high / ratio) == pytest.approx(half)
            assert np.log(ratio / low) == pytest.approx(half)


def test_lockdown_intervals_hold_ordinary_changes_about_as_often_as_they_should() -> None:
    # The page reads April 2020's interval as unable to tell the change from no change. Built the
    # same way for every month of an ordinary pooled year against its three preceding pooled
    # years, the intervals are neither much too wide nor much too narrow.
    usable = list(seasonality.PROFILE_YEARS)
    quantile = risk_trends.t_quantile(seasonality.month_scatter().df_resid["road_fuel_tonnes"])
    scores = []
    for year in usable[3:]:
        before = tuple(usable[usable.index(year) - 3 : usable.index(year)])
        table = seasonality.lockdown_months(year, before)
        ratio = 1 + table.deaths_per_road_fuel_tonnes_change
        width = np.log(1 + table.deaths_per_road_fuel_tonnes_change_high) - np.log(
            1 + table.deaths_per_road_fuel_tonnes_change_low
        )
        scores.extend(np.log(ratio) / (width / (2 * quantile)))
    scores = np.asarray(scores)
    assert len(scores) == 12 * (len(usable) - 3)
    assert 0.75 < scores.std(ddof=1) < 1.33
    assert np.mean(np.abs(scores) > quantile) <= 0.1


def test_monthly_fuel_sales_moved_with_the_2022_discount() -> None:
    # The notes say monthly sales move with when fuel is bought: road fuel sold per day fell more
    # from December 2022 to January 2023, after the general discount ended, than between the same
    # months of any ordinary pooled year. It also rose more from March to April 2022, when the
    # discount began, but a hauliers' strike in the second half of March 2022 held March down too,
    # so the April step is consistent with the claim without showing it on its own.
    panel = seasonality.monthly_panel()
    days = [calendar.monthrange(y, m)[1] for y, m in zip(panel.year, panel.month)]
    per_day = (panel.road_fuel_tonnes / np.asarray(days, dtype=float)).to_numpy()
    step = pd.Series(
        per_day[1:] / per_day[:-1],
        index=pd.MultiIndex.from_arrays([panel.year.to_numpy()[1:], panel.month.to_numpy()[1:]]),
    )
    year = seasonality.FUEL_DISCOUNT_YEAR
    ordinary = [y for y in seasonality.PROFILE_YEARS if y not in (year, year + 1)]
    assert len(ordinary) >= 5
    assert step[(year, 4)] > max(step[(y, 4)] for y in ordinary)
    assert step[(year + 1, 1)] < min(step[(y, 1)] for y in ordinary)


def test_lockdown_baselines_end_in_2019_and_hold_the_published_one() -> None:
    baselines = seasonality.lockdown_baselines()
    assert (baselines.baseline_last == seasonality.LOCKDOWN_YEAR - 1).all()
    assert list(baselines.n_years) == list(range(1, len(baselines) + 1))
    assert baselines.baseline_first.min() == min(seasonality.PROFILE_YEARS)
    published = baselines[baselines.published]
    assert list(published.n_years) == [len(seasonality.LOCKDOWN_BASELINE)]
    april = seasonality.lockdown_months().set_index("month").loc[seasonality.LOCKDOWN_MONTH]
    for column in ("deaths_change", "deaths_per_road_fuel_tonnes_change"):
        assert float(published[column].iloc[0]) == pytest.approx(float(april[column]))
    assert (baselines.month == seasonality.LOCKDOWN_MONTH).all()


def test_month_p_values_are_adjusted_for_the_twelve_months() -> None:
    effects = seasonality.month_effects()
    for _, group in effects.groupby("exposure"):
        p, holm = group.p_value.to_numpy(), group.p_holm.to_numpy()
        assert ((p <= holm) & (holm <= 1)).all()
        # Holm's adjustment keeps the order of the p-values and multiplies the smallest by 12.
        order = np.argsort(p)
        assert np.all(np.diff(holm[order]) >= 0)
        assert holm[order[0]] == pytest.approx(min(1, 12 * p[order[0]]))
        # A p-value below 0.05 goes with an interval that leaves out 1.
        outside = (group.low > 1) | (group.high < 1)
        assert (outside == (group.p_value < 0.05)).all()


def test_month_intervals_use_students_t_on_the_residual_degrees_of_freedom() -> None:
    # The model estimates its dispersion from the residuals of twelve months a year, less one
    # effect for each year and eleven for the months.
    windows = seasonality.month_effect_windows()
    assert (windows.df_resid == 12 * windows.n_years - windows.n_years - 11).all()
    for table in (seasonality.month_effects(), windows):
        assert table.df_resid.max() < 200
        quantile = stats.t.ppf(0.975, table.df_resid)
        error = np.log(table.high / table.low) / (2 * quantile)
        assert np.log(table.high / table.rate_ratio).to_numpy() == pytest.approx(quantile * error)
        t = np.abs(np.log(table.rate_ratio)) / error
        assert (2 * stats.t.sf(t, table.df_resid)) == pytest.approx(table.p_value.to_numpy())


def test_month_effect_windows_leave_out_one_year_at_a_time() -> None:
    windows = seasonality.month_effect_windows()
    assert (windows.exposure == "road_fuel_tonnes").all()
    assert (windows.groupby("window").size() == 12).all()
    published = windows[windows.window == "published"].set_index("month")
    effects = seasonality.month_effects()
    fuel = effects[effects.exposure == "road_fuel_tonnes"].set_index("month")
    assert published.rate_ratio.to_numpy() == pytest.approx(fuel.rate_ratio.to_numpy())
    dropped = windows[windows.left_out_year.notna()]
    assert sorted(set(dropped.left_out_year.astype(int))) == list(seasonality.PROFILE_YEARS)
    for row in dropped.drop_duplicates("window").itertuples():
        years = {int(year) for year in row.years.split()}
        assert years == set(seasonality.PROFILE_YEARS) - {int(row.left_out_year)}
    # Every year since 30-day deaths were counted, without the pandemic years.
    counted = windows[windows.window == "from_2011"].iloc[0]
    assert counted.first_year == 2011 and {2020, 2021}.isdisjoint(
        {int(year) for year in counted.years.split()}
    )


# As above: a panel with no scatter, which the model fits exactly.
@pytest.mark.filterwarnings("ignore:Perfect separation or prediction detected")
def test_raw_month_effects_allow_for_the_length_of_the_month(monkeypatch) -> None:
    # Deaths proportional to the days in the month, with no other seasonality: per day, every
    # month is the same, and February is not low just for being short.
    months = np.tile(np.arange(1, 13), 4)
    years = np.repeat([2015, 2017, 2018, 2019], 12)
    days = np.array([[31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1] for m in months])
    panel = pd.DataFrame(
        {
            "year": years,
            "month": months,
            "deaths_all": 10 * days.astype(float),
            "road_fuel_tonnes": 1e6 * days.astype(float),
        }
    )
    monkeypatch.setattr(seasonality, "monthly_panel", lambda: panel)
    effects = seasonality.month_effects(years=(2015, 2017, 2018, 2019))
    raw = effects[effects.exposure == "none"].rate_ratio
    assert raw.to_numpy() == pytest.approx(np.ones(12), abs=1e-6)
