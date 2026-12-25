"""Road deaths since the first year of the series: the segmented trends, the recent years against
the pre-pandemic projection, deaths per measured interurban kilometre, the last year against the
last one before the pandemic, the fall in deaths per tonne of fuel and why the records cannot split
it into crash frequency and severity, and the road types the measured kilometres separate. How the
trends were fitted, the projection under other choices and the interurban series in detail are
technical notes on the methodology page (``technical_notes``)."""

from __future__ import annotations

import calendar
import math
from types import SimpleNamespace

import pandas as pd
from scipy import stats

from dgt_stats import (
    dgt_coding,
    dgt_places,
    io_traffic,
    labels,
    regions,
    risk_trends,
    road_class,
    seasonality,
)
from dgt_stats.site.components import (
    ALL_PAGES,
    DOCS_URL,
    _change,
    _fmt_dec,
    _fmt_int,
    _fmt_pct,
    _join,
    _signed_pct,
    downloads,
    figure,
    figure_ref,
    limitation,
    read_table,
    render_page,
    summary,
    table,
)
from dgt_stats.site.numbers import _long_run_numbers, _risk_numbers

MEASURE_SHORT = {
    "count": "Deaths",
    "road_fuel": "Deaths per tonne of fuel",
}
# The shift that counting only the deaths on the measured networks makes to the last measured
# year's comparison must be the same, to within this, with and without the Catalan and Basque
# provinces, whose owners the name rules read (``dgt_coding.NAME_RULES``): the Catalan records code
# a road's owner by the outcome and, in 2025, code nearly every crash on the State's roads as
# another body's, and the Basque records code the same road's owner differently from year to year.
# Otherwise one region's coding, or the rule that reads it, not where deaths happened, would be
# moving it.
COVERAGE_TOLERANCE = 0.01
# A projected year this close to its trend is described as on it.
ON_TREND = 0.01
# "Usually", in the lead, is at least this share of the rebuilt projections, for each of the last
# two years.
USUALLY = 2 / 3
# The kinds of road outside the two road classes that the technical notes name, by DGT road-type
# code: service roads, slip roads, local tracks, cycle paths and tracks, and DGT's "other".
NAMED_OTHER_KINDS = (7, 8, 10, 12, 13, road_class.OTHER_ROAD_TYPE)
# The community whose records hold most of the deaths coded "other" on numbered roads.
BASQUE_COUNTRY = "Basque Country"
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
TITLES = dict(ALL_PAGES)
# The section of the methodology page that holds this page's technical notes.
NOTES = "long-run-method"


def _years(values: list[int]) -> str:
    """A single year when every value is the same, otherwise the range of years."""
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def _year_list(years: list[int]) -> str:
    """Years in words, joined by commas and a final 'and'."""
    return _join([str(year) for year in years])


def _thirty_day_deaths(first: int) -> str:
    """How DGT got the deaths after the first 24 hours before it counted them: a sentence without
    its stop. ``risk_trends`` gives the sources."""
    return (
        f"For {first} to {risk_trends.DEATHS_30D_COUNTED_FROM - 1}, DGT estimated the deaths "
        "between 24 hours and 30 days after the crash as percentages of the people admitted to "
        "hospital, by zone and road user, taken from follow-up studies of samples of them and "
        f"revised in {_year_list(list(risk_trends.DEATHS_30D_FACTORS_REVISED))}; since "
        f"{risk_trends.DEATHS_30D_COUNTED_FROM} it has counted them"
    )


def _off(ratio: float) -> str:
    """How far a ratio to trend lies from 1, as an unsigned percentage."""
    return _fmt_pct(abs(float(ratio) - 1), 0)


def _against(ratio: float, what: str = "the trend") -> str:
    """A ratio to trend in words: so many per cent below or above the trend, or on the trend."""
    if round((float(ratio) - 1) * 100) == 0:
        return f"on {what}"
    return f"{_off(ratio)} {'above' if float(ratio) > 1 else 'below'} {what}"


def _cell(row: pd.Series) -> str:
    """A projected year in a table cell: its difference from trend, flagged when outside its range
    no further ahead than ranges built the same way held before the pandemic (``held_horizon``);
    further ahead the range is too narrow for a year outside it to be read as unusual."""
    flag = ""
    if bool(row.outside_interval) and int(row.horizon) <= int(row.held_horizon):
        flag = " (above)" if float(row.ratio) > 1 else " (below)"
    return f"{_change(float(row.ratio), 0)}{flag}"


def _points_up(rate: float) -> str:
    """A rate in percentage points, rounded up to one decimal, so that the stated drift is always
    enough."""
    return f"{math.ceil(rate * 1000) / 10:.1f}"


def _beyond(row: pd.Series) -> bool:
    """Whether a change lies outside the interval of an ordinary year."""
    return float(row.ratio_low_yty) > 1 or float(row.ratio_high_yty) < 1


def _size(ratio: float, decimals: int = 1) -> str:
    """How far a ratio lies from 1, as an unsigned percentage."""
    return _fmt_pct(abs(float(ratio) - 1), decimals)


def _higher_or_lower(value: float) -> str:
    """A change in words that take their direction from its sign: '0.6% higher', '2.8% lower'.
    A change that prints as 0.0% has no direction, so it is refused."""
    if _fmt_pct(abs(float(value))) == _fmt_pct(0):
        raise ValueError("the change prints as no change, so it has no direction")
    return f"{_fmt_pct(abs(float(value)))} {'higher' if float(value) > 0 else 'lower'}"


def _facts() -> SimpleNamespace:
    """Every figure the page and its technical notes quote, read from the tables, with the checks
    that the sentences built on them still hold."""
    numbers = _long_run_numbers()
    series, segments, projected = numbers["series"], numbers["segments"], numbers["projected"]
    efficiency, last = numbers["efficiency"], numbers["last"]
    sensitivity = read_table("longrun_projection_sensitivity").set_index(
        ["measure", "variant", "year"]
    )
    panel = read_table("risk_annual_panel").set_index("year")
    first = int(series.year.min())
    fit_end = int(series[series.period == "fitted"].year.max())
    pandemic = int(projected.index.get_level_values("year").min())
    after = range(pandemic, last + 1)
    peak = int(panel.deaths_30d.idxmax())
    by_measure = {
        measure: segments[segments.measure == measure].reset_index(drop=True)
        for measure in MEASURE_SHORT
    }
    if any(len(frame) != 3 for frame in by_measure.values()):
        raise ValueError("long-run page: a measure no longer has three segments")
    count_segments, fuel_segments = by_measure["count"], by_measure["road_fuel"]
    steep, flat = count_segments.iloc[1], count_segments.iloc[2]
    fuel_flat = fuel_segments.iloc[-1]
    fuel_first = int(fuel_segments.start.iloc[0])
    fuel_start = int(fuel_flat.start)
    first_breaks = [int(frame.start.iloc[1]) for frame in by_measure.values()]
    second_breaks = [int(frame.start.iloc[2]) for frame in by_measure.values()]
    opening = {measure: float(frame.annual_change.iloc[0]) for measure, frame in by_measure.items()}
    middle = [float(frame.annual_change.iloc[1]) for frame in by_measure.values()]
    decade = [b - a for a, b in zip(first_breaks, second_breaks)]
    gap = max(max(first_breaks) - min(first_breaks), max(second_breaks) - min(second_breaks))
    last_segments = {measure: frame.iloc[-1] for measure, frame in by_measure.items()}
    plateau_start = int(flat.start)
    dispersions = {
        measure: float(frame.dispersion.iloc[0]) for measure, frame in by_measure.items()
    }

    def at(measure: str, year: int, variant: str = "main") -> pd.Series:
        return sensitivity.loc[(measure, variant, year)]

    count = {year: projected.loc[("count", year)] for year in after}
    fuel = {year: projected.loc[("road_fuel", year)] for year in after}
    second = pandemic + 1
    recent = (last - 1, last)

    count_out = [year for year in after if bool(count[year].outside_interval)]
    fuel_out = [year for year in after if bool(fuel[year].outside_interval)]
    # The first year from which the count stays inside its range to the last: none, if the last
    # year lies outside it.
    count_back = min(
        (
            year
            for year in after
            if not any(bool(count[later].outside_interval) for later in range(year, last + 1))
        ),
        default=last + 1,
    )
    # How many years ahead ranges built this way held before the pandemic, for each measure
    # (``risk_trends.held_horizon``): a year outside its range is read as such only that far
    # ahead, and further ahead by its distance from the trend.
    held = {
        measure: int(series[series.measure == measure].held_horizon.iloc[0])
        for measure in MEASURE_SHORT
    }
    count_read = [year for year in count_out if year - fit_end <= held["count"]]
    count_unread = [year for year in count_out if year - fit_end > held["count"]]
    fuel_above = [year for year in after if float(fuel[year].ratio) > 1]
    projection = {
        measure: series[(series.measure == measure) & (series.period == "projected")].iloc[0]
        for measure in MEASURE_SHORT
    }
    other_start = f"start_{plateau_start}"
    fuel_later = [at("road_fuel", year, other_start) for year in recent]
    later_slope = float(fuel_later[0].annual_change)
    # The per-fuel trend started a year after and a year before its own turning point.
    fuel_next = [at("road_fuel", year, f"start_{fuel_start + 1}") for year in recent]
    fuel_previous = [at("road_fuel", year, f"start_{fuel_start - 1}") for year in recent]
    # The ratios to the per-fuel trend under each start given, the published one first.
    start_gaps = {
        year: [float(fuel[year].ratio)]
        + [float(rows[place].ratio) for rows in (fuel_later, fuel_next, fuel_previous)]
        for place, year in enumerate(recent)
    }
    # The per-fuel trend's turning points, where its course changed before the pandemic.
    fuel_turns = [int(year) for year in fuel_segments.start.iloc[1:]]
    # How the projection's ranges fared before the pandemic: for each measure, how many years they
    # missed at each horizon; per tonne of fuel, as far ahead as the last two years lie from the
    # end of the fit, how many readings they missed and in how many the rebuilt projections were
    # at least as far off as the last two years are. Each of those projections is read twice, five
    # and six years ahead, so that a year can be read from two of them.
    backtest = read_table("longrun_projection_backtest")
    backtest_coverage = risk_trends.projection_coverage(backtest).set_index(["measure", "horizon"])
    fuel_backtest = backtest[backtest.measure == "road_fuel"]
    count_backtest = backtest[backtest.measure == "count"]
    horizons = [year - fit_end for year in recent]
    backtest_far = fuel_backtest[fuel_backtest.horizon.isin(horizons)]
    backtest_misses = int(backtest_far.outside_interval.astype(bool).sum())
    backtest_readings = len(backtest_far)
    backtest_projections = int(backtest_far.origin.nunique())
    backtest_years_read = int(backtest_far.year.nunique())
    backtest_first, backtest_last = (
        int(fuel_backtest.origin.min()),
        int(fuel_backtest.origin.max()),
    )
    count_first, count_last = int(count_backtest.origin.min()), int(count_backtest.origin.max())
    backtest_expected = round((1 - risk_trends.COVERAGE) * backtest_readings)
    backtest_nearest, backtest_horizon = int(backtest.horizon.min()), int(backtest.horizon.max())
    # How many rebuilt projections were at least as far off as each of the last two years, and of
    # how many, as far ahead; and the same over both years.
    further_off = [
        risk_trends.as_far_off(backtest, "road_fuel", year - fit_end, float(fuel[year].ratio))
        for year in recent
    ]
    further = sum(far for far, _ in further_off)
    # The rebuilt ranges carry the scatter of their own years and come out wider than the
    # published ones in most years. Read against the published ranges instead
    # (``risk_trends.outside_ranges``), the same years show how ranges as narrow would have fared;
    # and the years read against their range are set against how far the rebuilt projections
    # strayed as far ahead, so that the reading does not rest on the published range alone.
    published_projection = {
        measure: series[(series.measure == measure) & (series.period == "projected")].set_index(
            "horizon"
        )
        for measure in MEASURE_SHORT
    }
    narrow_projection = risk_trends.projection_coverage(
        pd.concat(
            [
                rows.assign(
                    outside_interval=risk_trends.outside_ranges(rows, published_projection[measure])
                )
                for measure, rows in backtest.groupby("measure")
            ]
        )
    ).set_index(["measure", "horizon"])

    def wider_share(measure: str, horizon: int) -> float:
        """The share of a measure's rebuilt ranges at ``horizon`` wider than the published one."""
        rows = backtest[(backtest.measure == measure) & (backtest.horizon == horizon)]
        published = published_projection[measure].loc[horizon]
        width = float(published.range_high) - float(published.range_low)
        return float(((rows.range_high - rows.range_low) > width).mean())

    count_read_far = [
        risk_trends.as_far_off(backtest, "count", year - fit_end, float(count[year].ratio))
        for year in count_read
    ]

    def missed(measure: str, horizon: int, coverage: pd.DataFrame = backtest_coverage) -> str:
        """The years a measure's backtest ranges missed at a horizon, of the years read there:
        their own ranges, or those of another ``coverage`` such as ``narrow_projection``."""
        row = coverage.loc[(measure, horizon)]
        return f"{_fmt_int(row.outside)} of {_fmt_int(row.years)}"

    per_tonne_rate = panel.deaths_30d / panel.road_fuel_tonnes
    early_fall = 1 - float(per_tonne_rate.loc[plateau_start] / per_tonne_rate.loc[fuel_start])
    count_alone = at("count", pandemic)
    count_observed = series[series.measure == "count"].set_index("year").observed
    # The count since its last turning point on deaths within 24 hours, which the police count
    # directly, and the ratio of 30-day to 24-hour deaths over the years DGT has counted 30-day
    # deaths: the single step that best splits them, at least two years either side (the least
    # squares within the two groups), checked below to leave no overlap between the groups.
    alone_24h = at("count", pandemic, "deaths_24h")
    within_day = panel.deaths_24h
    counted_from = risk_trends.DEATHS_30D_COUNTED_FROM
    day_ratio = (panel.deaths_30d / panel.deaths_24h).loc[counted_from:last]

    def within_squares(year: int) -> float:
        groups = (day_ratio.loc[: year - 1], day_ratio.loc[year:])
        return float(sum(((group - group.mean()) ** 2).sum() for group in groups))

    dip_end = min(range(counted_from + 2, last), key=within_squares)
    dip, after_dip = day_ratio.loc[: dip_end - 1], day_ratio.loc[dip_end:]

    # The per-fuel projection keeps falling after the fit ends; how far it fell by the last year.
    refit_slope = float(projection["road_fuel"].projection_annual_change)
    trend_fall = 1 - (1 + refit_slope) ** (last - fit_end)

    # The last year against the base year, as counts and as rates, with an ordinary year's
    # variation measured around the count's last pre-pandemic segment.
    risk = _risk_numbers()
    latest, base_year = risk["latest"], risk["base"]
    scatter = read_table("risk_dispersion").set_index("outcome")
    scatter_first = int(scatter.loc["deaths_30d", "first_year"])
    scatter_last = int(scatter.loc["deaths_30d", "last_year"])
    deaths = latest.xs("deaths_30d", level="outcome")
    hosp = latest.xs("hospitalised_30d", level="outcome")
    df_resid = int(scatter.loc["deaths_30d", "df_resid"])
    ratio = {key: float(deaths.loc[key, "ratio_to_base"]) for key in deaths.index}
    # Admissions rise beyond ordinary variation in number and per tonne of fuel: the yearly
    # growth in kilometres per tonne since the base year that would bring the rise per tonne's
    # lower bound to no change.
    hosp_drift = float(hosp.loc["road_fuel", "ratio_low_yty"]) ** (1 / (last - base_year)) - 1
    per_fuel_index = deaths.loc["road_fuel"]
    # How far the deaths and the two denominators moved from the base year: residents on 1 July
    # and road fuel sold in the year.
    deaths_change = ratio["count"] - 1
    residents_change = float(panel.loc[last, "residents"] / panel.loc[base_year, "residents"]) - 1
    fuel_change = (
        float(panel.loc[last, "road_fuel_tonnes"] / panel.loc[base_year, "road_fuel_tonnes"]) - 1
    )
    index = risk["index"].set_index(["outcome", "denominator", "year"])

    def rate(outcome: str, key: str, year: int) -> float:
        """The rate of ``outcome`` under denominator ``key`` in ``year`` (the count for ``count``)."""
        return float(index.loc[(outcome, key, year), "rate"])

    # The p-value of each change in the table of the last year against the base year, alone and
    # allowing for all the table's comparisons together (Holm).
    shown = [(outcome, key) for _, outcome, key, _ in SINCE_ROWS]
    p_alone = {pair: float(latest.loc[pair, "p_value"]) for pair in shown}
    p_together = dict(zip(shown, risk_trends.holm([p_alone[pair] for pair in shown])))
    hosp_p, hosp_p_together = (
        p_alone[("hospitalised_30d", "road_fuel")],
        p_together[("hospitalised_30d", "road_fuel")],
    )
    # An ordinary year's change in deaths around no change, the same under every denominator
    # because it rests on the two years' counts, and the rise a real change would need for the
    # comparison to find it four times in five.
    death_quantile = float(scatter.loc["deaths_30d", "t_quantile"])
    death_errors = [
        math.log(float(deaths.loc[key, "ratio_high_yty"]) / float(deaths.loc[key, "ratio_to_base"]))
        / death_quantile
        for key in deaths.index
    ]
    ordinary = death_quantile * death_errors[0]
    detectable = risk_trends.detectable_change(death_errors[0], df_resid, POWER) - 1
    # How often the comparison would find a real rise of that size as the page prints it, to a
    # tenth of a point (the power of the two-sided t test).
    printed_shift = math.log1p(round(detectable, 3)) / death_errors[0]
    printed_power = float(
        stats.nct.sf(death_quantile, df_resid, printed_shift)
        + stats.nct.cdf(-death_quantile, df_resid, printed_shift)
    )
    # Who and where the extra admissions were, and the rise without the riders of personal
    # mobility and other vehicles, whose travel burns no road fuel in the main.
    admitted = panel.loc[[base_year, last]]
    rise = {column: float(admitted[column].diff().iloc[-1]) for column in admitted.columns}
    pmv_from = int(panel.hospitalised_pmv.first_valid_index())
    without = latest.loc[("hospitalised_without_pmv_other", "road_fuel")]
    # The same rates against the trend they were on over the scatter window, continued.
    trend = read_table("risk_trend_reading").set_index(["outcome", "denominator", "year"])
    hosp_trend = trend.loc[("hospitalised_30d", "road_fuel", last)]
    hosp_trend_count = trend.loc[("hospitalised_30d", "count", last)]
    without_trend = trend.loc[("hospitalised_without_pmv_other", "road_fuel", last)]
    trend_outcomes = set(trend.index.get_level_values("outcome"))
    # How such readings fared before the pandemic (``risk_trends.trend_reading_backtest``), for
    # the two the page gives: admissions per tonne of fuel, all and without personal mobility and
    # other vehicles. The rebuilt readings' own ranges carry the scatter of each stretch, far more
    # than that of the scatter window, so they say little about the published ranges: the same
    # years are also read against the published ranges (``risk_trends.outside_ranges``), and the
    # last year is read by how many rebuilt readings were at least as far off as far ahead.
    reading_backtest = read_table("risk_trend_reading_backtest")
    read_ahead = last - base_year
    admissions_read = ("hospitalised_30d", "hospitalised_without_pmv_other")
    reading_fuel = reading_backtest[
        reading_backtest.outcome.isin(admissions_read)
        & (reading_backtest.denominator == "road_fuel")
    ]
    reading_coverage = risk_trends.projection_coverage(reading_fuel, by=("outcome",))
    reading_misses = int(reading_coverage.outside.max())
    reading_years = int(reading_coverage.years.max())
    reading_first = (int(reading_fuel.first_year.min()), int(reading_fuel.last_year.min()))
    reading_last = (int(reading_fuel.first_year.max()), int(reading_fuel.last_year.max()))

    def published_reading(outcome: str) -> pd.DataFrame:
        """The published reading's ranges for ``outcome`` per tonne of fuel, by horizon."""
        rows = trend.loc[(outcome, "road_fuel")]
        return rows.set_axis(rows.index - base_year, axis=0)

    at_published = pd.concat(
        [
            rows.assign(
                outside_interval=risk_trends.outside_ranges(
                    rows, published_reading(outcome), "ratio_to_trend"
                )
            )
            for outcome, rows in reading_fuel.groupby("outcome")
        ]
    )
    published_coverage = risk_trends.projection_coverage(at_published, by=("outcome",))
    published_held = published_coverage.set_index(["outcome", "horizon"]).held
    # As far ahead as ranges as narrow as the published ones would have held, for each reading;
    # the years they would have missed one horizon further, the first they fail, and at the last
    # year's horizon.
    narrow_held = {
        outcome: risk_trends.held_horizon(rows)
        for outcome, rows in published_coverage.groupby("outcome")
    }
    narrow_first_missed = narrow_held["hospitalised_30d"] + 1
    narrow_misses = published_coverage.set_index(["outcome", "horizon"]).outside
    # The stretches' scatter factors and how much wider than the published range their ranges
    # were, on the logarithmic scale, at the last year's horizon: for all admissions.
    stretches = reading_fuel[reading_fuel.outcome == "hospitalised_30d"]
    stretch_scatter = (float(stretches.dispersion.min()), float(stretches.dispersion.max()))
    stretch_last = stretches[stretches.horizon == read_ahead]
    width_ratio = stretch_last.range_high.map(math.log) / math.log(
        float(published_reading("hospitalised_30d").loc[read_ahead, "range_high"])
    )
    # How many rebuilt readings were at least as far off as each published one, as far ahead.
    far_admissions = {
        outcome: risk_trends.as_far_off(
            reading_fuel,
            outcome,
            read_ahead,
            float(row.ratio_to_trend),
            key="outcome",
            column="ratio_to_trend",
        )
        for outcome, row in (
            ("hospitalised_30d", hosp_trend),
            ("hospitalised_without_pmv_other", without_trend),
        )
    }
    # For deaths as a count the trend reading continues the projection's trend with the same
    # variance; its range is symmetric on the logarithmic scale, the projection's on the count's.
    # The tables hold ten significant digits, hence the tolerance.
    deaths_trend = {year: trend.loc[("deaths_30d", "count", year)] for year in after}
    same_trend = all(
        math.isclose(float(deaths_trend[year].expected), float(count[year].expected), rel_tol=1e-6)
        and math.isclose(
            math.log(float(deaths_trend[year].range_high)),
            float(count[year].range_high) - 1,
            rel_tol=1e-6,
        )
        for year in after
    )
    # The extra yearly growth in kilometres per tonne, beyond the pace the trend carries, that
    # would close the gap of admissions per tonne to their trend. The trend's range is not read
    # that far ahead, so the drift closes the gap rather than bringing the year inside the range.
    hosp_trend_drift = float(hosp_trend.ratio_to_trend) ** (1 / (last - base_year)) - 1
    # The count's years back inside the trend's range, against the average of the scatter window.
    plateau_mean = float(scatter.loc["deaths_30d", "mean_count"])
    against_mean = {
        year: float(panel.loc[year, "deaths_30d"]) / plateau_mean
        for year in range(count_back, last + 1)
    }

    # Deaths per tonne of road fuel split two ways: by injury crashes and by people admitted.
    split = read_table("risk_frequency_severity").set_index("year")
    split_first, split_last = int(split.index.min()), int(split.index.max())
    end = split.loc[split_last]
    frequency = float(end.frequency_index) / 100
    severity = float(end.severity_index) / 100
    per_fuel = float(end.deaths_per_fuel_index) / 100
    admitted = float(end.hospitalised_per_fuel_index) / 100
    per_admission = float(end.deaths_per_hospitalised_index) / 100
    # The two steps in the recorded injury-crash series inside the split's years.
    step_year = int(
        (panel.crashes_interurban / panel.crashes_interurban.shift()).loc[split_first:].idxmax()
    )
    step_all = float(panel.loc[step_year, "crashes"] / panel.loc[step_year - 1, "crashes"]) - 1
    step_interurban = (
        float(
            panel.loc[step_year, "crashes_interurban"]
            / panel.loc[step_year - 1, "crashes_interurban"]
        )
        - 1
    )
    urban_from, urban_to = plateau_start, plateau_start + 3
    urban_step = (
        float(panel.loc[urban_to, "crashes_urban"] / panel.loc[urban_from, "crashes_urban"]) - 1
    )
    interurban_then = (
        float(
            panel.loc[urban_to, "crashes_interurban"] / panel.loc[urban_from, "crashes_interurban"]
        )
        - 1
    )

    km_check = read_table("longrun_km_check").set_index(["measure", "year"])
    km_panel = read_table("longrun_km_panel").set_index("year")
    coverage = read_table("longrun_km_coverage").set_index("year")
    cov_first, cov_last = int(coverage.index.min()), int(coverage.index.max())
    km_last = int(km_panel.index.max())
    km_first = int(km_check.index.get_level_values("year").min())
    km_comparable = int(km_panel[km_panel.comparable.astype(bool)].index.min())
    km_row = km_check.loc[("per_km", km_last)]
    km_pandemic = km_check.loc[("per_km", pandemic)]
    km_projected = [km_check.loc[("per_km", year)] for year in range(pandemic, km_last + 1)]
    fuel_km_row = km_check.loc[("per_fuel", km_last)]
    # The same interurban deaths against their trend over national fuel and per measured
    # kilometre, year by year: the first projected year from which the fuel denominator gives the
    # higher ratio in every year, the first from which both ratios are above 1 in every year, and
    # the year in which the fuel ratio is highest. They are read by their ratios, not by their
    # ranges, which beyond one year ahead are too narrow to read.
    km_years = range(pandemic, km_last + 1)
    fuel_km_ratio = {year: float(km_check.loc[("per_fuel", year)].ratio) for year in km_years}
    per_km_ratio = {year: float(km_check.loc[("per_km", year)].ratio) for year in km_years}
    fuel_km_from = next(
        (
            year
            for year in km_years
            if all(fuel_km_ratio[later] > per_km_ratio[later] for later in range(year, km_last + 1))
        ),
        None,
    )
    fuel_km_above = next(
        (
            year
            for year in km_years
            if all(
                min(fuel_km_ratio[later], per_km_ratio[later]) > 1
                for later in range(year, km_last + 1)
            )
        ),
        None,
    )
    fuel_km_peak = max(km_years, key=fuel_km_ratio.get)
    km_base = int(km_row.projection_start)
    # The current edition of the Ministry's series and what it revised against the edition it
    # replaced, recorded when it was archived (``io_traffic.ROAD_TRAFFIC_REVISIONS``).
    traffic_edition = labels.ROAD_TRAFFIC_YEAR
    replaced_edition, revised_years = io_traffic.ROAD_TRAFFIC_REVISIONS.get(
        traffic_edition, (None, ())
    )
    # The earlier years that were partly estimated in their own editions.
    estimated_before = tuple(
        year for year in io_traffic.ROAD_TRAFFIC_ESTIMATED_YEARS if year < km_last
    )
    share, share_rest = coverage.outside_share, coverage.outside_share_rest

    def shift(shares: pd.Series) -> float:
        """How far counting only the deaths on the measured networks moves the last measured
        year's comparison with its trend, fitted to the years up to ``fit_end``."""
        return (1 - float(shares.loc[km_last])) / (1 - float(shares.loc[fit_end])) - 1

    share_shift, share_shift_rest = shift(share), shift(share_rest)
    placeholder_deaths = int(coverage.deaths_placeholder.sum())
    # The deaths whose road's name puts them on the measured networks against their owner code:
    # Catalan, where the code depends on the outcome, and Basque, where it follows the year.
    named_in_basque = coverage.deaths_named_in_basque
    named_in = coverage.deaths_named_in - named_in_basque
    # The owner codes of the Basque N- roads year by year: the same roads change code.
    basque_codes = read_table("road_class_basque_owner_coding")
    basque_n = basque_codes[basque_codes.road_group == "N"].set_index("year")
    basque_n_codes = basque_n[list(road_class.OWNER_COLUMNS)].idxmax(axis=1)
    per_tonne = km_panel.km_per_tonne
    vehicle_km = km_panel.vehicle_km
    km_fall = 1 - float(vehicle_km.loc[pandemic]) / float(vehicle_km.loc[fit_end])

    def drift(a: int, b: int) -> float:
        """Average annual growth of measured interurban km per tonne of national fuel."""
        return (float(per_tonne.loc[b]) / float(per_tonne.loc[a])) ** (1 / (b - a)) - 1

    drift_before, drift_after = drift(fuel_start, fit_end), drift(fit_end, km_last)
    # The same growth after the fit to the year before the last: a check on the choice of end year,
    # not on the estimated kilometres, as those of both years are partly estimated.
    drift_earlier = drift(fit_end, km_last - 1)
    # How much faster a year measured interurban km per tonne grew after the fit than before: to
    # the last year of kilometres and to the year before it.
    drift_extra = (1 + drift_after) / (1 + drift_before) - 1
    drift_extra_earlier = (1 + drift_earlier) / (1 + drift_before) - 1

    # The extra annual growth of km per tonne of fuel from the first projected year that would
    # close a year's gap to the per-fuel trend. Beyond one year ahead the trend's range is too
    # narrow to read a year against, so the drift is the one that closes the gap, not the one that
    # brings the year inside the range.
    at_pace = efficiency[efficiency.hypothetical_extra_annual_gain == 0].set_index("year")

    def needed(year: int) -> float:
        return float(at_pace.loc[year, "ratio"]) ** (1 / (year - fit_end)) - 1

    # The last measured year's per-fuel gap, had kilometres per tonne grown that much faster on
    # all roads as they did on the measured interurban roads.
    gap_with_drift = float(fuel[km_last].ratio) / (1 + drift_extra) ** (km_last - fit_end) - 1

    # Conventional and multi-lane roads against motorways and dual carriageways (DGT's autopistas
    # and autovías).
    roads = read_table("road_class_risk")
    road_year = int(roads.year.max())
    roads_last = roads[roads.year == road_year].set_index("road_class")
    conventional, motorway = roads_last.loc["conventional"], roads_last.loc["motorway"]
    road_deaths = float(conventional.deaths_per_bn_km / motorway.deaths_per_bn_km)
    road_crashes = float(conventional.injury_crashes_per_bn_km / motorway.injury_crashes_per_bn_km)
    # Deaths per injury crash as the ratio of the two: the deaths count the records whose
    # circumstances are placeholders and the crashes leave them out (``road_class.crashes``), so
    # that the deaths per kilometre are exactly the crashes per kilometre times this ratio.
    road_deadly = road_deaths / road_crashes
    # Kilometres are taken as exact. Each death count varies as the sum of its crashes' deaths
    # squared, which allows for crashes that kill several people; a Poisson count would have
    # variance equal to the deaths themselves.
    road_log_se = math.sqrt(
        float(conventional.deaths_squared_sum) / float(conventional.deaths) ** 2
        + float(motorway.deaths_squared_sum) / float(motorway.deaths) ** 2
    )
    road_poisson_se = math.sqrt(1 / float(conventional.deaths) + 1 / float(motorway.deaths))
    road_low = road_deaths * math.exp(-risk_trends.NORMAL_QUANTILE * road_log_se)
    road_high = road_deaths * math.exp(risk_trends.NORMAL_QUANTILE * road_log_se)
    all_roads = roads.pivot(index="year", columns="road_class", values="deaths_per_bn_km")
    road_years = all_roads.conventional / all_roads.motorway
    # The deaths on the same networks' urban crossings, in neither rate because the Ministry does
    # not say whether its kilometres include those stretches, and how far counting them would
    # raise the ratio.
    crossing_deaths = roads.pivot(
        index="year", columns="road_class", values="deaths_urban_crossings"
    )
    with_crossings = roads.pivot(
        index="year", columns="road_class", values="deaths_per_bn_km_with_crossings"
    )
    crossing_rise = with_crossings.conventional / with_crossings.motorway / road_years - 1
    # The Catalan records' crashes on numbered roads coded as on urban crossings, far fewer in the
    # latest records than in each of the years the rule reads them against: those since the
    # records last coded none so (``dgt_coding.urban_crossing_falls``).
    recodings = read_table("dgt_audit_recodings").set_index("year")
    crossing_falls = dgt_coding.urban_crossing_falls(recodings.reset_index()).set_index("year")
    crossing_year = int(recodings.index.max())
    crossing_before = [int(year) for year in crossing_falls.loc[crossing_year, "reference"]]
    # Barcelona's rondes, read as interurban where the latest records name them and code them as
    # urban roads: inside the city those records name none after the month below, so the later
    # crashes on them stay in towns (``dgt_coding.read_as_interurban``).
    rondes_now = int(recodings.loc[crossing_year, "barcelona_rondes_crashes"])
    # The placeholder records' deaths the shares leave out, and those on roads the records do not
    # name (``dgt_coding.recodings_by_year``).
    placeholder_unnamed = int(recodings.placeholder_deaths_interurban_unnamed.sum())
    # The Catalan deaths the latest share counts outside the networks on roads the records do not
    # name, which may carry a number: were they all on numbered roads, the share and the shift of
    # the comparison would be these.
    outside_unnamed = int(recodings.loc[km_last, "catalan_deaths_outside_unnamed"])
    outside_catalan = int(recodings.loc[km_last, "catalan_deaths_outside"])
    share_if_numbered = float(coverage.deaths_outside.loc[km_last] - outside_unnamed) / float(
        coverage.deaths_outside.loc[km_last] + coverage.deaths_counted_network.loc[km_last]
    )
    shift_if_numbered = (1 - share_if_numbered) / (1 - float(share.loc[fit_end])) - 1
    rondes_before = int(recodings.loc[crossing_year - 1, "barcelona_rondes_crashes"])
    rondes_earlier = recodings.loc[: crossing_year - 1]
    rondes_month = calendar.month_name[
        int(recodings.loc[crossing_year, "barcelona_rondes_last_month"])
    ]
    # Deaths on the measured networks' other kinds of road, in neither class, over the same years.
    other_roads = roads[roads.road_class == road_class.OTHER_CLASS].set_index("year").deaths
    other_roads = other_roads.reindex(road_years.index)
    class_deaths = roads[roads.road_class.isin(road_class.RISK_CLASSES)].groupby("year").deaths
    other_share = float((other_roads / class_deaths.sum()).max())
    # The same deaths by DGT road-type code and community. Most of those DGT codes only as
    # "other" are on numbered roads.
    other_kinds = read_table("road_class_other_roads")
    other_kinds = other_kinds[other_kinds.year.isin(road_years.index)]
    coded_other = other_kinds[other_kinds.road_type == road_class.OTHER_ROAD_TYPE]
    coded_other_deaths = int(coded_other.deaths.sum())
    coded_other_numbered = int(coded_other.deaths_numbered_road.sum())
    coded_other_basque = int(
        coded_other[coded_other.community == BASQUE_COUNTRY].deaths_numbered_road.sum()
    )
    # DGT's inspection-based kilometres, the other source: separate yearly estimation exercises,
    # compared only across a step within one approach.
    exercises = read_table("risk_km_crosscheck").set_index("year")
    exercise_years = [int(year) for year in exercises.index]
    same_approach = exercises.comparable_with_year_before.astype(bool)
    like_years = [int(year) for year in exercises.index[same_approach]]
    changed_years = [year for year in exercise_years[1:] if year not in like_years]
    if not like_years or not changed_years:
        raise ValueError(
            "long-run page: the tables no longer support: DGT's kilometres have one step within "
            "one approach and one across a change of method"
        )
    like_year, changed_year = like_years[0], changed_years[0]
    # The exercises after the first change of method, each made unlike the one before.
    later_years = changed_years[1:]
    like_step, changed_step = exercises.loc[like_year], exercises.loc[changed_year]

    # The largest step in the people admitted that one city's records hold within the trend's years
    # (``dgt_places.trend_step``): the count's trend had the city kept its rate per crash, and the
    # rise per resident since the base year with the scatter of that trend, on the other terms of
    # its interval (``risk_trends.risk_index``). The published figures keep the records as they are.
    city_admissions = read_table("dgt_audit_town_admissions")
    trend_years = int(hosp_trend_count.first_year), int(hosp_trend_count.last_year)
    step = dgt_places.trend_step(city_admissions, *trend_years)
    step_fall = 1 - (step.admitted / step.crashes) / (step.admitted_before / step.crashes_before)
    people_admitted = panel.hospitalised_30d
    without_step = dgt_places.trend_without_step(city_admissions, people_admitted, *trend_years)
    per_resident = latest.loc[("hospitalised_30d", "residents")]
    step_spread = risk_trends.t_quantile(without_step.df) * math.sqrt(
        without_step.dispersion
        * (1 / people_admitted.loc[last] + 1 / people_admitted.loc[base_year])
    )
    per_resident_low, per_resident_high = (
        float(per_resident.ratio_to_base) * math.exp(side * step_spread) for side in (-1, 1)
    )

    # The municipalities whose crashes in towns the records hold only partly in the base year or the
    # last (``dgt_places.town_coverage``'s low years): the people admitted after those crashes, and
    # the rise per tonne of fuel without them, on the terms of its interval.
    towns = read_table("dgt_audit_town_coverage")
    towns = towns[towns.year.isin((base_year, last))]
    part_towns = set(towns.municipality[towns.low_year.astype(bool)])
    part_admitted = towns[towns.municipality.isin(part_towns)].groupby("year").admitted.sum()
    without_towns = people_admitted.loc[[base_year, last]] - part_admitted
    towns_ratio = (without_towns[last] / without_towns[base_year]) / (1 + fuel_change)
    towns_spread = risk_trends.t_quantile(df_resid) * math.sqrt(
        float(scatter.loc["hospitalised_30d", "dispersion"]) * (1 / without_towns).sum()
    )
    towns_low, towns_high = (towns_ratio * math.exp(side * towns_spread) for side in (-1, 1))

    # The page and the notes state each of these; stop if the tables stop supporting them.
    checks = {
        "more people were admitted in the last year than in the base year in the towns whose "
        "crashes the records hold only partly in either, and without them the rise per tonne is "
        "smaller and still beyond ordinary variation": part_admitted[base_year]
        < part_admitted[last]
        and 1 < towns_low
        and towns_ratio < float(latest.loc[("hospitalised_30d", "road_fuel")].ratio_to_base),
        "the projection starts the year after the fit ends": pandemic == fit_end + 1,
        "the count projection continues the last segment of the count": int(
            projection["count"].projection_start
        )
        == plateau_start,
        "before the pandemic, ranges built this way held one year ahead and not two for both "
        "measures, so beyond that a year outside its range is not called unusual": all(
            years == 1 for years in held.values()
        )
        and all(
            bool(backtest_coverage.loc[(measure, 1)].held)
            and not bool(backtest_coverage.loc[(measure, 2)].held)
            for measure in MEASURE_SHORT
        ),
        "both backtests run to the same last origin, and per tonne of fuel from a later first "
        "one": count_last == backtest_last and count_first < backtest_first,
        "as far ahead as ranges held, most rebuilt ranges were wider than the published ones, "
        "which would have missed more years than chance allows there, for both measures": all(
            wider_share(measure, held[measure]) > 0.5
            and not bool(narrow_projection.loc[(measure, held[measure])].held)
            for measure in MEASURE_SHORT
        )
        and held["count"] == held["road_fuel"],
        "the years read against their range lie further from the trend than every rebuilt "
        "projection as far ahead": len(count_read_far) == len(count_read)
        and all(far == 0 and years > 0 for far, years in count_read_far),
        "count below its range in the first pandemic year, the one year read against it, below "
        "the trend outside its range in the second, and inside its range from then on": (
            count_out == [pandemic, second]
            and count_read == [pandemic]
            and count_unread == [second]
            and all(float(count[y].ratio) < 1 for y in count_out)
            and count_back == second + 1
        ),
        "per fuel inside its range in the pandemic years and above the trend every year from a "
        "later year to the last, every year outside its range lying beyond the one year read": (
            not any(bool(fuel[y].outside_interval) for y in (pandemic, second))
            and all(float(fuel[y].ratio) < 1 for y in (pandemic, second))
            and bool(fuel_above)
            and fuel_above == list(range(fuel_above[0], last + 1))
            and fuel_above[0] > second
            and all(year - fit_end > held["road_fuel"] for year in fuel_out)
            and last - 2 > pandemic
        ),
        "per fuel projected from the count's last turning point: smaller gaps above the trend in "
        "the last two years": (
            all(
                1 < float(row.ratio) < float(fuel[year].ratio)
                for row, year in zip(fuel_later, recent)
            )
            and int(fuel_later[0].segment_start) == plateau_start > fuel_start
        ),
        "per fuel fell more slowly from the count's last turning point": -0.02 < later_slope < 0
        and later_slope > float(fuel_flat.annual_change),
        "per fuel on deaths within 24 hours: same turning points, last two years above the trend": (
            str(at("road_fuel", last, "deaths_24h").breaks)
            == str(at("road_fuel", last, "main").breaks)
            and all(float(at("road_fuel", y, "deaths_24h").ratio) > 1 for y in recent)
        ),
        "the count on deaths within 24 hours: same turning points": str(
            at("count", last, "deaths_24h").breaks
        )
        == str(at("count", last, "main").breaks),
        "plateau flat as a count": float(last_segments["count"].low)
        < 0
        < float(last_segments["count"].high),
        "the count refitted alone rises without a clear trend": float(count_alone.annual_change) > 0
        and float(count_alone.annual_change_low) < 0 < float(count_alone.annual_change_high),
        "outside the pandemic years no year since the count's last turning point has had fewer "
        "deaths, and the last year had more": all(
            float(panel.loc[year, "deaths_30d"]) >= float(panel.loc[plateau_start, "deaths_30d"])
            for year in range(plateau_start, last + 1)
            if year not in seasonality.PANDEMIC_YEARS
        )
        and float(panel.loc[last, "deaths_30d"]) > float(panel.loc[plateau_start, "deaths_30d"])
        and seasonality.PANDEMIC_YEARS == (pandemic, second),
        "deaths within 24 hours rose less than within 30 days, from the same turning point, "
        "without a clear trend": float(within_day.loc[last] / within_day.loc[plateau_start])
        < float(panel.loc[last, "deaths_30d"] / panel.loc[plateau_start, "deaths_30d"])
        and 1 < float(within_day.loc[last] / within_day.loc[plateau_start])
        and int(alone_24h.segment_start) == plateau_start
        and float(alone_24h.annual_change_low)
        < 0
        < float(alone_24h.annual_change)
        < float(alone_24h.annual_change_high),
        "the 30-day to 24-hour ratio was lower in the first counted years, which reach into the "
        "count's last segment": float(f"{dip.max():.2f}") < float(f"{after_dip.min():.2f}")
        and counted_from <= plateau_start <= dip_end - 1,
        "the years back inside the count's range lie near the scatter window's average, below "
        "the trend": all(abs(value - 1) < 0.05 for value in against_mean.values())
        and all(float(count[year].ratio) < 1 for year in against_mean),
        "per fuel last segment falls": float(last_segments["road_fuel"].high) < 0,
        "the steep segment is the steepest and the count fell in it": float(steep.annual_change)
        == float(count_segments.annual_change.min())
        and float(steep.high) < 0
        and float(steep.annual_change) < -0.08,
        "most of the count's fall to the plateau came in the steep segment": float(
            panel.loc[int(steep.start), "deaths_30d"]
        )
        - float(panel.loc[plateau_start, "deaths_30d"])
        > float(panel.loc[peak, "deaths_30d"]) - float(panel.loc[int(steep.start), "deaths_30d"])
        and peak < int(steep.start),
        "the two measures place their turning points close together": gap <= 3,
        "the first segment is a slower fall for both measures": max(opening.values()) < 0
        and max(middle) < min(opening.values()),
        "the plateau is the count's last segment": plateau_start
        == int(last_segments["count"].start),
        "each segment of the count's fall ends where the next starts": int(steep.end)
        == plateau_start,
        "deaths fell by about three quarters from the first year to the count's last turning "
        "point": 0.7
        < 1 - float(panel.loc[plateau_start, "deaths_30d"] / panel.loc[first, "deaths_30d"])
        < 0.8,
        "deaths per tonne of fuel fell by about three quarters": 0.7 < 1 - per_fuel < 0.8,
        "by injury crashes most of the fall is severity": severity < frequency < 1,
        "by admissions all of the fall is frequency": admitted < per_fuel and per_admission > 1,
        "deaths and road fuel sales were both below their pre-pandemic level in both pandemic "
        "years": all(
            float(panel.loc[year, column]) < float(panel.loc[fit_end, column])
            for year in (pandemic, second)
            for column in ("deaths_30d", "road_fuel_tonnes")
        ),
        "the table's counts are the annual counts": all(
            float(count_observed.loc[y]) == float(panel.loc[y, "deaths_30d"])
            for y in range(plateau_start, last + 1)
        ),
        "kilometre trend starts at the first comparable year": km_first == km_comparable,
        "the current edition of the measured kilometres ends in its own year, and what it revised "
        "against the edition it replaced is recorded, within the years both hold": (
            traffic_edition == km_last
            and replaced_edition is not None
            and bool(revised_years)
            and all(
                int(km_panel.index.min()) <= year <= replaced_edition < traffic_edition
                for year in revised_years
            )
        ),
        "per km inside and above trend in the last year, inside in every projected year": (
            not any(bool(row.outside_interval) for row in km_projected) and float(km_row.ratio) > 1
        ),
        "per km on trend in the first pandemic year while kilometres fell": abs(
            float(km_pandemic.ratio) - 1
        )
        < ON_TREND
        and km_fall > 0,
        "the same interurban deaths stand higher relative to their trend over national fuel than "
        "per measured kilometre in every year from a projected year after the first to the last "
        "measured one, and both stand above their trends in every year from a later one; the fuel "
        "ratio is highest, and furthest above the per-kilometre one, in a year before the last, "
        "and each gap prints apart": (
            fuel_km_from is not None
            and fuel_km_above is not None
            and pandemic < fuel_km_from < fuel_km_above <= fuel_km_peak < km_last
            and fuel_km_peak
            == max(
                range(fuel_km_from, km_last + 1),
                key=lambda year: fuel_km_ratio[year] - per_km_ratio[year],
            )
            and all(
                _off(fuel_km_ratio[year]) != _off(per_km_ratio[year])
                for year in (fuel_km_peak, km_last)
            )
        ),
        "microdata reproduce the interurban series": bool(
            (coverage.deaths_microdata == coverage.deaths_series).all()
        ),
        "counting only deaths on the measured roads keeps the last year inside its range": float(
            km_row.range_low
        )
        < float(km_row.ratio) * (1 + share_shift)
        < float(km_row.range_high)
        and _fmt_pct(abs(share_shift)) != _fmt_pct(0),
        "the coverage shift is the same, within the tolerance, without the Catalan and Basque "
        "provinces": abs(share_shift - share_shift_rest) < COVERAGE_TOLERANCE
        and (share_shift < 0) == (share_shift_rest < 0)
        and _fmt_pct(abs(share_shift_rest)) != _fmt_pct(0),
        "the shares leave out only the deaths of the placeholder records, which are Catalan": bool(
            (
                coverage.deaths_counted_network
                + coverage.deaths_outside
                + coverage.deaths_placeholder
                == coverage.deaths_microdata + coverage.deaths_read_interurban
            ).all()
        )
        and placeholder_deaths > 0
        and [int(y) for y in coverage.index[coverage.deaths_placeholder > 0]] == [km_last],
        "the placeholder deaths the shares leave out are those the recodings table reads as "
        "interurban, most of them on roads the records do not name": bool(
            recodings.placeholder_deaths_interurban.reindex(coverage.index)
            .eq(coverage.deaths_placeholder)
            .all()
        )
        and placeholder_deaths / 2 < placeholder_unnamed <= placeholder_deaths,
        "were the latest Catalan deaths outside the networks on unnamed roads all on numbered "
        "roads, the share would be lower and the last year's comparison, moved by it, still "
        "inside its range": 0 < outside_unnamed <= outside_catalan
        and share_if_numbered < float(share.loc[km_last])
        and float(km_row.range_low)
        < float(km_row.ratio) * (1 + shift_if_numbered)
        < float(km_row.range_high),
        "interurban km per tonne grew, and faster after the fit than before": 0
        < drift_before
        < drift_after,
        "the road-type comparison uses the last year of measured kilometres": road_year == km_last,
        "the latest records, which code the rondes as urban roads, name them inside the city "
        "until a month before the year's end, and on fewer crashes than the year before": int(
            recodings.loc[crossing_year, "rondes_read_interurban"]
        )
        > 0
        and int(recodings.loc[crossing_year, "barcelona_rondes_last_month"]) < 12
        and rondes_now < rondes_before,
        "the years before code nearly all the crashes on the rondes as on interurban roads": int(
            rondes_earlier.barcelona_rondes_urban_crossing.sum()
            + rondes_earlier.rondes_outside_urban.sum()
        )
        < 0.01
        * int(
            rondes_earlier.barcelona_rondes_crashes.sum()
            + rondes_earlier.rondes_outside_crashes.sum()
        ),
        "in the road-type comparison's last year the Catalan records code far fewer crashes on "
        "numbered roads as on urban crossings than in any year since they last coded none so, "
        "every year of the span up to it": crossing_year == road_year
        and bool(crossing_falls.loc[road_year, "flagged"])
        and crossing_before == list(range(crossing_before[0], road_year))
        and int(recodings.loc[road_year, "catalan_named_urban_crossing"])
        < int(recodings.loc[crossing_before, "catalan_named_urban_crossing"].min()),
        "deaths on urban crossings lie almost all on conventional roads, and counting them would "
        "raise the road-type ratio a little in every year": float(crossing_deaths.motorway.max())
        <= 0.1 * float(crossing_deaths.conventional.min())
        and 0 < float(crossing_rise.min()) <= float(crossing_rise.max()) < 0.05,
        "conventional roads have more crashes per km, more of them deadly, crashes the larger "
        "factor": road_crashes > road_deadly > 1,
        "crashes with several deaths widen the interval of the road-type ratio": road_log_se
        >= road_poisson_se,
        "the measured networks' other kinds of road carry few deaths beside the two classes": bool(
            other_roads.notna().all()
        )
        and other_share < 0.05,
        "the kinds of road outside the two classes add up to the road-type table's row of them": (
            other_kinds.groupby("year").deaths.sum().reindex(road_years.index).eq(other_roads).all()
        ),
        "the notes name every kind of road outside the two classes that had deaths": set(
            other_kinds[other_kinds.deaths > 0].road_type.astype(int)
        )
        <= set(NAMED_OTHER_KINDS),
        "most deaths coded 'other' are on numbered roads, most of those in the Basque Country": (
            BASQUE_COUNTRY in regions.COMMUNITIES
            and coded_other_numbered > coded_other_deaths / 2
            and coded_other_basque > coded_other_numbered / 2
        ),
        "the name puts some Catalan deaths on the measured networks in every year": bool(
            (named_in > 0).all()
        ),
        "the name puts some Basque deaths on the measured networks in every year": bool(
            (named_in_basque > 0).all()
        ),
        "the Basque records code the same N- roads to different owners in different years": (
            basque_n_codes.nunique() > 1
        ),
        "the years whose kilometres the page calls partly estimated are": {
            km_last,
            km_last - 1,
            fuel_km_peak,
        }
        <= set(io_traffic.ROAD_TRAFFIC_ESTIMATED_YEARS),
        "measured interurban km per tonne already grew faster up to the year before the last, by "
        "a drift that prints": 0 < drift_extra_earlier
        and f"{drift_extra_earlier * 100:.1f}" != f"{0:.1f}",
        "the per-fuel projection's ranges missed far more pre-pandemic readings at the last two "
        "years' horizons than a 95% range would": sorted(set(backtest_far.horizon)) == horizons
        and backtest_misses > 0.25 * backtest_readings > backtest_expected
        and max(horizons) == backtest_horizon,
        "each rebuilt per-fuel projection is read once at each of the last two years' horizons, "
        "over fewer different years than readings": backtest_readings
        == len(horizons) * backtest_projections
        and backtest_projections < backtest_years_read < backtest_readings,
        "the rebuilt per-fuel projections were at least as far off as the last two years in most "
        "pre-pandemic readings at the same horizons": further > backtest_readings / 2,
        "the rebuilt per-fuel projections were usually as far off as each of the last two years, "
        "as far ahead": all(far >= USUALLY * years > 0 for far, years in further_off),
        "the per-fuel gaps of the last two years depend on where the trend starts: over the starts "
        "given they span more than half of each gap": all(
            max(gaps) - min(gaps) > (gaps[0] - 1) / 2 > 0 for gaps in start_gaps.values()
        ),
        "the per-fuel trend changed course at two turning points before the pandemic": len(
            fuel_turns
        )
        == 2
        and fuel_turns[-1] == fuel_start,
        "per fuel above trend in the last two years with the last segment a year either side "
        "of its turning point": all(float(row.ratio) > 1 for row in (*fuel_next, *fuel_previous))
        and all(int(row.segment_start) == fuel_start + 1 for row in fuel_next)
        and all(int(row.segment_start) == fuel_start - 1 for row in fuel_previous),
        # The answer to 'has it got worse?' on the last year against the base year.
        "the base year is the fit's last year and the index runs to the last year": (
            base_year == fit_end and risk["last"] == last
        ),
        "the count's projection uses the same scatter as an ordinary year": math.isclose(
            float(projection["count"].projection_dispersion),
            float(scatter.loc["deaths_30d", "dispersion"]),
            rel_tol=1e-9,
        )
        and int(projection["count"].projection_start) == scatter_first,
        "the per-fuel projection continues the per-fuel trend's last segment, falling": int(
            projection["road_fuel"].projection_start
        )
        == fuel_start
        and refit_slope < 0,
        "the two readings reconcile: change on the base year over the trend's fall gives the "
        "excess": abs(
            float(per_fuel_index.ratio_to_base) / (1 - trend_fall) / float(fuel[last].ratio) - 1
        )
        < 0.02,
        "per fuel within ordinary variation of its own base year": float(
            per_fuel_index.ratio_low_yty
        )
        <= 1
        <= float(per_fuel_index.ratio_high_yty)
        and float(per_fuel_index.ratio_to_base) > 1,
        "no change in deaths lies beyond an ordinary year": not any(
            _beyond(deaths.loc[key]) for key in deaths.index
        ),
        "deaths rose as a count, fell per resident and rose per tonne of fuel": (
            ratio["count"] > 1 and ratio["residents"] < 1 and ratio["road_fuel"] > 1
        ),
        "residents grew more than deaths and road fuel sold grew less than deaths, each by a "
        "change that prints": residents_change > deaths_change > fuel_change > 0
        and _fmt_pct(residents_change) != _fmt_pct(deaths_change)
        and _fmt_pct(fuel_change) != _fmt_pct(deaths_change)
        and _fmt_pct(fuel_change) != _fmt_pct(0),
        "against the base year, admissions rise beyond ordinary variation in number and per "
        "tonne of fuel but not per resident, and a small drift in kilometres per tonne would "
        "bring the rise per tonne within it": (
            [key for key in hosp.index if _beyond(hosp.loc[key])] == ["count", "road_fuel"]
            and all(float(hosp.loc[key, "ratio_low_yty"]) > 1 for key in ("count", "road_fuel"))
            and 0 < hosp_drift < 0.01
        ),
        "the admissions excess is just beyond ordinary variation, and not once the table's "
        "comparisons are allowed for, as the two printed p-values show": 0.01
        < hosp_p
        < 0.05
        < hosp_p_together
        and float(_p(hosp_p)) < 0.05 < float(_p(hosp_p_together)),
        "an ordinary year moves deaths about the same either way, and a change must be larger "
        "than that to be found four times in five": max(death_errors) - min(death_errors) < 1e-9
        and abs(round(100 * (1 - math.exp(-ordinary))) - round(100 * ordinary)) <= 1
        and abs(round(100 * (math.exp(ordinary) - 1)) - round(100 * ordinary)) <= 1
        and math.exp(ordinary) - 1 < detectable,
        "a real rise of the size printed would be found as often as the page says": abs(
            printed_power - POWER
        )
        < 0.005,
        "most of the extra admissions were on urban streets; riders of personal mobility and "
        "other vehicles and motorcyclists both rose, and are parts of the rise": rise[
            "hospitalised_urban"
        ]
        > rise["hospitalised_30d"] / 2
        and 0 < rise["hospitalised_pmv_other"]
        and 0 < rise["hospitalised_motorcycle"]
        and rise["hospitalised_pmv_other"] + rise["hospitalised_motorcycle"]
        < rise["hospitalised_30d"]
        and base_year < pmv_from <= last,
        "without personal mobility and other vehicles, admissions per tonne rose within "
        "ordinary variation": float(without.ratio_to_base) > 1 and not _beyond(without),
        "admissions had been falling, and against that trend continued they are above it per "
        "tonne of fuel, also without personal mobility and other vehicles, each gap printing": (
            float(hosp_trend.trend_annual_change) < 0
            and float(hosp_trend_count.trend_annual_change) < 0
            and all(float(row.ratio_to_trend) > 1 for row in (hosp_trend, without_trend))
            and all(_off(row.ratio_to_trend) != _off(1) for row in (hosp_trend, without_trend))
            and int(hosp_trend.first_year) == scatter_first
            and int(hosp_trend.last_year) == base_year
        ),
        "rebuilt over every earlier stretch as long as the scatter window, admissions per tonne "
        "of fuel, all and without personal mobility and other vehicles, were at least as far off "
        "their trend as the last year is, as far ahead, in at least one in twenty stretches, so "
        "the gaps do not by themselves show a change": set(far_admissions) == set(admissions_read)
        and all(
            years == reading_years and 0 < far >= (1 - risk_trends.COVERAGE) * years
            for far, years in far_admissions.values()
        )
        and set(reading_coverage.horizon) == set(range(1, read_ahead + 1))
        and set(reading_coverage.years) == {reading_years}
        and reading_last[1] - reading_last[0] == scatter_last - scatter_first
        and reading_last[1] + read_ahead <= fit_end,
        "admissions scattered far more around every earlier stretch's trend than over the "
        "scatter window, with and without personal mobility and other vehicles, every rebuilt "
        "range at the last year's horizon was wider than the published one, and ranges as "
        "narrow as the published ones would have missed more years than chance allows from a "
        "horizon short of the last year's to the last year's, the same number for both "
        "readings": all(
            float(reading_fuel[reading_fuel.outcome == outcome].dispersion.min())
            > 2 * float(row.dispersion)
            for outcome, row in zip(admissions_read, (hosp_trend, without_trend))
        )
        and len(width_ratio) == reading_years
        and float(width_ratio.min()) > 1
        and _fmt_dec(float(width_ratio.min()), 1) != _fmt_dec(1.0, 1)
        and len(set(narrow_held.values())) == 1
        and narrow_first_missed < read_ahead
        and all(
            not bool(published_held.loc[(outcome, horizon)])
            for outcome in admissions_read
            for horizon in (narrow_first_missed, read_ahead)
        )
        and all(
            len({int(narrow_misses.loc[(outcome, horizon)]) for outcome in admissions_read}) == 1
            for horizon in (narrow_first_missed, read_ahead)
        ),
        "the trend reading gives deaths and admissions under every denominator and leaves out "
        "injury crashes, whose trend over the scatter window carries the step in recorded urban "
        "crashes while interurban ones fell": trend_outcomes
        == {"deaths_30d", "hospitalised_30d", "hospitalised_without_pmv_other"}
        and set(trend.index.get_level_values("denominator")) == set(risk_trends.DENOMINATORS)
        and scatter_first <= urban_from < urban_to <= scatter_last
        and urban_step > 0 > interurban_then,
        "for deaths as a count the trend reading continues the projection's trend with the same "
        "variance, its range set on the logarithmic scale and the projection's on the count's": (
            same_trend
        ),
        "measured interurban kilometres per tonne grew faster after the base year than the "
        "admissions threshold against it, to the last year and to the year before its partly "
        "estimated kilometres, after almost no growth over the scatter window, and less than "
        "would close the gap to the trend": all(
            hosp_drift < growth
            and (1 + growth) / (1 + drift(scatter_first, fit_end)) - 1 < hosp_trend_drift
            for growth in (drift_after, drift_earlier)
        )
        and abs(drift(scatter_first, fit_end)) < 0.001,
        "admissions scatter more than Poisson chance allows, and deaths by an estimate above it "
        "whose interval includes chance alone": float(
            scatter.loc["hospitalised_30d", "dispersion_low"]
        )
        > 1
        and float(scatter.loc["deaths_30d", "dispersion_low"]) <= 1
        and float(_fmt_dec(scatter.loc["deaths_30d", "dispersion"])) > 1,
        "every interval of a change since the base year is wider than chance alone would make "
        "it": all(
            float(latest.loc[pair, "ratio_low_yty"]) < float(latest.loc[pair, "ratio_poisson_low"])
            and float(latest.loc[pair, "ratio_high_yty"])
            > float(latest.loc[pair, "ratio_poisson_high"])
            for pair in shown
        ),
        "the scatter window is the count's last segment before the pandemic": (
            scatter_first == plateau_start and scatter_last == fit_end
        ),
        "a smaller extra drift closes the later year's gap than the earlier year's": 0
        < needed(last)
        < needed(last - 1),
        "the measured roads' faster growth in km per tonne would close part of the last "
        "measured year's per-fuel gap, not all of it, as printed": km_last == last
        and 0 < drift_extra < needed(km_last)
        and 0 < gap_with_drift < float(fuel[km_last].ratio) - 1
        and _fmt_pct(gap_with_drift, 0) != _off(fuel[km_last].ratio)
        and _fmt_pct(gap_with_drift, 0) != _fmt_pct(0, 0),
        # DGT's kilometres: yearly exercises, the second by the approach of the first and each
        # later one by another method, so one step is compared and the others are named as
        # crossing a change.
        "DGT's kilometres are consecutive yearly exercises, one step within one approach and "
        "every later step across a change of method": len(exercise_years) >= 3
        and exercise_years == list(range(exercise_years[0], exercise_years[-1] + 1))
        and like_years == [exercise_years[1]]
        and changed_years == exercise_years[2:]
        and not bool(same_approach.iloc[0]),
        "DGT's latest release gives every exercise's vehicle-kilometres": bool(
            exercises.billion_km.notna().all()
        ),
        "the compared step and the first step across the change of method each print as a "
        "change in km per tonne": all(
            _fmt_pct(abs(float(step.km_per_tonne_change))) != _fmt_pct(0)
            for step in (like_step, changed_step)
        ),
        "each DGT kilometre report is cited for the exercise it describes": (
            risk_trends.KM_REPORT_2024_TITLE.endswith(str(changed_year))
            and all(
                getattr(risk_trends, f"KM_REPORT_{year}_TITLE").endswith(str(year))
                for year in later_years
            )
        ),
        "each exercise after the change of method is described from its own report": all(
            year in risk_trends.KM_LATER_EXERCISES for year in later_years
        ),
        "a step in one city's records is part of the yearly fall in the people admitted and of "
        "the scatter around it": float(hosp_trend_count.trend_annual_change)
        < without_step.annual_change
        < 0
        and without_step.dispersion < float(scatter.loc["hospitalised_30d", "dispersion"])
        and without_step.df == df_resid,
        "the rise in the people admitted per resident is within ordinary variation as published, "
        "and at its edge without that step": float(per_resident.ratio_low_yty)
        < 1
        <= per_resident_low
        < 1.01,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"long-run page: the tables no longer support: {failed}")
    return SimpleNamespace(**locals())


# The rows of the table of the last year against the base year: label, outcome, denominator and
# the decimals of the rates.
SINCE_ROWS = (
    ("Deaths", "deaths_30d", "count", 0),
    ("Deaths per 100,000 residents", "deaths_30d", "residents", 2),
    ("Deaths per million tonnes of road fuel", "deaths_30d", "road_fuel", 1),
    ("Hospital admissions per million tonnes of road fuel", "hospitalised_30d", "road_fuel", 0),
)
# The chance with which the comparison should find a real change, for the size it states.
POWER = 0.8
TIMES = {0.8: "four times in five"}


def _p(value: float) -> str:
    """A p-value to two decimals."""
    return f"{float(value):.2f}"


def _since_2019(f: SimpleNamespace) -> str:
    """The last year against the base year: deaths as a count, per resident and per tonne of road
    fuel, and hospital admissions per tonne, with an ordinary year's variation; then admissions
    per tonne without the vehicles that burn no fuel, and against the trend they were on."""
    base, last = f.base_year, f.last
    deaths, hosp = f.deaths, f.hosp

    def size(row: pd.Series) -> str:
        return _size(float(row.ratio_to_base))

    def interval(low: float, high: float, decimals: int = 1) -> str:
        return f"{_change(float(low), decimals)} to {_change(float(high), decimals)}"

    rows = []
    for label, outcome, key, decimals in SINCE_ROWS:
        row = f.latest.loc[(outcome, key)]

        def value(v: float, d: int = decimals) -> str:
            return _fmt_int(v) if d == 0 else _fmt_dec(v, d)

        rows.append(
            {
                "Measure": label,
                str(base): value(f.rate(outcome, key, base)),
                str(last): value(f.rate(outcome, key, last)),
                "Change": _change(float(row.ratio_to_base)),
                "95% interval of the change": interval(row.ratio_low_yty, row.ratio_high_yty),
            }
        )
    body = (
        f'<h2 id="since-{base}">Against {base}, deaths in {last} changed by less than an ordinary '
        f"year's variation, about {_fmt_pct(f.ordinary, 0)} either way</h2>"
        f"<p>Spain recorded {_fmt_int(deaths.loc['count', 'count'])} road deaths in {last}, "
        f"{size(deaths.loc['count'])} more than in {base}. Per resident they fell "
        f"{size(deaths.loc['residents'])} and per tonne of road fuel sold they rose "
        f"{size(deaths.loc['road_fuel'])}, because the population grew "
        f"{_fmt_pct(f.residents_change)}, more than deaths, and road fuel sold grew "
        f"{_fmt_pct(f.fuel_change)}, less than deaths. Ordinary year-to-year variation spans about "
        f"{_fmt_pct(f.ordinary, 0)} either way between two years, so only a large change would "
        f"stand out: a real rise of {_fmt_pct(f.detectable)} would be found {TIMES[POWER]}.</p>"
    )
    body += table(
        pd.DataFrame(rows),
        f"Deaths and hospital admissions in {last} against {base}. They include those of "
        "visitors, who are not among Spain's residents. Each interval is that of the change, "
        "widened for the ordinary year-to-year scatter around the "
        f"{f.scatter_first}–{f.scatter_last} trend.",
    )
    body += (
        "<p>An ordinary year's variation is how far each annual count moved around its trend "
        f"over {f.scatter_first}–{f.scatter_last}, the last segment of the count's trend before "
        "the pandemic. The variance of admissions was "
        f"{_fmt_dec(f.scatter.loc['hospitalised_30d', 'dispersion'])} times what chance alone "
        f"gives (95% interval {_fmt_dec(f.scatter.loc['hospitalised_30d', 'dispersion_low'])}–"
        f"{_fmt_dec(f.scatter.loc['hospitalised_30d', 'dispersion_high'])}). That of deaths is an "
        f"estimated {_fmt_dec(f.scatter.loc['deaths_30d', 'dispersion'])} times, but the interval "
        f"of that estimate ({_fmt_dec(f.scatter.loc['deaths_30d', 'dispersion_low'])}–"
        f"{_fmt_dec(f.scatter.loc['deaths_30d', 'dispersion_high'])}) includes chance alone. The "
        "table's intervals allow for each count's scatter and for how roughly "
        f"{WORDS[f.scatter_last - f.scatter_first + 1]} years measure it, so they are wider than "
        f'chance alone would make them (<a href="data.html#{NOTES}">technical notes</a>); they '
        "treat every denominator as exact.</p>"
    )
    rise = f.rise
    # The growth in measured kilometres per tonne since the base year, to the last year of
    # kilometres and to the year before it: given once where the two print alike.
    to_earlier, to_last = _fmt_pct(f.drift_earlier), _fmt_pct(f.drift_after)
    grew = (
        f"{to_last} a year, both to {f.km_last - 1} and to {f.km_last}"
        if to_earlier == to_last
        else f"{to_earlier} a year to {f.km_last - 1}, and {to_last} a year to {f.km_last}"
    )
    body += (
        "<h3>More people were admitted to hospital: "
        f"{size(hosp.loc['road_fuel'])} more per tonne of fuel than in {base}</h3>"
        f"<p>People admitted to hospital after a crash rose {size(hosp.loc['count'])} in number "
        f"and {size(hosp.loc['road_fuel'])} per tonne of road fuel, both beyond ordinary "
        f"variation, and {size(hosp.loc['residents'])} per resident, within it. Per tonne of fuel "
        "the rise is just beyond that variation, though not once the table's "
        f"{WORDS[len(SINCE_ROWS)]} comparisons are allowed for (p = {_p(f.hosp_p)}, or "
        f"{_p(f.hosp_p_together)} allowing for them), and the rise would fall within that "
        f"variation had kilometres per tonne of fuel grown {_points_up(f.hosp_drift)}% a year "
        f"since {base}.</p><p>On the interurban roads whose traffic is measured, kilometres per "
        f"tonne of fuel hardly changed over {f.scatter_first}–{f.fit_end}. From {f.fit_end} they "
        f"grew {grew}, on kilometres that are partly estimated in both years. "
        "Admissions, unlike deaths, depend on how completely the lesser casualties are "
        "recorded.</p>"
        f"<p>Of the {_fmt_int(rise['hospitalised_30d'])} more people admitted in {last} than in "
        f"{base}, {_fmt_int(rise['hospitalised_urban'])} were hurt on urban streets. Riders of "
        "personal mobility vehicles, such as electric scooters, and of vehicles DGT groups as "
        f"“other” account for {_fmt_int(rise['hospitalised_pmv_other'])} of the rise, and "
        f"motorcyclists for {_fmt_int(rise['hospitalised_motorcycle'])}. Personal mobility "
        "vehicles burn no road fuel and have their own column in DGT's yearbook only from "
        f"{f.pmv_from}; without them and the “other” vehicles, admissions per tonne rose "
        f"{size(f.without)} (95% interval of the change "
        f"{interval(f.without.ratio_low_yty, f.without.ratio_high_yty)}), within ordinary "
        "variation.</p>"
    )
    trend = f.hosp_trend
    far_all, stretches = f.far_admissions["hospitalised_30d"]
    far_without, _ = f.far_admissions["hospitalised_without_pmv_other"]
    body += (
        "<p>Admissions had been falling, though, by "
        f"{_fmt_pct(-float(f.hosp_trend_count.trend_annual_change))} a year as a count and "
        f"{_fmt_pct(-float(trend.trend_annual_change))} a year per tonne of fuel over "
        f"{int(trend.first_year)}–{int(trend.last_year)}. Against that trend continued, "
        f"admissions per tonne in {last} were {_off(trend.ratio_to_trend)} above it, and "
        "without personal mobility and “other” vehicles "
        f"{_off(f.without_trend.ratio_to_trend)} above their own. Kilometres per tonne would "
        f"have had to grow {_points_up(f.hosp_trend_drift)}% a year faster than over "
        f"{int(trend.first_year)}–{int(trend.last_year)} to close the gap.</p>"
        f"<p>Fitted the same way to each of the {stretches} earlier stretches of "
        f"{WORDS[f.scatter_last - f.scatter_first + 1]} years with fuel sales, such trends were "
        f"at least as far off {WORDS[f.read_ahead]} years ahead in {far_all} of them for all "
        f"admissions and {far_without} without those vehicles, so these gaps do not by "
        "themselves show a change after the pandemic. "
        f"The comparison with {base} asks whether the rate rose; the trend asks whether its fall "
        "went on.</p>"
    )
    body += (
        f"<p>Part of the fall over {int(f.hosp_trend_count.first_year)}–"
        f"{int(f.hosp_trend_count.last_year)} is in how the records were made. In "
        f"{int(f.step.year)} the people admitted per crash in {f.step['name']} city's records drop "
        f"by {_fmt_pct(f.step_fall, 0)}, while the number of crashes holds "
        '(<a href="data.html#coding-breaks">coding breaks</a>); had the city kept its rate of '
        f"{int(f.step.year) - 1}, Spain's admissions would have fallen by "
        f"{_fmt_pct(-f.without_step.annual_change)} a year rather than "
        f"{_fmt_pct(-float(f.hosp_trend_count.trend_annual_change))}. The step widens an ordinary "
        "year's variation too: without it the variance is "
        f"{_fmt_dec(f.without_step.dispersion)} times what chance alone gives rather than "
        f"{_fmt_dec(f.scatter.loc['hospitalised_30d', 'dispersion'])}, and the rise per resident "
        f"since {base} is at the edge of ordinary variation (95% interval "
        f"{interval(f.per_resident_low, f.per_resident_high)}).</p>"
        f"<p>The records also hold only part of some towns' crashes, in {base} or in {last} "
        '(<a href="data.html#coding-breaks">coding breaks</a>). In the '
        f"{len(f.part_towns)} municipalities concerned, the people admitted after crashes in towns "
        f"go from {_fmt_int(f.part_admitted[base])} to {_fmt_int(f.part_admitted[last])}. Without "
        f"them, admissions per tonne rose {_fmt_pct(f.towns_ratio - 1)} (95% interval of the "
        f"change {interval(f.towns_low, f.towns_high)}).</p>"
    )
    return body


def page_long_run(captions: dict[str, str]) -> str:
    f = _facts()
    last, plateau_start, fit_end = f.last, f.plateau_start, f.fit_end
    steep, fuel, count = f.steep, f.fuel, f.count
    notes_link = f'<a href="data.html#{NOTES}">technical notes</a>'

    body = summary(
        f"Road deaths in Spain fell by about three quarters from {f.first} to {plateau_start} "
        "and, outside the pandemic years, have not been lower since: "
        f"{_fmt_int(f.count_observed.loc[plateau_start])} died in {plateau_start} and "
        f"{_fmt_int(f.count_observed.loc[last])} in {last}. Per tonne of road fuel sold, a "
        f"stand-in for traffic, deaths in {last - 1} and {last} were "
        f"{_off(fuel[last - 1].ratio)} and {_off(fuel[last].ratio)} above their pre-pandemic "
        f"trend; such trends fitted before {f.pandemic} were usually as far off that far ahead, "
        "and the gap depends on where the trend starts. "
        # The latest measured kilometres are partly estimated (table 1.2.15's notes), as the
        # interurban section and the notes say.
        f"Per measured interurban kilometre, partly estimated for {f.km_last}, deaths stayed "
        "within their trend's range."
    )

    headline = f.panel.deaths_30d
    body += (
        f'<h2 id="trend">Deaths fell steeply from {int(steep.start)} to {int(steep.end)} and, '
        "outside the pandemic years, have not been lower since</h2>"
        f"<p>Between {f.peak} and {plateau_start} the annual count of deaths fell "
        f"{_fmt_pct(1 - float(headline.loc[plateau_start]) / float(headline.loc[f.peak]), 0)}, "
        f"from {_fmt_int(headline.loc[f.peak])} to {_fmt_int(headline.loc[plateau_start])}, "
        f"most of it after {int(steep.start)}, when it fell "
        f"{_fmt_pct(-float(steep.annual_change))} a year (Figure "
        f"{figure_ref('l1_trend_projection')}). Outside the pandemic years, "
        f"{_year_list(list(seasonality.PANDEMIC_YEARS))}, no year since {plateau_start} has had "
        f"fewer deaths. Fitted alone, the count of {plateau_start}–{fit_end} rises "
        f"{_fmt_pct(float(f.count_alone.annual_change))} a year "
        f"(95% interval {_signed_pct(float(f.count_alone.annual_change_low), 1)} to "
        f"{_signed_pct(float(f.count_alone.annual_change_high), 1)}), a rise that is not "
        "statistically clear.</p>"
        "<p>Deaths within 24 hours, which the police count directly, rose "
        f"less, from {_fmt_int(f.within_day.loc[plateau_start])} in {plateau_start} to "
        f"{_fmt_int(f.within_day.loc[last])} in {last}: "
        f"{_fmt_pct(float(f.within_day.loc[last] / f.within_day.loc[plateau_start]) - 1, 0)} "
        "against "
        f"{_fmt_pct(float(headline.loc[last] / headline.loc[plateau_start]) - 1, 0)} within 30 "
        f"days. Fitted alone, they rise {_fmt_pct(float(f.alone_24h.annual_change))} a year over "
        f"{plateau_start}–{fit_end} (95% interval "
        f"{_signed_pct(float(f.alone_24h.annual_change_low), 1)} to "
        f"{_signed_pct(float(f.alone_24h.annual_change_high), 1)}). The difference lies in the "
        f"ratio of 30-day to 24-hour deaths: {f.dip.min():.2f}–{f.dip.max():.2f} in "
        f"{_years([int(f.dip.index.min()), int(f.dip.index.max())])}, the first years in which "
        "DGT, Spain's traffic authority, counted 30-day deaths, and "
        f"{f.after_dip.min():.2f}–{f.after_dip.max():.2f} from {f.dip_end}.</p>"
    )
    body += figure(
        "l1_trend_projection",
        f"Two panels of annual road deaths since {f.first}: all deaths against the trend of the "
        "count, and all deaths against the trend per tonne of road fuel. Each "
        f"trend is fitted to {fit_end} and projected forward with a shaded range, which assumes "
        f"the trend went on. Deaths fell steeply to {int(steep.end)} and then stopped falling; "
        f"the count lies well below its trend in {_year_list(f.count_out)} and within its range "
        "afterwards, and deaths per tonne of fuel lie above their trend from "
        f"{f.fuel_above[0]}.",
        captions,
    )

    body += (
        f'<h2 id="recent-years">In {last - 1} and {last} deaths per tonne of fuel were above '
        "their pre-pandemic trend, while the count was within its range</h2>"
        f"<p>Deaths per tonne of fuel have been above the trend since {f.fuel_above[0]}, by "
        f"{_off(fuel[last - 1].ratio)} and {_off(fuel[last].ratio)} in {last - 1} and {last}. In "
        f"{f.pandemic} and {f.second} they stayed within its range, as fuel sales, like deaths, "
        f"were below their {fit_end} level. The count was below its range in "
        f"{_year_list(f.count_read)} "
        f"and {_off(count[f.count_unread[0]].ratio)} below the trend in "
        f"{_year_list(f.count_unread)}, and has been within the range since {f.count_back} "
        f"(Figure {figure_ref('l1_trend_projection')} and the table below).</p>"
        f"<p>The range is a 95% prediction interval of the trend fitted up to {fit_end}: where a "
        "year would fall had the trend's last segment gone on with its ordinary "
        "scatter. It does not allow for the trend changing "
        "course, as the decline of deaths per tonne of fuel did around "
        f"{_year_list(f.fuel_turns)}. Rebuilt from the data up to each year from "
        f"{f.count_first} (the count) or {f.backtest_first} (per tonne of fuel) to "
        f"{f.backtest_last}, such ranges missed {f.missed('count', 1)} and "
        f"{f.missed('road_fuel', 1)} years {WORDS[f.held['count']]} year ahead, no more than a "
        "95% range leaves to chance.</p>"
        f"<p>{WORDS[f.held['count'] + 1].capitalize()} years ahead they missed "
        f"{f.missed('count', f.held['count'] + 1)} and "
        f"{f.missed('road_fuel', f.held['road_fuel'] + 1)}, and per tonne of fuel "
        f"{f.backtest_misses} of the {f.backtest_readings} readings {WORDS[f.horizons[0]]} and "
        f"{WORDS[f.horizons[1]]} years ahead ({f.backtest_projections} projections over "
        f"{f.backtest_years_read} different years), where a 95% range would miss about "
        f"{WORDS[f.backtest_expected]}. So beyond {WORDS[f.held['count']]} year ahead a year "
        "outside its range is not called unusual, only given its distance from the trend; a year "
        "inside it would be inside a wider range too.</p>"
        f"<p>The gap of the count in {_year_list(f.count_read)} was larger than any of the "
        f"{f.count_read_far[0][1]} projections rebuilt before {f.pandemic} left "
        f"{WORDS[f.held['count']]} year ahead. {WORDS[f.horizons[0]].capitalize()} and "
        f"{WORDS[f.horizons[1]]} years ahead, the per-fuel projections rebuilt before {f.pandemic} "
        f"were at least as far off as in {last - 1} and {last} in {f.further} of those "
        f"{f.backtest_readings} readings, so gaps of this size do not by themselves show a change "
        "after the pandemic.</p>"
    )
    yearly = []
    for year in range(plateau_start, last + 1):
        projected_year = year >= f.pandemic
        row = count.get(year)
        yearly.append(
            {
                "Year": year,
                "Deaths": _fmt_int(f.count_observed.loc[year]),
                "Trend (95% range)": (
                    f"{_fmt_int(row.expected)} ({_fmt_int(row.low)}–{_fmt_int(row.high)})"
                    if projected_year
                    else ""
                ),
                "Against the trend": _cell(row) if projected_year else "",
                "Per tonne of fuel, against its trend": _cell(fuel[year]) if projected_year else "",
            }
        )
    body += table(
        pd.DataFrame(yearly),
        f"Road deaths within 30 days, {plateau_start}–{last}, and from {f.pandemic} against the "
        f"pre-pandemic trends. The trend continues the count's {plateau_start}–{fit_end} trend. "
        "The last column sets deaths per tonne of road fuel against their own "
        f"{f.fuel_start}–{fit_end} trend. Above or below: outside the trend's range, marked "
        f"only {WORDS[f.held['count']]} year ahead, as far as ranges built this way held before "
        f"{f.pandemic}.",
        {"Year": "year"},
    )
    flat_years = list(f.against_mean)
    body += (
        f"<p>Against the {f.scatter_first}–{fit_end} average of "
        f"{_fmt_int(f.plateau_mean)} deaths a year, {_year_list(flat_years)} were "
        f"{_join([_signed_pct(f.against_mean[year] - 1, 1) for year in flat_years])}: their "
        "shortfalls against the trend come from its extrapolated rise of "
        f"{_fmt_pct(float(f.count_alone.annual_change))} a year, which is not statistically "
        "clear.</p>"
    )
    body += (
        "<p>The gaps per tonne of fuel depend on where the trend starts: from "
        f"{plateau_start}, where the count turned, they are {_off(f.fuel_later[0].ratio)} and "
        f"{_off(f.fuel_later[1].ratio)} in {last - 1} and {last}, from {f.fuel_start + 1} "
        f"{_off(f.fuel_next[0].ratio)} and {_off(f.fuel_next[1].ratio)}, from "
        f"{f.fuel_start - 1} {_off(f.fuel_previous[0].ratio)} and "
        f"{_off(f.fuel_previous[1].ratio)}, against {_off(fuel[last - 1].ratio)} and "
        f"{_off(fuel[last].ratio)} from {f.fuel_start}.</p>"
        "<p>Had the kilometres a tonne of fuel represents "
        f"grown {_points_up(f.needed(last - 1))} percentage points a year faster from "
        f"{f.pandemic} than over {f.fuel_start}–{fit_end}, the {last - 1} gap would close; for "
        f"{last}, {_points_up(f.needed(last))} points would be enough. The projections under other "
        f"choices are in the {notes_link}.</p>"
    )

    body += (
        '<h2 id="interurban">On interurban roads, deaths per measured kilometre stayed within '
        f"their trend's range, with {f.km_last}'s kilometres partly estimated</h2>"
        f"<p>Per measured kilometre, interurban deaths in {f.km_last} were "
        f"{_against(f.km_row.ratio)}, inside its range of ±{_off(f.km_row.range_high)}. That "
        "year's kilometres are partly estimated: for the administrations that sent no traffic "
        f"counts, and with the {f.km_last - 1} lengths of regional and provincial roads. The "
        "Ministerio de Transportes measures vehicle-kilometres on State, regional and "
        "provincial interurban roads.</p>"
        "<p>Roads run by municipalities and other bodies, with "
        f"{_fmt_pct(float(f.share.min()))} to {_fmt_pct(float(f.share.max()))} of interurban "
        f"deaths a year in {f.cov_first}–{f.cov_last}, are not measured; leaving out their "
        f"deaths would move the {f.km_last} comparison "
        f"{_higher_or_lower(f.share_shift)}, still inside the range. In {f.km_last} "
        + (
            f"all {_fmt_int(f.outside_unnamed)}"
            if f.outside_unnamed == f.outside_catalan
            else f"{_fmt_int(f.outside_unnamed)} of the {_fmt_int(f.outside_catalan)}"
        )
        + " Catalan deaths among them are on roads the records do not name; were those all "
        f"numbered roads, the comparison would move {_higher_or_lower(f.shift_if_numbered)}, "
        "also inside the range. Where the owner code depends on whether a crash was fatal (Catalan "
        "provinces) or on the year (Basque provinces), a numbered road's owner is read from its "
        'name (<a href="data.html#coding-breaks">coding breaks</a>).</p>'
    )
    body += (
        '<h2 id="road-fuel">Road fuel stands in for kilometres driven, which no source counts '
        "on all roads</h2>"
        "<p>The kilometres a tonne of fuel represents can change with fuel economy, electric "
        "driving, the mix of freight and private travel, and fuel bought in Spain but burnt "
        "elsewhere, so a change per tonne cannot be read as a change per kilometre. As a check "
        "on road fuel, the same interurban deaths were "
        f"{_off(f.fuel_km_ratio[f.km_last])} above their trend per tonne of national road fuel in "
        f"{f.km_last} and {_off(f.per_km_ratio[f.km_last])} above their trend per measured "
        f"kilometre; in {f.fuel_km_peak}, "
        f"{_off(f.fuel_km_ratio[f.fuel_km_peak])} and "
        f"{_off(f.per_km_ratio[f.fuel_km_peak])}. The kilometres of both years are partly "
        "estimated.</p>"
        f"<p>Measured kilometres per tonne of fuel grew {_fmt_pct(f.drift_before)} a year over "
        f"{f.fuel_start}–{fit_end}. From {fit_end} they grew faster, by "
        f"{f.drift_extra * 100:.1f} percentage points a year to {f.km_last} and by "
        f"{f.drift_extra_earlier * 100:.1f} points to {f.km_last - 1}; the kilometres of both "
        "years are partly estimated. Had "
        f"kilometres per tonne grown {f.drift_extra * 100:.1f} points faster on all roads, the "
        f"{f.km_last} gap to the per-fuel trend would be {_fmt_pct(f.gap_with_drift, 0)} rather "
        f"than {_off(fuel[f.km_last].ratio)}. Whether they did is unknown, so the gap in deaths "
        "per tonne of fuel stays unresolved.</p>"
    )

    body += _since_2019(f)

    body += (
        '<h2 id="frequency-and-severity">Deaths per tonne of fuel fell by three quarters, but '
        "the records cannot tell fewer crashes from less deadly ones</h2>"
        f"<p>Deaths per tonne of road fuel fell {_fmt_pct(1 - f.per_fuel, 0)} between "
        f"{f.split_first} and {f.split_last}. Split by injury crashes, crashes per tonne fell "
        f"{_fmt_pct(1 - f.frequency, 0)} and deaths per crash {_fmt_pct(1 - f.severity, 0)}; "
        "split by people admitted to hospital, admissions per tonne fell "
        f"{_fmt_pct(1 - f.admitted, 0)} and deaths per admission rose "
        f"{_fmt_pct(f.per_admission - 1, 0)}. Each split depends on how completely the lesser "
        "casualties are recorded, so how the fall divides between how often crashes happen and "
        "how deadly they are cannot be told from these series.</p>"
    )

    body += (
        f'<h2 id="road-types">Conventional roads have {f.road_years.min():.0f} to '
        f"{f.road_years.max():.0f} times the deaths per vehicle-kilometre of motorways and "
        "dual carriageways</h2>"
        "<p>On the networks whose traffic is measured, conventional roads had "
        f"{_fmt_dec(f.conventional.deaths_per_bn_km, 2)} deaths per billion "
        f"vehicle-kilometres in {f.road_year}, and motorways and dual carriageways "
        '(<span lang="es">autovías</span>) together '
        f"{_fmt_dec(f.motorway.deaths_per_bn_km, 2)}: {f.road_deaths:.2f} times as many (95% "
        f"interval {f.road_low:.2f}–{f.road_high:.2f}, which allows for crashes with several "
        f"deaths but takes the kilometres as exact; those of {f.road_year} are partly "
        f"estimated). Over {int(f.road_years.index.min())}–{int(f.road_years.index.max())} the "
        f"ratio ran from {f.road_years.min():.2f} to {f.road_years.max():.2f}. Conventional roads "
        "here have one carriageway or two, and roads for motor vehicles "
        '(<span lang="es">vías para automóviles</span>) count with them.</p><p>The '
        f"{f.road_year} records code far fewer Catalan crashes on numbered roads as on a road "
        "through a town (DGT's urban crossing) than those of "
        f"{f.crossing_before[0]}–{f.crossing_before[-1]}, so that year's "
        f'conventional roads may include some (<a href="data.html#coding-{f.road_year}">changes of '
        f"{f.road_year}</a>).</p>"
    )

    body += limitation(
        f"{_thirty_day_deaths(f.first)}. Refitted on deaths within 24 hours, which the police "
        "count directly throughout, the trends turn in the same years."
    )
    body += downloads(
        [
            ("risk_annual_panel", "the yearly counts, residents and road fuel"),
            ("longrun_series", "deaths against trend"),
            ("longrun_segments", "trend segments"),
            ("longrun_projection_sensitivity", "the projection under other choices"),
            ("longrun_projection_backtest", f"the projection's ranges tried before {f.pandemic}"),
            ("longrun_efficiency", "hypothetical fuel drifts"),
            ("dgt_audit_town_admissions", "people admitted by city, year and month"),
            ("dgt_audit_town_coverage", "crashes in towns by municipality, year and month"),
            ("longrun_km_panel", "interurban deaths, kilometres and road fuel by year"),
            ("longrun_km_check", "trend per measured kilometre, with the fuel check"),
            ("longrun_km_coverage", "interurban deaths on roads the kilometres leave out"),
            ("risk_km_crosscheck", "DGT's yearly kilometre estimates, by method"),
            ("risk_index", f"{f.base_year} to {last} under each denominator"),
            ("risk_dispersion", "the year-to-year scatter of each count"),
            (
                "risk_trend_reading",
                f"deaths and admissions against their own {f.scatter_first}–{f.scatter_last} trend",
            ),
            ("risk_frequency_severity", "crash frequency and severity"),
            ("road_class_risk", "road types per measured kilometre"),
        ],
        method=(f"data.html#{NOTES}", "how the trends were fitted, projected and checked"),
    )
    return render_page(
        "long-run",
        f"Long-run trends in road deaths, {f.first}–{last}",
        f"Road deaths in Spain since {f.first} as a count, per tonne of road fuel and, on "
        f"interurban roads, per measured kilometre, with trends fitted up to {fit_end} and "
        f"projected forward, and {last} against {f.base_year}.",
        body,
    )


def technical_notes(captions: dict[str, str]) -> str:
    """How the long-run trends were fitted, the projection under other choices, the interurban
    series and the recording questions behind the page: one section for the methodology page."""
    f = _facts()
    last, fit_end, first = f.last, f.fit_end, f.first
    pandemic = f.pandemic
    projection = f.projection
    document = f'<a href="{DOCS_URL}/methodology.md#the-analyses">methods document</a>'

    body = (
        f'<h2 id="{NOTES}">{TITLES["long-run"]}: fitting, projections and checks</h2>'
        f'<p>These notes support <a href="long-run.html">{TITLES["long-run"]}</a>; the '
        f"{document} summarises the method, and these notes give the detail.</p>"
        "<p>Each series is a segmented log-linear Poisson regression (a joinpoint model) with "
        "up to "
        f"{WORDS[risk_trends.MAX_BREAKS]} turning points, which describe the series and say "
        "nothing about causes. The variance is the mean times a dispersion factor estimated from "
        f"the data and never below 1 ({_fmt_dec(f.dispersions['count'])} for the count, "
        f"{_fmt_dec(f.dispersions['road_fuel'])} per tonne of fuel); deaths per tonne of road "
        "fuel use the logarithm of fuel as an offset. Segments are at least "
        f"{WORDS[risk_trends.MIN_SEGMENT_YEARS]} years long, and the number of turning points is "
        "chosen by QBIC, taking the simplest model within "
        f"{_fmt_dec(risk_trends.QBIC_TOLERANCE, 0)} points of the lowest. The count falls "
        f"{_fmt_pct(-f.opening['count'])} a year to {int(f.count_segments.end.iloc[0])} and "
        f"deaths per tonne of fuel {_fmt_pct(-f.opening['road_fuel'])} a year from "
        f"{f.fuel_first} to {int(f.fuel_segments.end.iloc[0])}; both then fall "
        f"{_fmt_pct(-max(f.middle))} to {_fmt_pct(-min(f.middle))} a year for "
        f"{_years(f.decade)} years, after which deaths "
        f"per tonne of fuel kept falling, {_fmt_pct(-float(f.fuel_flat.annual_change))} a year "
        f"from {f.fuel_start} to {fit_end}. Segment intervals use Student's t and take the "
        "turning points as known and the years as independent "
        '(<a href="tables/longrun_segments.csv">segments</a>).</p>'
        "<p>The projection continues the last segment, refitted on its own years, so it "
        "carries the scatter of those years: "
        f"{_fmt_dec(float(projection['count'].projection_dispersion))} for the count, the "
        f"factor that sets an ordinary year's variation on the last year against {f.base_year}, "
        f"and {_fmt_dec(float(projection['road_fuel'].projection_dispersion))} per tonne of "
        "fuel. A year's range is the 95% prediction interval, with Student's t for "
        f"{WORDS[int(projection['count'].projection_df)]} and "
        f"{WORDS[int(projection['road_fuel'].projection_df)]} residual degrees of freedom. It "
        f"widens with the distance from {fit_end} only through the uncertainty of the segment's "
        "slope: it assumes the segment went on and leaves out the trends that fit the same years "
        "about as well but diverge when projected, whereas intervals that keep such trends widen "
        "where extrapolating makes them diverge "
        f'(<a href="{risk_trends.CHO_KIM_HAZLETT_2026_URL}">'
        f"{risk_trends.CHO_KIM_HAZLETT_2026_CITATION}</a>).</p>"
        "<p>How far ahead a projection "
        "can be read is measured instead: each is rebuilt from the data up to "
        f"every earlier year from {f.count_first} (the count) or {f.backtest_first} (per tonne "
        f"of fuel) to {f.backtest_last} and read {WORDS[f.backtest_nearest]} to "
        f"{WORDS[f.backtest_horizon]} years ahead, and the ranges of a horizon count as holding "
        "where they missed no more years than chance would "
        "leave a 95% range to miss, by an exact binomial test at the "
        f"{_fmt_pct(1 - risk_trends.COVERAGE, 0)} level. At one horizon each origin reads a "
        "different year, but neighbouring origins are fitted to nearly the same years and "
        "consecutive years depart from a trend together, so their misses are correlated and the "
        'test is approximate (<a href="tables/longrun_projection_backtest.csv">ranges tried '
        f"before {pandemic}</a>). They held {WORDS[f.held['count']]} year ahead for both "
        "measures and no further, so beyond that a year outside its range is not called "
        "unusual, only given its distance from the trend "
        '(<a href="tables/longrun_series.csv">deaths against trend</a>); a year inside its range '
        "would be inside a wider one too. "
        f"{WORDS[f.held['count']].capitalize()} year ahead, most rebuilt ranges were wider than "
        "the published ones, as each carries the scatter and the slope's uncertainty of its own "
        "years: read against the published ranges instead, the same years would have missed "
        f"{f.missed('count', f.held['count'], f.narrow_projection)} and "
        f"{f.missed('road_fuel', f.held['road_fuel'], f.narrow_projection)}, more than chance "
        "leaves a 95% range to miss. The one year read against its range, the count in "
        f"{_year_list(f.count_read)}, left a gap larger than any rebuilt projection did "
        f"{WORDS[f.held['count']]} year ahead, so its reading does not rest on the published "
        "range alone.</p><p>Refitted on "
        "deaths within 24 hours, which the police count directly, the search finds the same "
        f"turning points, and deaths per tonne of fuel in {last - 1} and {last} are still "
        f"{_off(f.at('road_fuel', last - 1, 'deaths_24h').ratio)} and "
        f"{_off(f.at('road_fuel', last, 'deaths_24h').ratio)} above the trend. "
        f"Deaths per tonne of fuel in {last} were "
        f"{_fmt_pct(float(f.per_fuel_index.ratio_to_base) - 1)} above {f.base_year}, within an "
        f"ordinary year's variation, but above a trend that kept falling, about "
        f"{_fmt_pct(-f.refit_slope, 0)} a year and {_fmt_pct(f.trend_fall, 0)} in all by "
        f"{last}.</p>"
        f"<p>The intervals of the changes from {f.base_year} to {last} multiply the Poisson "
        f"variance of each count by its scatter factor over {f.scatter_first}–{f.scatter_last}, "
        "never taken below 1, and use Student's t with the trend fit's "
        f"{WORDS[f.df_resid]} residual degrees of freedom "
        '(<a href="tables/risk_dispersion.csv">scatter factors</a>).</p>'
        f"<p>The section on {last} against {f.base_year} also sets hospital admissions per "
        "tonne of fuel, all and without riders of personal mobility and “other” vehicles, against "
        f"their own {f.scatter_first}–{f.scatter_last} trend, continued. Each reading's range "
        "allows for the trend's uncertainty and for an ordinary year's scatter around it, with "
        f"the scatter factor of the count and Student's t, as in the comparison with "
        f"{f.base_year}, and is symmetric on the logarithmic scale. Rebuilt the same way over "
        "every earlier stretch of "
        f"{WORDS[f.scatter_last - f.scatter_first + 1]} years with fuel sales, from "
        f"{f.reading_first[0]}–{f.reading_first[1]} to {f.reading_last[0]}–{f.reading_last[1]}, "
        f"and read up to {WORDS[f.read_ahead]} years ahead, such readings' own ranges missed at "
        f"most {f.reading_misses} of the {f.reading_years} years at any horizon. But admissions "
        "scattered far more around those stretches' trends, with scatter factors of "
        f"{f.stretch_scatter[0]:.0f} to {f.stretch_scatter[1]:.0f} for all admissions against "
        f"{_fmt_dec(float(f.hosp_trend.dispersion))} over "
        f"{f.scatter_first}–{f.scatter_last}, so {WORDS[f.read_ahead]} years ahead their ranges "
        f"were {_fmt_dec(float(f.width_ratio.min()), 1)} to "
        f"{_fmt_dec(float(f.width_ratio.max()), 1)} times as wide as the published one on the "
        "logarithmic scale. Read against the published ranges instead, the same years would have "
        f"missed {int(f.narrow_misses.loc[('hospitalised_30d', f.narrow_first_missed)])} of the "
        f"{f.reading_years} {WORDS[f.narrow_first_missed]} "
        f"year{'s' if f.narrow_first_missed > 1 else ''} ahead and "
        f"{int(f.narrow_misses.loc[('hospitalised_30d', f.read_ahead)])} "
        f"{WORDS[f.read_ahead]} years ahead, all admissions and without those riders alike, more "
        "than chance leaves a 95% range to miss. So the backtest does not show that the "
        f"published ranges hold {WORDS[f.read_ahead]} years ahead, and {last} is read instead by "
        "its distance from the trend and by how many rebuilt readings were at least as far off "
        f"as far ahead: {f.far_admissions['hospitalised_30d'][0]} of "
        f"{f.far_admissions['hospitalised_30d'][1]} for all admissions and "
        f"{f.far_admissions['hospitalised_without_pmv_other'][0]} without those riders "
        '(<a href="tables/risk_trend_reading_backtest.csv">trend readings tried before '
        f"{f.pandemic}</a>). The linked table gives deaths and admissions under "
        'every denominator (<a href="tables/risk_trend_reading.csv">trend reading</a>); it leaves '
        "out injury crashes, whose trend over those years carries the step in recorded urban "
        f"crashes of {f.urban_from}–{f.urban_to} described below. For deaths as a count it "
        "continues the projection's trend with the same variance, but the projection's ranges are "
        "symmetric on the scale of the count, so the two differ slightly.</p>"
    )
    body += figure(
        "l4_km_against_fuel",
        "Two panels of interurban deaths as a ratio to their pre-pandemic trend, with the "
        f"trend's range shaded from {pandemic}. Per measured kilometre the ratio stays within "
        "the range every year; over national road fuel, shown as a check on fuel as a measure "
        f"of traffic, it lies above the per-kilometre ratio from {f.fuel_km_from}, furthest in "
        f"{f.fuel_km_peak}.",
        captions,
    )
    # DGT's kilometres per tonne of fuel on the like-for-like step and on the step across the
    # change of method; the later exercises' steps are named, not compared.
    later = "".join(
        f" The {year} exercise follows the {year - 1} method but fits its models to the "
        f"inspections of {year}, with {risk_trends.KM_LATER_EXERCISES[year][0]} (DGT, "
        f'<a href="{getattr(risk_trends, f"KM_REPORT_{year}_URL")}">'
        f"{getattr(risk_trends, f'KM_REPORT_{year}_TITLE')}</a>, "
        f"{risk_trends.KM_LATER_EXERCISES[year][2]}), so its step from {year - 1} is not "
        "compared either."
        for year in f.later_years
    )
    body += (
        "<p>The interurban series divides interurban deaths by the vehicle-kilometres the "
        "Ministerio de Transportes measures by traffic counts on State, regional and "
        f"provincial roads. The kilometre series is comparable only from {f.km_comparable}. Each "
        f"recent year is partly estimated in the edition that first gives it: in {f.km_last} the "
        f"regional and provincial networks keep their {f.km_last - 1} lengths, the latest "
        "published, and the traffic of the administrations that sent no counts is estimated from "
        "the others' growth or counts; the editions of the "
        f"{WORDS[len(f.estimated_before)]} years before did the same for their own last year, and "
        f"their totals for {_year_list(f.estimated_before)} are repeated here. Each edition repeats every year; of the years the {f.traffic_edition} edition shares "
        f"with the {f.replaced_edition} edition it replaced, it revises "
        f"{_year_list(f.revised_years)} alone. Over national road fuel the same deaths stand "
        "higher relative to their trend than per measured kilometre in every year from "
        f"{f.fuel_km_from}, and both stand above their trends from {f.fuel_km_above} (Figure "
        f"{figure_ref('l4_km_against_fuel')}). Roads run by municipalities and "
        f"other bodies carry {_fmt_pct(float(f.share.loc[fit_end]))} of interurban deaths in "
        f"{fit_end} and {_fmt_pct(float(f.share.loc[f.km_last]))} in {f.km_last}, so the level "
        f"of the rate is too high by about that share, and its comparison by "
        f"{_fmt_pct(abs(f.share_shift))}. Without the Catalan and Basque provinces, whose records "
        "code a road's owner by the outcome or by the year, the shift is "
        f"{_fmt_pct(abs(f.share_shift_rest))}, within "
        f"{WORDS[round(COVERAGE_TOLERANCE * 100)]} percentage point of it. The shares read the "
        "Catalan and Basque records' owners as described below, and leave out the "
        f"{_fmt_int(f.placeholder_deaths)} deaths recorded in {f.km_last} with placeholders for "
        "the crash's circumstances, "
        f"{WORDS.get(f.placeholder_unnamed, _fmt_int(f.placeholder_unnamed))} of them naming no "
        f'road (<a href="data.html#coding-{f.km_last}">changes of {f.km_last}</a>). In '
        f"{f.km_last} "
        + (
            f"all {_fmt_int(f.outside_unnamed)}"
            if f.outside_unnamed == f.outside_catalan
            else f"{_fmt_int(f.outside_unnamed)} of the {_fmt_int(f.outside_catalan)}"
        )
        + " Catalan deaths the share counts outside the networks are on roads the records do not "
        "name: were they all on numbered roads, the share would be "
        f"{_fmt_pct(f.share_if_numbered)} rather than {_fmt_pct(float(f.share.loc[f.km_last]))}, "
        "and counting only deaths on the measured roads would move the comparison "
        f"{_fmt_pct(abs(f.shift_if_numbered))} {'higher' if f.shift_if_numbered > 0 else 'lower'} "
        f"rather than {_fmt_pct(abs(f.share_shift))} "
        f"{'higher' if f.share_shift > 0 else 'lower'}, still inside the trend's range. Measured "
        "interurban kilometres per tonne of "
        f"national fuel grew {_fmt_pct(f.drift_before)} a year over {f.fuel_start}–{fit_end} "
        f"and {_fmt_pct(f.drift_after)} a year over {fit_end}–{f.km_last}.</p>"
        "<p>DGT's inspection-based kilometres cover every road but cannot extend that check. Its "
        f"{f.exercise_years[-1]} release sets side by side the mean kilometres of "
        f"{WORDS[len(f.exercise_years)]} separate estimation exercises, for "
        f"{_year_list(f.exercise_years)}, and DGT says the {f.changed_year} exercise used a "
        "different method, which changed some values (DGT, "
        f'<a href="{risk_trends.KM_REPORT_2024_URL}">{risk_trends.KM_REPORT_2024_TITLE}</a>, '
        'p. 4; <a href="sources.html#kilometre-estimates">kilometre estimates</a>). Only the step '
        f"from {f.like_year - 1} to {f.like_year} compares estimates made by the same approach: "
        "on the vehicle-kilometres the release gives for every exercise, kilometres per tonne "
        f"of fuel were {_higher_or_lower(f.like_step.km_per_tonne_change)} in {f.like_year} than "
        "in "
        f"{f.like_year - 1}. In {f.changed_year} they were "
        f"{_higher_or_lower(f.changed_step.km_per_tonne_change)} than in {f.changed_year - 1}, a "
        "step "
        f"that crosses the change of method and cannot be told apart from it.{later} These "
        "estimates therefore cannot measure the change over "
        f"{f.exercise_years[0]}–{f.exercise_years[-1]}.</p>"
        "<p>If fewer lesser casualties are recorded, crashes per tonne fall and deaths per "
        "crash rise by the same factor, leaving deaths per tonne unchanged. The injury-crash "
        f"series has two steps: injury crashes rose {_fmt_pct(f.step_all, 0)} from "
        f"{f.step_year - 1} to {f.step_year}, and urban ones {_fmt_pct(f.urban_step, 0)} between "
        f"{f.urban_from} and {f.urban_to} while interurban ones fell "
        f"{_fmt_pct(-f.interurban_then, 0)}. On the measured networks in {f.road_year}, whose "
        "kilometres are partly estimated, conventional roads had "
        f"{f.road_crashes:.2f} times the injury crashes per "
        "vehicle-kilometre of motorways and dual carriageways, and "
        f"{f.road_deadly:.2f} times the deaths per injury "
        f"crash. The road types and the share of interurban deaths outside the measured "
        f"networks read the crashes on Barcelona's rondes that the {f.road_year} records name "
        "and code as urban as interurban, as the other years code nearly all of them; inside the "
        f"city those records name no crash on them after {f.rondes_month} "
        f"({_fmt_int(f.rondes_now)} in all, against {_fmt_int(f.rondes_before)} the year before), "
        "so the later crashes there stay in towns. The "
        f"{f.road_year} records also code far fewer Catalan crashes on numbered roads as on "
        f"urban crossings than those of {f.crossing_before[0]}–{f.crossing_before[-1]}, and no "
        "rule can tell which of the crashes they code as interurban were on one, so that year's "
        "conventional roads may include some "
        f'(<a href="data.html#coding-{f.road_year}">changes of {f.road_year}</a>).</p>'
        "<p>Whether a crash lies on the measured networks, for the share of interurban deaths "
        "outside them and for the road-type comparison, is read from the owner code of its "
        "road. In the records for the four Catalan provinces that code depends on whether a "
        f"crash was fatal, and in {f.km_last} it names another body for nearly every crash on the "
        'State\'s roads (<a href="#coding-breaks">coding breaks</a>), so there a crash on a '
        "numbered State, Generalitat or Diputació road counts as on the measured networks "
        "whatever its owner code, except on Barcelona's rondes within the city, which are "
        f"municipal there; that adds {_fmt_int(f.named_in.min())} to "
        f"{_fmt_int(f.named_in.max())} Catalan deaths a year. In the records for the three "
        "Basque provinces the owner code of the same road changes from year to year "
        '(<a href="#coding-breaks">coding breaks</a>), and the Ministerio de Transportes counts '
        "the Basque provincial councils' roads with the regional networks, so there too a crash "
        "on a numbered road (A-, AP-, N-, BI- or GI-) counts as on the measured networks "
        f"whatever its owner code; that adds {_fmt_int(f.named_in_basque.min())} to "
        f"{_fmt_int(f.named_in_basque.max())} Basque deaths a year.</p>"
        "<p>Deaths on the measured networks' service roads, slip roads, local tracks and cycle "
        "paths, and on roads whose kind DGT records only as “other”, are in neither class of the "
        'road-type comparison (<a href="tables/road_class_other_roads.csv">kinds of road '
        f"outside the classes</a>): {_fmt_int(f.other_roads.min())} to "
        f"{_fmt_int(f.other_roads.max())} a year in "
        f"{int(f.road_years.index.min())}–{int(f.road_years.index.max())}, never more than "
        f"{_fmt_pct(f.other_share)} of the deaths in the two classes. Of the "
        f"{_fmt_int(f.coded_other_deaths)} deaths coded “other” in those years, "
        f"{_fmt_int(f.coded_other_numbered)} were on numbered roads, "
        f"{_fmt_int(f.coded_other_basque)} of them in the {BASQUE_COUNTRY}.</p>"
        "<p>Deaths on urban crossings, where the roads of the measured networks run through a "
        "town, are in none of the rates per measured kilometre: "
        f"{_fmt_int(f.crossing_deaths.conventional.min())} to "
        f"{_fmt_int(f.crossing_deaths.conventional.max())} a year on conventional roads in "
        f"{int(f.road_years.index.min())}–{int(f.road_years.index.max())}. The Ministerio de "
        "Transportes does not say whether its kilometres include those stretches. If they do, the "
        "rates are too low, and counting those deaths would raise the ratio of conventional roads "
        f"to motorways and dual carriageways by {_fmt_pct(f.crossing_rise.min())} to "
        f"{_fmt_pct(f.crossing_rise.max())} "
        '(<a href="tables/road_class_risk.csv">road types per measured kilometre</a>).</p>'
        f"<p>{_thirty_day_deaths(first)} from the mortality records.</p>"
    )
    return body
