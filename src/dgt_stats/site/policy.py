"""The points-based driving licence: monthly road deaths around its start, a fall at the change
whose persistence depends on the trend assumed for the earlier months, and the falsification tests:
the same calculation at other Julys (the July placebos), of which the licence's has the largest
step but not the largest 17-month fall, and forecasts made before each July. The model, the six
pre-trends and every specification are technical notes on the methodology page
(``technical_notes``)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd

from dgt_stats import policy, risk_trends
from dgt_stats.site.components import (
    ALL_PAGES,
    _fmt_dec,
    _fmt_pct,
    _join,
    _ordinal,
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
from dgt_stats.site.numbers import _long_run_numbers, _policy_numbers


def _number_word(value: int) -> str:
    """A small count in words."""
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    return words[value] if 0 <= value < len(words) else str(value)


# The number of forms of pre-trend the model is fitted under, in words.
FORMS = _number_word(len(policy.PRETREND_FORMS))
# Human labels for the specifications of ``q8_points_sensitivity``, each weighted over the
# pre-trends. The one whose label carries dates keeps the table's own wording, lightly rephrased
# (see ``_specification_label``).
SPECIFICATIONS = {
    "main": f"Main estimate: weighted over the {FORMS} trends",
    "every_position": "Weighted over every position of every trend",
    "no_slope": "Step without a change of slope",
    "negative_binomial": "Negative binomial model",
}
DATED_SPECIFICATIONS = {"long": ("Post-period to", "Window extended to")}
TITLES = dict(ALL_PAGES)
# The section of the methodology page that holds this page's technical notes.
NOTES = "policy-method"


def _specification_label(variant: str, label: str) -> str:
    if variant in SPECIFICATIONS:
        return SPECIFICATIONS[variant]
    old, new = DATED_SPECIFICATIONS[variant]
    if not label.startswith(old):
        raise ValueError(f"policy page: unexpected label for {variant}: {label}")
    return new + label[len(old) :]


def _times(value: int) -> str:
    """A small count of occasions in words: once, twice, three times."""
    words = {1: "once", 2: "twice", 3: "three times", 4: "four times", 5: "five times"}
    return words.get(value, f"{value} times")


def _month(value: object) -> str:
    """A month and its year in words."""
    return f"{pd.Timestamp(value):%B %Y}"


def _year_runs(years: list[int]) -> str:
    """Years as runs of consecutive years, so [1, 3, 4, 5] reads '1 and 3–5'."""
    runs: list[list[int]] = []
    for year in sorted(years):
        if runs and year == runs[-1][-1] + 1:
            runs[-1].append(year)
        else:
            runs.append([year])
    return _join([str(r[0]) if len(r) == 1 else f"{r[0]}–{r[-1]}" for r in runs])


def _months_after(start: pd.Timestamp, months: float) -> pd.Timestamp:
    """The month ``months`` (rounded) after ``start``."""
    return start + pd.DateOffset(months=int(round(months)))


def _interval(row: pd.Series, prefix: str, decimals: int = 1) -> str:
    """An estimate and its 95% interval, as 'estimate (low to high)' in signed percentages."""
    names = {"level": ("level_change", "level_low", "level_high")}.get(
        prefix, (f"{prefix}_change", f"{prefix}_low", f"{prefix}_high")
    )
    estimate, low, high = (float(row[name]) for name in names)
    return (
        f"{_signed_pct(estimate, decimals)} ({_signed_pct(low, decimals)} to "
        f"{_signed_pct(high, decimals)})"
    )


def _july_change(row: object) -> str:
    """One July's change averaged over the months after it: its year, and the change in brackets."""
    return f"July {int(row.year)} ({_signed_pct(float(row.mean_change), 1)})"


def _gap_range(gaps: pd.Series) -> str:
    """Shortfalls below the projections, every one negative, from the smallest to the largest in
    whole percentages: '13% to 18%'."""
    if not bool((gaps < 0).all()):
        raise ValueError("policy page: a month quoted as below every projection is not")
    return f"{abs(float(gaps.max())) * 100:.0f}% to {abs(float(gaps.min())) * 100:.0f}%"


def _floor(value: float, decimals: int = 2) -> str:
    """A positive number rounded down, so that 'p of x or more' is never an overstatement."""
    return f"{math.floor(value * 10**decimals) / 10**decimals:.{decimals}f}"


def _facts() -> SimpleNamespace:
    """Every figure the page and its technical notes quote, read from the tables, with the checks
    that the sentences built on them still hold."""
    numbers = _policy_numbers()
    chosen, weighted = numbers["pretrends"], numbers["weighted"]
    forms = chosen.set_index("form")
    sensitivity, starts = numbers["sensitivity"], numbers["starts"]
    calendar, calibration = numbers["calendar"], numbers["calibration"]
    forecast, transitions, series = numbers["forecast"], numbers["transitions"], numbers["series"]
    it = policy.INTERVENTIONS["points_licence"]
    licence_date = f"{it.date.day} {it.date:%B %Y}"
    break_month = f"{it.date:%B %Y}"
    pre_months, post_months = policy.CALENDAR_PRE_MONTHS, it.post_months
    main_pre_months = policy._months_between(it.pre_start, it.date)
    best, second = chosen.iloc[0], chosen.iloc[1]
    bend, shift, straight = forms.loc["bend"], forms.loc["shift"], forms.loc["straight"]
    others = chosen[chosen.form != "straight"]
    # The trends under which the step's own interval includes zero.
    open_steps = chosen[(chosen.level_low <= 0) & (chosen.level_high >= 0)]
    projection = policy.projection_names(chosen)
    # The positions a bend or change of level may take.
    first_knot = it.pre_start + pd.DateOffset(months=policy.EDGE_MONTHS)
    last_knot = it.date - pd.DateOffset(months=policy.EDGE_MONTHS + 1)
    # The point at which the slope change has worn the step away under the bend.
    back_on_path = _months_after(it.date, float(bend.months_to_zero))
    # Observed deaths against each projection: in the first two months together, in each of them,
    # and in the rest.
    after = series[series.post.astype(bool)].reset_index(drop=True)
    first, rest = after.iloc[:2], after.iloc[2:]
    gaps = pd.DataFrame(
        {
            form: {
                "first": float(first.deaths.sum() / first[f"counterfactual_{form}"].sum() - 1),
                "month1": float(first.deaths.iloc[0] / first[f"counterfactual_{form}"].iloc[0] - 1),
                "month2": float(first.deaths.iloc[1] / first[f"counterfactual_{form}"].iloc[1] - 1),
                "rest": float(rest.deaths.sum() / rest[f"counterfactual_{form}"].sum() - 1),
            }
            for form in forms.index
        }
    ).T
    month1, month2 = (_month(first.period.iloc[i]).split()[0] for i in (0, 1))
    first_months = f"{month1} and {_month(first.period.iloc[1])}"
    rest_months = f"{_month(rest.period.iloc[0])} to {_month(rest.period.iloc[-1])}"
    # The July placebos and the forecasts, in the design of the main estimate (``weighted``) and
    # with a straight line.
    july = calendar[calendar.design == "weighted"]
    true_july = july[july.is_true].iloc[0]
    other_julys = july[~july.is_true].sort_values("level_change")
    runner_up = other_julys.iloc[0]
    mean_ahead = july[july.mean_change < float(true_july.mean_change)]
    # Averaged over the months after the break: every July from the largest fall to the largest
    # rise, and the other Julys whose own intervals exclude zero, for the step and for the average.
    by_mean = july.sort_values("mean_change")
    clear_steps = other_julys[(other_julys.low > 0) | (other_julys.high < 0)]
    clear_means = other_julys[(other_julys.mean_low > 0) | (other_julys.mean_high < 0)]
    clear_falls = clear_means[clear_means.mean_change < 0]
    clear_rises = clear_means[clear_means.mean_change > 0].sort_values("year")
    step_cal = calibration.loc[("weighted", "step")]
    mean_cal = calibration.loc[("weighted", "mean")]
    straight_step_cal = calibration.loc[("straight", "step")]
    straight_mean_cal = calibration.loc[("straight", "mean")]
    weighted_forecast = forecast[forecast.design == "weighted"]
    straight_forecast = forecast[forecast.design == "straight"]
    true_forecast = weighted_forecast[weighted_forecast.is_true].iloc[0]
    true_straight_forecast = straight_forecast[straight_forecast.is_true].iloc[0]
    # The forecast check ranks the Julys by the proportional shortfall (the log ratio).
    beyond = weighted_forecast[
        weighted_forecast.log_ratio < float(true_forecast.log_ratio)
    ].sort_values("log_ratio")
    straight_beyond = straight_forecast[
        straight_forecast.log_ratio < float(true_straight_forecast.log_ratio)
    ].sort_values("log_ratio")
    placebo_years = sorted(int(year) for year in july.year)
    left_out = sorted(set(range(placebo_years[0], placebo_years[-1] + 1)) - set(placebo_years))
    # The twelve-month comparison, read against the steep segment of the long-run count. It ranks
    # every July with twelve months on each side whose twenty-four months miss the pandemic.
    true_transition = transitions[transitions.year == it.date.year].iloc[0]
    ranked = transitions[transitions["rank"].notna()]
    larger = ranked[ranked.twelve_month_ratio < float(true_transition.twelve_month_ratio)]
    comparable = [
        int(year)
        for year in transitions[transitions.twelve_month_ratio.notna()].year
        if not policy._overlaps_excluded(
            pd.Timestamp(year=int(year) - 1, month=7, day=1),
            pd.Timestamp(year=int(year) + 1, month=6, day=1),
        )
    ]
    # The month with most deaths in each year of the series: the placebos sit at other Julys
    # because it is usually July or August.
    peaks = transitions.peak_month.dropna().astype(int)
    segments = _long_run_numbers()["segments"].query("measure == 'count'")
    steep = segments[(segments.start <= it.date.year) & (segments.end > it.date.year)].iloc[0]
    # Before this year DGT estimated the deaths after the first 24 hours.
    counted_from = risk_trends.DEATHS_30D_COUNTED_FROM
    extended = sensitivity.loc["long"]
    # The window starts: every January from the first of the series to the last whose months
    # before the change leave room for every form of pre-trend, and the start whose 17-month
    # interval excludes no change.
    other_starts = starts[starts.start_year != it.pre_start.year]
    first_start, last_start = int(starts.start_year.min()), int(starts.start_year.max())
    start_room = {
        year: policy.leaves_room_for_every_form(
            policy._months_between(pd.Timestamp(year=year, month=1, day=1), it.date)
        )
        for year in (last_start, last_start + 1)
    }
    clear_starts = starts[(starts.mean_low > 0) | (starts.mean_high < 0)]
    earliest_start = starts[starts.start_year == first_start].iloc[0]
    # The drop of the best trends falls in the months before the July with the next largest
    # step in which that July's trends cannot place a change.
    drop = pd.Timestamp(best.knot1)
    runner_up_date = pd.Timestamp(year=int(runner_up.year), month=7, day=1)
    edge_months = policy.EDGE_MONTHS
    # Neighbouring placebo windows, a year apart, share most of their months.
    window_months = pre_months + post_months
    shared_months = window_months - 12
    unmapped = set(sensitivity.index) - set(SPECIFICATIONS) - set(DATED_SPECIFICATIONS)
    steps = chosen.level_change.astype(float)
    means = chosen.mean_change.astype(float)
    # The fits' residual degrees of freedom, the fewest under any form, and how much wider their
    # intervals would be on Student's t than on the normal quantile they use.
    terms = read_table("q8_points_fit").groupby("form").term.nunique()
    fit_df = int((chosen.set_index("form").n_months - terms).min())
    t_wider = risk_trends.t_quantile(fit_df) / policy.Z95 - 1
    checks = {
        "a quantile of Student's t in place of the normal one would widen the fits' intervals by "
        "less than a fiftieth": set(terms.index) == set(forms.index) and 0 < t_wider < 0.02,
        "every specification has a human label": not unmapped,
        "the table holds the six forms of pre-trend": set(forms.index)
        == set(policy.PRETREND_FORMS),
        "the weights sum to one": abs(float(chosen.weight.sum()) - 1) < 1e-9,
        "the main specification is the weighted estimate": abs(
            float(sensitivity.loc["main", "mean_change"]) - float(weighted.mean_change)
        )
        < 1e-12,
        "the window starts include the main one": int(it.pre_start.year) in set(starts.start_year),
        "the Julys left out inside the placebo range are those whose window holds the change": (
            bool(left_out)
            and all(
                pd.Timestamp(year=y, month=7, day=1) - pd.DateOffset(months=pre_months)
                <= it.date
                < pd.Timestamp(year=y, month=7, day=1) + pd.DateOffset(months=post_months)
                for y in left_out
            )
        ),
        # The opening and the heading: a fall at the change under every trend, a weighted step
        # whose interval excludes no change, and a 17-month change the trends disagree on.
        "every pre-trend gives a step down at the change": bool((steps < 0).all()),
        "the step's interval includes zero under the bend and the curve and under no other "
        "trend": sorted(open_steps.form) == ["bend", "curve"],
        "the weighted step's interval lies below zero": float(weighted.level_high) < 0,
        "the weighted 17-month interval includes no change": float(weighted.mean_low)
        < 0
        < float(weighted.mean_high),
        "under the drop in level the fall lasts": float(shift.mean_high) < 0
        and float(shift.end_change) < 0,
        "under the bend it wears off within the window": float(bend.end_change) > 0
        and math.isfinite(float(bend.months_to_zero))
        and float(bend.months_to_zero) < post_months,
        # How the earlier months fit: the best two forms drop in the same month and are within
        # two points; the best declines faster after its drop; the bend steepens the decline;
        # the straight line alone is far behind.
        "the best two forms are a drop in level, with and without a change of slope": (
            best.form == "shift_bend" and second.form == "shift"
        ),
        "the best two forms drop in the same month": best.knot1 == second.knot1,
        "the second form is within two QAIC points": float(second.delta_qaic) < 2,
        "both best forms drop": float(best.level_shift) < 0 and float(second.level_shift) < 0,
        "after its drop the best form declines faster": float(best.slope_after)
        < float(best.slope_before)
        < 0,
        "the bend steepens the decline": float(bend.slope_after) < float(bend.slope_before) < 0,
        "the bend fits less well than the best two forms": float(bend.delta_qaic)
        > float(second.delta_qaic),
        "a form under which the fall wears off is within seven QAIC points": float(bend.delta_qaic)
        < 7,
        "the straight line is more than ten QAIC points behind and every other form less": float(
            straight.delta_qaic
        )
        > 10
        and bool((others.delta_qaic < 10).all()),
        # The monthly pattern: largest in the first two months under every projection, together
        # and each on its own, and a step followed by a rising slope in every model.
        "the fall is largest in the first two months under every projection": bool(
            (gaps["first"] < gaps["rest"]).all() and (gaps["first"] < 0).all()
        ),
        "each of the first two months lies below every projection, and below the later months": (
            bool((gaps[["month1", "month2"]].max(axis=1) < gaps["rest"]).all())
            and bool((gaps[["month1", "month2"]] < 0).all().all())
        ),
        "every model draws a return after the step": bool(
            (chosen.slope_change_annual.astype(float) > 0).all()
        ),
        "after the first two months deaths run close to the bend's projection": abs(
            float(gaps.loc["bend", "rest"])
        )
        < 0.02,
        "and below the drop in level's": float(gaps.loc["shift", "rest"]) < -0.05,
        "the drop in level projects a slower decline than the bend": float(shift.slope_after)
        > float(bend.slope_after),
        "no projection lies below the deaths of the later months": bool((gaps["rest"] <= 0).all()),
        "the July that fell further after its forecast is the one with the next largest step": (
            list(beyond.year) == [int(runner_up.year)]
        ),
        "the drop in level projects above the bend after the change": bool(
            (after.counterfactual_shift > after.counterfactual_bend).all()
        ),
        # The July placebos, fitted as the main estimate is.
        "the true July has the largest step of the July placebos": int(true_july["rank"]) == 1
        and float(true_july.level_change) < float(other_julys.level_change.min()),
        "that July came before the licence": int(runner_up.year) < it.date.year,
        # The heading and the text under the figure: the true July's 17-month fall is the second
        # largest; more than one other July each way has a change at least nine tenths as large, on
        # the log scale; and the other Julys whose intervals exclude zero are named, with the
        # direction of their changes.
        "the true July's 17-month fall is the second largest": int(true_july.mean_rank)
        == list(by_mean.year).index(it.date.year) + 1
        == 2,
        "other Julys were followed by 17-month falls and rises as large or nearly so": all(
            int((side >= 0.9 * abs(math.log1p(float(true_july.mean_change)))).sum()) >= 2
            for side in (
                -other_julys.mean_change.map(math.log1p),
                other_julys.mean_change.map(math.log1p),
            )
        ),
        "of the other Julys' steps, only the next largest has an interval that excludes zero": (
            list(clear_steps.year) == [int(runner_up.year)]
            and int(step_cal.n_excluding_zero) == len(clear_steps)
        ),
        "of the other Julys' 17-month averages, the intervals of the largest fall and of the two "
        "largest rises exclude zero, and no other": list(clear_falls.year)
        == [int(by_mean.year.iloc[0])]
        == [int(runner_up.year)]
        and len(clear_rises) == 2
        and set(clear_rises.year) == set(by_mean.year.iloc[-2:])
        and int(mean_cal.n_excluding_zero) == len(clear_means),
        "as many intervals are expected to exclude zero by chance for the step as for the "
        "average": float(step_cal.expected_excluding_zero)
        == float(mean_cal.expected_excluding_zero),
        "its step is at least seven tenths of the true July's": float(runner_up.level_change)
        <= 0.7 * float(true_july.level_change),
        "the July with the next largest step was followed by a larger 17-month fall": float(
            runner_up.mean_change
        )
        < float(true_july.mean_change),
        "that July is the only one with a larger 17-month fall": list(mean_ahead.year)
        == [int(runner_up.year)],
        "the forecasts put the same Julys ahead of the true one as the 17-month averages": sorted(
            int(year) for year in beyond.year
        )
        == sorted(int(year) for year in mean_ahead.year),
        "rank 1 of the July placebos falls short of conventional significance": 1
        / float(true_july.n_fits)
        > 0.05,
        "the calibrated step interval lies below zero": float(step_cal.calibrated_high) < 0,
        "the calibrated 17-month interval includes no change": float(mean_cal.calibrated_low)
        < 0
        < float(mean_cal.calibrated_high),
        "placebo windows a year apart share most of their months": 0
        < window_months / 2
        < shared_months
        and bool((july.year.sort_values().diff() == 1).any()),
        "the calibration describes the calendar-matched July": int(step_cal.year) == it.date.year
        and abs(float(step_cal.estimate) - float(true_july.level_change)) < 1e-9,
        "the straight line's 17-month intervals are far too narrow at the placebos": int(
            straight_mean_cal.n_excluding_zero
        )
        > 2 * float(straight_mean_cal.expected_excluding_zero)
        and float(straight_mean_cal.se_ratio) > 2,
        "the weighted step varies less from July to July than its errors imply, the average "
        "more": float(step_cal.se_ratio) < 1 < float(mean_cal.se_ratio),
        "the months after the change fell below their forecast": float(true_forecast.log_ratio) < 0,
        "the forecast ranks other Julys above the true one": len(beyond) >= 1,
        "the forecast rank is the proportional shortfall": int(true_forecast["rank"])
        == len(beyond) + 1,
        "the straight-line forecast rank is the proportional shortfall": int(
            true_straight_forecast["rank"]
        )
        == len(straight_beyond) + 1,
        # The attribution: deaths had already dropped by about as much in January 2004, and the
        # placebo at July 2004 counts that fall, or part of it, after that July, because its
        # trends cannot place a change in the months before that July in which the drop falls.
        "the earlier drops in level lie within the range of the steps at the change": bool(
            float(steps.min())
            <= min(float(best.level_shift), float(second.level_shift))
            <= max(float(best.level_shift), float(second.level_shift))
            <= float(steps.max())
        ),
        "the earlier drop falls in the year of the July with the next largest step": drop.year
        == int(runner_up.year),
        "and in the months before that July in which its trends cannot place a change": (
            runner_up_date - pd.DateOffset(months=edge_months) <= drop < runner_up_date
        ),
        # The technical notes.
        "no residuals show serial correlation": bool(
            (chosen.ljung_box_min_p.astype(float) > 0.05).all()
        ),
        "the window starts are every January from the first of the series": first_start
        == int(transitions.year.min())
        and list(starts.start_year) == list(range(first_start, last_start + 1)),
        "the last window start is the last that leaves room for every form of pre-trend": (
            start_room[last_start] and not start_room[last_start + 1]
        ),
        "every window start gives a step down": bool((starts.level_change < 0).all()),
        "the 17-month interval includes no change for every window start but the first": list(
            clear_starts.start_year
        )
        == [first_start],
        "under the first window start the 17-month interval lies below zero": float(
            earliest_start.mean_high
        )
        < 0,
        "the best fit from the first window start bends in the first month that window allows": (
            earliest_start.best_form in ("bend", "two_bends")
            and pd.Timestamp(earliest_start.best_knot1)
            == pd.Timestamp(year=first_start, month=1, day=1)
            + pd.DateOffset(months=policy.EDGE_MONTHS)
        ),
        "the twelve-month comparisons rank every July whose twenty-four months miss the pandemic": (
            [int(year) for year in ranked.year] == comparable
            and int(true_transition.n_ranked) == len(ranked)
        ),
        "the twelve-month fall is a large one but not the largest": bool(
            len(larger) >= 1 and (larger.year > it.date.year).all()
        ),
        "deaths fell across the July of the change": float(true_transition.twelve_month_ratio) < 0,
        "deaths peak in July or August in most years of the series": len(peaks) == len(transitions)
        and int(peaks.isin((7, 8)).sum()) > len(peaks) / 2,
        "the fitted window lies before the year DGT began to count 30-day deaths": it.post_end.year
        < counted_from,
        "the change falls inside the steep segment of the long-run count, and the fall across "
        "it is no larger than a year of that segment's decline": float(steep.annual_change) < 0
        and abs(math.expm1(float(true_transition.twelve_month_ratio)))
        < abs(float(steep.annual_change)) * 1.25,
        "the window ends before the second break": it.post_end < it.second_break,
    }
    failed = [claim for claim, holds in checks.items() if not holds]
    if failed:
        raise ValueError(f"policy page: the tables no longer support: {failed}")
    return SimpleNamespace(**locals())


def _pretrend_table(f: SimpleNamespace) -> str:
    """Table 1: the step and the 17-month change under each pre-trend, and weighted."""
    rows = pd.concat([f.chosen, f.weighted.to_frame().T], ignore_index=True)
    shown = pd.DataFrame(
        {
            "Trend before the change": rows.label,
            # A weight under one per cent keeps a decimal, so that it is not printed as zero.
            "Weight": [_fmt_pct(float(v), 1 if float(v) < 0.01 else 0) for v in rows.weight],
            f"Step at {f.break_month}": [_interval(r, "level") for _, r in rows.iterrows()],
            f"Average over the {f.post_months} months": [
                _interval(r, "mean") for _, r in rows.iterrows()
            ],
        }
    )
    return table(
        shown,
        f"Change in deaths at {f.break_month} and averaged over the {f.post_months} months from "
        "it, under each trend for the earlier months. In brackets, 95% intervals. The better a "
        f"trend fits the months before {f.break_month}, the higher its weight. The last row "
        "weights the trends, and its intervals also allow for not knowing which is right.",
    )


def page_policy(captions: dict[str, str]) -> str:
    f = _facts()
    it, best, second, bend, shift = f.it, f.best, f.second, f.bend, f.shift
    weighted, post_months = f.weighted, f.post_months
    true_july, runner_up = f.true_july, f.runner_up
    step_cal, mean_cal, true_forecast = f.step_cal, f.mean_cal, f.true_forecast
    notes_link = f'<a href="data.html#{NOTES}">technical notes</a>'
    steps = f.steps.abs()

    body = summary(
        f"Spain's points-based driving licence came into force on {f.licence_date}. Road deaths "
        f"fell around that date: the model finds a step down of {steps.min() * 100:.0f}% to "
        f"{steps.max() * 100:.0f}%, depending on the trend assumed for the earlier months "
        f"(weighted by how well each fits, {_signed_pct(float(weighted.level_change), 1)}, 95% "
        f"interval {_signed_pct(float(weighted.level_low), 1)} to "
        f"{_signed_pct(float(weighted.level_high), 1)}). Whether the fall lasted depends on that "
        f"trend: averaged over the {post_months} months to {_month(it.post_end)}, the change runs "
        f"from {_signed_pct(float(f.means.max()), 1)} to {_signed_pct(float(f.means.min()), 1)}, "
        f"weighted {_signed_pct(float(weighted.mean_change), 1)} (95% interval "
        f"{_signed_pct(float(weighted.mean_low), 1)} to "
        f"{_signed_pct(float(weighted.mean_high), 1)}). The series cannot show that the licence "
        "caused the fall."
    )

    body += (
        '<h2 id="estimate">A fall at the change; whether it lasted depends on the trend assumed '
        "before it</h2>"
        "<p>Deaths fell at the change. How they would have gone on without it is not known, so a "
        f"model of monthly deaths is fitted with {FORMS} trends for the earlier months, each "
        f"weighted by how well it fits them. Weighted, the step at {f.break_month} is "
        f"{_signed_pct(float(weighted.level_change), 1)} (95% interval "
        f"{_signed_pct(float(weighted.level_low), 1)} to "
        f"{_signed_pct(float(weighted.level_high), 1)}). Every trend gives a fall, of "
        f"{steps.min() * 100:.1f}% to {steps.max() * 100:.1f}%, but under "
        f"{_number_word(len(f.open_steps))} of the {FORMS}, a bend in {_month(bend.knot1)} and a "
        "curve, the 95% interval includes zero, that is, no change (the table below).</p>"
        f"<p>Whether the fall lasted is not clear. Averaged over the {post_months} months from "
        f"{f.break_month}, the change is {_signed_pct(float(weighted.mean_change), 1)} (95% "
        f"interval {_signed_pct(float(weighted.mean_low), 1)} to "
        f"{_signed_pct(float(weighted.mean_high), 1)}), and the trends disagree. If deaths "
        f"dropped in {_month(shift.knot1)} and then went on falling as slowly as before, by "
        f"{abs(float(shift.slope_after)) * 100:.1f}% a year, the model has them end the window, in "
        f"{_month(it.post_end)}, {abs(float(shift.end_change)) * 100:.1f}% below that path. If "
        f"instead their decline steepened in {_month(bend.knot1)}, to "
        f"{abs(float(bend.slope_after)) * 100:.1f}% a year, the model has them back on that path "
        f"by about {_month(f.back_on_path)} and {float(bend.end_change) * 100:.1f}% above it at "
        "the end.</p>"
    )
    body += _pretrend_table(f)
    body += (
        "<p>The model is fitted to monthly deaths within 30 days from "
        f"{_month(it.pre_start)} to {_month(it.post_end)}. It allows for the usual differences "
        f"between the calendar months, and for a step and a change of slope at {f.break_month}. "
        "Each bend or drop in the earlier trend is placed where it best fits the months before "
        f"{f.break_month} alone. The best two trends have deaths drop in {_month(best.knot1)}, by "
        f"{abs(float(best.level_shift)) * 100:.1f}% or "
        f"{abs(float(second.level_shift)) * 100:.1f}%; the bend in {_month(bend.knot1)} fits less "
        f"well but is not ruled out, and a straight line fits clearly worse ({notes_link}).</p>"
        "<p>The fall was largest in the first two months (Figure "
        f"{figure_ref('p1_points_series')}). Deaths in {f.first_months} together were "
        f"{_gap_range(f.gaps['first'])} below every projection, {_gap_range(f.gaps['month1'])} in "
        f"{f.month1} and {_gap_range(f.gaps['month2'])} in {f.month2}; from {f.rest_months} they "
        f"were between {abs(float(f.gaps['rest'].max())) * 100:.0f}% and "
        f"{abs(float(f.gaps['rest'].min())) * 100:.0f}% below, depending on the projection. The "
        "model can only draw a steady return after the step, as it has one change of slope.</p>"
    )
    body += figure(
        "p1_points_series",
        f"Line chart of observed monthly road deaths, {it.pre_start.year}–{it.post_end.year}, "
        f"with the model fitted over {_number_word(len(f.chosen))} trends for the earlier "
        "months and, from "
        f"{f.licence_date}, two projections without the change: "
        f"{f.projection['bend'][0].lower()}{f.projection['bend'][1:]} (dashed) and "
        f"{f.projection['shift'][0].lower()}{f.projection['shift'][1:]} (dotted). Deaths drop "
        "below both at the change; afterwards they run, on average, close to the dashed "
        "projection and below the dotted one.",
        captions,
    )

    body += (
        f'<h2 id="placebos">July {it.date.year} has the largest step of '
        f"{int(true_july.n_fits)} Julys, but not the largest {post_months}-month fall</h2>"
        "<p>Deaths usually peak in July or August, so a change placed at 1 July can pick up an "
        "ordinary summer movement. As a test, the same calculation was made at other Julys, when "
        f"no licence began: every one from {f.placebo_years[0]} to {f.placebo_years[-1]} whose "
        f"window, the {f.pre_months} months before it and the {post_months} from it, avoids "
        f"{f.break_month} and the pandemic. On windows of that length July {it.date.year} has the "
        f"largest step of the {int(true_july.n_fits)}, "
        f"{_signed_pct(float(true_july.level_change), 1)}, and July {int(runner_up.year)} the "
        f"next, {_signed_pct(float(runner_up.level_change), 1)} (Figure "
        f"{figure_ref('p2_july_placebos')}).</p>"
    )
    body += figure(
        "p2_july_placebos",
        f"Dot chart of the estimated step in monthly deaths at 1 July of each of "
        f"{int(true_july.n_fits)} years from {f.placebo_years[0]} to {f.placebo_years[-1]}, "
        f"with 95% intervals; the Julys of {_year_runs(f.left_out)} are left out because their "
        f"windows include {f.break_month}. July {it.date.year} has the largest fall, "
        f"{_signed_pct(float(true_july.level_change), 1)}, with July {int(runner_up.year)} "
        f"({_signed_pct(float(runner_up.level_change), 1)}) next. Of the other "
        f"{int(step_cal.n_placebos)} intervals, {int(step_cal.n_excluding_zero)} "
        f"exclude{'s' if int(step_cal.n_excluding_zero) == 1 else ''} zero.",
        captions,
    )
    body += (
        f"<p>Averaged over the {post_months} months, July {it.date.year} stands out less: falls "
        "and rises as large or nearly so follow other Julys. The largest falls follow "
        f"{_join([_july_change(row) for row in f.by_mean.iloc[:3].itertuples()])}, and the "
        "largest rises "
        f"{_join([_july_change(row) for row in f.by_mean.iloc[:-3:-1].itertuples()])}.</p>"
        f"<p>At the {int(step_cal.n_placebos)} other Julys the calculation's 95% intervals "
        f"exclude zero {_times(int(step_cal.n_excluding_zero))} for the step (July "
        f"{int(runner_up.year)}) and {_times(int(mean_cal.n_excluding_zero))} for the "
        f"{post_months}-month average: a fall after July {int(runner_up.year)} and rises after "
        f"{_join([f'July {int(year)}' for year in f.clear_rises.year])}. If nothing had changed "
        f"at those Julys, about {float(step_cal.expected_excluding_zero):.1f} would be expected "
        "for each.</p>"
        "<p>An interval set by the spread of the steps at the other Julys, a rough guide since "
        f"their windows overlap, puts the July {it.date.year} step at "
        f"{_signed_pct(float(step_cal.calibrated_low), 1)} to "
        f"{_signed_pct(float(step_cal.calibrated_high), 1)}, which excludes zero; the same "
        f"interval for the {post_months}-month average, "
        f"{_signed_pct(float(mean_cal.calibrated_low), 1)} to "
        f"{_signed_pct(float(mean_cal.calibrated_high), 1)}, includes zero. "
        f"Forecasts made from the {f.pre_months} months before each July agree with the "
        f"{post_months}-month averages: the months after "
        f"{f.break_month} fall {abs(math.expm1(float(true_forecast.log_ratio))) * 100:.1f}% "
        f"below their forecast, the {_ordinal(int(true_forecast['rank']))} largest shortfall of "
        f"{int(true_forecast.n_fits)}, after July "
        f"{_join([str(int(y)) for y in f.beyond.year])}.</p>"
    )

    body += (
        '<h2 id="attribution">The fall cannot be attributed to the licence</h2>'
        f"<p>Deaths had already fallen by about as much in {f.drop.year}, "
        f"{_number_word(it.date.year - f.drop.year)} years before the licence. The two "
        f"best-fitting trends place that fall in {_month(best.knot1)}, a drop of "
        f"{abs(float(best.level_shift)) * 100:.1f}% or "
        f"{abs(float(second.level_shift)) * 100:.1f}%. The estimate at July "
        f"{int(runner_up.year)} cannot place a change in the {f.edge_months} months before it, so "
        "it counts that fall, or part of it, as coming after July "
        f"{int(runner_up.year)}.</p>"
        "<p>With one national series and no comparison group, the fall cannot be separated from "
        f"anything else that changed in the summer of {it.date.year}. The window ends in "
        f"{_month(it.post_end)}, before the Penal Code reform that made driving far above the "
        f'speed limit or the alcohol limit a crime in itself (<a href="{policy.PENAL_REFORM_URL}">'
        f"{policy.PENAL_REFORM_CITATION}</a>) and before the recession that followed; over a "
        "longer window they cannot be separated from the licence. Every specification tried, and "
        f"the twelve-month comparisons, are in the {notes_link}.</p>"
    )
    body += limitation(
        f"In every month of the window, {_month(it.pre_start)} to {_month(it.post_end)}, DGT, "
        "Spain's traffic authority, estimated the deaths after the first 24 hours from the people "
        f"admitted to hospital; it has counted them only since {f.counted_from}."
    )
    body += downloads(
        [
            ("q8_points_series", "monthly deaths, the fitted model and its projections"),
            ("q8_points_fit", "the model's coefficients under each trend"),
            ("q8_points_pretrends", "the estimate under each trend for the earlier months"),
            ("q8_points_trend_choice", "how the trends fit the earlier months"),
            ("q8_points_calendar_placebo", "the same calculation at other Julys"),
            ("q8_points_calibration", "how the estimates at other Julys calibrate the intervals"),
            ("q8_points_forecast", "forecasts made before each July"),
            ("q8_points_transitions", "twelve months either side of each July"),
            ("q8_points_sensitivity", "every specification"),
            ("q8_points_window_starts", "windows opening in other years"),
        ],
        method=(f"data.html#{NOTES}", "the model, the other Julys and every specification"),
    )
    return render_page(
        "policy",
        f"The {it.date.year} points-based licence",
        f"Monthly road deaths in Spain from {it.pre_start.year} to {it.post_end.year}, before "
        f"and after the points-based driving licence came into force in {f.break_month}.",
        body,
    )


def technical_notes(captions: dict[str, str]) -> str:
    """The model, the pre-trends, the July placebos and every specification: one section for the
    methodology page."""
    del captions
    f = _facts()
    it, chosen, weighted, sensitivity = f.it, f.chosen, f.weighted, f.sensitivity
    best, second, bend, two_bends = f.best, f.second, f.bend, f.forms.loc["two_bends"]
    break_month, post_months, pre_months = f.break_month, f.post_months, f.pre_months
    true_july, step_cal, mean_cal = f.true_july, f.step_cal, f.mean_cal
    true_transition, extended = f.true_transition, f.extended
    licence = f'<a href="policy.html">{TITLES["policy"]}</a>'
    lag1 = chosen.residual_lag1.astype(float)
    dispersion = chosen.dispersion.astype(float)
    every, no_slope = sensitivity.loc["every_position"], sensitivity.loc["no_slope"]
    starts = f.other_starts

    body = (
        f'<h2 id="{NOTES}">{TITLES["policy"]}: model, pre-trends, placebos and '
        "specifications</h2>"
        f"<p>These notes support {licence}.</p>"
        "<p>The model is a Poisson regression of monthly deaths within 30 days from "
        f"{_month(it.pre_start)} to {_month(it.post_end)}, with a term for each calendar month, a "
        "trend for the earlier months (the pre-trend), and a step and a change of slope at "
        f"{break_month}. Intervals are quasi-Poisson: the Poisson variances are scaled by the "
        f"Pearson dispersion, {dispersion.min():.1f} to {dispersion.max():.1f} across the "
        "pre-trends, so the standard errors are scaled by its square root. They use the normal "
        f"quantile; Student's t on the fits' residual degrees of freedom ({f.fit_df} at the "
        f"fewest) would make them at most {_fmt_pct(f.t_wider)} wider. The Pearson "
        "residuals show no serial correlation under any pre-trend: the lag-one autocorrelation "
        f"lies between {_fmt_dec(lag1.min(), 2)} and "
        f"{'+' if lag1.max() > 0 else ''}{_fmt_dec(lag1.max(), 2)}, and Ljung–Box tests at lags "
        f"1 to {policy.LJUNG_BOX_LAGS} give p-values of "
        f"{_floor(float(chosen.ljung_box_min_p.min()))} or more. No allowance for "
        "autocorrelation is made. A Newey–West correction with 12 lags would be "
        f"biased towards intervals that are too narrow in a series of {int(weighted.n_months)} "
        "months. In simulated interrupted time series with a comparison group and "
        "autocorrelated errors, least-squares fits with Newey–West standard errors also found a "
        "change where there was none too often, and their intervals missed the true change too "
        f'often (<a href="{policy.LINDEN_2026_URL}">{policy.LINDEN_2026_CITATION}</a>). The '
        "intervals are checked against the July placebos instead: the same calculation made at "
        "other Julys, when no licence began. The spread of the placebo estimates also sets an "
        f'interval of its own (<a href="policy.html#placebos">{TITLES["policy"]}</a>).</p>'
        f"<p>The pre-trend takes one of {FORMS} forms: a straight line; a quadratic curve; one "
        f"bend, where the slope changes; two bends at least {policy.MIN_BEND_GAP} months apart; a "
        "one-off change of level; and a change of level with a bend in the same month, the form "
        "the model gives the change itself. A bend or change of level may fall in any month "
        f"from {_month(f.first_knot)} to {_month(f.last_knot)}, which leaves "
        f"{policy.EDGE_MONTHS} months on either side, and every position is fitted to the "
        f"{f.main_pre_months} months before {break_month} alone. Forms and positions are "
        "compared by QAIC, a measure of fit that penalises extra terms: the Poisson AIC with the "
        "log-likelihood divided by the Pearson dispersion of the best fit with most terms "
        f"({float(f.numbers['trend'].dispersion.iloc[0]):.2f}), each searched position counting "
        "as a parameter. The best position of each form is kept and the forms are weighted by "
        "exp(−ΔQAIC/2). The weighted estimate averages theirs on the log scale, and its interval "
        "adds the spread between them to their own variances (Burnham and Anderson's "
        "unconditional variance). Forms that fit the months before the change about as well can "
        "project very different paths after it. Gaussian-process regression widens its "
        "intervals where extrapolation makes such fits diverge ("
        f'<a href="{risk_trends.CHO_KIM_HAZLETT_2026_URL}">'
        f"{risk_trends.CHO_KIM_HAZLETT_2026_CITATION}</a>, "
        "with interrupted time series among their examples); for the choice of trend, the "
        f"weighted interval here allows only for the spread across the {FORMS} forms.</p>"
        "<p>The months before the change do not settle the choice of form. The best fit has deaths "
        f"drop {abs(float(best.level_shift)) * 100:.1f}% in {_month(best.knot1)} and then decline "
        f"{abs(float(best.slope_after)) * 100:.1f}% a year, against "
        f"{abs(float(best.slope_before)) * 100:.1f}% before. A drop of "
        f"{abs(float(second.level_shift)) * 100:.1f}% in the same month, on an unchanged decline "
        f"of {abs(float(second.slope_before)) * 100:.1f}% a year, is "
        f"{float(second.delta_qaic):.1f} QAIC points behind. Two bends, in "
        f"{_month(two_bends.knot1)} and {_month(two_bends.knot2)}, are "
        f"{float(two_bends.delta_qaic):.1f} points behind; a decline that steepens once, in "
        f"{_month(bend.knot1)}, from {abs(float(bend.slope_before)) * 100:.1f}% to "
        f"{abs(float(bend.slope_after)) * 100:.1f}% a year, {float(bend.delta_qaic):.1f}; the "
        f"curve {float(f.forms.loc['curve', 'delta_qaic']):.1f}; and the straight line "
        f"{float(f.straight.delta_qaic):.1f}, a clearly worse fit.</p>"
        f"<p>The window opens in {_month(it.pre_start)}, {f.main_pre_months} months before the "
        "change. That is a judgement, so the weighted estimate is also given with the window "
        f"opening in every January from {f.first_start}, where the series begins, to "
        f"{f.last_start}, the last that leaves room for two bends {policy.MIN_BEND_GAP} months "
        "apart: the step then runs from "
        f"{_signed_pct(float(f.starts.level_change.max()), 1)} to "
        f"{_signed_pct(float(f.starts.level_change.min()), 1)} and the {post_months}-month "
        f"average from {_signed_pct(float(f.starts.mean_change.max()), 1)} to "
        f"{_signed_pct(float(f.starts.mean_change.min()), 1)}. The interval of the average "
        f"includes zero for every start but January {f.first_start}, where the average is "
        f"{_interval(f.earliest_start, 'mean')} and the best fit puts a bend in "
        f"{_month(f.earliest_start.best_knot1)}, the first month that window allows for a change. "
        "Averaged instead over every position of every form, each form "
        f"given equal weight in advance, the {post_months}-month average is "
        f"{_interval(every, 'mean')}. A step without a change of slope, which cannot wear off, "
        f"gives {_interval(no_slope, 'level')}.</p>"
        f"<p>The July placebos fit {pre_months} months before and {post_months} after every July "
        f"from {f.placebo_years[0]} to {f.placebo_years[-1]} whose window avoids {break_month} "
        f"and the pandemic, the pre-trends chosen and weighted on each window's {pre_months} "
        f"earlier months. July {it.date.year}'s step ranks first of {int(true_july.n_fits)}, a "
        f"one-sided p-value of about {1 / float(true_july.n_fits):.2f}, the smallest this test "
        f"can give, and its {post_months}-month average "
        f"{_ordinal(int(true_july.mean_rank))}, behind July {int(f.runner_up.year)}'s. The "
        "placebo steps vary less than the procedure's standard errors imply "
        f"({float(step_cal.se_ratio):.1f} times as much), the {post_months}-month averages more "
        f"({float(mean_cal.se_ratio):.1f} times). Windows a year apart share "
        f"{f.shared_months} of their {f.window_months} months, so the placebos are not "
        "independent, and their spread, and the intervals set by it, are only a rough guide. "
        "Fitted with a straight line "
        f"instead, the step intervals exclude zero at {int(f.straight_step_cal.n_excluding_zero)} "
        f"of the {int(f.straight_step_cal.n_placebos)} placebos, but those of the "
        f"{post_months}-month average at {int(f.straight_mean_cal.n_excluding_zero)}: a straight "
        f"line projected {post_months} months ahead misses by more than its intervals allow.</p>"
        f"<p>Forecasting the {post_months} months after each July from the {pre_months} months "
        f"before it with the same weighted pre-trends, the months after {break_month} fall "
        f"{abs(math.expm1(float(f.true_forecast.log_ratio))) * 100:.1f}% below their forecast, "
        f"the {_ordinal(int(f.true_forecast['rank']))} largest shortfall of "
        f"{int(f.true_forecast.n_fits)}, after July "
        f"{_join([str(int(y)) for y in f.beyond.year])}; with a straight line, "
        f"{abs(math.expm1(float(f.true_straight_forecast.log_ratio))) * 100:.1f}%, the "
        f"{_ordinal(int(f.true_straight_forecast['rank']))}, after July "
        f"{_join([str(int(y)) for y in f.straight_beyond.year])}. Deaths in the twelve months "
        f"from July {it.date.year} were "
        f"{abs(math.expm1(float(true_transition.twelve_month_ratio))) * 100:.1f}% below the "
        f"twelve months before, the {_ordinal(int(true_transition['rank']))} largest fall of the "
        f"{int(true_transition.n_ranked)} Julys from {int(f.ranked.year.min())} to "
        f"{int(f.ranked.year.max())} whose twenty-four months avoid the pandemic; over "
        f"{int(f.steep.start)}–{int(f.steep.end)} deaths fell about "
        f"{_fmt_pct(abs(float(f.steep.annual_change)), 0)} a year anyway.</p>"
        f"<p>The window ends before the Penal Code reform of {_month(it.second_break)}. Extended "
        f"to {_month(it.long_post_end)} with a second step at the reform, the weighted step is "
        f"{_interval(extended, 'level')}. DGT estimated the deaths after the first 24 hours from "
        f"the people admitted to hospital until {f.counted_from - 1}, and every month of the "
        "fitted window rests on those estimates.</p>"
    )
    rows = [
        (_specification_label(variant, str(row.label)), row)
        for variant, row in sensitivity.iterrows()
    ]
    rows += [(f"Window from January {int(row.start_year)}", row) for _, row in starts.iterrows()]
    shown = pd.DataFrame(
        {
            "Specification": [label for label, _ in rows],
            f"Step at {break_month}": [_interval(row, "level") for _, row in rows],
            f"Average over the {post_months} months": [_interval(row, "mean") for _, row in rows],
        }
    )
    body += table(
        shown,
        f"Change in deaths at {break_month} and averaged over the {post_months} months from "
        f"it under each specification, each weighted over the {FORMS} pre-trends, with 95% "
        "intervals that allow for not knowing which pre-trend is right.",
    )
    return body
