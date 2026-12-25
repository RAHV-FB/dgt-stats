"""Seasonal variation in road deaths: deaths by month, per day and per tonne of road fuel sold, and
the fall in deaths during the lockdown beside road fuel. How months are compared is a technical
note on the methodology page (``technical_notes``)."""

from __future__ import annotations

import calendar
import math
from types import SimpleNamespace

import pandas as pd

from dgt_stats import seasonality
from dgt_stats.risk_trends import DEATHS_30D_COUNTED_FROM
from dgt_stats.site.components import (
    ALL_PAGES,
    _fmt_pct,
    _join,
    _signed_pct,
    downloads,
    figure,
    figure_ref,
    read_table,
    render_page,
    summary,
)
from dgt_stats.site.numbers import _season_numbers

FUEL = "road_fuel_tonnes"
# The two other monthly measures of traffic set beside deaths on the index.
OTHER_TRAFFIC = ("petrol_tonnes", "toll_intensity")
# The measures that are daily averages rather than monthly totals.
DAILY = ("toll_intensity",)
MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
TITLES = dict(ALL_PAGES)
# The section of the methodology page that holds this page's technical notes.
NOTES = "seasons-method"
# A month whose p-value, adjusted for the twelve months compared, is at or above this no longer
# stands apart from the average month.
ALPHA = 0.05


def _month_run(months: list[int]) -> str:
    """'February to May' for consecutive months, otherwise 'March, May and June'."""
    if len(months) > 2 and months == list(range(months[0], months[-1] + 1)):
        return f"{MONTHS[months[0] - 1]} to {MONTHS[months[-1] - 1]}"
    return _join([MONTHS[m - 1] for m in months])


def _count_word(value: int) -> str:
    """A small count in words."""
    words = (
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
    )
    return words[value - 2] if 2 <= value <= 12 else str(value)


def _years(years: tuple[int, ...]) -> str:
    """Consecutive years as a range with an en dash, otherwise as a list in words."""
    years = tuple(sorted(years))
    if len(years) > 1 and years == tuple(range(years[0], years[-1] + 1)):
        return f"{years[0]}–{years[-1]}"
    return _join([str(year) for year in years])


def _p(value: float) -> str:
    """An adjusted p-value to three decimals: the page prints those nearest the threshold they are
    compared with, and two decimals could print one as the threshold itself."""
    return f"{value:.3f}"


def _either(items: list[str]) -> str:
    """'a', 'a or b', 'a, b or c'."""
    return _join(items).replace(" and ", " or ") if len(items) > 1 else _join(items)


def _interval(row: pd.Series) -> str:
    """A month effect's 95% interval, both ends unsigned: '1.06–1.18'."""
    return f"{float(row.low):.2f}–{float(row.high):.2f}"


def _times(value: float) -> str:
    return f"{float(value):.2f} times"


def _fall(value: float) -> str:
    return _fmt_pct(-value, 0)


def _baseline(row: pd.Series) -> str:
    """A lockdown baseline in words: the month of one year alone, or the range of its years."""
    first, last = int(row.baseline_first), int(row.baseline_last)
    month = MONTHS[int(row.month) - 1]
    return f"{month} {first} alone" if first == last else f"{first}–{last}"


def _facts() -> SimpleNamespace:
    """Every figure the page and its technical notes quote, read from the tables, with the checks
    that the sentences built on them still hold."""
    numbers = _season_numbers()
    effects, lockdown = numbers["effects"], numbers["lockdown"]
    profile = read_table("season_profile").set_index("month")
    windows = read_table("season_month_windows")
    baselines = read_table("season_lockdown_baselines")

    def effect(exposure: str, month: int) -> pd.Series:
        return effects.loc[(exposure, month)]

    exposures = sorted(set(effects.index.get_level_values("exposure")))
    if exposures != ["none", FUEL]:
        raise ValueError(f"seasons page: month effects under other exposures: {exposures}")
    july, august = effect("none", 7), effect("none", 8)
    july_fuel, august_fuel = effect(FUEL, 7), effect(FUEL, 8)
    above = [m for m in range(1, 13) if float(effect(FUEL, m).low) > 1]
    below = [m for m in range(1, 13) if float(effect(FUEL, m).high) < 1]
    others_above = [m for m in above if m not in (7, 8)]
    set_apart = sorted(above + below)
    # Per day, the months whose interval lies above the average month, and those below it.
    day_above = [m for m in range(1, 13) if float(effect("none", m).low) > 1]
    day_below = [m for m in range(1, 13) if float(effect("none", m).high) < 1]
    pooled = effect(FUEL, 1)
    first, last = int(pooled.first_year), int(pooled.last_year)
    left_out = sorted(
        set(range(first, last + 1)) - {int(year) for year in str(pooled.years).split()}
    )

    # Allowing for the twelve months compared (Holm's method), the months set apart per tonne of
    # fuel whose difference from the average month is no longer clear.
    unclear = [m for m in set_apart if float(effect(FUEL, m).p_holm) >= ALPHA]
    kept = [m for m in set_apart if m not in unclear]
    # The kept month closest to losing its place.
    closest = max(kept, key=lambda m: float(effect(FUEL, m).p_holm))
    pooled_years = [int(year) for year in str(pooled.years).split()]

    # The same model with each pooled year left out in turn, and over every year since 30-day
    # deaths were counted: the months whose interval then reaches 1, and the years that do it.
    def same_side(row) -> bool:
        return float(row.low) > 1 if int(row.month) in above else float(row.high) < 1

    published = windows[windows.window == "published"].set_index("month")
    dropped = windows[windows.left_out_year.notna()]
    fragile: dict[int, list[int]] = {}
    for row in dropped[dropped.month.isin(set_apart)].itertuples():
        if not same_side(row):
            fragile.setdefault(int(row.month), []).append(int(row.left_out_year))
    # The months that keep a clear difference over the pooled years and lose it, by the adjusted
    # p-value, in some of the refits that leave a year out: how many of those refits.
    n_refits = len(set(dropped.left_out_year))
    slips = {
        m: int((dropped[dropped.month == m].p_holm.astype(float) >= ALPHA).sum()) for m in kept
    }
    slips = {m: n for m, n in sorted(slips.items(), key=lambda item: -item[1]) if n}
    shift = max(
        abs(float(row.rate_ratio) - float(published.loc[int(row.month), "rate_ratio"]))
        for row in dropped.itertuples()
    )
    # The largest move, rounded up to a hundredth, so the bound the notes print holds.
    shift_bound = math.ceil(shift * 100) / 100
    # The same for the year of the fuel discount alone, whose sales moved with when fuel was bought.
    discount_year = seasonality.FUEL_DISCOUNT_YEAR
    discount = windows[windows.window == f"without_{discount_year}"].set_index("month")
    discount_shift = max(
        (
            abs(float(discount.loc[m, "rate_ratio"]) - float(published.loc[m, "rate_ratio"]))
            for m in discount.index
        ),
        default=0.0,
    )
    discount_bound = math.ceil(discount_shift * 100) / 100
    counted = windows[windows.window == f"from_{DEATHS_30D_COUNTED_FROM}"].set_index("month")
    counted_years = int(counted.n_years.iloc[0])

    lockdown_year = seasonality.LOCKDOWN_YEAR
    baseline = _years(seasonality.LOCKDOWN_BASELINE)
    april = lockdown.loc[seasonality.LOCKDOWN_MONTH]
    deaths_fall = float(april.deaths_change)
    fuel_fall = float(april.road_fuel_tonnes_change)
    per_tonne = float(april.deaths_per_road_fuel_tonnes_change)
    per_tonne_low = float(april.deaths_per_road_fuel_tonnes_change_low)
    per_tonne_high = float(april.deaths_per_road_fuel_tonnes_change_high)
    petrol_fall = float(april.petrol_tonnes_change)
    diesel_fall = float(april.diesel_tonnes_change)
    leap = lockdown[lockdown.days == 29]
    leap_month = int(leap.index[0]) if len(leap) else 0
    # The lengths of the same month in the baseline years, which the leap month is set against.
    leap_baseline_days = sorted(
        {calendar.monthrange(year, leap_month or 1)[1] for year in seasonality.LOCKDOWN_BASELINE}
    )
    central = baselines[baselines.published.astype(bool)]
    others = baselines[~baselines.published.astype(bool)]
    shortest = baselines.loc[baselines.n_years.idxmin()]
    longest = baselines.loc[baselines.n_years.idxmax()]
    per_tonne_changes = baselines.deaths_per_road_fuel_tonnes_change.astype(float)
    other_changes = others.deaths_per_road_fuel_tonnes_change.astype(float)

    def summer(month: int) -> dict[str, float]:
        return {c: float(profile.loc[month, c]) for c in profile.select_dtypes("number").columns}

    july_index, august_index = summer(7), summer(8)

    def ratio(month: int, series: str) -> float:
        """Deaths on the index against a traffic series on it: below 1, deaths fall short."""
        return float(profile.loc[month, "deaths_all"]) / float(profile.loc[month, series])

    def length(month: int) -> float:
        """The month's days against the average month's, over the pooled years."""
        return sum(
            calendar.monthrange(year, month)[1] / ((365 + calendar.isleap(year)) / 12)
            for year in pooled_years
        ) / len(pooled_years)

    def daily_ratio(month: int, series: str) -> float:
        """``ratio`` with deaths per day where the series is a daily average, as toll traffic
        is: the page reads the index as printed, and this checks the reading holds per day."""
        return ratio(month, series) / (length(month) if series in DAILY else 1)

    traffic = (FUEL, *OTHER_TRAFFIC)

    def robust(months: list[int], measure) -> tuple[list[int], list[int]]:
        """The months set apart per tonne of fuel that stay on the same side against every
        measure: those below it, and those above it."""
        return (
            [m for m in months if m in below and all(measure(m, s) < 1 for s in traffic)],
            [m for m in months if m in above and all(measure(m, s) > 1 for s in traffic)],
        )

    robust_below, robust_above = robust(set_apart, ratio)

    def reach(month: int) -> tuple[float, float]:
        """How far the month's 95% interval per tonne of fuel reaches below and above its ratio."""
        row = effect(FUEL, month)
        return 1 - float(row.low) / float(row.rate_ratio), float(row.high) / float(
            row.rate_ratio
        ) - 1

    def slight(measure, series: str) -> list[int]:
        """Of the months that stay on their side against every measure, those that do so against
        ``series`` by less than their own interval per tonne of fuel reaches on that side."""
        return [m for m in robust_below if measure(m, series) * (1 + reach(m)[1]) >= 1] + [
            m for m in robust_above if measure(m, series) * (1 - reach(m)[0]) <= 1
        ]

    slight_toll = slight(ratio, "toll_intensity")
    slight_gaps = [abs(ratio(m, "toll_intensity") - 1) for m in slight_toll]
    slight_reach = [end for m in slight_toll for end in reach(m)]

    def against(month: int, measure) -> list[str]:
        """The other measures of traffic that put a month set apart per tonne of fuel on the other
        side of the average month."""
        return [s for s in OTHER_TRAFFIC if (measure(month, s) > 1) != (month in above)]

    # The months set apart per tonne of fuel that do not keep their side against every measure,
    # which the heading of section 2 names, and the measures that disagree about each. The lead
    # names the summer months among them; section 2 sets out February and August, then the rest.
    disputed = [m for m in set_apart if m not in robust_below + robust_above]
    disagree = {m: against(m, ratio) for m in disputed}
    also_disputed = [m for m in disputed if m not in (2, 8)]

    def shown(month: int, series: str) -> int:
        """A month's value on the index as the page prints it."""
        return int(f"{float(profile.loc[month, series]):.0f}")

    february_gap, august_gap = 1 - ratio(2, FUEL), ratio(8, FUEL) - 1

    def model(exposure: str, month: int) -> float:
        """A month's ratio in the month model, with the average month at 100 as on the index."""
        return 100 * float(effect(exposure, month).rate_ratio)

    # The index of deaths averages monthly totals, which the length of the month moves and the
    # per-day model allows for: how far the two stand apart, in points of the index.
    index_gap = {
        m: abs(float(profile.loc[m, "deaths_all"]) - model("none", m)) for m in range(1, 13)
    }
    furthest = max(index_gap, key=index_gap.get)
    other_gaps = sorted({round(gap) for m, gap in index_gap.items() if m != furthest})
    # The page and the notes state each of these; stop if the tables stop supporting them.
    checks = {
        "July and August above the average month per tonne of fuel": 7 in above and 8 in above,
        "the summer excess smaller per tonne than per day": float(july_fuel.rate_ratio)
        < float(july.rate_ratio)
        and float(august_fuel.rate_ratio) < float(august.rate_ratio),
        "more road fuel is sold in July and August than in the average month": float(
            profile.loc[7, FUEL]
        )
        > 100
        and float(profile.loc[8, FUEL]) > 100,
        "months below the average month per tonne of fuel": bool(below),
        "road fuel sold falls from July to August while petrol rises": float(profile.loc[8, FUEL])
        < float(profile.loc[7, FUEL])
        and float(profile.loc[8, "petrol_tonnes"]) > float(profile.loc[7, "petrol_tonnes"]),
        "deaths above road fuel sold in July and August on the index": all(
            index["deaths_all"] > index[FUEL] for index in (july_index, august_index)
        ),
        "the pooled years leave out the lockdown year": lockdown_year in left_out,
        "deaths are highest in July and next in August, per day and on the index": sorted(
            range(1, 13), key=lambda m: -float(effect("none", m).rate_ratio)
        )[:2]
        == [7, 8]
        and list(profile.deaths_all.sort_values(ascending=False).index[:2]) == [7, 8],
        # The lead's summer peak names every month clear of the average month and above it.
        "per day the months whose intervals lie above the average month are July, August and "
        "September, as per tonne of fuel": day_above == above == [7, 8, 9],
        "road fuel sold peaks in July, petrol and toll traffic in August, toll traffic highest": (
            int(profile[FUEL].idxmax()) == 7
            and int(profile.petrol_tonnes.idxmax()) == 8
            and int(profile.toll_intensity.idxmax()) == 8
            and float(profile.loc[8, "toll_intensity"])
            > max(float(profile.loc[8, c]) for c in ("deaths_all", FUEL, "petrol_tonnes"))
        ),
        "deaths above toll traffic in neither summer month": all(
            float(profile.loc[m, "deaths_all"]) < float(profile.loc[m, "toll_intensity"])
            for m in (7, 8)
        ),
        # Section 2: February and August against the other two measures of traffic. Toll traffic
        # is a daily average and deaths a monthly total, so each reading of the printed index is
        # checked with deaths per day as well.
        "August's excess per tonne of fuel is gone against petrol sold": 8 in above
        and 0 < 1 - ratio(8, "petrol_tonnes") < august_gap / 4,
        "August's excess per tonne of fuel is a shortfall against toll traffic": 8 in above
        and ratio(8, "toll_intensity") < 1
        and daily_ratio(8, "toll_intensity") < 1,
        "February's shortfall per tonne: barely there against petrol, gone against toll": 2 in below
        and february_gap > 0
        and 0 < 1 - ratio(2, "petrol_tonnes") < february_gap / 4
        and ratio(2, "toll_intensity") > 1
        and daily_ratio(2, "toll_intensity") > 1,
        "some months set apart per tonne keep their side against every measure, also per day": (
            bool(robust_below)
            and bool(robust_above)
            and robust(set_apart, daily_ratio) == (robust_below, robust_above)
        ),
        "against toll traffic, and no other measure, May and September keep their side by less "
        "than their intervals per tonne reach, also per day": slight_toll
        == slight(daily_ratio, "toll_intensity")
        == [5, 9]
        and not slight(ratio, FUEL)
        and not slight(ratio, "petrol_tonnes")
        and max(slight_gaps) < min(slight_reach),
        "the index per tonne of fuel puts each month set apart on the model's side": all(
            (ratio(m, FUEL) > 1) == (m in above) for m in set_apart
        ),
        "another measure disagrees about each month that does not keep its side, also per day": all(
            disagree[m] and against(m, daily_ratio) == disagree[m] for m in disputed
        ),
        # The lead: of the summer months above the average month per tonne of fuel, the other two
        # measures disagree about August, and toll traffic alone about July.
        "the summer months the lead calls disputed are the months above the average month per "
        "tonne of fuel that do not keep their side": [m for m in above if m not in robust_above]
        == [7, 8],
        "petrol sold and toll traffic disagree about August, toll traffic alone about July": (
            disagree.get(8) == list(OTHER_TRAFFIC) and disagree.get(7) == ["toll_intensity"]
        ),
        # Section 2 after February and August: toll traffic alone disagrees about March, whose
        # shortfall per tonne it removes, and July, whose excess it turns into a shortfall.
        "toll traffic alone disagrees about March and July, and the printed index shows it": (
            also_disputed == [3, 7]
            and 3 in below
            and 7 in above
            and all(disagree[m] == ["toll_intensity"] for m in also_disputed)
            and shown(3, "deaths_all") > shown(3, "toll_intensity")
            and shown(7, "deaths_all") < shown(7, "toll_intensity")
        ),
        # The notes: the index of deaths against the per-day model, and the length of the month
        # as the reason they differ.
        "the index of deaths is furthest from the per-day model in February and 1 to 2 points off "
        "in the other months": furthest == 2 and other_gaps == [1, 2] and index_gap[2] > 5,
        "divided by the length of the month, the index of deaths is within 1 point of the per-day "
        "model": all(
            abs(float(profile.loc[m, "deaths_all"]) / length(m) - model("none", m)) < 1
            for m in range(1, 13)
        ),
        "per tonne of fuel the index and the model agree to within 1 point": all(
            abs(100 * ratio(m, FUEL) - model(FUEL, m)) < 1 for m in range(1, 13)
        ),
        # Section 1: the months compared, and the years pooled.
        "some of the shortfalls per tonne of fuel, and no excess, are unclear for the twelve "
        "comparisons": bool(unclear) and set(unclear) <= set(below),
        "no month set apart but those loses its side when a pooled year is left out": set(fragile)
        <= set(unclear),
        "the published window of the windows table is the month model's": all(
            abs(float(published.loc[m, "rate_ratio"]) - float(effect(FUEL, m).rate_ratio)) < 1e-9
            for m in range(1, 13)
        ),
        "pooling every year since 30-day deaths were counted sets the same months apart": [
            m for m in range(1, 13) if float(counted.loc[m, "low"]) > 1
        ]
        == above
        and [m for m in range(1, 13) if float(counted.loc[m, "high"]) < 1] == below,
        # Section 3: the lockdown.
        "deaths per tonne fell in the April lockdown, with no change in the interval": (
            per_tonne < 0 and per_tonne_low < 0 < per_tonne_high
        ),
        "every other baseline gives a fall per tonne, each interval including no change": bool(
            len(others)
        )
        and bool((per_tonne_changes < 0).all())
        and bool((baselines.deaths_per_road_fuel_tonnes_change_high.astype(float) > 0).all()),
        "the baselines table holds the published April": len(central) == 1
        and abs(float(central.deaths_per_road_fuel_tonnes_change.iloc[0]) - per_tonne) < 1e-9,
        "diesel fell less than road fuel, and road fuel less than petrol, in April": diesel_fall
        > fuel_fall
        > petrol_fall,
        "February of the lockdown year is the one month of the comparison with 29 days, against "
        "28 in every baseline year": list(leap.index) == [2] and leap_baseline_days == [28],
        "the year of the fuel discount is a pooled year, left out in its own refit": discount_year
        in seasonality.PROFILE_YEARS
        and len(discount) == 12,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"seasons page: the tables no longer support: {failed}")
    return SimpleNamespace(**locals())


def page_seasons(captions: dict[str, str]) -> str:
    f = _facts()
    above, below, others_above, effect = f.above, f.below, f.others_above, f.effect
    lockdown_year = f.lockdown_year
    fuel_link = '<a href="long-run.html#road-fuel">road fuel as a measure of traffic</a>'
    # The summer months of the lead, each against the average month: per day, then per tonne.
    peak, *later = above
    day = {m: float(effect("none", m).rate_ratio) for m in above}
    per_day = _join(
        [f"{MONTHS[peak - 1]} had {_times(day[peak])} the average month's deaths"]
        + [f"{MONTHS[m - 1]} {day[m]:.2f}" for m in later]
    )
    per_tonne = _join([f"{float(effect(FUEL, m).rate_ratio):.2f}" for m in above])

    body = summary(
        f"Over {f.first}–{f.last} without {_join([str(year) for year in f.left_out])}, Spain's "
        f"road deaths peaked in summer: per day, {per_day}. Per tonne of road fuel, the only "
        f"monthly stand-in for traffic covering all roads, they were {per_tonne}. Other traffic "
        "measures disagree about August, and toll-motorway traffic about July, so whether summer "
        f"is riskier per kilometre is unknown. In the April {lockdown_year} lockdown deaths fell "
        f"{_fall(f.deaths_fall)} against April {f.baseline} and fuel sold {_fall(f.fuel_fall)}, a "
        "difference the data cannot tell from chance."
    )

    body += (
        f'<h2 id="month-effects">Per tonne of fuel, {_month_run(above)} are above the average '
        f"month and {_month_run(below)} below it</h2>"
    )
    body += figure(
        "m2_month_effects",
        "Deaths in each month against the average month, per day and per tonne of road "
        f"fuel sold, with 95% intervals. Per day, {_month_run(f.day_above)} lie above the average "
        f"month and {_month_run(f.day_below)} below it; per tonne of fuel, {_month_run(above)} lie "
        f"above it and {_month_run(below)} below it.",
        captions,
    )
    body += (
        "<p>Each month is compared with the average month of the same year, so the long-run "
        "trend does not enter the pattern. Per tonne of road fuel, the 95% intervals for July "
        f"({_interval(f.july_fuel)}) and August ({_interval(f.august_fuel)}) lie above 1 (Figure "
        f"{figure_ref('m2_month_effects')}). "
        f"{_month_run(below)} lie between "
        f"{_times(min(float(effect(FUEL, m).rate_ratio) for m in below))} and "
        f"{_times(max(float(effect(FUEL, m).rate_ratio) for m in below))} the average month, "
        "with intervals below 1"
        + (
            f"; {_month_run(others_above)}, at "
            + _join([_times(effect(FUEL, m).rate_ratio) for m in others_above])
            + (", has an interval" if len(others_above) == 1 else ", have intervals")
            + " above 1"
            if others_above
            else ""
        )
        + ". The intervals of the other months include the average month.</p>"
    )
    # The shortfalls that the twelve comparisons leave unclear, one or several.
    one = len(f.unclear) == 1
    names = _join([MONTHS[m - 1] for m in f.unclear])
    no_longer_clear = (
        f"{names}'s shortfall is no longer clear, with an adjusted p-value of "
        if one
        else f"the shortfalls of {names} are no longer clear, with adjusted p-values of "
    ) + _join([_p(float(effect(FUEL, m).p_holm)) for m in f.unclear])
    # Whether their intervals also reach 1 when a pooled year is left out; no other month's does
    # (the checks).
    left_out = (
        "".join(
            f", and {MONTHS[month - 1]}'s interval includes 1 when "
            f"{_either([str(year) for year in years])} is left out of the pooled years"
            for month, years in sorted(f.fragile.items())
        )
        if f.fragile
        else f", though {'its interval stays' if one else 'their intervals stay'} below 1 "
        "whichever pooled year is left out"
    )
    # The months whose adjusted p-values, unlike their intervals, lose their place in a refit.
    slipped = (
        ", but "
        + _join(
            [
                f"{MONTHS[month - 1]}'s adjusted p-value passes {ALPHA} in {_count_word(n)} of the "
                f"{_count_word(f.n_refits)} refits"
                if position == 0
                else f"{MONTHS[month - 1]}'s in {_count_word(n)}"
                for position, (month, n) in enumerate(f.slips.items())
            ]
        )
        if f.slips
        else ""
    )
    body += (
        "<p>Each interval is for its month taken alone. Allowing for the twelve months compared "
        f"(Holm's method), {no_longer_clear}{left_out}. "
        f"The other {_count_word(len(f.kept))} months keep adjusted p-values below {ALPHA} over "
        f"the pooled years, {MONTHS[f.closest - 1]}'s the highest at "
        f"{_p(float(effect(FUEL, f.closest).p_holm))}. With any one of those years left out, the "
        f"intervals of all {_count_word(len(f.kept))} stay on their side of the average month"
        f"{slipped}.</p>"
    )

    body += (
        '<h2 id="traffic-measures">The measures of traffic disagree about '
        f"{_month_run(f.disputed)}, so the pattern per kilometre is unknown</h2>"
    )
    body += figure(
        "m1_season_profile",
        "Index of deaths, road fuel sold, petrol sold and toll-motorway traffic by month of the "
        "year, with the average month at 100. Deaths are highest in July and next in August. "
        "Road fuel sold peaks in July and falls in August, while petrol sold and toll-motorway "
        "traffic peak in August, the motorway traffic furthest above the average month.",
        captions,
    )

    def index(month: int, series: str) -> str:
        return str(f.shown(month, series))

    body += (
        "<p>No series counts the kilometres driven on all Spanish roads month by month, so road "
        f"fuel sold stands in for them ({fuel_link}). It peaks in July and falls in August, "
        "while petrol sold, which leaves out diesel vehicles, and traffic on the state toll "
        "motorways, a small part of the network, peak in August (Figure "
        f"{figure_ref('m1_season_profile')}).</p>"
        "<p>On an index with the average month at 100, deaths stand at "
        f"{index(8, 'deaths_all')} in the average August, road fuel sold at {index(8, FUEL)}, "
        f"petrol sold at {index(8, 'petrol_tonnes')} and toll-motorway traffic at "
        f"{index(8, 'toll_intensity')}, so August's excess per tonne of fuel is gone against "
        "petrol sold and becomes a shortfall against toll-motorway traffic. "
        "In the average February deaths "
        f"stand at {index(2, 'deaths_all')}, road fuel sold at {index(2, FUEL)}, petrol sold at "
        f"{index(2, 'petrol_tonnes')} and toll-motorway traffic at "
        f"{index(2, 'toll_intensity')}, so the shortfall February shows per tonne of fuel is "
        "barely there against petrol sold and gone against toll traffic.</p>"
        "<p>Toll-motorway traffic disagrees about March and July too, though petrol sold does "
        "not: in the average March "
        f"deaths stand at {index(3, 'deaths_all')} and toll-motorway traffic at "
        f"{index(3, 'toll_intensity')}, and in the average July at {index(7, 'deaths_all')} and "
        f"{index(7, 'toll_intensity')}, so against toll traffic March's shortfall per tonne of "
        "fuel is gone and July's excess becomes a shortfall.</p>"
        "<p>On this index, of the months set apart per tonne of fuel only "
        f"{_join([MONTHS[m - 1] for m in f.robust_below])}, below the average month, and "
        f"{_join([MONTHS[m - 1] for m in f.robust_above])}, above it, stay on the same side "
        "against all three measures. Against toll traffic "
        f"{_join([MONTHS[m - 1] for m in f.slight_toll])} do so by only "
        f"{_join([_fmt_pct(gap, 0) for gap in f.slight_gaps])}, less than the "
        f"{_fmt_pct(min(f.slight_reach), 0)} to {_fmt_pct(max(f.slight_reach), 0)} that their 95% "
        "intervals per tonne of fuel reach on either side. Which measure comes closest to the "
        "kilometres driven on all "
        "roads is unknown, and so is how much of the pattern per tonne of fuel would remain per "
        "kilometre.</p>"
    )

    body += (
        f'<h2 id="lockdown">In the April {lockdown_year} lockdown, deaths fell '
        f"{_fall(f.deaths_fall)}, but whether they fell per kilometre cannot be told</h2>"
    )
    body += figure(
        "m3_lockdown",
        f"Change in deaths and in road fuel sold per day in each month of {lockdown_year}, "
        f"against the same month of {f.baseline}. In April deaths fell {_fall(f.deaths_fall)} "
        f"and road fuel sold {_fall(f.fuel_fall)}.",
        captions,
    )
    body += (
        f"<p>April {lockdown_year} was the one full month under the strictest restrictions. "
        f"Against the average April of {f.baseline}, deaths fell {_fall(f.deaths_fall)} and road "
        f"fuel sold {_fall(f.fuel_fall)} (Figure {figure_ref('m3_lockdown')}), so deaths per "
        "tonne of road fuel fell "
        f"{_fall(f.per_tonne)} (95% interval {_signed_pct(f.per_tonne_low)} to "
        f"{_signed_pct(f.per_tonne_high)}): the data cannot tell this change from no change. "
        f"Against the other baselines that end in {int(f.shortest.baseline_last)}, from "
        f"{_baseline(f.shortest)} to {_baseline(f.longest)}, the fall per tonne ranges from "
        f"{_fall(f.other_changes.max())} to {_fall(f.other_changes.min())}, and each interval "
        "includes zero.</p>"
        f"<p>Diesel, the fuel of nearly all trucks, fell {_fall(f.diesel_fall)} against April "
        f"{f.baseline} and petrol {_fall(f.petrol_fall)}, so diesel made up more of the fuel still "
        "sold than in an ordinary April, a sign that freight held up better than private travel. "
        "A truck burns more fuel per kilometre than a car, so the more freight in the mix, the "
        "fewer kilometres a tonne of fuel stands for, and the change per tonne cannot be read as a "
        "change per kilometre.</p>"
    )

    body += downloads(
        [
            ("season_profile", "monthly indices"),
            (
                "season_month_effects",
                "each month against the average month, per day and per tonne of road fuel",
            ),
            (
                "season_month_windows",
                "each month per tonne of road fuel with other years pooled",
            ),
            ("season_lockdown", f"{lockdown_year} month by month"),
            (
                "season_lockdown_baselines",
                f"April {lockdown_year} against other baselines",
            ),
        ],
        method=(f"data.html#{NOTES}", "how months are compared, and the traffic series"),
    )
    return render_page(
        "seasons",
        "Seasonal variation in road deaths",
        f"Monthly road deaths in Spain from {f.first} to {f.last}, set beside sales of road fuel "
        f"and petrol and traffic on the toll motorways, with the {lockdown_year} lockdown "
        "treated separately.",
        body,
    )


def technical_notes(captions: dict[str, str]) -> str:
    """How months are compared and the traffic series: one section for the methodology page."""
    del captions
    f = _facts()
    seasons = f'<a href="seasons.html">{TITLES["seasons"]}</a>'
    windows = '<a href="tables/season_month_windows.csv">table of other years</a>'
    baselines = '<a href="tables/season_lockdown_baselines.csv">table of baselines</a>'
    leap = f.leap.iloc[0]
    leap_month = f"{MONTHS[int(leap.name) - 1]} {f.lockdown_year}"
    return (
        f'<h2 id="{NOTES}">{TITLES["seasons"]}: the month model and the traffic series</h2>'
        f"<p>These notes support {seasons}.</p>"
        "<p>Each month is compared with the average month of the same year, by a quasi-Poisson "
        "regression of monthly deaths on year and month, with the days in the month, or road "
        f"fuel sold, as the offset. It pools {_count_word(int(f.pooled.n_years))} years from "
        f"{f.first} to {f.last}, leaving out {_join([str(year) for year in f.left_out])}. "
        "The index in the figure of deaths and traffic by month averages each year's ratio to "
        "its mean month on monthly totals, so it does not allow for the length of the month as the "
        f"per-day model does: {MONTHS[f.furthest - 1]} stands at "
        f"{f.shown(f.furthest, 'deaths_all')} on the index and at "
        f"{f.model('none', f.furthest):.0f} in the model, and the other months differ by "
        f"{f.other_gaps[0]} to {f.other_gaps[-1]} points. Per tonne of fuel the two agree to "
        "within 1 point.</p>"
        "<p>The 95% intervals are for each month taken alone and use Student's t on the model's "
        f"{int(f.pooled.df_resid)} residual degrees of freedom. The table of month effects also "
        "gives each month's p-value, from the same distribution, and that p-value "
        "adjusted by Holm's method for the twelve months compared. Leaving each of the "
        f"{_count_word(int(f.pooled.n_years))} pooled years out in turn moves no month's ratio "
        f"per tonne by more than {f.shift_bound:.2f}. Starting in {f.first} is a choice: pooling "
        f"instead the {_count_word(f.counted_years)} years from {DEATHS_30D_COUNTED_FROM} to "
        f"{f.last} outside the pandemic (DGT has counted 30-day deaths, rather than estimating "
        f"them, since {DEATHS_30D_COUNTED_FROM}) sets the same months above and below the "
        f"average month. The {windows} gives every refit.</p>"
        "<p>Road fuel sold is the one series that divides deaths. It is fuel sold, not fuel "
        "burnt: monthly sales move with when fuel is bought, around price and tax changes such "
        f"as the fuel discount of {f.discount_year}, and this adds noise to single months. "
        f"Leaving {f.discount_year} out moves no month's ratio per tonne by more than "
        f"{f.discount_bound:.2f}. Petrol sold, which leaves out diesel vehicles, and traffic on "
        "the state toll motorways, a small part of the network, are shown beside deaths only.</p>"
        f"<p>The {f.lockdown_year} comparison is made per day: each month's deaths and fuel sold "
        f"are divided by its days, so that {leap_month}, with {int(leap.days)} days against "
        f"{_join([str(days) for days in f.leap_baseline_days])} in the baseline years, does not "
        "show its extra day as a rise. The 95% interval of the change in deaths per tonne allows "
        "for chance in the death counts, with the dispersion and the degrees of freedom of the "
        "month model per tonne of fuel, and takes fuel sold as fixed. It does not allow for any "
        "change in deaths per tonne "
        f"that {f.lockdown_year} would have seen without the lockdown; the {baselines}, which "
        f"sets April {f.lockdown_year} against every baseline from {_baseline(f.shortest)} to "
        f"{_baseline(f.longest)}, shows how far the choice of baseline moves the comparison. The "
        "changes in petrol and diesel sold describe the mix of the fuel and divide nothing.</p>"
    )
