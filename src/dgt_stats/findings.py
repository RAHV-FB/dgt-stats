"""The study's conclusions in one short document, ``docs/FINDINGS.md``.

For each research question the document gives the answer, the evidence, how strong it is and the
main limit. The numbers are formatted from the committed result tables with the helpers and
facts of the site's pages (``dgt_stats.site``), so the document and the site do not disagree on
them. The qualitative claims that each section lists in its checks, and those its page's facts
check, are tested against the tables first: if a table no longer supports one, :func:`render`
raises instead of writing it. A claim that no check lists is not tested. ``scripts/build_site.py``
writes the document after the pages, and a test holds the committed file to the build.

Strength labels: *Strong* (counted, or an interval far from no effect, and robust to the checks
run), *Moderate* (clear on the central assumptions, open to a stated alternative), *Weak*
(suggestive), *Not established* (the data cannot tell).
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pandas as pd

from dgt_stats import validate
from dgt_stats.exposure_risk import national as national_rates
from dgt_stats.factors import PROVISIONAL_SPEED_YEAR
from dgt_stats.paths import PROJECT_ROOT
from dgt_stats.risk_trends import COVERAGE
from dgt_stats.site import (
    drivers,
    factors,
    long_run,
    models,
    policy,
    regional,
    seasons,
    severity,
    vehicles,
)
from dgt_stats.site.components import SITE_URL, _fmt_int, _fmt_pct, _join, read_table
from dgt_stats.site.numbers import ABOVE, per_km_ratio, side_of_one
from dgt_stats.site.regional_common import _year_label

DOCUMENT = PROJECT_ROOT / "docs" / "FINDINGS.md"
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September")


def _require(section: str, checks: dict[str, bool]) -> None:
    failed = [claim for claim, holds in checks.items() if not holds]
    if failed:
        raise ValueError(f"findings ({section}): the tables no longer support: {failed}")


def _times(value: float, decimals: int = 1) -> str:
    return f"{float(value):.{decimals}f}"


def _ci(low: float, high: float, decimals: int = 1) -> str:
    return f"{float(low):.{decimals}f}–{float(high):.{decimals}f}"


def _dash(text: object) -> str:
    return str(text).replace("-", "–")


def _signed(value: float, decimals: int = 1) -> str:
    return f"{value * 100:+.{decimals}f}%".replace("-", "−")


def _years(checks: pd.DataFrame) -> str:
    """The span of the years a set of checks covers: '2014–2025'."""
    return f"{int(checks.year.min())}–{int(checks.year.max())}"


def _month(value: object) -> str:
    """A month and its year in words."""
    return f"{pd.Timestamp(value):%B %Y}"


def _claim(strength: str, text: str) -> str:
    return f"- **{strength}.** {text}"


def _section(number: int, question: str, answer: str, claims: list[str], limit: str) -> list[str]:
    return [
        f"## {number}. {question}",
        "",
        answer,
        "",
        *claims,
        "",
        f"Main limit: {limit}",
        "",
    ]


# ----------------------------------------------------------------------------- 1. long run
def _long_run() -> list[str]:
    f = long_run._facts()
    deaths = f.panel.deaths_30d
    first, end, last = int(f.first), int(f.steep.end), int(f.last)
    fall = 1 - float(deaths.loc[end]) / float(deaths.loc[first])
    per_tonne_fall = 1 - float(f.per_fuel)
    crash_gain = 1 - float(f.frequency)
    count_ratio = f.deaths.loc["count"]
    fuel_years = list(f.recent)
    later = {int(year): row for year, row in zip(f.recent, f.fuel_later)}
    km = f.km_row
    alone, hosp_fuel = f.count_alone, f.hosp.loc["road_fuel"]
    # How many trends fitted to earlier stretches were at least as far off admissions per tonne,
    # all and without personal mobility and other vehicles, as far ahead as the last year.
    far_all, far_years = f.far_admissions["hospitalised_30d"]
    far_without, _ = f.far_admissions["hospitalised_without_pmv_other"]
    _require(
        "long run",
        {
            "the count's last segment refitted alone has no clear trend": float(
                alone.annual_change_low
            )
            < 0
            < float(alone.annual_change_high),
            "the steep fall ended: the refitted last segment's interval lies wholly above the "
            "steepest segment's": float(alone.annual_change_low) > float(f.steep.high),
            "deaths have not fallen since the end of the steep fall": float(deaths.loc[last])
            > float(deaths.loc[end])
            and float(alone.annual_change) > 0,
            "admissions per tonne of fuel are just beyond ordinary year-to-year variation, within "
            "it without personal mobility and other vehicles, and above their falling trend both "
            "with and without them, by gaps that trends fitted to earlier stretches matched as "
            "far ahead in at least one in twenty stretches": float(hosp_fuel.ratio_to_base) > 1
            and float(hosp_fuel.ratio_low_yty) > 1
            and 0.01 < float(hosp_fuel.p_value) < 0.05
            and float(f.without.ratio_to_base) > 1
            and float(f.without.ratio_low_yty) <= 1 <= float(f.without.ratio_high_yty)
            and float(f.hosp_trend.trend_annual_change) < 0
            and float(f.hosp_trend.ratio_to_trend) > 1
            and float(f.without_trend.ratio_to_trend) > 1
            and all(far >= (1 - COVERAGE) * years for far, years in f.far_admissions.values()),
            "deaths fell by about three quarters to the end of the steep fall": 0.7 < fall < 0.8,
            "the steepest fall is the fall to the last segment": int(f.steep.end)
            == int(f.flat.start),
            "the last segment has no clear trend": float(f.flat.low) < 0 < float(f.flat.high),
            "per tonne of fuel, deaths fell by more than half": per_tonne_fall > 0.5,
            "per injury crash, crashes per tonne and deaths per crash both fell": float(f.severity)
            < 1
            and float(f.frequency) < 1,
            "per admission the fall is all frequency": float(f.admitted) < float(f.per_fuel)
            and float(f.per_admission) > 1,
            "both steps in the recorded injury-crash series lie inside the split's years": int(
                f.split_first
            )
            <= int(f.step_year) - 1
            and int(f.urban_to) <= int(f.split_last)
            and float(f.step_all) > 0
            and float(f.urban_step) > 0,
            "per fuel is above the trend in the last two years, further ahead than ranges built "
            "this way held before the pandemic": all(
                float(f.fuel[year].ratio) > 1 and year - f.fit_end > f.held["road_fuel"]
                for year in fuel_years
            ),
            "a trend started at the last turning point leaves smaller gaps above it in each of the "
            "last two years": all(
                1 < float(later[year].ratio) < float(f.fuel[year].ratio) for year in fuel_years
            ),
            "the per-fuel projection's ranges missed most pre-pandemic years at the same horizons, "
            "and the rebuilt projections were at least as far off as the last two years in most "
            "of them": f.backtest_misses > f.backtest_years / 2
            and f.further > f.backtest_years / 2,
            "per measured km is inside its trend range": not bool(km.outside_interval),
            "the count in the last year is within an ordinary year's variation of 2019": float(
                count_ratio.ratio_low_yty
            )
            <= 1
            <= float(count_ratio.ratio_high_yty),
        },
    )
    claims = [
        _claim(
            "Strong",
            "Deaths within 30 days fell by about three quarters, from an estimated "
            f"{_fmt_int(deaths.loc[first])} in {first} to {_fmt_int(deaths.loc[end])} in {end}, "
            f"fastest in {f.steep.start}–{end}: {_signed(f.steep.annual_change)} a year "
            f"({_signed(f.steep.low)} to {_signed(f.steep.high)}, given the turning points). "
            f"That fall then ended: fitted alone, the {f.flat.start}–{f.flat.end} count "
            f"changes {_signed(alone.annual_change)} a year "
            f"({_signed(alone.annual_change_low)} to {_signed(alone.annual_change_high)}).",
        ),
        _claim(
            "Moderate",
            f"Deaths per tonne of road fuel sold fell by {_fmt_pct(per_tonne_fall, 0)} between "
            f"{f.split_first} and {f.split_last}.",
        ),
        _claim(
            "Not established",
            "How that fall divides between fewer crashes and less deadly ones. Recorded crashes "
            f"per tonne fell {_fmt_pct(crash_gain, 0)} and deaths per crash "
            f"{_fmt_pct(1 - float(f.severity), 0)}, but recorded crashes rose "
            f"{_fmt_pct(f.step_all, 0)} from {f.step_year - 1} to {f.step_year} and urban ones "
            f"{_fmt_pct(f.urban_step, 0)} over {f.urban_from}–{f.urban_to}; admissions to "
            f"hospital per tonne fell {_fmt_pct(1 - float(f.admitted), 0)} and deaths per "
            f"admission rose {_fmt_pct(float(f.per_admission) - 1, 0)}. Each split rests on how "
            "fully the lesser casualties are recorded.",
        ),
        _claim(
            "Not established",
            f"A post-pandemic rise in risk. Per tonne of fuel, {fuel_years[0]} and {fuel_years[1]} "
            f"are {_fmt_pct(f.fuel[fuel_years[0]].ratio - 1, 0)} and "
            f"{_fmt_pct(f.fuel[fuel_years[1]].ratio - 1, 0)} above the {f.fuel_start}–{f.fit_end} "
            f"trend and {_fmt_pct(later[fuel_years[0]].ratio - 1, 0)} and "
            f"{_fmt_pct(later[fuel_years[1]].ratio - 1, 0)} above one started in "
            f"{f.plateau_start}; projections rebuilt before {f.pandemic} were at least as far off "
            f"{long_run.WORDS[f.horizons[0]]} and {long_run.WORDS[f.horizons[1]]} years ahead in "
            f"{f.further} of {f.backtest_years} years. Deaths per measured interurban kilometre, "
            f"partly estimated in {f.km_last}, are {_fmt_pct(km.ratio - 1, 0)} above trend, "
            "inside its range.",
        ),
        _claim(
            "Weak",
            f"Hospital admissions per tonne of fuel in {last} are "
            f"{_fmt_pct(hosp_fuel.ratio_to_base - 1, 0)} above {f.base_year}, just beyond "
            "ordinary year-to-year variation ("
            f"{_signed(hosp_fuel.ratio_low_yty - 1)} to {_signed(hosp_fuel.ratio_high_yty - 1)}), "
            f"but not once the {long_run.WORDS[len(long_run.SINCE_ROWS)]} comparisons made are "
            "allowed for; without riders of personal mobility and other vehicles, "
            f"{_fmt_pct(f.without.ratio_to_base - 1, 1)} "
            f"({_signed(f.without.ratio_low_yty - 1)} to "
            f"{_signed(f.without.ratio_high_yty - 1)}), within it. The two are "
            f"{_fmt_pct(f.hosp_trend.ratio_to_trend - 1, 0)} and "
            f"{_fmt_pct(f.without_trend.ratio_to_trend - 1, 0)} above their falling "
            f"{int(f.hosp_trend.first_year)}–{int(f.hosp_trend.last_year)} trends continued; "
            f"trends fitted to {far_years} earlier stretches were at least as far off "
            f"{long_run.WORDS[f.read_ahead]} years ahead in {far_all} and {far_without}. These "
            "police-recorded admissions, not DGT's hospital-coded serious injuries (MAIS3+), "
            "depend on how fully they are recorded.",
        ),
        _claim(
            "Not established",
            f"A change in deaths since {f.base_year}. Deaths in {last} are "
            f"{_fmt_pct(count_ratio.ratio_to_base - 1, 1)} above {f.base_year} (95% interval of "
            "the change "
            f"{_signed(count_ratio.ratio_low_yty - 1)} to {_signed(count_ratio.ratio_high_yty - 1)}"
            f"); a real rise of {_fmt_pct(f.detectable)} would be found {long_run.TIMES[long_run.POWER]}.",
        ),
    ]
    return _section(
        1,
        f"How have road deaths changed since {first}?",
        f"Deaths fell steeply to {end} and have not fallen since. In {last}, "
        f"{_fmt_int(deaths.loc[last])} died.",
        claims,
        f"neither fuel sold nor, from {f.km_first}, the measured interurban kilometres measure all "
        "travel.",
    )


# ----------------------------------------------------------------------------- 2. road classes
def _road_classes() -> list[str]:
    f = long_run._facts()
    ratios = f.road_years
    first, last = int(ratios.index.min()), int(ratios.index.max())
    _require(
        "road classes",
        {
            "conventional roads have three to four times the deaths per km of motorways in "
            "every year": 3 <= float(ratios.min()) and float(ratios.max()) < 4.5,
            "the last year's interval excludes equal rates": float(f.road_low) > 1,
            "the last year is the Ministry edition's latest, whose kilometres are partly "
            "estimated": int(f.road_year) == int(f.km_last),
        },
    )
    claims = [
        _claim(
            "Strong",
            f"Per measured vehicle-kilometre, deaths on conventional interurban roads were "
            f"{_times(ratios.min(), 2)} to {_times(ratios.max(), 2)} times those on motorways and "
            f"autovías "
            f"in each year of {first}–{last}; in {f.road_year}, {_times(f.road_deaths, 2)} times "
            f"({_ci(f.road_low, f.road_high, 2)}, taking the kilometres as exact; those of "
            f"{f.road_year} are partly estimated).",
        ),
    ]
    return _section(
        2,
        "Which roads are deadliest per kilometre driven?",
        "Conventional roads, much more than motorways and autovías.",
        claims,
        "urban streets and municipal roads, whose kilometres are not measured, are not compared.",
    )


# ----------------------------------------------------------------------------- seasons
def _seasons() -> list[str]:
    f = seasons._facts()
    july, august = f.july_fuel, f.august_fuel
    profile = f.profile
    _require(
        "seasons",
        {
            "July to September deaths exceed the average month per tonne of fuel": f.above
            == [7, 8, 9],
            "the April fall per tonne of road fuel has an interval that includes no change": (
                f.per_tonne < 0 and f.per_tonne_low < 0 < f.per_tonne_high
            ),
            "diesel fell less than petrol in April": f.diesel_fall > f.petrol_fall,
            "petrol sold and toll traffic peak in August, where they put deaths below traffic and "
            "road fuel puts them above it": f.ratio(8, seasons.FUEL) > 1
            and all(
                int(profile[series].idxmax()) == 8
                and f.ratio(8, series) < 1
                and f.daily_ratio(8, series) < 1
                for series in seasons.OTHER_TRAFFIC
            ),
            "toll traffic alone of the other two measures puts July's deaths below traffic, where "
            "road fuel puts them above it": f.ratio(7, seasons.FUEL) > 1
            and f.against(7, f.ratio) == f.against(7, f.daily_ratio) == ["toll_intensity"],
        },
    )

    def ratio(row: pd.Series, of: str = "") -> str:
        """A month against the average month, with its interval: '1.11 times (1.06–1.17)'."""
        return f"{_times(row.rate_ratio, 2)}{of} ({_ci(row.low, row.high, 2)})"

    # The months above the average month are the same per day and per tonne of fuel (the page's
    # checks): July, August and September.
    claims = [
        _claim(
            "Strong",
            f"Over {f.first}–{f.last} without {_join([str(year) for year in f.left_out])}, "
            f"{MONTHS[6]} had "
            + ratio(f.july, " times the average month's deaths per day")
            + f", {MONTHS[7]} {ratio(f.august)} and {MONTHS[8]} {ratio(f.effect('none', 9))}.",
        ),
        _claim(
            "Moderate",
            "Per tonne of road fuel sold, the same months exceed the average: "
            f"{MONTHS[6]} {ratio(july, ' times')}, {MONTHS[7]} {ratio(august)} and "
            f"{MONTHS[8]} {ratio(f.effect(seasons.FUEL, 9))}.",
        ),
        _claim(
            "Not established",
            f"A fall in deaths per unit of traffic in the April {f.lockdown_year} lockdown. "
            f"Against the Aprils of {f.baseline}, deaths fell {_fmt_pct(-f.deaths_fall, 0)} and "
            f"road fuel sold {_fmt_pct(-f.fuel_fall, 0)}, deaths per tonne "
            f"{_fmt_pct(-f.per_tonne, 0)} ({_signed(f.per_tonne_low, 0)} to "
            f"{_signed(f.per_tonne_high, 0)}). Diesel, nearly all lorries' fuel, fell "
            f"{_fmt_pct(-f.diesel_fall, 0)} and petrol {_fmt_pct(-f.petrol_fall, 0)}, changing "
            "what a tonne stood for.",
        ),
    ]
    return _section(
        3,
        "When in the year are deaths highest?",
        f"In {_join([MONTHS[month - 1] for month in f.day_above])}.",
        claims,
        "road fuel sold, not kilometres driven, is the only monthly stand-in for traffic that "
        "covers all roads; petrol sold and toll-motorway traffic, peaking in August, disagree "
        "with it about August, and toll-motorway traffic about July, so whether summer is riskier "
        "per kilometre is unknown.",
    )


# ----------------------------------------------------------------------------- 3. policy
def _policy() -> list[str]:
    f = policy._facts()
    weighted, bend, shift, best, second = f.weighted, f.bend, f.shift, f.best, f.second
    july, runner_up = f.true_july, f.runner_up
    _require(
        "points licence",
        {
            "every pre-trend gives a step down at July 2006": bool((f.steps < 0).all()),
            "the weighted step's interval lies below zero": float(weighted.level_high) < 0,
            "the weighted 17-month change includes no change": float(weighted.mean_low)
            < 0
            < float(weighted.mean_high),
            "the drop in level gives a fall that lasts": float(shift.mean_high) < 0,
            "the bend gives one that wears off within the window": float(bend.end_change) > 0,
            "July 2006 has the largest step of the placebo Julys": int(july["rank"]) == 1,
            "the July with the next largest step was followed by a larger 17-month fall": float(
                runner_up.mean_change
            )
            < float(july.mean_change),
            "the earlier drops in level are about as large as the step": bool(
                float(f.steps.min()) <= float(best.level_shift) <= float(f.steps.max())
                and float(f.steps.min()) <= float(second.level_shift) <= float(f.steps.max())
            ),
            "the earlier drop falls in the months before the July with the next largest step in "
            "which that July's trends cannot place a change": f.drop.year == int(runner_up.year)
            and f.runner_up_date - pd.DateOffset(months=f.edge_months) <= f.drop < f.runner_up_date,
            # The Julys are refitted on a shorter window than the main estimate's, so their
            # figures for July 2006 are its own and are quoted as such.
            "the July refits use a shorter window than the main estimate": f.pre_months
            < f.main_pre_months,
        },
    )
    months = int(weighted.post_months)
    claims = [
        _claim(
            "Weak",
            f"Over {_month(f.it.pre_start)} to {_month(f.it.post_end)}, under every trend tried "
            "for the earlier months, the model puts a step at "
            f"{f.break_month} of {_signed(f.steps.max())} to {_signed(f.steps.min())}; weighted "
            f"by how well each trend fits those months, {_signed(weighted.level_change)} "
            f"({_signed(weighted.level_low)} to {_signed(weighted.level_high)}). "
            f"Refitted the same way on the {f.pre_months} months before and {months} after each "
            f"of {int(july.n_fits)} Julys of {f.placebo_years[0]}–{f.placebo_years[-1]}, July "
            f"{f.it.date.year} has the largest step, "
            f"{_signed(july.level_change)}, with July {int(runner_up.year)} next at "
            f"{_signed(runner_up.level_change)}.",
        ),
        _claim(
            "Not established",
            f"That the fall lasted. Averaged over the {months} months from {f.break_month} the "
            f"change runs from {_signed(f.means.max())} to {_signed(f.means.min())} across the "
            f"trends: a drop in level in {_month(shift.knot1)} gives a fall that lasts, "
            f"{_signed(shift.mean_change)} ({_signed(shift.mean_low)} to "
            f"{_signed(shift.mean_high)}), a bend in {_month(bend.knot1)} one that wears off by "
            f"about {_month(f.back_on_path)}, {_signed(bend.mean_change)} "
            f"({_signed(bend.mean_low)} to {_signed(bend.mean_high)}). Weighted, it is "
            f"{_signed(weighted.mean_change)} ({_signed(weighted.mean_low)} to "
            f"{_signed(weighted.mean_high)}).",
        ),
        _claim(
            "Not established",
            "That the licence caused the fall. The two best-fitting trends place a fall of about "
            f"as much in {_month(best.knot1)}, {_fmt_pct(-float(best.level_shift))} or "
            f"{_fmt_pct(-float(second.level_shift))}. The refit at July {int(runner_up.year)} "
            f"cannot place a change in the {f.edge_months} months before that July, so it counts "
            "that fall, or part of it, after it: in those refits, the "
            f"{months} months after July {int(runner_up.year)} fell further than those after "
            f"July {f.it.date.year} ({_signed(runner_up.mean_change)} against "
            f"{_signed(july.mean_change)}).",
        ),
    ]
    return _section(
        4,
        f"Did deaths fall when the {f.it.date.year} points licence began?",
        "They fell around its introduction; the series cannot show it caused the fall or "
        "whether it lasted.",
        claims,
        "one national monthly series, a long downward trend and no comparison group.",
    )


# ----------------------------------------------------------------------------- 4. drivers
def _drivers() -> list[str]:
    f = drivers._facts()
    numbers = f.numbers
    oldest = f.severity.loc["75+"]
    young = per_km_ratio(numbers, "18-29")
    middle = per_km_ratio(numbers, "30-44")
    ranges = numbers["involved_ranges"]
    older, oldest_km = f.older.loc["65-74"], f.older.loc["75+"]
    # Men against women: car drivers per car-licence holder (the pooled years, as on the drivers
    # page and in the driver risk tool), all motor-vehicle drivers for scale, and per km.
    killed_licence = f.adult.loc["deaths_per_million_licences"]
    motor = f.motor
    involved_sex, killed_sex, young_sex = f.involved_sex, f.killed_sex, f.young_sex
    _require(
        "drivers",
        {
            "drivers aged 75 and over die clearly more often once involved": float(
                oldest.killed_ratio_low
            )
            > 2,
            "and between drivers of the same sex": float(oldest.killed_ratio_same_sex_low) > 2,
            "drivers aged 75 and over have the highest ratio of deaths once involved": float(
                oldest.killed_ratio_to_45_64
            )
            == float(f.severity.killed_ratio_to_45_64.max()),
            "drivers aged 18-29 are involved clearly more often per km on every assumption": float(
                ranges.loc["18-29", "range_min"]
            )
            > 1,
            "drivers aged 30-44 are above 45-64 on every assumption, but the lowest alternative "
            "is within its own sampling error of 1": float(ranges.loc["30-44", "range_min"]) > 1
            and "30-44" in f.suggested,
            "both surveys' provinces are among Spain's lowest in young licence holding relative "
            "to 45-64, and per licence holder the 18-29 ratio is lower": int(
                f.source_provinces["rank"].max()
            )
            in drivers.LOWEST_PROVINCES
            and float(f.per_licence.involved_ratio)
            < float(f.central.loc["18-29", "involved_ratio"]),
            "the direction holds on every assumption at 18-29 only, and is only suggested at "
            "30-44 and 75 and over": f.robust == ["18-29"] and f.suggested == ["30-44", "75+"],
            "65-74: the sampling interval lies above 1, clear of Monte Carlo error, but the range "
            "includes 1": side_of_one(
                older.ratio_low, older.ratio_high, older.mc_se_low, older.mc_se_high
            )
            == ABOVE
            and float(ranges.loc["65-74", "range_min"])
            < 1
            < float(ranges.loc["65-74", "range_max"]),
            "75 and over, on the splits at 75: the sampling interval and the range lie above 1, "
            "the range's lower end under 1.5 and within its own profile's sampling error of 1": (
                side_of_one(
                    oldest_km.ratio_low,
                    oldest_km.ratio_high,
                    oldest_km.mc_se_low,
                    oldest_km.mc_se_high,
                )
                == ABOVE
                and 1 < float(ranges.loc["75+", "range_min"]) < 1.5
                and "75+" in f.suggested
                and f.oldest_end["reach"] < 1
            ),
            "male car drivers die clearly more often per car-licence holder, also at equal age": (
                float(killed_licence.low) > 1 and float(killed_licence.age_adjusted_low) > 1
            ),
            "across all motor-vehicle drivers the ratio is higher": float(motor.low)
            > float(killed_licence.high),
            "per km neither sex is shown to be involved more often": float(involved_sex.range_low)
            < 1
            < float(involved_sex.range_high),
            "per km no age group shows men involved more or less often than women on every "
            "regional profile": all(
                float(row.range_low) < 1 < float(row.range_high)
                for row in (young_sex, *f.middle_sex)
            ),
            "per km men are killed clearly more often on every regional profile, the lowest "
            "profile's own sampling error leaving it above 1": float(killed_sex.range_low) > 1
            and f.sex_reach > 1,
        },
    )
    claims = [
        _claim(
            "Strong",
            "Counted, not estimated: car drivers aged 75 and over in an injury crash died "
            f"{_times(oldest.killed_ratio_to_45_64)} times as often as those aged 45–64 in "
            f"{national_rates.YEAR} "
            f"({_ci(oldest.killed_ratio_low, oldest.killed_ratio_high)}), "
            f"{_times(oldest.killed_ratio_same_sex)} times "
            f"({_ci(oldest.killed_ratio_same_sex_low, oldest.killed_ratio_same_sex_high)}) between "
            "those of the same sex.",
        ),
        _claim(
            "Strong",
            f"Male car drivers were killed {_times(killed_licence.ratio)} times as often as "
            f"female ones per car-licence holder ({f.sex_years}; "
            f"{_ci(killed_licence.low, killed_licence.high)}), "
            f"{_times(killed_licence.ratio_age_adjusted)} times at equal age "
            f"({_ci(killed_licence.age_adjusted_low, killed_licence.age_adjusted_high)}). For all "
            "motor-vehicle drivers, motorcyclists included, the ratio per holder of a licence of "
            f"any class is {_times(motor.ratio)} ({_ci(motor.low, motor.high)}).",
        ),
        _claim(
            "Moderate",
            f"Per kilometre in {national_rates.YEAR}, car drivers aged 18–29 were in injury "
            f"crashes {young['ratio']} times "
            f"as often as those aged 45–64 (sampling interval {young['interval']}; range "
            f"{young['range']}), more likely too high than too low: both surveys come from "
            f"{drivers.lowest_licence_provinces(f)} where young adults hold car licences least "
            f"often relative to 45–64. Men were killed {_times(killed_sex.ratio_men_to_women)} "
            "times as often as women per kilometre (range "
            f"{_ci(killed_sex.range_low, killed_sex.range_high)}).",
        ),
        _claim(
            "Weak",
            f"Per kilometre in {national_rates.YEAR}, car drivers aged 30–44 (about "
            f"{middle['ratio']} times; range "
            f"{middle['range']}) and 75 and over (range {per_km_ratio(numbers, '75+')['range']}, "
            "on an assumed split at 75) were above the 45–64 rate under every assumption tested, "
            "but at each age the lowest alternative is within its own sampling error of 1.",
        ),
        _claim(
            "Not established",
            "A difference per kilometre in how often car drivers aged 65–74 and 45–64 were in "
            f"injury crashes in {national_rates.YEAR} "
            f"({per_km_ratio(numbers, '65-74')['ratio']} times on the same split; "
            f"range across assumptions {per_km_ratio(numbers, '65-74')['range']}), or, at any "
            f"age, men and women ({_times(involved_sex.ratio_men_to_women, 2)} times at 18 and "
            f"over; range {_ci(involved_sex.range_low, involved_sex.range_high, 2)}).",
        ),
    ]
    return _section(
        5,
        "Which drivers are at higher risk?",
        "Older car drivers are likeliest to die once in a crash. Per kilometre, those aged "
        "18–29 are clearly in one more often than those aged 45–64; at 30–44 and 75 and over it "
        "is only suggested, the lowest alternative being within its own sampling error of 1.",
        claims,
        "results other than for all motor-vehicle drivers are of private-car drivers. No "
        "national source counts kilometres by driver age or sex, so per-kilometre results rest on "
        "regional surveys and on distance as exposure, for which time behind the wheel is an "
        f"alternative ({national_rates.GUILLEN_2026_CITATION}).",
    )


# ----------------------------------------------------------------------------- 5. vehicles
def _vehicles() -> list[str]:
    f = vehicles._facts()
    bike = f.intervals.loc[("fatal_involvement", "motorcycle")]
    car = f.intervals.loc[("fatal_involvement", "car")]
    bike_pooled = float(f.bike_fatal.loc[f.span, "ratio_per_bn_km"])
    fatal_shares = f.truck_fatal_shares
    years = f"{f.first_year}–{f.last_year}"
    # The one later year whose kilometres DGT estimated by the approach of the year compared.
    (later,) = f.later
    bike_later = f.bike_own.loc[later]
    _require(
        "vehicles",
        {
            "motorcycles lead per kilometre by far, in the year compared and over the years": (
                f.bike_per_km > 5 and bike_pooled > 5
            )
            and float(bike.per_billion_km_low) > float(car.per_billion_km_high),
            "on the kilometres of the one later year estimated by the same approach, motorcycles "
            "still lead by far, and the year cannot be told from the year compared": (
                float(bike_later.ratio_per_bn_km_low) > 5
                and float(bike_later.change_from_base_low)
                < 1
                < float(bike_later.change_from_base_high)
            ),
            "heavy trucks are in fewer injury crashes per km but more of them are fatal": (
                f.truck_crashes < 1 and f.truck_fatal_share > 2
            ),
            "the heavy truck's fatal share against a car's peaks in the year compared and stays "
            "high over the years": fatal_shares.drop(f.span).idxmax() == str(f.year)
            and float(fatal_shares[f.span]) > 2,
            "most deaths in heavy-truck fatal crashes are outside the truck": f.truck_occupants
            < 0.5,
        },
    )
    claims = [
        _claim(
            "Strong",
            f"Per kilometre in {f.year}, motorcycles were in fatal crashes "
            f"{_times(f.bike_per_km)} times as often as cars ({_ci(bike.per_billion_km_low, bike.per_billion_km_high)} "
            f"against {_ci(car.per_billion_km_low, car.per_billion_km_high)} per billion km), "
            "mostly because they are in more crashes; "
            f"{_times(bike_pooled)} over {years} on the same kilometres, "
            f"{_times(bike_later.ratio_per_bn_km)} in {later} on {later}'s (same approach, some "
            "variables changed).",
        ),
        _claim(
            "Moderate",
            f"In {f.year}, per kilometre, heavy trucks had {_times(f.truck_crashes, 2)} times "
            f"cars' injury crashes, but their fatal share was {_times(f.truck_fatal_share)} times "
            f"a car's, the highest of {years}, and {_times(fatal_shares[f.span])} times over "
            f"those years. Their occupants averaged {_times(f.truck_occupants, 2)} deaths per "
            "truck in a fatal crash, so most who died were outside it.",
        ),
    ]
    # The years whose kilometres DGT estimated by another method than the year compared.
    changed = f.bike_own[~f.bike_own.same_approach_as_base.astype(bool)]
    _require(
        "vehicles",
        {
            "on the kilometres DGT estimated by another method, motorcycles lead by less than in "
            "the year compared, and still by far": not changed.empty
            and 5 < float(changed.ratio_per_bn_km_low.min())
            and float(changed.ratio_per_bn_km.max()) < f.bike_per_km
        },
    )
    return _section(
        6,
        "Which vehicles are in the most fatal crashes?",
        "Per kilometre, motorcycles; per vehicle on the road, buses and heavy trucks.",
        claims,
        "the kilometres are DGT's modelled estimates, valid for groups of vehicles; on those of "
        f"{_join([str(year) for year in changed.index])}, made by another method, the "
        "motorcycles' ratio in those years is "
        f"{_join([_times(value) for value in changed.ratio_per_bn_km])}. The intervals cover "
        "chance in the crash counts only, treating each vehicle as independent.",
    )


# ----------------------------------------------------------------------------- 6. factors
def _factors() -> list[str]:
    f = factors._facts()
    pooled = read_table("speed_severity_pooled").set_index("road_type")
    adjusted = pooled.loc["adjusted"]
    types = pooled.drop(index="adjusted")
    low, high = types.loc[types.rate_ratio.idxmin()], types.loc[types.rate_ratio.idxmax()]
    _require(
        "factors",
        {
            "every road type has more deaths per crash where speed is recorded, clearly on all "
            "but dual carriageways, whose interval reaches below one": bool(
                (types.rate_ratio > 1).all()
                and (types.drop(index="dual_carriageway").ratio_low > 1).all()
                and float(types.loc["dual_carriageway", "ratio_low"]) <= 1
            ),
            "the lowest ratio is on dual carriageways and the highest on urban streets": (
                low.name == "dual_carriageway" and high.name == "urban"
            ),
            "the adjusted ratio lies between the road types'": float(low.rate_ratio)
            < float(adjusted.rate_ratio)
            < float(high.rate_ratio),
            "the interurban speed share is flat to 2020, then lower": f.flat_to == 2020
            and abs(f.inter_flat) < 0.05
            and f.inter_late_fall < -0.2,
            "the all-roads share fell, and by more than the same mix of crashes would give": (
                float(f.speed_all.share_last) < float(f.speed_all.share_first)
                and f.speed_all_fall > f.speed_same_mix_fall > 0
            ),
            "most of the move towards urban streets came in the step in recorded urban crashes": (
                f.mix_in_step > 0.5 and f.urban_step > 0.1
            ),
            "the urban ratio would need far more differential recording than the interurban": (
                float(f.needed.loc["urban"]) > 2 * float(f.needed_interurban.max())
            ),
        },
    )
    claims = [
        _claim(
            "Moderate",
            f"Crashes in which the police recorded inappropriate speed had "
            f"{_times(adjusted.rate_ratio)} times the deaths per crash of other crashes on the "
            f"same kind of road ({_dash(adjusted.year)}; 95% interval {_ci(adjusted.ratio_low, adjusted.ratio_high)}), "
            f"from {_times(low.rate_ratio)} times on dual carriageways (autovías), not clearly "
            f"above one, to {_times(high.rate_ratio)} times on urban streets.",
        ),
        _claim(
            "Weak",
            f"On interurban roads the share of crashes with inappropriate speed recorded was flat "
            f"to {f.flat_to} ({_fmt_pct(f.inter_series.loc[f.first])} in {f.first}, "
            f"{_fmt_pct(f.inter_series.loc[f.flat_to])} in {f.flat_to}) and fell to "
            f"{_fmt_pct(f.inter_series.loc[f.fall_to])} in {f.fall_to}. On all roads it fell "
            f"from {_fmt_pct(f.speed_all.share_first)} in {f.speed_all.first_year} to "
            f"{_fmt_pct(f.speed_all.share_last)} in {f.speed_all.last_year}, partly because the "
            "mix of recorded crashes moved towards urban streets, where speed is rarely recorded, "
            f"mostly in {f.step_to}, when recorded urban crashes rose {_fmt_pct(f.urban_step, 0)}. "
            "A change in recording practice is not excluded, so the series is not read as a "
            "change in behaviour.",
        ),
    ]
    return _section(
        7,
        "How do speed and the other recorded factors relate to deaths?",
        "Crashes recorded with inappropriate speed are deadlier.",
        claims,
        "the factor is a police judgement, recorded more or less often by year and place, so "
        "the association is open to recording bias: if speed made no difference, "
        f"recording it {float(f.needed_interurban.min()):.1f} to "
        f"{float(f.needed_interurban.max()):.1f} times as often in fatal crashes as in others "
        "would alone give the interurban ratios, and "
        f"{float(f.needed.loc['urban']):.1f} times the urban one. The report excludes Catalonia "
        f"and the Basque Country and ends in {f.last}, and is not extended with DGT's provisional "
        f"{PROVISIONAL_SPEED_YEAR} report on conventional roads, with many deaths' speed "
        "infraction pending.",
    )


# ----------------------------------------------------------------------------- 7. circumstances
def _circumstances() -> list[str]:
    f = severity._facts()
    place, street = f.conventional, f.head_on_street
    alternatives = f.other_conventional
    _require(
        "circumstances",
        {
            "a pedestrian struck raises the odds of a death clearly": float(f.pedestrian.or_low)
            > 1,
            "a head-on collision raises the odds of a death clearly": float(f.head_on.or_low) > 1,
            "a conventional interurban road raises the odds against urban streets clearly": float(
                place.or_low
            )
            > 1,
            "so does every other fit that keeps the outcome out of the predictors": float(
                alternatives.or_low.min()
            )
            > 1,
            "a head-on collision raises the odds on urban streets alone too": float(street.or_low)
            > 1,
        },
    )
    claims = [
        _claim(
            "Moderate",
            f"In {f.first_year}–{f.last_year}, against a {f.reference_crash}, a pedestrian struck "
            f"has {_times(f.pedestrian.odds_ratio)} times the odds of a death "
            f"({_ci(f.pedestrian.or_low, f.pedestrian.or_high)}) and a head-on collision "
            f"{_times(f.head_on.odds_ratio)} ({_ci(f.head_on.or_low, f.head_on.or_high)}), "
            "averages weighted towards interurban roads, which have "
            f"{_fmt_pct(f.interurban_share, 0)} of the crashes with a death; on urban streets "
            f"alone a head-on one has {_times(street.odds_ratio)} "
            f"({_ci(street.or_low, street.or_high)}). A conventional interurban road has "
            f"{_times(place.odds_ratio)} times an urban street's odds "
            f"({_ci(place.or_low, place.or_high)}), and "
            f"{_times(alternatives.odds_ratio.min())} to {_times(alternatives.odds_ratio.max())} "
            "in the other fits that keep the outcome out of the predictors.",
        ),
    ]
    return _section(
        8,
        "What goes with a death in Spain's injury crashes?",
        "The kind of crash and where it happens, much more than the weather or the light.",
        claims,
        "the records hold only injury crashes, so odds ratios are associations given a crash, and "
        "recording differs: the Catalan records fill in alignment, road surface and lighting by "
        "the outcome, Barcelona city's the "
        f"crash type and {severity._count(f.cells.city.nunique())} cities' street records "
        f"{severity._fields_or(f.cell_fields)} in a year or two; the regressions read none of "
        "these, nor the Catalan weather.",
    )


# ----------------------------------------------------------------------------- 8. Catalonia
def _catalonia() -> list[str]:
    c = regional._catalonia_facts()
    m = models._facts()
    heavy_ratio = m.heavy
    gap = m.gap
    through_model = float(m.zone["through_town"].roc_auc)
    through_table = float(m.zone_table["through_town"].roc_auc)
    pooled = m.pooled
    # The crash subtype with the highest fatal share, among subtypes with enough crashes to rank.
    subtypes = read_table("cat_fatal_share")
    subtypes = subtypes[(subtypes.dimension == "crash subtype") & ~subtypes.small_n.astype(bool)]
    top_subtype = subtypes.sort_values("share", ascending=False).iloc[0]
    _require(
        "Catalonia",
        {
            "head-on collisions have the highest fatal share of the crash subtypes": str(
                top_subtype.level
            )
            == "Col·lisió frontal",
            "the fatal share is higher with a heavy vehicle than on average": float(c.heavy.share)
            > float(c.overall.events) / float(c.overall.n),
            "the model's heavy-vehicle ratio is clearly above 1": float(heavy_ratio.ratio_low) > 1,
            "interurban roads have a higher fatal share than urban streets": float(
                c.interurban.share
            )
            > float(c.urban.share),
            "the Catalan fatal crashes equal DGT's in every province-year": c.equal_fatal_24h
            == len(c.dgt),
            "the model ranks better than the road-by-crash-type table": float(gap.high) < 0,
            "and, by less, better than the table that also splits by heavy vehicle": float(
                m.heavy_gap.high
            )
            < 0
            and float(m.heavy_gap.low) > float(gap.low),
            "averaged over the crashes, a heavy vehicle goes with about twice the fatal share": 1.7
            < float(m.average_heavy.ratio)
            < 2.3,
            "on roads through towns the model ranks no better than the table": through_model
            <= through_table,
        },
    )
    claims = [
        _claim(
            "Strong",
            f"Of {_fmt_int(c.overall.n)} crashes with a death or serious injury in Catalonia "
            f"({c.period}), {_fmt_pct(c.overall.events / c.overall.n)} were fatal, and in all "
            f"{len(c.dgt)} province-years of {c.overlap} the fatal ones equal DGT's crashes with a "
            "death within 24 hours. The fatal "
            f"share was {_fmt_pct(c.interurban.share)} on interurban roads and "
            f"{_fmt_pct(c.urban.share)} on urban streets, {_fmt_pct(c.heavy.share)} with a "
            f"heavy vehicle involved and {_fmt_pct(top_subtype.share)} in head-on collisions "
            "(the highest of any kind of crash).",
        ),
        _claim(
            "Moderate",
            "With the other recorded circumstances held equal, the model puts the fatal share "
            f"with a heavy vehicle involved at {_times(m.average_heavy.ratio)} times that without "
            f"one ({_ci(m.average_heavy.ratio_low, m.average_heavy.ratio_high)}), averaged over "
            "the recorded crashes; for a side collision on a regional road, at "
            f"{_times(heavy_ratio.ratio)} times that between two cars "
            f"({_ci(heavy_ratio.ratio_low, heavy_ratio.ratio_high)}), and at "
            f"{_times(m.heavy_refits.min())} to {_times(m.heavy_refits.max())} times in the "
            "model's variants and its refits on two periods. The intervals cover coefficient "
            "uncertainty only. "
            f"Predicting each year of {_dash(m.span)} from earlier ones, the model ranks fatal "
            "crashes better than a table by road and crash type "
            f"(ROC-AUC {_times(pooled.loc['model'].roc_auc, 2)} against "
            f"{_times(pooled.loc['road_x_crash_table'].roc_auc, 2)}) and, by less, than one also "
            "split by heavy vehicle "
            f"({_times(pooled.loc['road_x_crash_x_heavy_table'].roc_auc, 2)}), but not on roads "
            f"through towns ({_times(through_model, 2)} against {_times(through_table, 2)}).",
        ),
    ]
    return _section(
        9,
        "Which severe crashes in Catalonia were fatal?",
        "Those on interurban roads, involving heavy vehicles and in head-on collisions.",
        claims,
        "the model was tested only within Catalonia; its inputs are recorded in no other "
        "source, and its 24-hour fatal crashes are, in DGT's records, "
        f"{_fmt_pct(m.late_street.share_fatal_within_24h, 0)} of the crashes with a death within "
        f"30 days on urban streets and {_fmt_pct(m.late_pedestrian.share_fatal_within_24h, 0)} "
        "of those in which a pedestrian was struck, against "
        f"{_fmt_pct(m.late_interurban.share_fatal_within_24h, 0)} on interurban roads.",
    )


# ----------------------------------------------------------------------------- 9. Barcelona
def _barcelona() -> list[str]:
    b = regional._barcelona_facts()
    ages = b.ages[~b.ages.small_n.astype(bool)]
    _require(
        "Barcelona",
        {
            "pedestrians are far more often seriously hurt or killed than car drivers": float(
                b.pedestrian.ci_low
            )
            > float(b.car_driver.ci_high),
            "motorcyclists are far more often seriously hurt or killed than car drivers": float(
                b.motorcycle.ci_low
            )
            > float(b.car_driver.ci_high),
            "people aged 75 and over are the age group with the highest share": float(
                b.oldest.share
            )
            == float(ages.share.max()),
        },
    )
    claims = [
        _claim(
            "Strong",
            f"Of {_fmt_int(b.labelled)} people with a recorded outcome, "
            f"{_fmt_pct(b.severe_people / b.labelled)} were seriously injured or killed; "
            f"pedestrians ({_fmt_pct(b.pedestrian.share)}) and motorcyclists "
            f"({_fmt_pct(b.motorcycle.share)}) far more often than car drivers "
            f"({_fmt_int(b.car_driver.events)} of {_fmt_int(b.car_driver.n)}, "
            f"{_fmt_pct(b.car_driver.share, 2)}).",
        ),
        _claim(
            "Moderate",
            f"People aged 75 and over had the highest share by age ({_fmt_pct(b.oldest.share)}, "
            f"{regional._interval(b.oldest.ci_low, b.oldest.ci_high)}).",
        ),
    ]
    return _section(
        10,
        f"Who is seriously hurt in Barcelona's crashes ({b.year})?",
        "Pedestrians, motorcyclists and the oldest.",
        claims,
        "one year of the crashes the city police attended, as shares, not rates per trip or km.",
    )


# ----------------------------------------------------------------------------- 10. the data
def _data() -> list[str]:
    validation = read_table("validation")
    _require("data", {"every reconciliation check passes": bool(validation.passed.all())})
    # The reconciliation checks against DGT's published totals and its code lists (the codes of
    # each field, and each island code against the crash's province), apart from the checks of
    # DGT's files against one another (the series' road-user columns, the kilometre releases).
    consistency = validation.check.isin(validate.CONSISTENCY_CHECKS)
    city = regional._barcelona_dgt_facts()
    claims = [
        _claim(
            "Strong",
            f"All {_fmt_int((~consistency).sum())} checks against DGT's totals and codes pass, "
            f"and all {_fmt_int(consistency.sum())} between its files. The first cover "
            f"{_years(validation[~consistency])}, the second {_years(validation[consistency])}. In "
            f"Barcelona in {city.year} DGT's records hold "
            f"{_fmt_int(city.total.dgt_crashes_with_victim_24h)} crashes with a victim and the "
            f"city police's {_fmt_int(city.total.gu_crashes_with_victim)}, but "
            f"{_fmt_int(city.exception.dgt_crashes_with_victim_24h)} and "
            f"{_fmt_int(city.exception.gu_crashes_with_victim)} in {city.exception_month}.",
        ),
    ]
    return _section(
        11,
        "How far can the data be trusted?",
        "As counts, well; as measures of causes or of kilometres by age, only within the limits "
        "above.",
        claims,
        "the police records code circumstances unevenly across years and regions (the "
        f"[methodology]({SITE_URL}/data.html#coding-breaks) lists the coding breaks). The study "
        "would gain most from kilometres driven by age on a national basis, from a measure of "
        "exposure for the regional records and from exact age above 65 in the EMEF.",
    )


def _wrap(line: str) -> str:
    """A paragraph or list item wrapped at 100 columns; headings and blank lines as they are."""
    if not line or line.startswith("#"):
        return line
    indent = "  " if line.startswith("- ") else ""
    return textwrap.fill(
        line,
        width=100,
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    )


def render() -> str:
    """The document as text."""
    yearbook, catalonia = read_table("risk_annual_panel").year, read_table("cat_frequency").year
    barcelona = _year_label(read_table("bcn_person_severity_share"))
    lines = [
        "# Findings",
        "",
        f"This study covers road deaths and injuries in Spain from {int(yearbook.min())} to "
        f"{int(yearbook.max())}, police crash records for Catalonia ({int(catalonia.min())}–"
        f"{int(catalonia.max())}) and Barcelona ({barcelona}), and the kilometres driven by "
        "drivers of each age. Every result is descriptive or an association in recorded data, "
        f"not a causal effect. The pages with the full evidence are on the [site]({SITE_URL}/); "
        f"definitions, checks and technical notes are in the [methodology]({SITE_URL}/data.html). "
        "Strength: **Strong** is counted, or an interval far from no effect that survives the "
        "checks. **Moderate** is clear on the central assumptions, open to a stated alternative. "
        "**Weak** is suggestive. **Not established**: the data cannot tell. Unnamed bracketed "
        "ranges are 95% intervals.",
        "",
    ]
    for section in (
        _long_run,
        _road_classes,
        _seasons,
        _policy,
        _drivers,
        _vehicles,
        _factors,
        _circumstances,
        _catalonia,
        _barcelona,
        _data,
    ):
        lines += section()
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(_wrap(line) for line in lines) + "\n"


def write(path: Path = DOCUMENT) -> Path:
    """Write the document to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(), encoding="utf-8")
    return path
