"""The study's conclusions in one short document, ``docs/FINDINGS.md``.

For each research question the document gives the answer, the evidence, how strong it is and the
main limit. The numbers are formatted from the committed result tables with the helpers and
facts of the site's pages (``dgt_stats.site``), so the document and the site do not disagree on
them. The qualitative claims are tested against the tables first: if a table no longer supports
one, :func:`render` raises instead of writing it. Most are the pages' claims too, and reading a
page's facts runs that page's checks, so each section only names the checks it relies on, in a
comment, and lists in its own what no page checks. ``tests/test_findings_guards.py`` changes a
table against each of them and expects the section to stop. A claim that no check lists is not
tested. ``scripts/build_site.py`` writes the document after the pages, and a test holds the
committed file to the build.

Strength labels: *Strong* (counted, or an interval far from no effect, and robust to the checks
run), *Moderate* (clear on the central assumptions, open to a stated alternative), *Weak*
(suggestive), *Not established* (the data cannot tell).
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pandas as pd

from dgt_stats import io_traffic, validate
from dgt_stats.exposure_risk import national as national_rates
from dgt_stats.metrics import wilson
from dgt_stats.paths import PROJECT_ROOT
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
from dgt_stats.site.components import (
    SITE_URL,
    _fmt_int,
    _fmt_pct,
    _join,
    _pct_at_most,
    read_table,
)
from dgt_stats.site.numbers import per_km_ratio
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


def _years(table: pd.DataFrame) -> str:
    """The first and last year a table or a set of checks covers, joined by a dash."""
    return f"{int(table.year.min())}–{int(table.year.max())}"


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
    # The page's checks behind the other claims. The count: "deaths fell by about three quarters
    # from the first year to the count's last turning point", "each segment of the count's fall ends
    # where the next starts", "the steep segment is the steepest and the count fell in it", "the
    # count refitted alone rises without a clear trend", "outside the pandemic years no year since
    # the count's last turning point has had fewer deaths", "no change in deaths lies beyond an
    # ordinary year", "deaths rose as a count", "a real rise of the size printed would be found as
    # often as the page says".
    # Per tonne and its split: "deaths per tonne of fuel fell by about three quarters", "by injury
    # crashes most of the fall is severity", "by admissions all of the fall is frequency". After the
    # pandemic: "per fuel inside its range in the pandemic years and above the trend every year from
    # a later year to the last", "per fuel projected from the count's last turning point: smaller
    # gaps above the trend", "before the pandemic, ranges built this way held one year ahead and not
    # two", "the rebuilt per-fuel projections were at least as far off as the last two years in most
    # pre-pandemic readings", "each rebuilt per-fuel projection is read once at each of the last two
    # years' horizons", "per km inside and above trend in the last year". Admissions: "against
    # the base year, admissions rise beyond ordinary variation", "the admissions excess is just
    # beyond ordinary variation", "without personal mobility and other vehicles, admissions per
    # tonne rose within ordinary variation", "admissions had been falling, and against that trend
    # continued they are above it", "in at least one in twenty stretches". The limit: "kilometre
    # trend starts at the first comparable year".
    _require(
        "long run",
        {
            "the steep fall ended: the refitted last segment's interval lies wholly above the "
            "steepest segment's": float(alone.annual_change_low) > float(f.steep.high),
            "both steps in the recorded injury-crash series lie inside the split's years": int(
                f.split_first
            )
            <= int(f.step_year) - 1
            and int(f.urban_to) <= int(f.split_last)
            and float(f.step_all) > 0
            and float(f.urban_step) > 0,
            # Why the gaps to the per-fuel trend are set beside the rebuilt projections and not
            # read against a range.
            "the per-fuel projection's ranges missed most pre-pandemic readings at the last two "
            "years' horizons": f.backtest_misses > f.backtest_readings / 2,
        },
    )
    claims = [
        _claim(
            "Strong",
            "Deaths within 30 days fell by about three quarters, from an estimated "
            f"{_fmt_int(deaths.loc[first])} in {first} to {_fmt_int(deaths.loc[end])} in {end}, "
            f"fastest in {f.steep.start}–{end}: {_signed(f.steep.annual_change)} a year "
            f"({_signed(f.steep.low)} to {_signed(f.steep.high)}, turning points taken as known "
            "and years as independent). "
            f"Fitted alone, {f.flat.start}–{f.flat.end} gives {_signed(alone.annual_change)} a year "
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
            "A post-pandemic rise in risk. Deaths per tonne of fuel are "
            f"{_fmt_pct(f.fuel[fuel_years[0]].ratio - 1, 0)} and "
            f"{_fmt_pct(f.fuel[fuel_years[1]].ratio - 1, 0)} above the {f.fuel_start}–{f.fit_end} "
            f"trend in {fuel_years[0]} and {fuel_years[1]}, "
            f"{_fmt_pct(later[fuel_years[0]].ratio - 1, 0)} and "
            f"{_fmt_pct(later[fuel_years[1]].ratio - 1, 0)} above one from {f.plateau_start}; "
            f"{f.backtest_projections} projections rebuilt before {f.pandemic} were at least as far "
            f"off in {f.further} of {f.backtest_readings} readings "
            f"({long_run.WORDS[f.horizons[0]]} and {long_run.WORDS[f.horizons[1]]} years ahead, "
            f"{f.backtest_years_read} different years). Deaths per measured interurban km, partly "
            f"estimated in {f.km_last}, are {_fmt_pct(km.ratio - 1, 0)} above trend, within range.",
        ),
        _claim(
            "Weak",
            f"Hospital admissions per tonne of fuel in {last} are "
            f"{_fmt_pct(hosp_fuel.ratio_to_base - 1, 0)} above {f.base_year}, just beyond "
            "ordinary year-to-year variation ("
            f"{_signed(hosp_fuel.ratio_low_yty - 1)} to {_signed(hosp_fuel.ratio_high_yty - 1)}), "
            f"but not once the {long_run.WORDS[len(long_run.SINCE_ROWS)]} comparisons made are "
            "allowed for; without riders of personal mobility and “other” vehicles, "
            f"{_fmt_pct(f.without.ratio_to_base - 1, 1)} "
            f"({_signed(f.without.ratio_low_yty - 1)} to "
            f"{_signed(f.without.ratio_high_yty - 1)}), within it. The two are "
            f"{_fmt_pct(f.hosp_trend.ratio_to_trend - 1, 0)} and "
            f"{_fmt_pct(f.without_trend.ratio_to_trend - 1, 0)} above their falling "
            f"{int(f.hosp_trend.first_year)}–{int(f.hosp_trend.last_year)} trends continued; "
            f"of {far_years} trends of each fitted to earlier years, {far_all} and {far_without} "
            f"were at least as far off {long_run.WORDS[f.read_ahead]} years ahead. These "
            "police-recorded admissions, not DGT's hospital-coded serious injuries (MAIS3+), "
            "depend on how fully they are recorded.",
        ),
        _claim(
            "Not established",
            f"A change in deaths since {f.base_year}. The {_fmt_int(deaths.loc[last])} deaths of "
            f"{last} are {_fmt_pct(count_ratio.ratio_to_base - 1, 1)} above {f.base_year} "
            f"({_signed(count_ratio.ratio_low_yty - 1)} to {_signed(count_ratio.ratio_high_yty - 1)}"
            f"); a real rise of {_fmt_pct(f.detectable)} would be found {long_run.TIMES[long_run.POWER]}.",
        ),
    ]
    return _section(
        1,
        f"How have road deaths changed since {first}?",
        f"Deaths fell steeply to {end} and, outside the pandemic years, have not been lower since.",
        claims,
        f"neither fuel sold nor, from {f.km_first}, the measured interurban kilometres measure all "
        "travel.",
    )


# ----------------------------------------------------------------------------- 2. road classes
def _road_classes() -> list[str]:
    f = long_run._facts()
    ratios = f.road_years
    first, last = int(ratios.index.min()), int(ratios.index.max())
    # The page's check behind the note on the last year's kilometres, which the Ministry's edition
    # partly estimates as its latest: "the road-type comparison uses the last year of measured
    # kilometres".
    _require(
        "road classes",
        {
            "conventional roads have at least three times the deaths per km of motorways in every "
            "year": float(ratios.min()) >= 3,
            "the last year's interval excludes equal rates": float(f.road_low) > 1,
        },
    )
    claims = [
        _claim(
            "Strong",
            f"Per measured vehicle-kilometre, deaths on conventional interurban roads were "
            f"{_times(ratios.min(), 2)} to {_times(ratios.max(), 2)} times those on motorways and "
            f"dual carriageways in each year of {first}–{last}; in {f.road_year}, {_times(f.road_deaths, 2)} times "
            f"({_ci(f.road_low, f.road_high, 2)}, taking the kilometres as exact; those of "
            f"{f.road_year} are partly estimated).",
        ),
    ]
    return _section(
        2,
        "Which roads are deadliest per kilometre driven?",
        "Conventional roads, much more than motorways and dual carriageways (autovías).",
        claims,
        "urban streets and crossings, and roads of municipalities or other bodies, are left out.",
    )


# ----------------------------------------------------------------------------- seasons
def _seasons() -> list[str]:
    f = seasons._facts()
    july, august = f.july_fuel, f.august_fuel
    # Every claim of this section is one of the page's, whose checks stop the build first. The
    # answer, and the months of both rates: "per day the months whose intervals lie above the
    # average month are July, August and September, as per tonne of fuel". The lockdown: "deaths per
    # tonne fell in the April lockdown, with no change in the interval". The limit: "petrol sold and
    # toll traffic disagree about August, toll traffic alone about July", "another measure disagrees
    # about each month that does not keep its side, also per day".

    def ratios(*rows: pd.Series) -> str:
        """Months against the average month, each with its interval: '1.11 (1.06–1.17) and …'."""
        return _join([f"{_times(row.rate_ratio, 2)} ({_ci(row.low, row.high, 2)})" for row in rows])

    # The months above the average month, the same per day and per tonne of fuel.
    summer = _join([MONTHS[month - 1] for month in f.day_above])
    claims = [
        _claim(
            "Strong",
            f"Over {f.first}–{f.last} without {_join([str(year) for year in f.left_out])}, deaths "
            f"per day in {summer} were {ratios(f.july, f.august, f.effect('none', 9))} times the "
            "average month's.",
        ),
        _claim(
            "Moderate",
            f"Per tonne of fuel they were {ratios(july, august, f.effect(seasons.FUEL, 9))}.",
        ),
        _claim(
            "Not established",
            f"A fall in deaths per unit of traffic in the April {f.lockdown_year} lockdown. "
            f"Against the Aprils of {f.baseline}, deaths fell {_fmt_pct(-f.deaths_fall, 0)} and "
            f"road fuel sold {_fmt_pct(-f.fuel_fall, 0)}, deaths per tonne "
            f"{_fmt_pct(-f.per_tonne, 0)} ({_signed(f.per_tonne_low, 0)} to "
            f"{_signed(f.per_tonne_high, 0)}).",
        ),
    ]
    return _section(
        3,
        "When in the year are deaths highest?",
        f"In {summer}.",
        claims,
        "road fuel sold is not kilometres driven. Petrol sold disagrees with it about August, "
        "toll-motorway traffic about July and August, so whether summer is riskier per kilometre is "
        "unknown.",
    )


# ----------------------------------------------------------------------------- 3. policy
def _policy() -> list[str]:
    f = policy._facts()
    weighted, bend, shift, best, second = f.weighted, f.bend, f.shift, f.best, f.second
    july, runner_up = f.true_july, f.runner_up
    # The page's checks behind the other claims. The step: "every pre-trend gives a step down at
    # the change", "the step's interval includes zero under the bend and the curve and under no
    # other trend", "the weighted step's interval lies below zero", "the true July has the largest
    # step of the July placebos". Whether the fall lasted: "the weighted 17-month interval includes
    # no change", "under the drop in level the fall lasts", "under the bend it wears off within the
    # window". What caused it: "the best two forms are a drop in level, with and without a change
    # of slope", "the best two forms drop in the same month", "the earlier drops in level lie
    # within the range of the steps at the change", "the July with the next largest step was
    # followed by a larger 17-month fall", "the true July's 17-month fall is the second largest",
    # "the earlier drop falls in the year of the July with the
    # next largest step", "and in the months before that July in which its trends cannot place a
    # change".
    _require(
        "points licence",
        {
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
            f"{f.break_month} of {_signed(f.steps.max())} to {_signed(f.steps.min())} "
            f"({policy._number_word(len(f.open_steps))} of {policy.FORMS} intervals include zero); "
            f"weighted by how well each fits, {_signed(weighted.level_change)} "
            f"({_signed(weighted.level_low)} to {_signed(weighted.level_high)}). "
            f"Refitted on the {f.pre_months} months before and {months} after each "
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
            "that fall, or part of it, as coming after. Of those refits, July "
            f"{int(runner_up.year)}'s has the largest {months}-month fall, "
            f"{_signed(runner_up.mean_change)}, and July {f.it.date.year}'s the next, "
            f"{_signed(july.mean_change)}.",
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
    # Men against women: car drivers per car-licence holder (the pooled years, as on the drivers
    # page and in the driver risk tool), all motor-vehicle drivers for scale, and per km.
    killed_licence = f.adult.loc["deaths_per_million_licences"]
    motor = f.motor
    involved_sex, killed_sex = f.involved_sex, f.killed_sex
    # Every claim of this section is one of the page's, whose checks stop the build first. Once in
    # a crash: "a crash is far more often fatal for drivers aged 75 and over than for those aged
    # 45-64", "between drivers of the same sex, 65-74 and 75 and over die more often once involved
    # than 45-64", "drivers aged 65-74 and 75 and over die more often once involved than drivers
    # aged 45-64, and 75 and over most often". Men and women per licence holder: "men are higher
    # than women per licence holder and once involved in every age band and at equal age", "across
    # all motor-vehicle drivers the gaps between men and women per licence holder are wider than
    # among car drivers". Per kilometre by age: "drivers aged 18-29 are involved more often per km
    # than 45-64, clearly", "at 30-44 the sampling interval and every alternative lie above 1",
    # "the direction holds under every alternative at 18-29, above 45-64; at 30-44 and at 75 and
    # over every alternative lies above 1 but the range's lower end comes from a profile whose own
    # sampling interval takes it to 1", "for drivers aged 65-74 a difference from 45-64 is not
    # established", "for drivers aged 75 and over, conditional on the splits at 75". The surveys'
    # provinces: "the two surveys' provinces are among Spain's two or three provinces with the
    # lowest young licence holding relative to 45-64". Men and women per kilometre: "at every age
    # the range across the regional profiles includes 1", "men are killed more often per km under
    # every regional profile, and the sampling error of the profile that gives the lowest ratio
    # leaves it above 1".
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
            "but at each age the lowest alternative's own sampling interval reaches 1.",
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
        "is only suggested, as the lowest alternative's own sampling interval reaches 1.",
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
    # The one later year whose kilometres DGT estimated by the approach of the year compared, by
    # the page's check "DGT's first kilometre exercise is the year compared here; of the later
    # ones, the first followed the same approach and each one after it used another method".
    (later,) = f.later
    bike_later = f.bike_own.loc[later]
    per_vehicle = f.rates.fatal_involvement_per_100k_vehicles.map(_times)
    # The page's checks behind the other claims. Motorcycles: "motorcycles lead per kilometre,
    # clear of every other type's interval", "motorcycles are in fatal crashes far more often per
    # kilometre than cars in every year" (and so over the years together, whose ratio is the mean
    # of the years' weighted by the cars in fatal crashes), "the motorcycle's excess is mostly
    # frequency", "on the later year made by the same approach, motorcycles' ratio to cars cannot
    # be told from the year compared here's". Heavy trucks: "the heavy truck's excess is severity,
    # by a wide margin", "the heavy truck's fatal share against a car's is highest in the year
    # compared here and still a severity excess over the years", "most deaths in heavy-truck fatal
    # crashes are outside the truck". Per vehicle, and the answer: "buses and heavy trucks lead per
    # vehicle, and each ranks lower per kilometre". The limit: "on the kilometres of the exercises made by
    # another method, motorcycles' ratio to cars is lower than in the year compared here, and still
    # far above one".
    _require(
        "vehicles",
        {
            "motorcycles still lead by far on the kilometres of the one later year estimated by the "
            "same approach": float(bike_later.ratio_per_bn_km_low) > 5,
        },
    )
    claims = [
        _claim(
            "Strong",
            f"Per kilometre in {f.year}, motorcycles were in fatal crashes "
            f"{_times(f.bike_per_km)} times as often as cars ({_ci(bike.per_billion_km_low, bike.per_billion_km_high)} "
            f"against {_ci(car.per_billion_km_low, car.per_billion_km_high)} per billion km), "
            "mostly through more crashes; "
            f"{_times(bike_pooled)} over {years} on the same kilometres, "
            f"{_times(bike_later.ratio_per_bn_km)} in {later} on {later}'s (same approach, some "
            f"variables changed). In fatal crashes per 100,000 vehicles in {f.year}: buses "
            f"{per_vehicle['bus']}, heavy trucks {per_vehicle['heavy_truck']}, motorcycles "
            f"{per_vehicle['motorcycle']}, cars {per_vehicle['car']}.",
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
    return _section(
        6,
        "Which vehicles are in the most fatal crashes?",
        "Per kilometre, motorcycles; per vehicle on the road, buses and heavy trucks.",
        claims,
        "the kilometres are DGT's modelled estimates, valid for groups of vehicles; on those of "
        f"{_join([str(year) for year in f.other_years])}, made by another method, the "
        "motorcycles' ratio in those years is "
        f"{_join([_times(value) for value in f.bike_other_own])}. The intervals cover "
        "chance in the crash counts only, treating each vehicle as independent.",
    )


# ----------------------------------------------------------------------------- 6. factors
def _factors() -> list[str]:
    f = factors._facts()
    pooled = read_table("speed_severity_pooled").set_index("road_type")
    adjusted = pooled.loc["adjusted"]
    types = pooled.drop(index="adjusted")
    low, high = types.loc[types.rate_ratio.idxmin()], types.loc[types.rate_ratio.idxmax()]
    # Every claim of this section is one of the page's, whose checks stop the build first. Deaths
    # per crash: "every road type's ratio is above one", "the intervals lie above one on every road
    # type but dual carriageways, whose interval reaches below it", "dual carriageways carry the
    # smallest ratio", "urban streets carry the largest ratio and the lowest ordinary death rate",
    # "the adjusted ratio lies between the road-type ratios". The share with speed recorded:
    # "interurban speed was flat for some years until the turning year", "interurban speed fell by
    # a fifth or more over the two years after it", "recorded inappropriate speed fell on all
    # roads". The mix of crashes gives part of that last fall, as it is larger than the falls on
    # the two kinds of road, and they give the rest: "the all-roads fall is larger than the fall on
    # either kind of road", "interurban speed fell the year after and did not recover by the last
    # year", "about half of the urban speed fall came that year", "urban speed fell again after the
    # step", "more of the crashes were on urban streets at the end", "speed is rarely recorded on
    # urban streets", "most of the move of crashes towards urban streets came that year", "recorded
    # urban crashes rose by more than a tenth in the year after the first". The limit: "every ratio
    # would need speed recorded more often in fatal crashes", "the urban ratio would need at least
    # twice the recording difference of any other".
    claims = [
        _claim(
            "Moderate",
            f"Crashes in which the police recorded inappropriate speed had "
            f"{_times(adjusted.rate_ratio)} times the deaths per crash of other crashes on the "
            f"same kind of road ({_dash(adjusted.year)}; 95% interval {_ci(adjusted.ratio_low, adjusted.ratio_high)}), "
            f"from {_times(low.rate_ratio)} times on dual carriageways, not clearly above "
            f"one, to {_times(high.rate_ratio)} times on urban streets.",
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
            f"mostly in {f.step_to}, when the speed report's urban crashes rose "
            f"{_fmt_pct(f.urban_step, 0)}. "
            "A change in recording practice is not excluded, so the series is not read as a "
            "change in behaviour.",
        ),
    ]
    return _section(
        7,
        "How do speed and the other recorded factors relate to deaths?",
        "Crashes recorded with inappropriate speed are deadlier.",
        claims,
        "the factor is a police judgement, recorded more or less often by year and severity, so "
        "the association is open to recording bias: if speed made no difference, "
        f"recording it {float(f.needed_interurban.min()):.1f} to "
        f"{float(f.needed_interurban.max()):.1f} times as often in fatal crashes as in others "
        "would alone give the interurban ratios, and "
        f"{float(f.needed.loc['urban']):.1f} times the urban one. The report excludes Catalonia "
        f"and the Basque Country and ends in {f.last}; DGT's annual reports for later years count "
        "the crashes with speed recorded, but not the deaths in them.",
    )


# ----------------------------------------------------------------------------- 7. circumstances
def _circumstances() -> list[str]:
    f = severity._facts()
    place, street = f.conventional, f.head_on_street
    alternatives = f.other_conventional
    dark, rain = f.fatal.loc[("lighting", "dark, no lighting")], f.fatal.loc[("weather", "rain")]
    # The recorded conditions of light and weather, without their reference levels and the levels
    # that stand for a field left unread or unrecorded.
    conditions = f.fatal.loc[["lighting", "weather"]]
    against = conditions.index[conditions.is_reference.astype(bool)]
    conditions = conditions[
        ~conditions.is_reference.astype(bool) & ~conditions.is_nuisance.astype(bool)
    ]
    # The page's checks behind the other claims: "the two largest odds ratios are a head-on
    # collision and a pedestrian struck", "the two crash types and the place in the lead go with a
    # death far more strongly than any weather, road surface or light", "no other single term
    # outside zone and road type comes close", "every interurban road type goes with higher odds
    # than an urban street", "besides those two crash types, no single term outside zone and road
    # type has an interval that reaches as far from 1 as the conventional interurban contrast's
    # begins", "most crashes with a death are on interurban roads".
    _require(
        "circumstances",
        {
            "a conventional interurban road raises the odds in every other fit that keeps the "
            "outcome out of the predictors": float(alternatives.or_low.min()) > 1,
            "a head-on collision raises the odds on urban streets alone too": float(street.or_low)
            > 1,
            "the odds of light are taken against daylight's and those of weather against clear "
            "weather's": set(against) == {("lighting", "daylight"), ("weather", "clear")},
            "every light and weather condition's interval ends nearer 1 than those of the crash "
            "types and the road named begin": max(
                float(conditions.or_high.max()), 1 / float(conditions.or_low.min())
            )
            < min(float(row.or_low) for row in (f.pedestrian_one, f.head_on, street, place)),
        },
    )
    claims = [
        _claim(
            "Moderate",
            f"In {f.first_year}–{f.last_year}, against a {f.reference_crash} of two vehicles, a "
            "pedestrian struck by one has "
            f"{_times(f.pedestrian_one.odds_ratio)} times the odds of a death "
            f"({_ci(f.pedestrian_one.or_low, f.pedestrian_one.or_high)}) and a head-on collision "
            f"{_times(f.head_on.odds_ratio)} ({_ci(f.head_on.or_low, f.head_on.or_high)}), "
            "averages weighted towards interurban roads "
            f"({_fmt_pct(f.interurban_share, 0)} of the crashes with a death); on urban streets "
            f"alone a head-on one {_times(street.odds_ratio)} "
            f"({_ci(street.or_low, street.or_high)}). A conventional interurban road has "
            f"{_times(place.odds_ratio)} times an urban street's odds "
            f"({_ci(place.or_low, place.or_high)}), and "
            f"{_times(alternatives.odds_ratio.min())} to {_times(alternatives.odds_ratio.max())} "
            "in the other fits without the outcome in the predictors. Unlit darkness has "
            f"{_times(dark.odds_ratio)} times daylight's ({_ci(dark.or_low, dark.or_high)}) "
            f"and rain {_times(rain.odds_ratio)} times clear weather's "
            f"({_ci(rain.or_low, rain.or_high)}).",
        ),
    ]
    # The page's checks behind the limit. What the records fill in by the outcome: "the Catalan
    # records give alignment unknown to almost every crash off urban streets without the outcome
    # and to a minority of those with it", "in rain the Catalan records code most crashes with
    # the outcome on a dry surface and almost all others on a wet one", "between 01:00 and 04:59
    # the Catalan records code crashes with the outcome in daylight several times as often as the
    # others", "Barcelona city's records give 'other crash type' to a far smaller share of the
    # crashes with a death or a hospital admission within 24 hours than of the others, as no other
    # place's do", "outside Catalonia the cells whose records fill a field in according to the
    # outcome, with enough crashes, are each one named city's urban streets in one year". What the
    # regressions leave unread there: "the not-read levels hold every Catalan crash and no other",
    # "the regressions leave crash type unread in Barcelona city's crashes and no others", "the
    # regressions leave unread exactly those cells' fields, every crash of each cell".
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
        "them there, nor the Catalan weather.",
    )


# ----------------------------------------------------------------------------- 8. Catalonia
def _catalonia() -> list[str]:
    c = regional._catalonia_facts()
    m = models._facts()
    pooled = m.pooled
    # Every claim of this section is one of the two pages', whose checks stop the build first. The
    # counts: "fatal counts equal DGT's 24-hour counts in every province-year", "crashes on
    # interurban roads are more often fatal than on urban streets", "crashes involving a heavy
    # vehicle are fatal more than twice as often as average", "head-on collisions are the most
    # often fatal type of crash, by a test against each other type". The model: "averaged over
    # every fitted crash, a heavy vehicle goes with about twice the estimate", "in every variant
    # and in both periods' refits a heavy vehicle goes with about twice the estimate, averaged over
    # every crash fitted", "the model's mean lies outside the recorded interval for the crashes
    # nearest the reference and the urban street, below it, and for no other row of the table",
    # "the model ranks crashes better than the table", "the model ranks crashes better than the
    # table that also splits by heavy vehicle, by less than it beats the two-way table", "on roads
    # through towns the crashes are too few to tell whether the model or the table ranks better",
    # "within a kind of road the model ranks crashes better than the table that also splits by heavy
    # vehicle beyond chance on interurban roads alone".
    claims = [
        _claim(
            "Strong",
            f"Of {_fmt_int(c.overall.n)} crashes with a death or serious injury in Catalonia "
            f"({c.period}), {_fmt_pct(c.overall.events / c.overall.n)} were fatal, and in all "
            f"{len(c.dgt)} province-years of {c.overlap} the fatal ones equal DGT's crashes with a "
            "death within 24 hours. The fatal "
            f"share was {_fmt_pct(c.interurban.share)} on interurban roads and "
            f"{_fmt_pct(c.urban.share)} on urban streets, {_fmt_pct(c.heavy.share)} with a "
            f"heavy vehicle involved and {_fmt_pct(c.top_type.share)} in head-on collisions "
            f"({_fmt_pct(c.head_on_urban.share)} on urban streets).",
        ),
        _claim(
            "Moderate",
            "Averaged over the crashes, other recorded circumstances held equal, the model puts "
            f"the fatal share with a heavy vehicle involved at {_times(m.average_heavy.ratio)} "
            "times that without one "
            f"({_ci(m.average_heavy.ratio_low, m.average_heavy.ratio_high)}, coefficient "
            f"uncertainty only; {_times(m.average_refits.min())} to "
            f"{_times(m.average_refits.max())} times in its variants and refits on two periods). "
            "It puts interurban front-side collisions of two cars or vans between junctions too "
            f"low ({_fmt_pct(m.like_reference.model_mean)} against "
            f"{_fmt_pct(m.like_reference.fatal_share)} recorded). "
            f"Predicting each year of {_dash(m.span)} from earlier ones, it ranks fatal "
            "crashes better than a table by road and crash type "
            f"(ROC-AUC {_times(pooled.loc['model'].roc_auc, 2)} against "
            f"{_times(pooled.loc['road_x_crash_table'].roc_auc, 2)}) and, by less, than one also "
            "split by heavy vehicle "
            f"({_times(pooled.loc['road_x_crash_x_heavy_table'].roc_auc, 2)}), though not clearly "
            "on every kind of road.",
        ),
    ]
    # The limit, on the first of the two pages: "deaths after the first 24 hours are commoner after
    # urban and pedestrian crashes, so a 30-day count lowers the ratio of the interurban fatal
    # share to the urban-street one".
    return _section(
        9,
        "Which severe crashes in Catalonia were fatal?",
        "More often those on interurban roads, head-on collisions there and those with a heavy "
        "vehicle.",
        claims,
        "the model was tested only within Catalonia; no other source records all its inputs, and "
        "its 24-hour fatal crashes are, in DGT's records, "
        f"{_fmt_pct(m.late_street.share_fatal_within_24h, 0)} of the crashes with a death within "
        f"30 days on urban streets and {_fmt_pct(m.late_pedestrian.share_fatal_within_24h, 0)} "
        "of those in which a pedestrian was struck, against "
        f"{_fmt_pct(m.late_interurban.share_fatal_within_24h, 0)} on interurban roads.",
    )


# ----------------------------------------------------------------------------- 9. Barcelona
def _barcelona() -> list[str]:
    b = regional._barcelona_facts()
    # The answer compares each of three groups with everyone else in the crashes: the 95% interval
    # of the group's share lies above that of the others'.
    apart = []
    for dimension, level in (
        ("road user", "pedestrian"),
        ("road user", "motorcycle driver"),
        ("age band", "75+"),
    ):
        rows = b.people[b.people.dimension == dimension].set_index("level")
        others = rows.drop(index=level)
        _, others_high = wilson(int(others.events.sum()), int(others.n.sum()))
        apart.append(float(rows.ci_low[level]) > others_high)
    _require(
        "barcelona",
        {
            "pedestrians, motorcyclists and people aged 75 and over are each more often seriously "
            "hurt than everyone else in the crashes": all(apart)
        },
    )
    # Every claim of this section is one of the page's, whose checks stop the build first: "the
    # person shares leave out only people with no recorded outcome and natural deaths",
    # "pedestrians are more often seriously hurt than car drivers", "motorcyclists are more often
    # seriously hurt than car drivers", "pedestrians and motorcyclists are far more often seriously
    # hurt than car drivers", "people aged 75 and over are more often seriously hurt than any
    # younger age band".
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
            "Strong",
            f"People aged 75 and over had the highest share by age ({_fmt_pct(b.oldest.share)}, "
            f"{regional._interval(b.oldest.ci_low, b.oldest.ci_high)}).",
        ),
    ]
    return _section(
        10,
        f"Who is seriously hurt in Barcelona's crashes ({b.year})?",
        "More often pedestrians, motorcyclists and people aged 75 and over than others in a crash.",
        claims,
        "one year of the crashes the city police attended, as shares, not rates per trip or km.",
    )


# ----------------------------------------------------------------------------- 10. the data
def _data() -> list[str]:
    validation = read_table("validation")
    # The checks against totals and codes DGT publishes, apart from those that its yearbook series
    # adds up and its kilometre releases repeat one another; and those of the first whose two
    # figures differ, by less than the tolerance of their check.
    consistency = validation.check.isin(validate.CONSISTENCY_CHECKS)
    apart = validate.unequal_checks(validation)
    # The years in which the series' columns fall short of its totals. Their checks pass because
    # the shortfall is the cyclists its bicycle column leaves out, which the note counts.
    series = validation[validation.check == "series_road_users"]
    short = series[series.expected != series.actual]
    short_years = sorted({int(year) for year in short.year})
    _require(
        "data",
        {
            "every check passes": bool(validation.passed.all()),
            "only the checks with a tolerance hold figures that differ": set(apart.check)
            == set(validate.TOLERANCE_CHECKS),
            "the yearbook series falls short of its totals only by cyclists its bicycle column "
            "leaves out": bool(short.note.fillna("").str.contains(validate.LEFT_OUT_NOTE).all()),
            "the yearbook series falls short in every year from the first that it does": short_years
            == list(range(min(short_years, default=0), int(series.year.max()) + 1)),
        },
    )
    city = regional._barcelona_dgt_facts()
    claims = [
        _claim(
            "Strong",
            f"All {_fmt_int((~consistency).sum())} checks against totals and codes DGT publishes "
            f"({_years(validation[~consistency])}) pass, {_fmt_int(len(apart))} to within "
            f"{_pct_at_most(apart.relative_gap.max())} and the rest exactly, and so do all "
            f"{_fmt_int(consistency.sum())} ({_years(validation[consistency])}) that its yearbook "
            f"series adds up (but for some cyclists from {short_years[0]}) and its kilometre "
            "releases repeat one another. In "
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
        # What the study lacks, each with the words that make it true. It holds kilometres by the
        # vehicle's age, rates per kilometre in Barcelona on a survey's kilometres, and exact ages
        # over 65 in Madrid's survey.
        f"the [police coding]({SITE_URL}/data.html#coding-breaks) of circumstances is uneven "
        "across years and regions. The study lacks national kilometres by driver age, a measure "
        "of travel in the regional crash records and exact ages over 65 in the Barcelona survey.",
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
    yearbook = read_table("risk_annual_panel").year
    # The three sets of crash records, as the site's first sentence names them: DGT's national
    # ones first, and who DGT is.
    national = _years(read_table("dgt_audit_recodings"))
    catalonia = _years(read_table("cat_frequency"))
    barcelona = _year_label(read_table("bcn_person_severity_share"))
    lines = [
        "# Findings",
        "",
        f"This study covers road deaths and injuries in Spain from {int(yearbook.min())} to "
        f"{int(yearbook.max())}, police crash records for Spain ({national}, from DGT, Spain's "
        f"traffic authority), Catalonia ({catalonia}) and Barcelona ({barcelona}), and "
        "kilometres by driver age. Every result is descriptive or an association in recorded "
        f"data, not a causal effect. The evidence and checks are on the [site]({SITE_URL}/). "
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
    # CORES's terms: its source notice ends whatever is written with its data, here the results per
    # tonne of road fuel and, in part, the ranges of the ratios per kilometre by age.
    lines.append(f"Road-fuel statistics: {io_traffic.cores_notice()}.")
    return "\n".join(_wrap(line) for line in lines) + "\n"


def write(path: Path = DOCUMENT) -> Path:
    """Write the document to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(), encoding="utf-8")
    return path
