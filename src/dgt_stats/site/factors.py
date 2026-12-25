"""Police-recorded inappropriate speed and its severity, and the other recorded crash factors,
compared only within runs of years without an abrupt jump in the series. How the speed report
and the crash records are combined, the model behind the adjusted ratio and the break rule are
technical notes on the methodology page (``technical_notes``). Every number is read from the
factor and speed tables, and many qualitative sentences are checked against them."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd

from dgt_stats import derive, factors
from dgt_stats.paths import MICRODATA_YEARS
from dgt_stats.site.components import (
    ALL_PAGES,
    DOCS_URL,
    SOURCE_REGISTER,
    _fmt_dec,
    _fmt_int,
    _fmt_pct,
    _join,
    _ratio_ci,
    _signed_pct,
    downloads,
    figure,
    figure_ref,
    read_table,
    render_page,
    summary,
    table,
)
from dgt_stats.site.numbers import _factor_numbers, _speed_numbers, _window

TITLES = dict(ALL_PAGES)
# The section of the methodology page that holds this page's technical notes.
NOTES = "factors-method"
WORDS = {3: "three", 4: "four"}
# A share is called flat, or said to level off, over years in which its highest value is less than
# this many times its lowest. The break rule marks a rise of 1.25 times in one year.
FLAT = 1.15


def _share(value: object, decimals: int = 1) -> str:
    return _fmt_pct(float(value), decimals)


def _years(span: object) -> str:
    """A table's period of years, with the en dash the pages print between them."""
    return str(span).replace("-", "–")


def _zone_series(row: pd.Series) -> str:
    """'the interurban illegal manoeuvres series', from a row of the year-to-year changes."""
    return f"the {row.zone} {str(row.factor).lower()} series"


def _trend(row: pd.Series) -> str:
    """A run's fitted change in share with its 95% interval, as signed percentages."""
    interval = f"{_signed_pct(float(row.trend_low))} to {_signed_pct(float(row.trend_high))}"
    return f"{_signed_pct(float(row.trend_change))} (95% interval {interval})"


def _facts() -> SimpleNamespace:
    """Every figure the page and its technical notes quote, with the checks that the sentences
    built on them still hold."""
    speed = _speed_numbers()
    pooled, all_roads = speed["pooled"], speed["all_roads"]
    adjusted = pooled.loc["adjusted"]
    last_speed = int(all_roads.index.max())
    latest = all_roads.loc[last_speed]
    yearly = speed["yearly"]
    by_type = yearly[yearly.totals_source == "microdata"]
    types_span = f"{int(by_type.year.min())}–{int(by_type.year.max())}"
    # The years in which the crash records reproduce the report's totals: every zone, crashes and
    # deaths, checked by ``validate.check_speed_report_scope``.
    scope = read_table("validation")
    scope = scope[scope.check == "speed_report_scope"]
    scope_years = sorted({int(year) for year in scope.year})
    reconciled = {
        int(year)
        for year, rows in scope.groupby("year")
        if rows.passed.astype(bool).all()
        and set(rows.unit)
        == {f"{zone}:{metric}" for zone in factors.ZONE_LABELS for metric in ("crashes", "deaths")}
    }
    crude, rate = float(adjusted.crude_ratio), float(adjusted.rate_ratio)
    adjusted_ci = f"{float(adjusted.ratio_low):.2f}–{float(adjusted.ratio_high):.2f}"
    where_share = 1 - math.log(rate) / math.log(crude)
    types = pooled.drop(index="adjusted")
    urban = pooled.loc["urban"]
    dual = pooled.loc["dual_carriageway"]
    # The road types whose interval lies above one, in Table 1's order.
    clear_types = [
        str(types.loc[key, "road_type_label"]).lower()
        for key in ("urban", "motorway", "other_interurban")
        if float(types.loc[key, "ratio_low"]) > 1
    ]
    # For scale: suppose speed made no difference, so that a crash on a road type carries a death
    # with the same chance d whether or not speed is recorded, and that police record speed k times
    # as often when someone died. With q the share of crashes with speed recorded, the ratio is
    # R = k(1 - q)/(1 + d(k - 1) - kq), about k when q and d are small; so each ratio would need
    # k = R(1 - d)/(1 - q + R(q - d)).
    crashes_all = types.speed_crashes + types.other_crashes
    recorded = types.speed_crashes / crashes_all
    death_rate = (types.speed_deaths + types.other_deaths) / crashes_all
    needed = (
        types.rate_ratio
        * (1 - death_rate)
        / (1 - recorded + types.rate_ratio * (recorded - death_rate))
    )
    needed_interurban = needed.drop(index="urban")
    # Speed crashes by hour and day of the week (the report's years together), and what the
    # report's urban roads hold.
    week = read_table("speed_time_of_week").set_index("zone")
    week_urban, week_inter = week.loc["urban"], week.loc["interurban"]
    parts = read_table("speed_urban_parts").set_index("code")
    through_town = parts.loc[2]
    urban_total = float(urban.speed_crashes + urban.other_crashes)
    urban_deaths_total = float(urban.speed_deaths + urban.other_deaths)
    # How the records' interurban road codes map to the report's road types (the report's
    # autovías are code 3; a conventional road with a dual carriageway, code 5, is not one), and
    # how the crash statistics explorer groups crashes, by road code alone.
    mapped = factors.report_road_type(
        pd.Series(["interurban"] * 4, dtype="string"), pd.Series([1, 2, 3, 5])
    ).tolist()
    explorer_dual = sorted(
        c for c, g in derive.ROAD_GROUP_BY_TYPE.items() if g == "dual_carriageway"
    )
    explorer_streets = sorted(
        c for c, g in derive.ROAD_GROUP_BY_TYPE.items() if g == "urban_street"
    )

    numbers = _factor_numbers()
    windows, changes = numbers["windows"], numbers["changes"]
    first, last = int(windows.first_year.min()), int(windows.last_year.max())
    alcohol_inter = _window(windows, "interurban", "Alcohol", last)
    alcohol_urban = _window(windows, "urban", "Alcohol", last)
    speed_all = _window(windows, "all", "Inappropriate speed", last)
    speed_inter = _window(windows, "interurban", "Inappropriate speed", last)
    speed_urban = _window(windows, "urban", "Inappropriate speed", last)
    urban_distraction = changes[
        (changes.zone == "urban") & (changes.factor == "Distraction or inattention") & changes.jump
    ]
    manoeuvres = _window(windows, "interurban", "Illegal manoeuvres", last)
    manoeuvres_urban = _window(windows, "urban", "Illegal manoeuvres", last)
    n_breaks = int(changes.is_break.sum())
    urban_alcohol_jump = changes[
        (changes.zone == "urban") & (changes.factor == "Alcohol") & changes.jump
    ]
    status = read_table("q9_infraction_shares")
    status = status[status.zone == "all"].set_index("year").share_unknown
    status_jump = int(status.diff().idxmax())
    rise, fall = urban_distraction.iloc[0], urban_distraction.iloc[-1]
    inter_distraction = changes[
        (changes.zone == "interurban") & (changes.factor == "Distraction or inattention")
    ]
    shares = numbers["shares"].share
    distraction_band = shares.xs(("interurban", "Distraction or inattention"))
    manoeuvre_shares = shares.xs(("interurban", "Illegal manoeuvres"))
    manoeuvres_reached = int(
        manoeuvre_shares[manoeuvre_shares >= float(manoeuvres.share_last)].index.min()
    )
    urban_alcohol_year = int(urban_alcohol_jump.to_year.iloc[0])
    urban_alcohol_ratio = float(urban_alcohol_jump.share_ratio.iloc[0])
    urban_runs = windows[
        (windows.zone == "urban") & (windows.factor == "Distraction or inattention")
    ].sort_values("first_year")
    urban_runs = urban_runs[urban_runs.first_year >= int(rise.to_year)]
    alcohol_changes = changes[
        (changes.zone == "interurban") & (changes.factor == "Alcohol")
    ].set_index("to_year")
    alcohol_shared = alcohol_changes.loc[int(rise.to_year)]
    alcohol_shares = shares.xs(("interurban", "Alcohol"))
    alcohol_since = float(alcohol_shares.loc[last] / alcohol_shares.loc[int(rise.to_year)] - 1)

    def spread(series: pd.Series) -> float:
        """How many times a series's lowest value its highest is."""
        return float(series.max() / series.min())

    # The interurban speed series: flat to its turning year, then a fall.
    inter_series = shares.xs(("interurban", "Inappropriate speed"))
    flat_to = factors.turning_year(inter_series)
    fall_to = flat_to + factors.FALL_YEARS
    inter_flat = float(inter_series.loc[flat_to] / inter_series.loc[first] - 1)
    inter_spread = spread(inter_series.loc[first:flat_to])
    inter_late_fall = float(inter_series.loc[fall_to] / inter_series.loc[flat_to] - 1)
    # Part of the all-roads fall in recorded speed is the shift of crashes towards urban streets,
    # where speed is rarely recorded: the interurban roads' share of the crashes, first and last.
    crashes = numbers["shares"].all_crashes
    first_interurban = float(
        crashes.loc[("interurban", "Inappropriate speed", first)]
        / crashes.loc[("all", "Inappropriate speed", first)]
    )
    last_interurban = float(
        crashes.loc[("interurban", "Inappropriate speed", last)]
        / crashes.loc[("all", "Inappropriate speed", last)]
    )
    speed_all_fall = 1 - float(speed_all.share_last) / float(speed_all.share_first)
    zone_breaks = changes[changes.is_break & (changes.zone != "all")].sort_values(
        ["zone", "factor", "to_year"]
    )
    unbroken = windows[
        (windows.zone != "all")
        & ~(
            (windows.zone == "urban")
            & windows.factor.isin(["Alcohol", "Distraction or inattention"])
        )
    ]
    unknown_after = status.loc[status_jump:]
    speed_changes = changes[changes.factor == "Inappropriate speed"]
    # Interurban illegal manoeuvres: the run holds only because its largest one-year rise sits
    # just under the break rule. Under the stricter rule it splits there.
    manoeuvre_changes = changes[
        (changes.zone == "interurban") & (changes.factor == "Illegal manoeuvres")
    ].set_index("to_year")
    manoeuvre_step_year = int(manoeuvre_changes.share_ratio.idxmax())
    manoeuvre_step = float(manoeuvre_changes.share_ratio.max())
    manoeuvres_since = manoeuvre_shares.loc[manoeuvre_step_year:last]
    stricter_ratio = factors.STRICTER_BREAK_RATIO
    stricter = factors.comparable_windows(
        break_ratio=stricter_ratio, shares=numbers["shares"].reset_index()
    )
    manoeuvres_after = _window(stricter, "interurban", "Illegal manoeuvres", last)
    robust = factors.threshold_robustness(numbers["shares"].reset_index())
    # The range as one-year rises, to one decimal, rounded inwards so that every threshold
    # printed leaves the runs as they are.
    robust_low_rise = math.ceil(round((robust["ratio_low"] - 1) * 1000, 6)) / 1000
    robust_high_rise = math.floor(round((robust["ratio_high"] - 1) * 1000, 6)) / 1000
    robust_low, robust_high = _fmt_pct(robust_low_rise), _fmt_pct(robust_high_rise)
    # The step in recorded urban crashes in 2015: the urban shares' denominator rose while urban
    # deaths and interurban crashes did not, and the urban share of every factor the page follows
    # fell that year, each by less than the break rule's threshold.
    step_to = first + 1
    zone_crashes = crashes.xs("Inappropriate speed", level="factor")
    urban_step = (
        float(zone_crashes.loc[("urban", step_to)] / zone_crashes.loc[("urban", first)]) - 1
    )
    inter_step = (
        float(zone_crashes.loc[("interurban", step_to)] / zone_crashes.loc[("interurban", first)])
        - 1
    )
    urban_yearly = yearly[yearly.road_type == "urban"].set_index("year")
    urban_deaths = urban_yearly.speed_deaths + urban_yearly.other_deaths
    urban_deaths_step = float(urban_deaths.loc[step_to] / urban_deaths.loc[first]) - 1
    urban_step_ratios = changes[(changes.zone == "urban") & (changes.to_year == step_to)]
    # The report gives five factors and the page follows four: the drug series is left out
    # (factors.OMITTED_FACTORS), and its urban share rose that year, so only the four fell. The
    # tables step stops if the report's labels differ from these (``factors.factor_shares``).
    followed = int(shares.index.get_level_values("factor").nunique())
    report_factors = len(factors.FACTOR_LABELS) + len(factors.OMITTED_FACTORS)
    urban_step_falls = 1 - urban_step_ratios.share_ratio
    urban_speed_series = shares.xs(("urban", "Inappropriate speed"))
    urban_speed_in_step = math.log(
        urban_speed_series.loc[step_to] / urban_speed_series.loc[first]
    ) / math.log(urban_speed_series.loc[last] / urban_speed_series.loc[first])
    urban_speed_after = (
        float(urban_speed_series.loc[last] / urban_speed_series.loc[step_to + 1]) - 1
    )
    # How much of the move of the crash mix towards urban streets came in that step.
    interurban_mix = zone_crashes.xs("interurban") / zone_crashes.xs("all")
    mix_in_step = float(
        (interurban_mix.loc[first] - interurban_mix.loc[step_to])
        / (interurban_mix.loc[first] - interurban_mix.loc[last])
    )
    # Interurban alcohol: its two largest one-year rises, and the largest's part of the rise after
    # the breaks.
    alcohol_steps = sorted(int(year) for year in alcohol_changes.share_ratio.nlargest(2).index)
    alcohol_peak_year = int(alcohol_changes.share_ratio.idxmax())
    alcohol_peak = float(alcohol_changes.share_ratio.max())
    alcohol_peak_part = math.log(alcohol_peak) / math.log(1 + alcohol_since)
    # Trends within the runs, against the changes between their end years.
    trends = read_table("factor_trends").set_index(["zone", "factor", "first_year"])
    road_trends = trends.drop(index="all", level="zone")

    def trend(zone: str, factor: str, run: pd.Series) -> pd.Series:
        return trends.loc[(zone, factor, int(run.first_year))]

    # The trends of the runs in which the page states a rise or a fall.
    stated_rises = [
        trend("interurban", "Alcohol", alcohol_inter),
        trend("urban", "Alcohol", alcohol_urban),
        trend("interurban", "Illegal manoeuvres", manoeuvres),
    ]
    stated_falls = [
        trend("urban", "Inappropriate speed", speed_urban),
        trend("interurban", "Inappropriate speed", speed_inter),
        trend("all", "Inappropriate speed", speed_all),
        trend("urban", "Illegal manoeuvres", manoeuvres_urban),
    ]
    stated = [*stated_rises, *stated_falls]
    # The urban falls of the step year in a run long enough for a trend.
    step_runs = windows[
        (windows.zone == "urban")
        & (windows.first_year < step_to)
        & (windows.last_year >= step_to)
        & (windows.n_years >= factors.MIN_TREND_YEARS)
    ]
    # A trend's interval takes the years as independent. The notes read none for the trends whose
    # neighbouring years go together, which they name in this order.
    together = [
        trend("interurban", "Illegal manoeuvres", manoeuvres),
        trend("urban", "Illegal manoeuvres", manoeuvres_urban),
        trend("interurban", "Inappropriate speed", speed_inter),
    ]
    named_together = {row.name for row in together}
    intervals_read = [row for row in stated if row.name not in named_together]
    together_years = {int(row.n_years) for row in together}
    # Any limit between the largest correlation of a trend whose interval is read and the smallest
    # of one whose is not divides the trends the same way; both ends rounded inwards.
    limit_from = math.ceil(max(float(row.residual_lag1) for row in intervals_read) * 100) / 100
    limit_to = math.floor(min(float(row.residual_lag1) for row in together) * 100) / 100
    # The road-type dispersions: one Poisson model per road type over the same years.
    n_type_years = int(by_type.year.nunique())
    type_df = int(types.df.iloc[0])
    checks = {
        "the crash records reproduce the report's totals in every year of the road-type "
        "comparison, and only in those": reconciled == {int(year) for year in by_type.year},
        "the report records five factors and the page reads the four it labels": report_factors == 5
        and set(numbers["shares"].index.get_level_values("factor"))
        == set(factors.FACTOR_LABELS.values()),
        "speed crashes are a larger share of deaths than of crashes": float(latest.share_of_deaths)
        > float(latest.share_of_crashes),
        "the adjusted ratio is above one and below the crude one": 1 < rate < crude,
        "the adjusted ratio is about two": 1.8 <= rate <= 2.2,
        "the adjusted ratio's interval excludes no difference": float(adjusted.ratio_low) > 1,
        "speed crashes concentrate where every crash is more often fatal": bool(
            types.speed_crashes.idxmax() == "other_interurban"
            and types.loc["other_interurban", "speed_crashes"] / types.speed_crashes.sum()
            > types.loc["other_interurban", "other_crashes"] / types.other_crashes.sum()
            and types.other_deaths_per_100.idxmax() == "other_interurban"
        ),
        "every road type's ratio is above one": bool((types.rate_ratio > 1).all()),
        "the intervals lie above one on every road type but dual carriageways, whose interval "
        "reaches below it": bool(
            (types.drop(index="dual_carriageway").ratio_low > 1).all()
            and float(dual.ratio_low) <= 1 < float(dual.rate_ratio)
        )
        and len(clear_types) == 3,
        "the crash records reproduce the report's totals in every year of the road-type ratios": (
            bool(scope.passed.all())
            and scope_years == sorted(int(year) for year in by_type.year.unique())
            and {unit.split(":")[0] for unit in scope.unit} == {"all", "urban", "interurban"}
        ),
        "each road type's dispersion rests on one degree of freedom fewer than its years": bool(
            (types.df == n_type_years - 1).all()
        ),
        "every ratio would need speed recorded more often in fatal crashes": bool(
            (needed > 1).all()
        ),
        "the urban ratio would need at least twice the recording difference of any other": float(
            needed.loc["urban"]
        )
        > 2 * float(needed_interurban.max()),
        "speed crashes cluster at night and at weekends on both kinds of road": bool(
            (week.night_share_speed > week.night_share_other).all()
            and (week.weekend_share_speed > week.weekend_share_other).all()
        ),
        "comparing within the same day and hour lowers both ratios, the urban one more": bool(
            (week.adjusted_ratio < week.crude_ratio).all()
            and float(week_urban.change) < float(week_inter.change) < 0
        ),
        "within the same day and hour the urban ratio stays far above the interurban one": float(
            week_urban.adjusted_ratio
        )
        > 2 * float(week_inter.adjusted_ratio),
        "the urban parts add up to the urban row of Table 1": bool(
            parts.crashes.sum() == urban_total and parts.deaths.sum() == urban_deaths_total
        ),
        "through-town stretches carry far more of the urban deaths than of the crashes": float(
            through_town.share_of_deaths
        )
        > 3 * float(through_town.share_of_crashes),
        "autopistas are motorways, autovías dual carriageways, and code 5 other interurban roads": (
            mapped == ["motorway", "motorway", "dual_carriageway", "other_interurban"]
        ),
        "the explorer has a dual-carriageway group and an urban-street group": bool(
            explorer_dual and explorer_streets
        ),
        "urban streets carry the largest ratio and the lowest ordinary death rate": bool(
            types.rate_ratio.idxmax() == "urban" and types.other_deaths_per_100.idxmin() == "urban"
        ),
        "dual carriageways carry the smallest ratio": types.rate_ratio.idxmin()
        == "dual_carriageway",
        "the adjusted model has extra variation to allow for": float(adjusted.dispersion) > 1,
        "the road-type ratios differ by more than chance": float(adjusted.heterogeneity_p) < 0.001,
        "letting the ratio differ by road type removes most of the extra variation": float(
            adjusted.dispersion_by_road_type
        )
        < float(adjusted.dispersion) / 2,
        "the adjusted ratio lies between the road-type ratios": float(types.rate_ratio.min())
        < rate
        < float(types.rate_ratio.max()),
        "most deaths in speed crashes are on other interurban roads": float(
            types.loc["other_interurban", "speed_deaths"]
        )
        > types.speed_deaths.sum() / 2,
        "the road-type intervals allow for year-to-year variation": bool(
            (types.dispersion >= 1).all()
        ),
        "the unknown speed status jumps and stays near half": bool(
            (unknown_after > 2 * status.iloc[0]).all() and unknown_after.between(0.45, 0.55).all()
        ),
        "the crash series with speed recorded has no break": not bool(speed_changes.is_break.any()),
        "recorded alcohol rose on interurban roads across the whole series": float(
            alcohol_inter.share_last
        )
        > float(alcohol_inter.share_first)
        and int(alcohol_inter.first_year) == first
        and int(alcohol_inter.last_year) == last,
        "recorded inappropriate speed fell on all roads": float(speed_all.share_last)
        < float(speed_all.share_first),
        "recorded inappropriate speed on both kinds of road is one run, without a break": all(
            int(run.first_year) == first and int(run.last_year) == last
            for run in (speed_inter, speed_urban)
        ),
        "interurban speed was flat for some years until the turning year": (
            flat_to - first >= factors.FALL_YEARS and abs(inter_flat) < 0.05 and inter_spread < FLAT
        ),
        "interurban speed fell by a fifth or more over the two years after it": inter_late_fall
        < -0.2,
        "interurban speed fell the year after and did not recover by the last year": bool(
            inter_series.loc[flat_to + 1] < inter_series.loc[flat_to]
            and inter_series.loc[last] < inter_series.loc[flat_to] * 0.85
        ),
        "urban alcohol rose after its break": float(alcohol_urban.share_last)
        > float(alcohol_urban.share_first),
        "illegal manoeuvres on interurban roads rose": float(manoeuvres.share_last)
        > float(manoeuvres.share_first),
        "urban distraction has one jump up and a later one down": len(urban_distraction) == 2
        and rise.share_ratio > 1 > fall.share_ratio,
        "interurban distraction has no break": not inter_distraction.is_break.any(),
        "urban alcohol jumps up in the year urban distraction does": list(
            urban_alcohol_jump.to_year
        )
        == [int(rise.to_year)]
        and urban_alcohol_ratio > 1,
        "the driver tables' unknown speed status jumps in the year of the urban breaks": (
            status_jump == int(rise.to_year)
        ),
        "urban distraction splits into two runs after its first break": len(urban_runs) == 2,
        "interurban alcohol rose in the year of the urban breaks without breaking the rule": bool(
            1 < float(alcohol_shared.share_ratio) < factors.BREAK_RATIO
            and not alcohol_shared.is_break
        ),
        "interurban alcohol kept rising after that year": alcohol_since > 0,
        "the all-roads fall is larger than the fall on either kind of road": speed_all_fall
        > max(
            1 - float(run.share_last) / float(run.share_first) for run in (speed_inter, speed_urban)
        ),
        "more of the crashes were on urban streets at the end": last_interurban < first_interurban,
        "speed is rarely recorded on urban streets": float(speed_urban.share_last)
        < float(speed_inter.share_last) / 3,
        "the driver tables leave about half of drivers without a speed status from that year": (
            0.45 <= float(status.loc[status_jump]) <= 0.55
        ),
        "the only breaks by kind of road are urban alcohol and urban distraction": set(
            zone_breaks.factor
        )
        == {"Alcohol", "Distraction or inattention"}
        and set(zone_breaks.zone) == {"urban"},
        "every other series by kind of road is one run from the first year to the last": bool(
            unbroken.groupby(["zone", "factor"]).size().eq(1).all()
            and unbroken.first_year.eq(first).all()
            and unbroken.last_year.eq(last).all()
        ),
        "interurban manoeuvres reached their last level in the year of their largest rise": (
            manoeuvre_step_year == manoeuvres_reached
        ),
        "interurban manoeuvres level off after their largest rise": last - manoeuvre_step_year
        >= factors.FALL_YEARS
        and spread(manoeuvres_since) < FLAT,
        "that rise is within five points under the break rule": stricter_ratio
        < manoeuvre_step
        < factors.BREAK_RATIO,
        "under a stricter rule interurban manoeuvres split there and change little after": int(
            manoeuvres_after.first_year
        )
        == manoeuvre_step_year
        and int(manoeuvres_after.last_year) == last
        and abs(float(manoeuvres_after.change_in_share)) < 0.05,
        "that rise is the lower edge of the thresholds that leave every run as it is": bool(
            robust["ratio_low"] == manoeuvre_step
            and robust["low"].zone == "interurban"
            and robust["low"].factor == "Illegal manoeuvres"
            and robust["ratio_low"] <= factors.BREAK_RATIO < robust["ratio_high"]
            and robust["min_crashes_high"] >= factors.MIN_CRASHES
        ),
        "the printed range lies inside the true one and holds the rule": robust["ratio_low"]
        <= 1 + robust_low_rise
        <= factors.BREAK_RATIO
        < 1 + robust_high_rise
        < robust["ratio_high"],
        "beyond the range the urban alcohol break of the first breaks' year goes": bool(
            robust["high"] is not None
            and robust["high"].zone == "urban"
            and robust["high"].factor == "Alcohol"
            and int(robust["high"].to_year) == int(rise.to_year)
        ),
        "recorded urban crashes rose by more than a tenth in the year after the first": urban_step
        > 0.1,
        "interurban crashes fell that year, and urban deaths rose much less than urban crashes": (
            inter_step < 0 and urban_deaths_step < urban_step / 3
        ),
        "the report gives five factors and the page follows four of them": report_factors == 5
        and followed == len(factors.FACTOR_LABELS) == 4,
        "the urban share of each of the four factors the page follows fell that year": bool(
            len(urban_step_ratios) == followed and (urban_step_ratios.share_ratio < 1).all()
        ),
        "each of those falls is smaller than the rule's, so none breaks it": bool(
            not urban_step_ratios.is_break.any()
            and urban_step_falls.max() < 1 - 1 / factors.BREAK_RATIO
        ),
        "about half of the urban speed fall came that year": 0.4 <= urban_speed_in_step <= 0.6,
        "urban speed fell again after the step": urban_speed_after < -0.1,
        "most of the move of crashes towards urban streets came that year": mix_in_step > 0.5,
        "interurban alcohol's largest one-year rise came in the year urban distraction fell": (
            alcohol_peak_year == int(fall.to_year) and alcohol_peak > 1
        ),
        "interurban alcohol's two largest one-year rises came in the years a series on urban "
        "streets broke": alcohol_steps == sorted({int(rise.to_year), int(fall.to_year)}),
        "that rise is about half of the interurban alcohol rise after the first breaks": 0.4
        <= alcohol_peak_part
        <= 0.6,
        "every rise the page states is that of the run's trend": all(
            float(row.trend_change) > 0 for row in stated_rises
        ),
        "every fall the page states is that of the run's trend": all(
            float(row.trend_change) < 0 for row in stated_falls
        ),
        "the urban falls of that year in a run long enough for a trend are among them": {
            ("urban", str(run.factor), int(run.first_year)) for run in step_runs.itertuples()
        }
        <= {row.name for row in stated_falls},
        "of those trends, neighbouring years go together in illegal manoeuvres on both kinds of "
        "road and in interurban speed, and in no other": {
            row.name for row in stated if float(row.residual_lag1) > factors.MAX_RESIDUAL_LAG1
        }
        == named_together
        and len(together_years) == 1,
        "every other rise's interval lies wholly above zero, every other fall's wholly below": all(
            float(row.trend_low) > 0 for row in stated_rises if row.name not in named_together
        )
        and all(
            float(row.trend_high) < 0 for row in stated_falls if row.name not in named_together
        ),
        "each of those intervals would still exclude zero at twice the width": all(
            abs(math.log1p(float(row.trend_change)))
            > math.log1p(float(row.trend_high)) - math.log1p(float(row.trend_low))
            for row in intervals_read
        ),
        "the limit on the residuals' correlation lies in the range that divides the trends the "
        "same way": limit_from < factors.MAX_RESIDUAL_LAG1 < limit_to,
        "the shares vary around their trends by more than chance": bool(
            (road_trends.pearson_dispersion > 2).all()
        ),
        "the speed ratios and the factor shares stop in the same year, before the provisional "
        "report's, which the crash records cover": last_speed
        == last
        < factors.PROVISIONAL_SPEED_YEAR
        <= max(MICRODATA_YEARS),
    }
    failed = [claim for claim, holds in checks.items() if not holds]
    if failed:
        raise ValueError(f"factors page: the tables no longer support: {failed}")
    return SimpleNamespace(**locals())


def page_factors(captions: dict[str, str]) -> str:
    f = _facts()
    alcohol_urban = f.alcohol_urban
    speed_all, speed_urban = f.speed_all, f.speed_urban
    manoeuvres, rise, fall = f.manoeuvres, f.rise, f.fall
    urban, dual, status = f.urban, f.dual, f.status
    status_jump = f.status_jump
    notes = f'<a href="data.html#{NOTES}">technical notes</a>'

    body = summary(
        "Outside Catalonia and the Basque Country, injury crashes where police recorded "
        f"inappropriate speed had {f.rate:.2f} times as many deaths per crash as other crashes on "
        f"the same kind of road in {f.types_span} (95% interval {f.adjusted_ci}): from "
        f"{float(dual.rate_ratio):.2f} times on dual carriageways, where the difference is not "
        f"clear, to {float(urban.rate_ratio):.2f} times on urban streets. These are associations "
        "in police records, not estimates of what speed causes. On interurban roads the share of "
        f"crashes with speed recorded was flat to {f.flat_to} and fell in "
        f"{f.flat_to + 1}–{f.fall_to}; a change in recording cannot be excluded."
    )

    body += (
        '<h2 id="road-types">More deaths per crash with speed recorded, clearly so on all but '
        "dual carriageways</h2>"
    )
    body += (
        f"<p>In {f.last_speed}, police recorded inappropriate speed in "
        f"{_fmt_pct(float(f.latest.share_of_crashes))} of injury crashes outside Catalonia and "
        "the Basque Country, and those crashes accounted for "
        f"{_fmt_pct(float(f.latest.share_of_deaths))} of the deaths. They are concentrated on "
        "interurban roads other than motorways and dual carriageways, where any crash is more "
        "often fatal and where most of their deaths occur, so comparing them with other crashes "
        "on the same kind of road and in the same year lowers the ratio of deaths per crash from "
        f"{f.crude:.2f}, all roads together, to {f.rate:.2f}.</p>"
    )
    body += figure(
        "f1_speed_severity",
        "Dot chart, on a logarithmic scale, of the ratio of deaths per 100 injury crashes with "
        "speed recorded to deaths per 100 other crashes, with 95% intervals, for four road types "
        "and for all roads adjusted for road type and year. The intervals for "
        f"{_join(f.clear_types)} lie above one; the one for dual carriageways reaches below it. "
        f"Urban streets have the largest ratio, {float(urban.rate_ratio):.1f}, and the adjusted "
        f"ratio is {f.rate:.1f}.",
        captions,
    )
    rows = []
    for key in ("urban", "motorway", "dual_carriageway", "other_interurban"):
        row = f.pooled.loc[key]
        rows.append(
            {
                "Road type": row.road_type_label,
                "Crashes with speed recorded": row.speed_crashes,
                "Deaths per 100 crashes with speed recorded": row.speed_deaths_per_100,
                "Deaths per 100 other crashes": row.other_deaths_per_100,
                "Ratio (95% interval)": _ratio_ci(
                    float(row.rate_ratio), float(row.ratio_low), float(row.ratio_high)
                ),
            }
        )
    body += table(
        pd.DataFrame(rows),
        f"Deaths per 100 injury crashes with and without speed recorded, by road type, Spain "
        f"outside Catalonia and the Basque Country, {f.types_span}. The intervals allow for the "
        "ratio varying from year to year more than chance alone would make it.",
        {
            "Crashes with speed recorded": "int",
            "Deaths per 100 crashes with speed recorded": "dec2",
            "Deaths per 100 other crashes": "dec2",
        },
    )
    body += (
        f"<p>The estimated ratio (Figure {figure_ref('f1_speed_severity')} and the table above) "
        "was largest on urban streets, where an ordinary injury crash rarely kills "
        f"({float(urban.other_deaths_per_100):.2f} deaths per 100 crashes, against "
        f"{float(urban.speed_deaths_per_100):.2f} with speed recorded), and smallest on dual "
        "carriageways, where it is not clearly above one (95% interval "
        f"{float(dual.ratio_low):.2f}–{float(dual.ratio_high):.2f}). The road-type ratios differ "
        f"by more than chance, so the all-roads summary of {f.rate:.2f} describes no single kind "
        "of road: it is weighted towards other interurban roads, and its interval holds for that "
        f"weighting, not for any one road type. How the ratios are estimated is set out in the "
        f"{notes}.</p>"
        "<p>Dual carriageways here are the roads DGT, Spain's traffic authority, calls "
        '<span lang="es">autovías</span>; conventional roads with a dual carriageway count among '
        "other interurban roads. Urban streets are DGT's whole urban zone: besides streets, it "
        "holds stretches of interurban roads through towns (DGT's urban crossings), and urban "
        "motorways and dual carriageways. The through-town stretches had "
        f"{_fmt_pct(float(f.through_town.share_of_crashes))} of the zone's crashes in "
        f"{f.types_span} but {_fmt_pct(float(f.through_town.share_of_deaths))} of its deaths.</p>"
        "<p>Deaths per 100 injury crashes on each road type, for every recorded crash in Spain, "
        'can be explored by region and year in the <a href="crash-explorer.html">crash '
        "statistics explorer</a>, which groups roads by their code alone, so its groups differ "
        "from these.</p>"
    )

    body += '<h2 id="recorded-factors">A recorded factor is a police record, not a cause</h2>'
    body += (
        "<p>Each share below is the proportion of injury crashes with the factor recorded. For "
        "speed, distraction and illegal manoeuvres that record is the officers' judgement about "
        "the crash, not a finding that the factor caused it. For alcohol DGT counts only crashes "
        "in which every driver was tested and at least one tested positive, so that share also "
        "rises when more crashes are fully tested. A crash can carry several factors, so the "
        "shares overlap. They describe the police record of crashes, not how often drivers "
        "drink, speed or are distracted on the road.</p>"
        "<p>No file records how fast anyone was travelling, so the ratio above shows that "
        "crashes with speed recorded were deadlier than other crashes on the same kind of road, "
        "not that speed caused those crashes or their deaths. Nor does it separate speed from "
        "the night-time and weekend driving and the other circumstances that go with it.</p>"
        "<p>Crashes with speed recorded cluster at night and at weekends: "
        f"{_fmt_pct(float(f.week_urban.night_share_speed), 0)} of the urban ones happened "
        f"between 22:00 and 06:00, against {_fmt_pct(float(f.week_urban.night_share_other), 0)} "
        "of other urban crashes. Compared only with crashes at the same hour of the same day of "
        f"the week, over {_years(f.week_urban.years)} (the years the report gives by hour), the "
        "ratio is "
        f"{_fmt_pct(-float(f.week_urban.change), 0)} lower on urban streets "
        f"({float(f.week_urban.adjusted_ratio):.2f} against "
        f"{float(f.week_urban.crude_ratio):.2f}) and {_fmt_pct(-float(f.week_inter.change), 0)} "
        f"lower on interurban roads ({float(f.week_inter.adjusted_ratio):.2f} against "
        f"{float(f.week_inter.crude_ratio):.2f}). That comparison removes only what the hour "
        "and the day carry.</p>"
        "<p>Recording could bias the ratio either way. Police may look harder for speed when "
        "someone has died, which would raise it, while speed that played a part but went "
        "unrecorded leaves those crashes among the others, which would lower it. The data "
        "cannot measure either bias.</p>"
        "<p>For scale: if speed made no difference to deaths, recording it more often in fatal "
        "crashes than in others would by itself produce a ratio above one. The interurban "
        f"ratios would need speed recorded {float(f.needed_interurban.min()):.1f} to "
        f"{float(f.needed_interurban.max()):.1f} times as often in fatal crashes; the urban "
        f"ratio of {float(urban.rate_ratio):.2f} would need it "
        f"{float(f.needed.loc['urban']):.1f} times as often.</p>"
        f"<p>The series stop at {f.last}, the speed report's last year. DGT's annual reports for "
        "later years count the crashes with speed recorded on all roads together. They give the "
        "share on interurban roads only in whole per cent, and the fatal crashes rather than the "
        "deaths, so they extend neither the ratios nor the shares by kind of road. DGT's "
        f"provisional report on conventional roads for {factors.PROVISIONAL_SPEED_YEAR} still "
        "lists the speed infraction of many of its deaths as pending confirmation. The "
        f'<a href="{SOURCE_REGISTER}">source register</a> names these reports and gives DGT\'s '
        "definitions of the factors.</p>"
    )

    body += (
        '<h2 id="trends">Recorded alcohol rose; on interurban roads recorded speed was flat to '
        f"{f.flat_to}, then fell</h2>"
    )
    break_phrases = [
        f"{zone} {factor.split(' or ')[0].lower()} in "
        + _join([str(int(y)) for y in group.to_year])
        for (zone, factor), group in f.zone_breaks.groupby(["zone", "factor"], sort=False)
    ]
    body += figure(
        "f2_factor_shares",
        "One panel per factor, each showing by year the share of injury crashes with that "
        "factor recorded on interurban roads and on urban streets. The lines break where a "
        f"series stops being comparable: {'; '.join(break_phrases)}. "
        "On interurban roads alcohol rises, illegal manoeuvres rise to "
        f"{f.manoeuvre_step_year} and then level off, and inappropriate speed is flat to "
        f"{f.flat_to} and then falls.",
        captions,
    )
    body += (
        "<p>Recorded inappropriate speed on interurban roads stayed between "
        f"{_share(f.inter_series.loc[: f.flat_to].min())} and "
        f"{_share(f.inter_series.loc[: f.flat_to].max())} of crashes until {f.flat_to}, then fell "
        f"from {_share(f.inter_series.loc[f.flat_to])} that year to "
        f"{_share(f.inter_series.loc[f.fall_to])} in {f.fall_to} (Figure "
        f"{figure_ref('f2_factor_shares')}).</p>"
        "<p>On urban streets recorded inappropriate speed fell from "
        f"{_share(speed_urban.share_first)} in {int(speed_urban.first_year)} to "
        f"{_share(speed_urban.share_last)} in {int(speed_urban.last_year)}. About half of that "
        f"came in {f.step_to}, when, outside Catalonia and the Basque Country, recorded urban "
        "injury crashes rose "
        f"{_fmt_pct(f.urban_step, 0)} and urban deaths {_fmt_pct(f.urban_deaths_step, 0)}, and "
        "the urban shares of all four factors the page follows fell; from "
        f"{f.step_to + 1} to {f.last} it fell {_fmt_pct(-f.urban_speed_after, 0)}. A fall in "
        "recorded speed can reflect less speeding, a change in how officers record it, or both; "
        "these data cannot separate them.</p>"
        f"<p>On all roads it fell from {_share(speed_all.share_first)} in "
        f"{int(speed_all.first_year)} to {_share(speed_all.share_last)} in "
        f"{int(speed_all.last_year)}, more than on either kind of road, because the mix of "
        "recorded crashes moved towards urban streets, where speed is rarely recorded. Of that "
        f"move, {_fmt_pct(f.mix_in_step, 0)} came in {f.step_to}, with the step in recorded "
        'urban crashes described in the <a href="data.html#long-run-method">notes on long-run '
        "trends</a>.</p>"
        "<p>Recorded alcohol on interurban roads rose from "
        f"{_share(f.alcohol_inter.share_first)} of crashes in {int(f.alcohol_inter.first_year)} "
        f"to {_share(f.alcohol_inter.share_last)} in {int(f.alcohol_inter.last_year)}. The "
        "series has no break, but its two largest one-year rises came in years when a series on "
        "urban streets broke: from "
        + ", and from ".join(
            f"{_share(f.alcohol_shares.loc[year - 1])} to {_share(f.alcohol_shares.loc[year])} in "
            f"{year}"
            for year in f.alcohol_steps
        )
        + f", about half of the rise after {int(rise.to_year)}. More recorded alcohol can reflect "
        "more drinking drivers, more breath tests after crashes, or both.</p>"
        f"<p>On urban streets recorded alcohol rose from {_share(alcohol_urban.share_first)} in "
        f"{f.urban_alcohol_year}, when its comparable run starts, to "
        f"{_share(alcohol_urban.share_last)} in {int(alcohol_urban.last_year)}. Distraction or "
        "inattention on interurban roads has "
        f"no break and stayed between {_share(f.distraction_band.min())} and "
        f"{_share(f.distraction_band.max())} of crashes.</p>"
        "<p>Illegal manoeuvres, which the report defines as failing to give way, too short a "
        "following distance, illegal overtaking, an improper turn, or negligent or reckless "
        f"driving, rose on interurban roads from {_share(manoeuvres.share_first)} in "
        f"{int(manoeuvres.first_year)} to {_share(manoeuvres.share_last)} in "
        f"{int(manoeuvres.last_year)}, a level they had already reached by "
        f"{f.manoeuvres_reached}. That year's rise, "
        f"{_fmt_pct(f.manoeuvre_step - 1, 0)}, is just under the "
        f"{_fmt_pct(factors.BREAK_RATIO - 1, 0)} break rule: under a "
        f"{_fmt_pct(f.stricter_ratio - 1, 0)} rule the series breaks "
        f"in {f.manoeuvre_step_year}, and from {f.manoeuvre_step_year} to {f.last} it stayed "
        f"between {_share(f.manoeuvres_since.min())} and {_share(f.manoeuvres_since.max())}.</p>"
    )
    body += '<h2 id="series-that-break">Where the series are not comparable</h2>'
    body += (
        "<p>A share can move because something changed on the road, because the way crashes "
        "are recorded changed, or both. A fixed rule therefore marks an abrupt rise or fall "
        "between two years, or too few crashes to test, as a break in comparability, and each "
        f"series is compared only within the runs of years between its breaks ({notes}). The "
        "rule finds discontinuities; it cannot say whether a break, or a trend within a run, "
        "comes from behaviour, from recording or from both.</p>"
        "<p>The rule also misses a change that moves every series of a kind of road in the same "
        f"year, each by less than its threshold: in {f.step_to} the four urban shares fell by "
        f"{_fmt_pct(f.urban_step_falls.min(), 0)} to {_fmt_pct(f.urban_step_falls.max(), 0)}, "
        f"against the rule's {_fmt_pct(1 - 1 / factors.BREAK_RATIO, 0)}. Recorded distraction "
        "on urban streets rose "
        f"{_fmt_pct(float(rise.share_ratio) - 1, 0)} in {int(rise.to_year)} and fell "
        f"{_fmt_pct(1 - float(fall.share_ratio), 0)} in {int(fall.to_year)} while the "
        f"interurban series moved smoothly, so it is not compared across {int(rise.to_year)} or "
        f"{int(fall.to_year)}. Recorded alcohol on urban streets rose "
        f"{_fmt_pct(f.urban_alcohol_ratio - 1, 0)} in {f.urban_alcohol_year} too; the reason for "
        "the shared timing is unknown.</p>"
        '<h3 id="driver-tables">The driver tables cannot show a trend in speeding</h3>'
        "<p>DGT's yearbook tables record for each driver in an injury crash whether the police "
        f"noted a speed infraction, but from {status_jump} about half of drivers have no speed "
        f"status ({_fmt_pct(status.loc[status_jump - 1], 0)} in {status_jump - 1}, "
        f"{_fmt_pct(status.loc[status_jump], 0)} in {status_jump}), so no trend in speeding "
        "can be read from them. The speed report's crash series, used above, counts a crash when "
        "officers marked a speed infraction as having influenced it or named inappropriate speed "
        f"as a factor in it, and shows no jump in {status_jump}.</p>"
    )
    body += downloads(
        [
            ("speed_severity_pooled", f"severity ratios, pooled {f.types_span}, and adjusted"),
            ("speed_severity", "severity ratios by year and road type"),
            ("speed_time_of_week", "severity ratios within the same hour and day of the week"),
            ("speed_urban_parts", "what the urban zone holds"),
            ("factor_shares", "shares by year, zone and factor"),
            ("factor_trends", "trends in each share within its comparable runs"),
            ("q9_infraction_shares", "speed status in the driver tables"),
        ],
        method=(f"data.html#{NOTES}", "how the ratios and the break rule work"),
    )
    return render_page(
        "factors",
        "Speed and other recorded factors",
        "Deaths per injury crash where the police recorded inappropriate speed, and how often "
        f"they recorded speed, alcohol, distraction and illegal manoeuvres from {f.first} to "
        f"{f.last}.",
        body,
    )


def technical_notes(captions: dict[str, str]) -> str:
    """The speed report, the adjusted ratio and the break rule: one section for the methodology
    page."""
    del captions
    f = _facts()
    adjusted = f.adjusted
    page = f'<a href="factors.html">{TITLES["factors"]}</a>'
    document = f'<a href="{DOCS_URL}/methodology.md#the-analyses">methods document</a>'
    return (
        f'<h2 id="{NOTES}">{TITLES["factors"]}: the speed report, the adjusted ratio and the '
        "break rule</h2>"
        f"<p>These notes support {page}; the {document} summarises the method, and these notes "
        "give the detail. The data are "
        'DGT\'s <span lang="es">Informe temático Factor Velocidad</span>, which leaves out '
        "Catalonia and the Basque Country and gives crashes and deaths with speed recorded by "
        "road type, and the injury crashes with each of five factors recorded, four of which "
        "the page follows. Totals of all crashes on each interurban road type come from DGT's "
        "crash records for the same provinces, which reproduce the report's totals exactly in "
        f"every year both cover, {f.scope_years[0]} to {f.scope_years[-1]}, the years of the "
        "comparison by road type; the report's interurban categories are matched to the records' "
        "road types by name, a match checked only through the interurban total.</p>"
        "<p>The report's <span lang=\"es\">autopistas</span>, the page's motorways, are the "
        "records' road codes 1 and 2, and its <span lang=\"es\">autovías</span>, the page's dual "
        "carriageways, code 3; conventional roads with a dual carriageway (code 5) count among "
        "other interurban roads. Its urban roads, the page's urban streets, are the records' "
        f"whole urban zone. In {_years(f.through_town.years)}, "
        f"{_fmt_pct(float(f.parts.loc[3, 'share_of_crashes']))} of that zone's crashes were on "
        f"streets, {_fmt_pct(float(f.through_town.share_of_crashes))} on stretches of interurban "
        f"roads through towns and {_fmt_pct(float(f.parts.loc[4, 'share_of_crashes']))} on urban "
        "motorways and dual carriageways, and the through-town stretches had "
        f"{_fmt_pct(float(f.through_town.share_of_deaths))} of its deaths "
        f"({float(f.through_town.deaths_per_100):.2f} per 100 crashes, against "
        f"{float(f.parts.loc[3, 'deaths_per_100']):.2f} on streets). The report gives no speed "
        "counts by these parts. The crash statistics explorer groups crashes by road code alone, "
        "whatever the zone: its dual carriageways are "
        f"code{'s' if len(f.explorer_dual) > 1 else ''} "
        f"{_join([str(code) for code in f.explorer_dual])} and its urban streets "
        f"code{'s' if len(f.explorer_streets) > 1 else ''} "
        f"{_join([str(code) for code in f.explorer_streets])}.</p>"
        "<p>The adjusted ratio is the speed coefficient of a quasi-Poisson model of deaths with "
        f"crashes as exposure and road type and year as terms. It brings the crude ratio of "
        f"{f.crude:.2f} down to {f.rate:.2f}. It assumes one ratio for every road type, which "
        "the data reject: letting the ratio differ by road type gives an F statistic of "
        f"{float(adjusted.heterogeneity_f):.1f} on {int(adjusted.heterogeneity_df)} and "
        f"{int(adjusted.heterogeneity_df_resid)} degrees of freedom (p &lt; 0.001), the "
        f"likelihood-ratio statistic of {float(adjusted.heterogeneity_lr):.0f} divided by its "
        "degrees of freedom and by the dispersion that remains once the ratio may differ, "
        f"{float(adjusted.dispersion_by_road_type):.1f}. So the adjusted ratio is a weighted "
        "summary of unequal ratios. Its interval is widened by the square root of the Pearson "
        f"dispersion ({float(adjusted.dispersion):.1f}) and uses Student's t on its "
        f"{int(adjusted.df)} degrees of freedom; it holds for that weighting of the four road "
        "types and is not a range for any one of them.</p>"
        "<p>The road-type intervals are Poisson intervals widened the same way by each road "
        f"type's own dispersion across years, {float(f.types.dispersion.min()):.1f} to "
        f"{float(f.types.dispersion.max()):.1f}. Each dispersion is estimated from the years "
        f"{f.types_span} alone, on {f.type_df} degrees of freedom, so the intervals use "
        "Student's t on those degrees of freedom rather than the normal quantile, as the study "
        "does wherever an interval rests on a scatter factor estimated from a few points. With "
        "it the dual-carriageway interval reaches below one.</p>"
        "<p>The report gives crashes and deaths with speed recorded by hour and day of the week "
        f"only for {_years(f.week_urban.years)} together, and no count of all crashes in the "
        f"same cells. The crash records give those counts from {int(f.week_urban.mix_from)}, so "
        f"the hour-and-day mix of their crashes, scaled to the report's totals for each kind of "
        f"road, stands in for the years before. Within the {int(f.week_urban.cells)} cells (a "
        "Mantel-Haenszel ratio), the urban ratio is "
        f"{float(f.week_urban.adjusted_ratio):.2f} rather than "
        f"{float(f.week_urban.crude_ratio):.2f}, and the interurban "
        f"{float(f.week_inter.adjusted_ratio):.2f} rather than "
        f"{float(f.week_inter.crude_ratio):.2f}. Of the crashes with speed recorded, "
        f"{_fmt_pct(float(f.week_urban.night_share_speed), 0)} of the urban ones and "
        f"{_fmt_pct(float(f.week_inter.night_share_speed), 0)} of the interurban ones happened "
        "between 22:00 and 06:00, against "
        f"{_fmt_pct(float(f.week_urban.night_share_other), 0)} and "
        f"{_fmt_pct(float(f.week_inter.night_share_other), 0)} of other crashes, and "
        f"{_fmt_pct(float(f.week_urban.weekend_share_speed), 0)} and "
        f"{_fmt_pct(float(f.week_inter.weekend_share_speed), 0)} at weekends, against "
        f"{_fmt_pct(float(f.week_urban.weekend_share_other), 0)} and "
        f"{_fmt_pct(float(f.week_inter.weekend_share_other), 0)}.</p>"
        "<p>The break rule marks a rise of more than "
        f"{_fmt_pct(factors.BREAK_RATIO - 1, 0)} or a fall of more than "
        f"{_fmt_pct(1 - 1 / factors.BREAK_RATIO, 0)} in one year, or fewer than "
        f"{_fmt_int(factors.MIN_CRASHES)} crashes in either year, as a break; {f.n_breaks} of "
        f"the {len(f.changes)} year-to-year changes are breaks or too small to test. The "
        "threshold is a convention, and an unbroken run is not proof that recording stayed the "
        "same: the rule rules out only single-year jumps in one series, and a change that moves "
        "every series of a kind of road in the same year, each by less than the threshold, "
        f"breaks none of them, as in {f.step_to} on urban streets. The drug series is left out "
        "because every change in it breaks the rule. The page calls a share flat, or says that it "
        "levels off, over years in which its highest value is less than "
        f"{_fmt_pct(FLAT - 1, 0)} above its lowest.</p>"
        "<p>The thresholds were set with the shares already in view, so the range over which "
        "the runs stay the same matters. Every run by kind of road is the same under any "
        f"threshold from a rise of {f.robust_low} to one of {f.robust_high} (with the matching "
        f"fall) and any minimum from 1 to {_fmt_int(f.robust['min_crashes_high'])} crashes. "
        f"Below that range {_zone_series(f.robust['low'])} breaks in "
        f"{int(f.robust['low'].to_year)}, as the page says; above it "
        f"{_zone_series(f.robust['high'])} no longer breaks in {int(f.robust['high'].to_year)}."
        "</p>"
        "<p>Within a run by kind of road the variance of the shares around a log-linear trend is "
        f"{float(f.road_trends.pearson_dispersion.min()):.1f} to "
        f"{float(f.road_trends.pearson_dispersion.max()):.0f} times what chance alone would "
        "give, so a change between two single years says little on its own. Each rise or fall the "
        f"page states within a run of {WORDS[factors.MIN_TREND_YEARS]} years or more is also the "
        "direction of a trend fitted to every year of the run (quasi-Poisson, with Student's t). "
        f"For interurban alcohol the trend gives {_trend(f.stated_rises[0])} against "
        f"{_signed_pct(float(f.stated_rises[0].change_in_share))} between the end years.</p>"
        "<p>A trend's interval takes the years as independent, which so few years can hardly "
        "check. In interurban and urban illegal manoeuvres and in interurban speed, neighbouring "
        "years tend to fall on the same side of the trend: the correlation between one year's "
        "residual and the next is "
        f"{_join([_fmt_dec(row.residual_lag1, 2) for row in f.together])}, where independent "
        f"years would give about {_fmt_dec(-2 / min(f.together_years))}. No interval is read "
        "for these.</p>"
        f"<p>The limit on that correlation is {factors.MAX_RESIDUAL_LAG1:.2f}, which independent "
        "years exceed less than one time in twenty. It was set with these "
        f"values in view; any limit from {f.limit_from:.2f} to {f.limit_to:.2f} divides the trends "
        "the same way. Staying below it does not show that the years are independent: over eight "
        "or ten years, neighbouring years that go together strongly usually stay below it too, and "
        f"the interval is then too narrow. In the other {WORDS[len(f.intervals_read)]} trends "
        "behind the page's statements the interval lies wholly above zero for a rise and wholly "
        "below zero for a fall, and would at twice the width.</p>"
    )
