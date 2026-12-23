"""Crash severity: how well a model of Catalonia's severe crashes tells which were fatal.

One page: the circumstances the model associates with a fatal outcome, how well it ranks crashes
against a table of fatal shares by road and crash type, its calibration, where it misses, and
the tests on years and places left out of its fitting, all within Catalonia. ``technical_notes``
says how the model was built, for the methodology page.

Every number is read from the ``sev_*`` tables, and many qualitative sentences are checked against
them. The method is in ``docs/SEVERITY_MODEL.md``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from dgt_stats.severity_model import C_LIMITS, LEFT_OUT_NETWORKS, TABLE_KEYS
from dgt_stats.site.components import (
    DOCS_URL,
    _fmt_dec,
    _fmt_int,
    _fmt_pct,
    _join,
    downloads,
    evidence_note,
    figure,
    limitation,
    read_table,
    render_page,
    summary,
    table,
)

MODEL_DOC = f"{DOCS_URL}/SEVERITY_MODEL.md"
# The contrasts quoted as worked examples, each a change of one input from the reference crash.
# The reference is in daylight at 10:00-13:59, so changes of the hour or the lighting alone would
# describe conditions that cannot go together; none is quoted.
EXAMPLES = (
    ("users", "heavy_vehicle", "A heavy vehicle (lorry or bus) involved as well as the car"),
    ("crash_type", "run_off_road", "The car ran off the road"),
    ("crash_type", "pedestrian_struck", "A pedestrian struck"),
    ("crash_type", "head_on", "A head-on collision"),
    ("junction", "junction", "Within a junction"),
    ("speed_limit", "40_50", "A posted limit of 40–50 km/h"),
    ("weather", "heavy_rain_snow", "In heavy rain, hail or snow"),
    ("road", "urban_street", "On an urban street"),
)
ZONE_SUBSETS = {
    "interurban": "zone: interurban",
    "urban": "zone: urban",
    "through_town": "zone: through_town",
}
ZONE_WORDS = {
    "urban": "urban streets",
    "through_town": "roads through towns",
    "interurban": "interurban roads",
}
SPECIFICATION_WORDS = {
    "common": "model whose terms are the same on every kind of road",
    "by_zone": "model whose terms may differ between urban streets and interurban roads",
}
# The rows of sev_population the page quotes.
FITTED = "fitted (named owner network or not a conventional road)"
EXCLUDED = "excluded: both"
EVERYTHING = "all crashes in the file"
# The base of the sev_contrasts row averaged over every fitted crash, and the variants of
# sev_sensitivity the page names.
AVERAGE_BASE = "every fitted crash"
PUBLISHED = "published"
KEPT_BY_NAME = "kept, network read from the road's name"
INTERACTION = "with a term for a heavy vehicle together with a vulnerable road user"
OTHER_SPECIFICATION = "the other specification at its own best penalty"
# A worked example needs this many recorded crashes like it in lighting and time of day, or the
# page says that it carries a term to a combination the records barely hold.
MIN_LIKE = 20
# A province-and-road group whose mean estimate lies inside the observed interval by less than
# this is named as at the edge of it.
EDGE = 0.001
# The road levels the Catalan file codes as such almost only in a few years (``sev_road_levels``).
CODED_SOME_YEARS = ("motorway", "dual_carriageway")
CAT_SOURCE = "Servei Català de Trànsit"


def _check(holds: bool, claim: str) -> None:
    if not holds:
        raise ValueError(f"models page: the tables no longer support: {claim}")


def _auc(value: float) -> str:
    """A ROC-AUC to two decimals."""
    return _fmt_dec(value, 2)


def _auc_gap(value: float) -> str:
    """A difference of two ROC-AUCs to three decimals: at two, a lead of 0.006 would print as
    0.01."""
    return _fmt_dec(value, 3)


def _range(low: float, high: float) -> str:
    """A percentage interval with the unit once, as 'low–high%'."""
    return f"{_fmt_dec(100 * float(low), 1)}–{_fmt_pct(high)}"


def _fmt_c(value: float) -> str:
    """A penalty setting C to two significant figures: 0.1, 0.032, 32."""
    return f"{float(value):,.0f}" if float(value) >= 100 else f"{float(value):.2g}"


def _other(specification: str) -> str:
    return next(key for key in SPECIFICATION_WORDS if key != specification)


def _words(value: int) -> str:
    """Small counts in words, as in running prose."""
    words = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    words += ("eleven", "twelve")
    return words[value] if 0 <= value < len(words) else f"{value:,}"


def _pooled(scores: pd.DataFrame) -> str:
    """The subset that pools every evaluation year (written ``first-last`` in the table)."""
    return str(scores.subset[scores.subset.str.fullmatch(r"\d{4}-\d{4}")].iloc[0])


def _examples_table(contrasts: pd.DataFrame, base: float) -> str:
    interurban = contrasts[contrasts.base == "interurban"].set_index(["input", "level"])
    rows = [
        {
            "The reference crash, changed in one respect": "(the reference crash)",
            "Estimated fatal share (95% confidence interval)": f"{_fmt_pct(base)}",
            "Times the reference (95% confidence interval)": "1",
        }
    ]
    for name, level, label in EXAMPLES:
        row = interurban.loc[(name, level)]
        rows.append(
            {
                "The reference crash, changed in one respect": label,
                "Estimated fatal share (95% confidence interval)": (
                    f"{_fmt_pct(row.probability)} "
                    f"({_range(row.probability_low, row.probability_high)})"
                ),
                "Times the reference (95% confidence interval)": (
                    f"{row.ratio:.2f} ({row.ratio_low:.2f}–{row.ratio_high:.2f})"
                ),
            }
        )
    return table(
        pd.DataFrame(rows),
        "Estimated share of crashes that were fatal, among crashes with a death or serious "
        "injury. The reference crash is a side or angle collision between two cars or "
        "vans on a conventional regional road in the province of Barcelona, between junctions, "
        "in daylight, fine weather and "
        "on a dry surface, between 10:00 and 13:59, with no posted limit recorded; each row "
        "changes one input. The intervals cover the "
        "uncertainty of the model's coefficients only, for the form and penalty the model was "
        "chosen with.",
    )


def _fifth(groups: pd.DataFrame, top: bool) -> float:
    """Observed fatal share in the fifth of crashes rated most (or least) likely to be fatal."""
    ordered = groups.sort_values("group")
    part = ordered.tail(2) if top else ordered.head(2)
    return float(part.positives.sum() / part.n.sum())


def _outside(row: pd.Series) -> bool:
    """The mean estimate lies outside the 95% interval of the observed share."""
    return not float(row.observed_low) <= float(row.mean_predicted) <= float(row.observed_high)


def _inside_by(row: pd.Series) -> float:
    """How far inside the 95% interval of the observed share the mean estimate lies (negative
    outside it), as a share."""
    estimate = float(row.mean_predicted)
    return min(estimate - float(row.observed_low), float(row.observed_high) - estimate)


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _digits(row: pd.Series) -> int:
    """Decimals for a percentage estimate and its observed interval: one, or two or three where
    fewer would print the estimate at an end of the interval."""
    digits = 1
    while digits < 3 and round(100 * float(row.mean_predicted), digits) in (
        round(100 * float(row.observed_low), digits),
        round(100 * float(row.observed_high), digits),
    ):
        digits += 1
    return digits


def _position(row: pd.Series) -> str:
    """Where the mean estimate lies against the 95% interval of the observed share."""
    if float(row.mean_predicted) < float(row.observed_low):
        return "below it"
    if float(row.mean_predicted) > float(row.observed_high):
        return "above it"
    return "just inside it" if _inside_by(row) < EDGE else "inside it"


def _estimate_text(row: pd.Series, between: str = " (") -> str:
    """'x% estimated and y% observed (interval)', with as many decimals as :func:`_digits`
    gives; ``between`` opens the interval."""
    digits = _digits(row)
    return (
        f"{_fmt_pct(row.mean_predicted, digits)} "
        f"estimated and {_fmt_pct(row.prevalence, digits)} observed{between}"
        f"{_fmt_dec(100 * float(row.observed_low), digits)}–"
        f"{_fmt_pct(row.observed_high, digits)}{')' if between.endswith('(') else ''}"
    )


def _place(row: pd.Series) -> str:
    return f"on {ZONE_WORDS[row.zone]} in the province of {row.province}"


def _miss_text(row: pd.Series) -> str:
    """'on interurban roads in the province of Girona, x% estimated and y% observed (interval)'."""
    return f"{_place(row)}, {_estimate_text(row)}"


def _ratio_text(row: pd.Series) -> str:
    """'0.63 (0.45–0.88)': a ratio with its 95% interval."""
    return f"{float(row.ratio):.2f} ({float(row.ratio_low):.2f}–{float(row.ratio_high):.2f})"


def _p(value: float) -> str:
    """A p-value as the page prints it, in HTML."""
    return "p &lt; 0.001" if float(value) < 0.001 else f"p = {float(value):.2f}"


def _stability_lists(stability: pd.DataFrame, periods: list[str]) -> tuple[list[str], list[str]]:
    """The worked examples whose 95% interval excludes 1 on the same side in models fitted
    separately on each period (held), and the others."""
    held, unsettled = [], []
    for name, level, label in EXAMPLES:
        rows = [stability.loc[(period, name, level)] for period in periods]
        above = all(float(r.ratio_low) > 1 for r in rows)
        below = all(float(r.ratio_high) < 1 for r in rows)
        ratios = " and ".join(f"{float(r.ratio):.2f}" for r in rows)
        entry = f"{label[:1].lower()}{label[1:]} ({ratios})"
        (held if above or below else unsettled).append(entry)
    return held, unsettled


def _cells(scores: pd.DataFrame, estimator: str = "model") -> pd.DataFrame:
    """The nested test's rows for each zone of each province, with the province and zone as
    columns."""
    cells = scores[
        scores.subset.str.startswith("province and zone: ") & (scores.estimator == estimator)
    ].copy()
    keys = cells.subset.str.removeprefix("province and zone: ").str.split("|", expand=True)
    cells["province"], cells["zone"] = keys[0], keys[1]
    return cells


def _misses(scores: pd.DataFrame, estimator: str = "model") -> pd.DataFrame:
    """The zones of provinces in which the nested test's mean estimate lies outside the 95%
    interval of the observed share, with the province and zone as columns."""
    cells = _cells(scores, estimator)
    return cells[cells.apply(_outside, axis=1)]


def _facts() -> SimpleNamespace:
    """Every figure the page and its technical notes quote, read from the tables, with the
    checks that the sentences built on them still hold."""
    scores = read_table("sev_rolling_scores")
    comparison = read_table("sev_comparison").set_index(["estimator", "metric"])
    calibration = read_table("sev_calibration")
    contrasts = read_table("sev_contrasts")
    choices = read_table("sev_choices")
    tests = read_table("sev_tests")
    population_rows = read_table("sev_population")
    population = population_rows[
        (population_rows.province == "all") & (population_rows.period == "all")
    ].set_index(["population", "zone"])
    stability = read_table("sev_stability")
    stability = stability[stability.base == "interurban"].set_index(["subset", "input", "level"])
    years = read_table("cat_frequency").year

    span = _pooled(scores)
    first_test, last_test = span.split("-")
    pooled = scores[scores.subset == span].set_index("estimator")
    calc, trees, tab = (pooled.loc[n] for n in ("model", "boosted_trees", "road_x_crash_table"))
    model_groups = calibration[calibration.estimator == "model"].sort_values("group")
    table_groups = calibration[calibration.estimator == "road_x_crash_table"]
    by_subset = scores.set_index(["subset", "estimator"])
    yearly_scores = scores[scores.subset.str.fullmatch(r"\d{4}") & (scores.estimator == "model")]
    table_years = scores[
        scores.subset.str.fullmatch(r"\d{4}") & (scores.estimator == "road_x_crash_table")
    ].set_index("subset")
    base = float(contrasts[contrasts.base == "interurban"].base_probability.iloc[0])
    interurban = contrasts[contrasts.base == "interurban"].set_index(["input", "level"])
    heavy = interurban.loc[("users", "heavy_vehicle")]
    junction = interurban.loc[("junction", "junction")]
    gap = comparison.loc[("road_x_crash_table", "roc_auc_minus_model")]
    tree_gap = comparison.loc[("boosted_trees", "roc_auc_minus_model")]
    zone = {key: by_subset.loc[(subset, "model")] for key, subset in ZONE_SUBSETS.items()}
    zone_table = {
        key: by_subset.loc[(subset, "road_x_crash_table")] for key, subset in ZONE_SUBSETS.items()
    }
    inside = ~model_groups.apply(_outside, axis=1)
    group_misses = model_groups[~inside]
    table_group_misses = table_groups[table_groups.apply(_outside, axis=1)]
    _check(
        group_misses.empty and table_group_misses.empty,
        "in every tenth of the crashes, the model's and the table's predictions lie inside the "
        "95% interval of the observed share",
    )
    misses = _misses(scores)
    miss_years = [str(row.subset) for row in yearly_scores.itertuples() if _outside(row)]
    published = choices[choices.fit == "published model"].iloc[0]
    yearly = choices[choices.fit != "published model"]
    at_limit = yearly[yearly.c_at_weak_limit.astype(bool)]
    fitted_all = population.loc[(FITTED, "all zones")]
    fitted_interurban = population.loc[(FITTED, "interurban roads")]
    everything = population.loc[(EVERYTHING, "all zones")]
    everything_interurban = population.loc[(EVERYTHING, "interurban roads")]
    excluded = population.loc[(EXCLUDED, "all zones")]
    first_year, last_year = int(years.min()), int(years.max())
    stability_periods = [s for s in stability.index.get_level_values(0).unique() if s[:1].isdigit()]

    # The held-out tests: the last year, each province left out, Barcelona city.
    later = tests[tests.experiment.str.startswith("temporal")].iloc[0]
    left_out = tests[tests.experiment.str.startswith("leave out")].copy()
    left_out["province"] = left_out.experiment.str.extract(r"leave out (\w+) demarcation")[0]
    left_out = left_out.set_index("province")
    city = tests[tests.experiment.str.contains("Barcelona municipality")].iloc[0]
    left_out_misses = left_out[left_out.apply(_outside, axis=1)]

    # A heavy vehicle averaged over every fitted crash, and whether its term adds to the other
    # road users' as the model assumes.
    average_heavy = contrasts[contrasts.base == AVERAGE_BASE].set_index(["input", "level"])
    average_heavy = average_heavy.loc[("users", "heavy_vehicle")]
    additive = read_table("sev_additivity").set_index(["zone", "vulnerable_user"])
    urban_vulnerable, urban_motor = (additive.loc[("urban", flag)] for flag in (True, False))
    interurban_additive = additive.loc[("interurban", True)]
    _check(
        1.75 <= float(average_heavy.ratio) <= 2.25 and float(average_heavy.ratio_low) > 1.5,
        "averaged over every fitted crash, a heavy vehicle goes with about twice the estimate",
    )
    _check(
        float(urban_vulnerable.p_value) < 0.001
        and float(urban_vulnerable.ratio) > 2
        and float(urban_motor.ratio) < float(urban_vulnerable.ratio) / 2
        and float(interurban_additive.p_value) > float(urban_vulnerable.p_value),
        "on urban streets a heavy vehicle goes with a far higher fatal share only when a "
        "pedestrian, cyclist, moped or motorcycle is involved, and a term for that improves the "
        "fit there more clearly than on interurban roads",
    )
    # The contrasts when one choice is made otherwise.
    variants = read_table("sev_sensitivity")
    variant_heavy = variants[(variants.input == "users") & (variants.level == "heavy_vehicle")]
    variant_heavy = variant_heavy.set_index("variant")
    kept_by_name = variant_heavy.loc[KEPT_BY_NAME]
    interaction = variant_heavy.loc[INTERACTION]
    other_form = variant_heavy.loc[OTHER_SPECIFICATION]
    left_out_ways = variant_heavy.drop(index=[PUBLISHED, INTERACTION, OTHER_SPECIFICATION])
    _check(
        abs(float(variant_heavy.loc[PUBLISHED].ratio) - float(heavy.ratio)) < 1e-9
        and abs(float(variant_heavy.loc[PUBLISHED].base_probability) - base) < 1e-9,
        "the sensitivity table starts from the published model",
    )
    # The variants and the refits on two periods, which the page gives before them.
    heavy_refits = pd.concat(
        [
            variant_heavy.ratio,
            pd.Series(
                {p: stability.loc[(p, "users", "heavy_vehicle")].ratio for p in stability_periods}
            ),
        ]
    ).astype(float)
    _check(
        len(stability_periods) == 2 and bool(heavy_refits.between(1.75, 2.25).all()),
        "in every variant and in both periods' refits a heavy vehicle goes with about twice the "
        "estimated share",
    )
    # How many recorded crashes are like each worked example in lighting and time of day.
    examples = interurban.loc[[(name, level) for name, level, _ in EXAMPLES]]
    thin = examples[examples.crashes_like_scenario < MIN_LIKE]
    _check(
        list(thin.index) == [("weather", "heavy_rain_snow")],
        "only the heavy-rain example rests on few recorded crashes like it",
    )
    rain_row = thin.iloc[0]
    fewest_like = int(examples.crashes_like_scenario.drop(index=thin.index).min())

    # The province-and-road groups: at the edge of the interval, without the option of a level
    # for each province, and with the crashes left out for their owner field scored too.
    cells = _cells(scores)
    edge = cells[~cells.apply(_outside, axis=1) & (cells.apply(_inside_by, axis=1) < EDGE)]
    flat_misses = _misses(scores, "model_without_province_option")
    flat = pooled.loc["model_without_province_option"]
    _check(
        len(flat_misses) > len(misses)
        and round(float(flat.roc_auc), 2) == round(float(calc.roc_auc), 2),
        "without the option of a level for each province the model reaches the same ROC-AUC to "
        "two decimals but misses in more groups",
    )
    # The left-out crashes scored too, under each rule for placing them on a network: read from
    # the road's name, and all on the regional network.
    left_scores = read_table("sev_left_out_scores")
    with_left_out = {
        rule: _cells(left_scores[left_scores.network == rule]).set_index(["province", "zone"])
        for rule in LEFT_OUT_NETWORKS
    }
    by_name_rule, regional_rule = LEFT_OUT_NETWORKS
    kept_cells = cells.set_index(["province", "zone"])
    interurban_cells = [p for p, z in kept_cells.index if z == "interurban"]
    interurban_misses = [p for p in interurban_cells if _outside(kept_cells.loc[(p, "interurban")])]
    outside_with = {
        rule: [p for p in interurban_cells if _outside(frame.loc[(p, "interurban")])]
        for rule, frame in with_left_out.items()
    }
    newly_outside = outside_with[by_name_rule]
    _check(
        bool(interurban_misses)
        and not set(interurban_misses) & {p for found in outside_with.values() for p in found}
        and len(newly_outside) == 1
        and set(outside_with[regional_rule]) <= set(newly_outside)
        and float(with_left_out[by_name_rule].loc[(newly_outside[0], "interurban")].mean_predicted)
        < float(with_left_out[by_name_rule].loc[(newly_outside[0], "interurban")].observed_low),
        "with the left-out crashes scored under either network rule, the interurban misses fall "
        "inside the observed interval, and with the network read from the road's name one other "
        "province's interurban estimate falls below it",
    )
    newly_low, newly_regional = (
        with_left_out[rule].loc[(newly_outside[0], "interurban")]
        for rule in (by_name_rule, regional_rule)
    )
    # Where the left-out crashes are and how they move each province's interurban fatal share.
    by_province = population_rows[population_rows.province != "all"]
    periods = sorted(by_province.period.unique())
    test_period = periods[-1]
    excluded_share = {
        period: by_province[(by_province.population == EXCLUDED) & (by_province.period == period)]
        .set_index("province")
        .crashes
        / by_province[(by_province.population == EVERYTHING) & (by_province.period == period)]
        .set_index("province")
        .crashes
        for period in periods
    }
    test_rows = by_province[by_province.period == test_period]
    test_all = test_rows[test_rows.population == EVERYTHING].set_index("province")
    test_kept = test_rows[test_rows.population == FITTED].set_index("province")
    test_left_out = test_rows[test_rows.population == EXCLUDED].set_index("province")
    deadlier = test_left_out.fatal_share > test_kept.fatal_share
    _check(
        bool((excluded_share[test_period] > excluded_share[periods[0]]).all())
        and list(deadlier[deadlier].index) == [newly_outside[0]],
        "the left-out crashes became commoner in the test years in every province, and only in "
        "one province were they more often fatal than the crashes kept",
    )
    # Barcelona city's streets and the province's other urban streets.
    city_streets = by_subset.loc[("Barcelona city, urban streets", "model")]
    rest_of_province = by_subset.loc[
        ("urban streets in the province of Barcelona outside the city", "model")
    ]
    if ("Barcelona", "urban") in set(zip(misses.province, misses.zone)):
        _check(
            not _outside(city_streets)
            and _outside(rest_of_province)
            and float(rest_of_province.mean_predicted) > float(rest_of_province.prevalence),
            "in Barcelona city the urban estimates were inside the observed interval, and "
            "elsewhere in the province of Barcelona they ran high",
        )
    # The 24-hour definition against the 30-day one, in DGT's records for the same provinces.
    late = read_table("cat_dgt_late_deaths").set_index(["dimension", "level"])
    late_interurban = late.loc[("zone", "interurban road")]
    late_street = late.loc[("zone", "urban street")]
    late_pedestrian = late.loc[("crash type", "pedestrian struck")]
    late_other = late.loc[("crash type", "other")]
    # How many times the 24-hour fatal share the 30-day one is. The page compares these
    # proportional rises: in percentage points the interurban share can rise as much as the
    # urban one.
    rise = {
        name: float(row.fatal_share_30d) / float(row.fatal_share_24h)
        for name, row in (
            ("street", late_street),
            ("pedestrian", late_pedestrian),
            ("interurban", late_interurban),
        )
    }
    _check(
        float(late_street.share_fatal_within_24h) < float(late_interurban.share_fatal_within_24h)
        and float(late_pedestrian.share_fatal_within_24h) < float(late_other.share_fatal_within_24h)
        and min(rise["street"], rise["pedestrian"]) > rise["interurban"],
        "deaths after the first 24 hours are commoner after urban and pedestrian crashes, so a "
        "30-day count raises their fatal share proportionally more than the interurban one",
    )
    # The loss in the validation years of each of the published model's choices and of the option
    # it rejected, and how clearly the choice beat it.
    choice, rejected = str(published.specification), _other(str(published.specification))
    town = str(published.through_town)
    town_rejected = "model" if town == "average" else "average"
    with_provinces, without_provinces = (
        published[f"validation_log_loss_{name}_provinces"] for name in ("with", "without")
    )
    if not bool(published.provinces):
        with_provinces, without_provinces = without_provinces, with_provinces
    losses = {
        "specification": tuple(
            float(published[f"validation_log_loss_{name}"]) for name in (choice, rejected)
        ),
        "through_town": tuple(
            float(published[f"through_town_log_loss_{name}"]) for name in (town, town_rejected)
        ),
        "provinces": (float(with_provinces), float(without_provinces)),
    }
    _check(
        all(chosen < other for chosen, other in losses.values()),
        "each of the published model's choices predicted the validation years better than the "
        "option it rejected, by its log loss",
    )
    clear = {name: float(published[f"{name}_margin_low"]) > 0 for name in losses}
    chance = {
        name: "a difference beyond chance" if found else "a difference within chance"
        for name, found in clear.items()
    }

    slope = float(calc.calibration_slope)
    _check(
        0.8 < slope < 1.25 and abs(float(calc.mean_predicted) - float(calc.prevalence)) < 0.005,
        "the pooled estimates are calibrated on the nested test, within the project's rule",
    )
    _check(float(gap.high) < 0, "the model ranks crashes better than the table")
    _check(float(tree_gap.high) < 0.03, "the trees rank no more than slightly better")
    trees_compared = (
        "a little better"
        if float(tree_gap.low) > 0
        else "a little worse"
        if float(tree_gap.high) < 0
        else "neither better nor worse beyond chance"
    )
    ahead = yearly_scores.set_index("subset").roc_auc > table_years.roc_auc
    ahead_text = (
        f"and it is ahead in every year from {first_test} to {last_test}"
        if bool(ahead.all())
        else f"and it is ahead in {_words(int(ahead.sum()))} of the {_words(len(ahead))} years"
    )
    # The second table, which also splits by whether a heavy vehicle was involved.
    heavy_gap = comparison.loc[("road_x_crash_x_heavy_table", "roc_auc_minus_model")]
    heavy_table_years = scores[
        scores.subset.str.fullmatch(r"\d{4}") & (scores.estimator == "road_x_crash_x_heavy_table")
    ].set_index("subset")
    ahead_heavy = yearly_scores.set_index("subset").roc_auc > heavy_table_years.roc_auc
    ahead_heavy_text = (
        "and the model is ahead in every year"
        if bool(ahead_heavy.all())
        else f"and the model is ahead in {_words(int(ahead_heavy.sum()))} of the "
        f"{_words(len(ahead_heavy))} years"
    )
    _check(
        float(heavy_gap.high) < 0 and float(heavy_gap.low) > float(gap.low),
        "the model ranks crashes better than the table that also splits by heavy vehicle, by "
        "less than it beats the two-way table",
    )
    # The second table adds the input with the largest contrast, in either direction, of those
    # the two-way table does not split by (the road's contrast, for one, is larger).
    untabled = contrasts[
        (contrasts.base == "interurban") & ~contrasts.input.isin(TABLE_KEYS)
    ].set_index(["input", "level"])
    _check(
        np.log(untabled.ratio.astype(float)).abs().idxmax() == ("users", "heavy_vehicle"),
        "a heavy vehicle has the largest contrast of any input the two-way table leaves out",
    )
    _check(
        float(zone["interurban"].roc_auc) > float(zone["urban"].roc_auc) > 0.6,
        "the model ranks interurban crashes best, urban ones less well",
    )
    _check(
        float(zone["through_town"].roc_auc) <= float(zone_table["through_town"].roc_auc),
        "on roads through towns the model ranks no better than the table",
    )
    _check(
        float(calc.roc_auc) > max(float(z.roc_auc) for z in zone.values())
        and float(zone["interurban"].prevalence) > 2 * float(zone["urban"].prevalence),
        "the pooled score is above every zone's, and the zones' fatal shares differ widely",
    )
    _check(
        1.75 <= float(heavy.ratio) <= 2.25 and float(heavy.ratio_low) > 1.5,
        "a heavy vehicle goes with about twice the estimated share",
    )
    _check(
        interurban.ratio.astype(float).idxmax() == ("users", "heavy_vehicle"),
        "a heavy vehicle brings the largest estimated increase of any one input, the provinces "
        "included",
    )
    _check(float(junction.ratio_high) < 1, "a junction goes with a lower share")
    held, unsettled = _stability_lists(stability, stability_periods[:2])
    _check(
        bool(held) and bool(unsettled),
        "some worked examples hold in both periods and some do not",
    )
    rain = [stability.loc[(p, "weather", "heavy_rain_snow")] for p in stability_periods[:2]]
    run_off = [stability.loc[(p, "crash_type", "run_off_road")] for p in stability_periods[:2]]
    _check(
        len(unsettled) == 2
        and float(rain[0].ratio_high) < 1
        and float(rain[1].ratio_low) <= 1 <= float(rain[1].ratio_high)
        and float(run_off[0].ratio_low) <= 1 <= float(run_off[0].ratio_high)
        and float(run_off[1].ratio_low) > 1,
        "of the worked examples, only heavy rain or snow is clearly below 1 in the earlier "
        "period alone and only running off the road clearly above 1 in the later period alone",
    )
    heavy_label = EXAMPLES[0][2]
    _check(
        any(entry.startswith(heavy_label[:1].lower() + heavy_label[1:]) for entry in held),
        "the heavy-vehicle association holds in both periods",
    )
    _check(not misses.empty, "the estimates miss in some provinces and kinds of road")
    _check(
        bool(published.c_bracketed),
        "the published penalty lies inside the grid it was chosen from",
    )
    _check(
        bool((yearly.c_bracketed.astype(bool) | yearly.c_at_weak_limit.astype(bool)).all()),
        "every test year's chosen penalty lies inside its grid, or at its weak end where the "
        "validation loss had stopped changing",
    )
    _check(
        float(excluded.fatal_share) > float(fitted_all.fatal_share)
        and float(everything_interurban.fatal_share) < float(fitted_interurban.fatal_share),
        "the left-out crashes raise the overall fatal share and lower the interurban one",
    )
    top, bottom = _fifth(model_groups, True), _fifth(model_groups, False)
    top_table, bottom_table = _fifth(table_groups, True), _fifth(table_groups, False)
    _check(top > top_table and bottom < bottom_table, "the model separates the extremes better")
    _check(
        bool((left_out.roc_auc > left_out.table_roc_auc).all())
        and float(city.roc_auc) > float(city.table_roc_auc)
        and float(later.roc_auc) > float(later.table_roc_auc),
        "in every held-out test the model ranks the held-out crashes above the table",
    )
    # The summary and a heading call the ranking moderate: 0.5 is no better than chance and 1 is
    # perfect, and the score lies between 0.7 and 0.8.
    _check(0.7 < float(calc.roc_auc) < 0.8, "the model ranks crashes only moderately well")
    _check(
        not left_out_misses.empty and len(left_out_misses) < len(left_out),
        "with a province left out, the estimates miss in some provinces and not in others",
    )
    _check(
        float(city.mean_predicted) < float(city.observed_low),
        "fitted without Barcelona city, the model puts the city's fatal share too low",
    )
    _check(
        float(later.observed_low) <= float(later.mean_predicted) <= float(later.observed_high),
        "the estimate for the last year, fitted on the years before, lies inside the observed "
        "interval",
    )
    first_period, second_period = (p.replace("-", "–") for p in stability_periods[:2])

    # The road levels the file codes as such almost only in a few years, and the contrasts
    # refitted with the coding of the other years applied to every year.
    coding_years = read_table("cat_road_type_by_year")
    coded = sorted(
        int(y)
        for y in coding_years[
            (coding_years.source == CAT_SOURCE) & coding_years.file_codes_motorways.astype(bool)
        ].year.unique()
    )
    coded_period = f"{coded[0]}–{coded[-1]}"
    levels = read_table("sev_road_levels")
    levels = levels[levels.road.isin(CODED_SOME_YEARS)]
    level_all = levels.groupby("road").crashes.sum()
    level_coded = levels[levels.year.isin(coded)].groupby("road").crashes.sum()
    in_test = levels.year.between(int(first_test), int(last_test))
    level_test = levels[in_test].groupby("road").crashes.sum().reindex(CODED_SOME_YEARS).fillna(0)
    mostly_coded = level_coded.reindex(CODED_SOME_YEARS) > 0.8 * level_all.reindex(CODED_SOME_YEARS)
    _check(
        bool(mostly_coded.all())
        and float(level_test.sum()) < 0.01 * float(calc.n)
        and not set(coded) & set(range(int(first_test), int(last_test) + 1)),
        "the motorway and dual-carriageway levels rest almost only on the years that code them, "
        "and the test years hold hardly any such crash",
    )
    _check(
        not any(name == "road" and level in CODED_SOME_YEARS for name, level, _ in EXAMPLES),
        "no worked example uses the motorway or dual-carriageway level",
    )
    recoded = read_table("sev_road_coding").set_index(["input", "level"])
    shifts = [
        abs(float(recoded.loc[(name, level), "ratio"]) - float(interurban.loc[(name, level)].ratio))
        for name, level, _ in EXAMPLES
    ]
    widths = [
        float(interurban.loc[(name, level)].ratio_high - interurban.loc[(name, level)].ratio_low)
        for name, level, _ in EXAMPLES
    ]
    recoded_base = float(recoded.base_probability.iloc[0])
    _check(
        all(shift < width / 4 for shift, width in zip(shifts, widths))
        and abs(recoded_base - base) < 0.005,
        "with one road coding for every year, the worked examples and the reference crash move "
        "far less than their intervals",
    )
    largest_shift = max(shifts)
    # Every name above is a fact the page or its notes quote.
    return SimpleNamespace(**locals())


def _ranking_table(f: SimpleNamespace) -> str:
    rows = [("All crashes", f.calc, f.tab)] + [
        (ZONE_WORDS[key][:1].upper() + ZONE_WORDS[key][1:], f.zone[key], f.zone_table[key])
        for key in ("interurban", "urban", "through_town")
    ]
    frame = pd.DataFrame(
        {
            "Group": [label for label, _, _ in rows],
            "Crashes": [int(model.n) for _, model, _ in rows],
            "Fatal": [int(model.positives) for _, model, _ in rows],
            "Model": [float(model.roc_auc) for _, model, _ in rows],
            "Table": [float(lookup.roc_auc) for _, _, lookup in rows],
        }
    )
    return table(
        frame,
        f"ROC-AUC of the model and of a table of fatal shares by road and crash type, "
        f"{f.first_test}–{f.last_test}, each year predicted from the years before it. 0.5 is no "
        "better than chance and 1 a perfect ranking.",
        {"Crashes": "int", "Fatal": "int", "Model": "dec2", "Table": "dec2"},
    )


def _tests_table(f: SimpleNamespace) -> str:
    rows = pd.concat([f.tests.iloc[:1], f.left_out.reset_index(drop=True), f.tests.iloc[-1:]])
    labels = [
        f"Last year ({f.later.test_domain}) from the years before it",
        *[f"{name} left out" for name in f.left_out.index],
        "Barcelona city from the rest of Catalonia",
    ]
    frame = pd.DataFrame(
        {
            "Test": labels,
            "Crashes": rows.test_n.to_numpy(),
            "Fatal share": rows.test_prevalence.to_numpy(),
            "Estimated": rows.mean_predicted.to_numpy(),
            "Model": rows.roc_auc.to_numpy(),
            "Same model fitted in the test crashes": rows.in_domain_cv_roc_auc.to_numpy(),
            "Table": rows.table_roc_auc.to_numpy(),
        }
    )
    return table(
        frame,
        "The model on crashes left out of its fitting: the share estimated and observed to be "
        "fatal, and ROC-AUC beside the same model fitted and cross-validated in the test "
        "crashes and beside the table fitted on the training crashes.",
        {
            "Crashes": "int",
            "Fatal share": "pct",
            "Estimated": "pct",
            "Model": "dec2",
            "Same model fitted in the test crashes": "dec2",
            "Table": "dec2",
        },
    )


def page_severity_models(captions: dict[str, str]) -> str:
    f = _facts()
    body = summary(
        "Among crashes in Catalonia in which someone was killed or seriously injured, a "
        "statistical model estimates the share that were fatal (someone died within 24 hours) "
        "from the road, the conditions, the type of crash and who was involved. Predicting each "
        f"year from {f.first_test} to {f.last_test} from earlier years only, it matched the "
        "overall fatal share and ranked crashes better than a simple table, except on roads "
        f"through towns, but only moderately well (ROC-AUC {_auc(f.calc.roc_auc)}). A heavy "
        "vehicle involved goes with about twice the fatal share."
    )

    body += '<h2 id="heavy-vehicles">Crashes involving a heavy vehicle: about twice the fatal share</h2>'
    body += (
        "<p>Starting from a typical crash on a regional road and changing one thing at a time "
        "shows which circumstances the records associate with a fatal outcome. With a lorry or "
        f"bus involved, the estimated fatal share is {float(f.heavy.ratio):.2f} times that of "
        f"the same crash between cars (95% confidence interval {float(f.heavy.ratio_low):.2f}–"
        f"{float(f.heavy.ratio_high):.2f}), the largest estimated increase of any input. Averaged "
        "over "
        "the crashes it is fitted on, each as recorded but for the heavy vehicle, the model's "
        "estimate "
        f"with a lorry or bus involved is {float(f.average_heavy.ratio):.2f} times its estimate "
        f"without one ({float(f.average_heavy.ratio_low):.2f}–"
        f"{float(f.average_heavy.ratio_high):.2f}). A crash within a "
        f"junction carries {float(f.junction.ratio):.2f} times the share of one between "
        f"junctions. Refitted separately on {f.first_period} and on {f.second_period}, "
        f"the interval excluded 1, on the same side, in both periods for "
        f"{_words(len(f.held))} of the {_words(len(EXAMPLES))} changes below. For heavy rain or "
        f"snow it excluded 1 only in the earlier period, at {_ratio_text(f.rain[0])} and then "
        f"{_ratio_text(f.rain[1])}, and for running off the road only in the later, at "
        f"{_ratio_text(f.run_off[0])} and then {_ratio_text(f.run_off[1])}.</p>"
    )
    body += _examples_table(f.contrasts, f.base)
    rain_like = int(f.rain_row.crashes_like_scenario)
    body += (
        "<p>Every row but one describes a combination the records hold at least "
        f"{_fmt_int(f.fewest_like)} times: crashes with the changed circumstance, in clear "
        "daylight between 10:00 and 13:59 like the reference crash. Of the "
        f"{_fmt_int(f.rain_row.crashes_with_level)} interurban crashes recorded in heavy rain, "
        f"hail or snow, only {_words(rain_like)} {'was' if rain_like == 1 else 'were'} in clear "
        "daylight between 10:00 and 13:59, so that row carries the model's term for heavy rain "
        "to a combination the records barely hold.</p>"
    )
    other_words = SPECIFICATION_WORDS[_other(str(f.published.specification))]
    body += (
        "<p>The intervals cover only the uncertainty of the coefficients, for the choices the "
        "model was built with, and some of those choices move the estimates. The "
        f"{other_words} predicted the validation years "
        + ("less well" if f.clear["specification"] else "slightly less well")
        + f", {f.chance['specification']} (log loss {f.losses['specification'][1]:.4f} against "
        f"{f.losses['specification'][0]:.4f}); it puts the reference crash at "
        f"{_fmt_pct(f.other_form.base_probability)} and the "
        f"same crash with a heavy vehicle at {_fmt_pct(f.other_form.probability)} (ratio "
        f"{float(f.other_form.ratio):.2f}). The model also leaves out "
        f"{_fmt_int(f.excluded.crashes)} crashes whose road owner is recorded as “other” or "
        "left blank, a choice made after results on every year had been seen. Kept, with "
        "their network read from the road's name, they would put the reference crash at "
        f"{_fmt_pct(f.kept_by_name.base_probability)} and the same crash with a heavy vehicle "
        f"at {_fmt_pct(f.kept_by_name.probability)} (ratio {float(f.kept_by_name.ratio):.2f}); "
        f"kept in any of the {_words(len(f.left_out_ways))} ways tried, the reference crash "
        f"lies between {_fmt_pct(f.left_out_ways.base_probability.min())} and "
        f"{_fmt_pct(f.left_out_ways.base_probability.max())}.</p>"
    )
    body += (
        "<p>The model adds a heavy vehicle's term to those of the other road users involved. "
        "On urban streets the records do not bear that out: with a pedestrian, cyclist, moped "
        f"or motorcycle involved, {_fmt_pct(f.urban_vulnerable.share_with_heavy_vehicle)} of "
        "crashes with a lorry or bus were fatal against "
        f"{_fmt_pct(f.urban_vulnerable.share_without_heavy_vehicle)} of those without one, but "
        f"between motor vehicles alone {_fmt_pct(f.urban_motor.share_with_heavy_vehicle)} "
        f"against {_fmt_pct(f.urban_motor.share_without_heavy_vehicle)}. A term for a heavy "
        "vehicle together with such a road user improves the fit on urban streets "
        f"(likelihood-ratio test, {_p(f.urban_vulnerable.p_value)})"
        + (
            f" and, less clearly, on interurban roads ({_p(f.interurban_additive.p_value)})"
            if float(f.interurban_additive.p_value) < 0.05
            else f" but not clearly on interurban roads ({_p(f.interurban_additive.p_value)})"
        )
        + ". With that term the reference crash's ratio would be "
        f"{float(f.interaction.ratio):.2f}, and the downloadable contrasts give none for road "
        "users from the urban reference crash. In all these variants, and refitted on either "
        "period, the model puts the share with a heavy vehicle at about twice that without, from "
        f"{f.heavy_refits.min():.2f} to {f.heavy_refits.max():.2f} times.</p>"
    )
    body += evidence_note(
        "These compare crashes that had already killed or seriously injured someone: a smaller "
        "fatal share in heavy rain or at a junction does not make them safer, as they may bring "
        "more crashes that are less often fatal. A posted limit is not a speed. Each figure is "
        "an association in police records, not the effect of changing a road or a vehicle. "
        'All injury crashes in Spain are on <a href="severity.html">Crash circumstances in '
        "Spain</a>."
    )

    body += '<h2 id="ranking">It ranks crashes better than a table, but only moderately</h2>'
    body += (
        "<p>Each year was predicted by a model whose settings and coefficients came only from "
        "the years before it. The options those settings were chosen from, a starting level for "
        "each province among them, and the leaving out of crashes with an unnamed road owner "
        "were set after earlier results on these years had been seen. A two-way table of the "
        "fatal share of each road and crash type, fitted on the same years, is the benchmark "
        "set before the test. Over the "
        f"{_fmt_int(f.calc.n)} crashes of {f.first_test}–{f.last_test} the model's ROC-AUC, the "
        "chance that it rates a fatal crash above a non-fatal one, is "
        f"{_auc(f.calc.roc_auc)} and the table's {_auc(f.tab.roc_auc)}; the model's lead is "
        f"{_auc_gap(-f.gap.high)}–{_auc_gap(-f.gap.low)} (95% interval), {f.ahead_text}. "
        "Against a table that also splits by whether a heavy vehicle was involved, the largest "
        "contrast of any input the two-way table leaves out, the lead is smaller, "
        f"{_auc_gap(-f.heavy_gap.high)}–{_auc_gap(-f.heavy_gap.low)} (95% interval), "
        f"{f.ahead_heavy_text}. On roads "
        f"through towns it does not beat the table ({_auc(f.zone['through_town'].roc_auc)} "
        f"against {_auc(f.zone_table['through_town'].roc_auc)}). Within one kind of road the "
        "ranking is harder, because the kind of road alone separates many fatal crashes from "
        f"the rest: the model ranks interurban crashes best ({_auc(f.zone['interurban'].roc_auc)}) "
        f"and urban ones less well ({_auc(f.zone['urban'].roc_auc)}).</p>"
    )
    body += _ranking_table(f)
    body += (
        "<p>Of the fifth of crashes it "
        f"rated most likely to have been fatal, {_fmt_pct(f.top, 0)} were; of the fifth it "
        f"rated least likely, {_fmt_pct(f.bottom, 0)}. The table separates them less "
        f"({_fmt_pct(f.top_table, 0)} and {_fmt_pct(f.bottom_table, 0)}): the gain is real but "
        "modest. The model cannot say whether a crash will happen, only how often crashes like a "
        "given one were fatal once recorded with a death or serious injury.</p>"
    )

    body += (
        '<h2 id="later-years">The estimates matched later years overall, but not in every '
        "province</h2>"
    )
    body += figure(
        "sev1_predicted_observed",
        "Dot chart of the observed share of fatal crashes against the predicted chance, in ten "
        "equal groups for the model (filled dots) and for a table by road and crash type (hollow "
        f"dots). The model's groups run from about {_fmt_pct(f.model_groups.observed.min(), 0)} "
        f"to {_fmt_pct(f.model_groups.observed.max(), 0)} fatal, the table's from about "
        f"{_fmt_pct(f.table_groups.observed.min(), 0)} to "
        f"{_fmt_pct(f.table_groups.observed.max(), 0)}; every group's prediction lies within the "
        "95% interval of the share observed.",
        captions,
    )
    body += (
        f"<p>Over all the years the model estimated {_fmt_pct(f.calc.mean_predicted)} fatal, "
        f"and {_fmt_pct(f.calc.prevalence)} were "
        f"({_range(f.calc.observed_low, f.calc.observed_high)}); its calibration slope is "
        f"{_fmt_dec(f.slope, 2)}, where 1 means the estimates spread as widely as the outcomes."
        + (
            f" The mean estimate fell outside the observed interval in {_join(f.miss_years)}."
            if f.miss_years
            else ""
        )
        + " By province and kind of road the estimates were less close. "
        + _capitalised(_join([_miss_text(row) for row in f.misses.itertuples()]))
        + " the mean estimate fell outside the 95% interval of the observed share, so an "
        "estimate for those roads should not be taken at face value"
        + (
            "; "
            + _join([_miss_text(row) for row in f.edge.itertuples()])
            + ", the mean estimate lay just inside the interval."
            if not f.edge.empty
            else "."
        )
        + (
            " Within the province of Barcelona the urban miss lies outside the city: on "
            "Barcelona city's streets the estimates were close "
            f"({_estimate_text(f.city_streets, ', ')}), and on the province's other urban streets "
            f"they ran high ({_estimate_text(f.rest_of_province, ', ')})."
            if ("Barcelona", "urban") in set(zip(f.misses.province, f.misses.zone))
            else ""
        )
        + "</p>"
    )
    resolved = list(f.misses[f.misses.zone == "interurban"].province)
    body += (
        "<p>On interurban roads these results depend on the crashes left out for their owner "
        "field. They were far commoner in the test years than before, and in those years more "
        f"often fatal than the crashes kept in the province of {f.newly_outside[0]} but less "
        f"often in the other {_words(len(f.test_all) - 1)}. Scored with them too, whether their "
        "network is read from the road's name or all of them are put on the regional network, "
        "the same yearly estimates fall inside the observed interval on interurban roads in the "
        f"province{'s' if len(resolved) > 1 else ''} of {_join(resolved)}. In the province of "
        f"{f.newly_outside[0]} they fall {_position(f.newly_low)} under the first rule "
        f"({_estimate_text(f.newly_low, ', ')}) and {_position(f.newly_regional)} under the "
        f"second ({_fmt_pct(f.newly_regional.mean_predicted, _digits(f.newly_regional))}). "
        "Offered no starting level for each province, the same rule reaches the same ROC-AUC to "
        f"two decimals ({_auc(f.flat.roc_auc)}) but its estimates miss in "
        f"{_words(len(f.flat_misses))} of the "
        f"{_words(len(f.cells))} province-and-road groups instead of {_words(len(f.misses))}."
        "</p>"
    )

    body += '<h2 id="tested-within-catalonia">Tested only within Catalonia</h2>'
    body += (
        "<p>No other source records the model's inputs, so it has been tested only on crashes "
        "from the same file: the last year, fitted on the years before it, each province left "
        "out of the fitting in turn, and Barcelona city fitted on the rest of Catalonia. In "
        "every test it ranked the held-out crashes better than the table, but its estimate of "
        f"the fatal share missed for {_join(list(f.left_out_misses.index))}, and fitted without "
        f"Barcelona city it put the city's fatal share too low ({_fmt_pct(f.city.mean_predicted)} "
        f"estimated against {_fmt_pct(f.city.test_prevalence)} observed). The last year, "
        f"{f.later.test_domain}, was estimated at {_fmt_pct(f.later.mean_predicted)} against "
        f"{_fmt_pct(f.later.test_prevalence)} observed. The model should not be used for a "
        "place it was not fitted on.</p>"
    )
    body += _tests_table(f)
    body += figure(
        "sev2_held_out",
        "Dot chart of the model's ROC-AUC on crashes left out of its fitting, with 95% "
        "intervals, beside the same model fitted in the test crashes: the last year, each "
        "province in turn and Barcelona city.",
        captions,
    )
    body += limitation(
        f"The model describes crashes recorded in Catalonia in {f.first_year}–{f.last_year} "
        "on roads with a named owning network or of another type; the crashes on roads whose "
        "owner is recorded as “other” or left blank are left out. “Fatal” means a death within "
        "24 hours, the Catalan definition; Spain's official figures count deaths within 30 "
        "days. Later deaths are commoner after urban and pedestrian crashes: in DGT's records "
        f"for the four provinces in {str(f.late_street.years).replace('-', '–')}, "
        f"{_fmt_pct(f.late_street.share_fatal_within_24h, 0)} of crashes on urban streets with "
        "a death within 30 days had one within 24 hours, and "
        f"{_fmt_pct(f.late_pedestrian.share_fatal_within_24h, 0)} of those in which a pedestrian "
        f"was struck, against {_fmt_pct(f.late_interurban.share_fatal_within_24h, 0)} on "
        "interurban roads. A count within 30 days would therefore raise the fatal share of urban "
        "and pedestrian crashes proportionally more than that of interurban ones: in those "
        f"records it is {_fmt_dec(f.rise['street'], 2)} times the 24-hour share on urban "
        f"streets and {_fmt_dec(f.rise['pedestrian'], 2)} times for crashes in which a "
        f"pedestrian was struck, against {_fmt_dec(f.rise['interurban'], 2)} times on "
        "interurban roads. The estimates are shares of recorded severe crashes, not the chance "
        "that a person in a crash dies."
    )
    body += downloads(
        [
            (
                "sev_contrasts",
                "one input changed at a time, with the number of recorded crashes like each",
            ),
            ("sev_sensitivity", "the contrasts when one choice is made otherwise"),
            ("sev_additivity", "heavy vehicles with and without a vulnerable road user"),
            ("sev_stability", "the contrasts on earlier and later years"),
            ("sev_coefficients", "coefficients and bootstrap standard errors"),
            ("sev_rolling_scores", "scores by year, zone, province and Barcelona city"),
            ("sev_comparison", "differences between the model, the trees and the two tables"),
            ("sev_calibration", "predicted against observed, by tenth"),
            ("sev_tests", "years and places left out of the fitting"),
            ("sev_geography", "provinces and Barcelona city's urban streets left out"),
            ("sev_population", "the crashes left out and the fatal share"),
            (
                "sev_left_out_scores",
                "scores with the crashes left out scored too, under two rules for their network",
            ),
            ("sev_choices", "the settings chosen for each test year and for the model"),
        ],
        method=("data.html#how-the-model-was-built", "how the model was built"),
    )
    return render_page(
        "severity-models",
        "Catalan crash severity model",
        "How well a model of crashes in Catalonia tells which crashes with a death or serious "
        "injury were fatal, and which circumstances it associates with a fatal outcome.",
        body,
    )


def technical_notes(captions: dict[str, str]) -> str:
    """How the Catalan severity model was built, for the methodology page."""
    del captions
    f = _facts()
    published, yearly = f.published, f.yearly
    final_grid_low = _fmt_c(published.c_lowest_tried)
    final_grid_high = _fmt_c(published.c_highest_tried)
    specification = (
        "one term for each other input, the same on every kind of road"
        if published.specification == "common"
        else "one term for each other input, which may differ between urban streets and "
        "interurban roads"
    )
    losses, chance = f.losses, f.chance
    shares = {period: f.excluded_share[period] for period in f.periods}
    others = [p for p in f.test_all.index if p != f.newly_outside[0]]
    return (
        '<h2 id="how-the-model-was-built">How the Catalan severity model was built</h2>'
        f"<p>The model is a penalised logistic regression fitted to the {_fmt_int(f.fitted_all.crashes)} "
        f"crashes of {f.first_year}–{f.last_year} in the Servei Català de Trànsit's file. It has "
        "a starting level for each zone (urban street, road through a town, interurban road) "
        f"in each province, and {specification}. Its settings were chosen by the rule used for "
        f"every test year: fitted on {published.train_years.replace('-', '–')} and scored on "
        f"{published.validation_years.replace('-', '–')}, the "
        f"{SPECIFICATION_WORDS[published.specification]} predicted those years "
        + ("better than" if f.clear["specification"] else "slightly better than")
        + f" the {SPECIFICATION_WORDS[f.rejected]} (log loss {losses['specification'][0]:.4f} "
        f"against {losses['specification'][1]:.4f}, {chance['specification']}), with a penalty "
        "setting C of "
        f"{_fmt_c(published.c)} (a smaller C penalises the terms more strongly), chosen from "
        f"values between {final_grid_low} and {final_grid_high} (the grid is extended by "
        "half-decades while its best value lies at an end, as far as "
        f"{_fmt_c(C_LIMITS[0])} and {_fmt_c(C_LIMITS[1])}) and better than its neighbours on "
        "both sides; "
        + (
            "roads through towns get the average fatal share of such roads in the province, "
            "which predicted those years "
            if published.through_town == "average"
            else "roads through towns get the model's estimate, which predicted those years "
        )
        + ("better than" if f.clear["through_town"] else "slightly better than")
        + f" the {f.town_rejected} (log loss {losses['through_town'][0]:.3f} against "
        f"{losses['through_town'][1]:.3f} on "
        f"{_fmt_int(published.through_town_validation_crashes)} crashes, "
        f"{chance['through_town']}); "
        + (
            "and each province has a starting level of its own because that predicted those "
            "years better than one level per zone for all of Catalonia "
            if bool(published.provinces)
            else "and the provinces share one starting level per zone because that predicted "
            "those years better than a level for each "
        )
        + f"(log loss {losses['provinces'][0]:.4f} against {losses['provinces'][1]:.4f}, "
        f"{chance['provinces']}). The options the rule chooses from, and the leaving out of "
        "the crashes described below, were set after earlier, unnested results on the test "
        "years had been seen. "
        + "In the test years the same rule chose the model whose terms may differ by kind of "
        f"road in {_words(int((yearly.specification == 'by_zone').sum()))} of the "
        f"{_words(len(yearly))} years, with C from {_fmt_c(yearly.c.min())} to "
        f"{_fmt_c(yearly.c.max())}, and a starting level for each province in "
        f"{_words(int(yearly.provinces.astype(bool).sum()))}"
        + (
            f"; in {_join([str(y) for y in f.at_limit.fit])} "
            "the best penalty was the weakest the grid allows, where the validation loss had "
            "stopped changing, so that year's model is in effect unpenalised"
            if len(f.at_limit)
            else ""
        )
        + ". Its intervals come from refitting it on crashes resampled with replacement.</p>"
        "<p>Left out are "
        f"{_fmt_int(f.excluded.crashes)} crashes on conventional roads whose owner is recorded "
        "as “other” or left blank: a blank owner is far commoner on fatal records and “other” "
        "on non-fatal ones, so the field records how a crash was documented, not the road. "
        "The estimates, the averages and the tests therefore describe crashes on roads with a "
        "named owning network or of another type. The choice to leave them out was made after "
        "results on every year, the test years included, had been seen. They were "
        f"{_fmt_pct(shares[f.periods[0]].min(), 0).removesuffix('%')}–"
        f"{_fmt_pct(shares[f.periods[0]].max(), 0)} of each province's interurban crashes in "
        f"{f.periods[0].replace('-', '–')} and "
        f"{_fmt_pct(shares[f.test_period].min(), 0).removesuffix('%')}–"
        f"{_fmt_pct(shares[f.test_period].max(), 0)} in {f.test_period.replace('-', '–')}, "
        "and in those years leaving them out lowers the interurban fatal share of the "
        f"province of {f.newly_outside[0]} from "
        f"{_fmt_pct(f.test_all.fatal_share[f.newly_outside[0]])} to "
        f"{_fmt_pct(f.test_kept.fatal_share[f.newly_outside[0]])} and raises it in the others: "
        + _join(
            [
                f"from {_fmt_pct(f.test_all.fatal_share[p])} to "
                f"{_fmt_pct(f.test_kept.fatal_share[p])} in {p}"
                for p in others
            ]
        )
        + ". Kept, with their network read from the road's name, they would put the model "
        f"page's reference crash at {_fmt_pct(f.kept_by_name.base_probability)} instead of "
        f"{_fmt_pct(f.base)} and the same crash with a heavy vehicle at "
        f"{_fmt_pct(f.kept_by_name.probability)} instead of {_fmt_pct(f.heavy.probability)} "
        f"(ratio {float(f.kept_by_name.ratio):.2f} instead of {float(f.heavy.ratio):.2f}). "
        "The crashes left out were fatal in "
        f"{_fmt_pct(f.excluded.fatal_share)} of cases. With them, "
        f"{_fmt_pct(f.everything.fatal_share)} of all crashes would count as fatal instead of "
        f"{_fmt_pct(f.fitted_all.fatal_share)}, and "
        f"{_fmt_pct(f.everything_interurban.fatal_share)} of interurban crashes instead of "
        f"{_fmt_pct(f.fitted_interurban.fatal_share)}.</p>"
        "<p>The file codes motorways and dual carriageways as such almost only in "
        f'{f.coded_period} (<a href="#coding-breaks">coding breaks</a>). Of the crashes the '
        f"model is fitted on, {_fmt_int(f.level_coded['motorway'])} of the "
        f"{_fmt_int(f.level_all['motorway'])} at its motorway level and "
        f"{_fmt_int(f.level_coded['dual_carriageway'])} of the "
        f"{_fmt_int(f.level_all['dual_carriageway'])} at its dual-carriageway level are from "
        f"those years, and the test years {f.first_test}–{f.last_test} hold only "
        f"{_fmt_int(f.level_test['motorway'])} and "
        f"{_fmt_int(f.level_test['dual_carriageway'])} "
        '(<a href="tables/sev_road_levels.csv">crashes by road level and year</a>). In the other '
        "years crashes on motorways and dual carriageways count under the conventional road of "
        "their owner network, the regional network of the reference crash among them. The "
        'contrasts for the two levels in the <a href="tables/sev_contrasts.csv">table of '
        "contrasts</a> therefore describe almost only crashes of those years, and no estimate on "
        "the model page uses them. Refitted with the file's coding of the other years applied to "
        "every year, which counts each motorway and dual-carriageway crash under the "
        "conventional road of its owner network (or leaves it out where none is named, as on "
        "conventional roads), the ratios of the worked examples on the model page move by at "
        f"most {f.largest_shift:.2f}, far less than the widths of their intervals, and the "
        f"reference crash's estimated fatal share from {_fmt_pct(f.base)} to "
        f'{_fmt_pct(f.recoded_base)} (<a href="tables/sev_road_coding.csv">contrasts refitted '
        "with one coding</a>).</p>"
        "<p>A more flexible method, gradient-boosted trees, ranked crashes "
        f"{f.trees_compared} ({_auc(f.trees.roc_auc)}) but gives no interval for an estimate and "
        f"cannot be read term by term, so the logistic model is the one published. The method "
        f'is described in the <a href="{MODEL_DOC}">model note</a>.</p>'
    )
