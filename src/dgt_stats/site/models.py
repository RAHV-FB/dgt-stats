"""Crash severity: how well a model of Catalonia's severe crashes tells which were fatal.

One page: a heavy vehicle's association with a fatal outcome averaged over the crashes, one crash
with a circumstance changed at a time beside what was recorded of the crashes like it, how well the
model ranks crashes against a table of fatal shares by road and crash type, its calibration, where
it misses, and the tests on years and places left out of its fitting, all within Catalonia.
``technical_notes`` says how the model was built, for the methodology page.

Every number is read from the ``sev_*`` tables, and many qualitative sentences are checked against
them. The method is in ``docs/SEVERITY_MODEL.md``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from dgt_stats.metrics import share_ratio
from dgt_stats.severity_model import (
    ANY_UNSPECIFIED,
    AVERAGE_BASE,
    AVERAGE_ZONE_BASES,
    C_LIMITS,
    LEFT_OUT_HANDLINGS,
    LEFT_OUT_NETWORKS,
    NIGHT_CODED_DAY,
    OTHER_SPECIFICATION,
    PUBLISHED,
    RAIN_CODED_DRY,
    WITH_FRONT_SIDE_CARS,
    WITH_FRONT_SIDE_VEHICLES,
    WITHOUT_SURFACE_AND_LIGHTING,
    WORKED_EXAMPLES,
    ZONES,
)
from dgt_stats.site.components import (
    DOCS_URL,
    _fmt_dec,
    _fmt_int,
    _fmt_pct,
    _join,
    _ordinal,
    downloads,
    evidence_note,
    figure,
    figure_ref,
    limitation,
    read_table,
    render_page,
    summary,
    table,
)

MODEL_DOC = f"{DOCS_URL}/SEVERITY_MODEL.md"
# The worked examples (``severity_model.WORKED_EXAMPLES``) and the rows' names: each changes one
# circumstance of the reference crash, a front-side collision between two cars or vans.
HEAVY = ("users", "heavy_vehicle")
RUN_OFF = ("crash_type", "run_off_road")
PEDESTRIAN = ("crash_type", "pedestrian_struck")
HEAD_ON = ("crash_type", "head_on")
JUNCTION = ("junction", "junction")
LOW_LIMIT = ("speed_limit", "40_50")
URBAN_STREET = ("road", "urban_street")
EXAMPLE_NAMES = {
    HEAVY: "A heavy vehicle (truck or bus) in place of one of the cars",
    RUN_OFF: "One car alone ran off the road",
    PEDESTRIAN: "A pedestrian struck by a car",
    HEAD_ON: "A head-on collision",
    JUNCTION: "Within a junction",
    LOW_LIMIT: "A posted limit of 40–50 km/h",
    URBAN_STREET: "On an urban street",
}
EXAMPLES = tuple((*example, EXAMPLE_NAMES[example]) for example in WORKED_EXAMPLES)
REFERENCE = ("reference", "reference")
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
# The specification the published model rejected, as the other form in which its terms were tried.
OTHER_FORM_WORDS = {
    "common": "with the same terms on every kind of road",
    "by_zone": "with terms that may differ between urban streets and interurban roads",
}
# The rows of sev_population the page quotes.
FITTED = "fitted (named owner network or not a conventional road)"
EXCLUDED = "excluded: both"
EVERYTHING = "all crashes in the file"
# The way of keeping the left-out crashes that the page quotes, a key of LEFT_OUT_HANDLINGS.
KEPT_BY_NAME = "kept, network read from the road's name"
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


def _examples_table(contrasts: pd.DataFrame, nearest: pd.DataFrame) -> str:
    """The reference crash and the worked examples: what the model estimates for each, and beside
    it what was recorded of the crashes nearest to it and the model's mean for those crashes."""
    interurban = contrasts[contrasts.base == "interurban"].set_index(["input", "level"])
    base = interurban.iloc[0]
    estimates = {
        REFERENCE: (base.base_probability, base.base_probability_low, base.base_probability_high)
    }
    ratios = {REFERENCE: "1"}
    for example in WORKED_EXAMPLES:
        row = interurban.loc[example]
        estimates[example] = (row.probability, row.probability_low, row.probability_high)
        ratios[example] = _ratio_text(row)
    rows = []
    for example, label in {REFERENCE: "(the reference crash)", **EXAMPLE_NAMES}.items():
        share, low, high = estimates[example]
        like = nearest.loc[example]
        rows.append(
            {
                "The reference crash, changed in one respect": label,
                "Estimated fatal share (95% interval)": (
                    f"{_fmt_pct(share)} ({_range(low, high)})"
                ),
                "Times the reference (95% interval)": ratios[example],
                "Nearest crashes recorded": _fmt_int(like.crashes),
                "Their recorded fatal share (95% interval)": (
                    f"{_fmt_pct(like.fatal_share)} "
                    f"({_range(like.fatal_share_low, like.fatal_share_high)})"
                ),
                "Mean estimate for them": _fmt_pct(like.model_mean),
            }
        )
    return table(
        pd.DataFrame(rows),
        "Estimated and recorded share of crashes that were fatal, among crashes with a death or "
        "serious injury. The reference crash is a front-side collision between two cars or vans on "
        "a conventional regional road in the province of Barcelona, between junctions, in "
        "daylight, fine weather and on a dry surface, between 10:00 and 13:59, where no limit was "
        "posted and the generic limit for the type of road applied. Each row changes one "
        "circumstance, and with it the number of vehicles or "
        "the pedestrian it implies. The nearest crashes are those recorded in the same zone "
        "(interurban roads or urban streets) with the row's crash type, position at a junction, "
        "number of vehicles and road users, and in the row that changes it the posted limit; "
        "their other circumstances vary.",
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


def _end(row: pd.Series, digits: int) -> str | None:
    """The end of the 95% interval of the observed share, lower or upper, that the mean estimate
    cannot be told from when both are printed as percentages with ``digits`` decimals."""
    estimate, low, high = (
        round(100 * float(value), digits)
        for value in (row.mean_predicted, row.observed_low, row.observed_high)
    )
    return "lower" if estimate == low else "upper" if estimate == high else None


def _digits(row: pd.Series) -> int:
    """Decimals for a percentage estimate and its observed interval: one, or two where one would
    print the estimate at an end of the interval and two do not. Where two would as well, it is
    printed with one, and the words beside it say that it lies at that end (:func:`_position`)."""
    return 2 if _end(row, 1) and not _end(row, 2) else 1


def _position(row: pd.Series, interval: str = "it") -> str:
    """Where the mean estimate lies against the 95% interval of the observed share."""
    if float(row.mean_predicted) < float(row.observed_low):
        return f"below {interval}"
    if float(row.mean_predicted) > float(row.observed_high):
        return f"above {interval}"
    if end := _end(row, 2):
        return f"at its {end} end" if interval == "it" else f"at {interval}'s {end} end"
    return f"{'just ' if _inside_by(row) < EDGE else ''}inside {interval}"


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
    """'on interurban roads in the province of Girona (x% estimated and y% observed, interval)'."""
    return f"{_place(row)} ({_estimate_text(row, ', ')})"


def _edge_text(row: pd.Series) -> str:
    """:func:`_miss_text` after where in the interval the estimate lies: "just inside the
    interval on …" or "at the interval's upper end on …"."""
    return f"{_position(row, 'the interval')} {_miss_text(row)}"


def _ratio_text(row: pd.Series, between: str = " (") -> str:
    """'0.63 (0.45–0.88)': a ratio with its 95% interval, which ``between`` opens."""
    return (
        f"{float(row.ratio):.2f}{between}{float(row.ratio_low):.2f}–{float(row.ratio_high):.2f}"
        f"{')' if between.endswith('(') else ''}"
    )


def _p(value: float) -> str:
    """A p-value as the page prints it, in HTML."""
    return "p &lt; 0.001" if float(value) < 0.001 else f"p = {float(value):.2f}"


def _stability_lists(
    stability: pd.DataFrame, periods: list[str]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """The worked examples whose 95% interval excludes 1 on the same side in models fitted
    separately on each period (held), and the others."""
    held, unsettled = [], []
    for example in WORKED_EXAMPLES:
        rows = [stability.loc[(period, *example)] for period in periods]
        above = all(float(r.ratio_low) > 1 for r in rows)
        below = all(float(r.ratio_high) < 1 for r in rows)
        (held if above or below else unsettled).append(example)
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
    span = _pooled(scores)
    leads = read_table("sev_comparison").set_index(["subset", "estimator", "metric"])
    comparison = leads.loc[span]
    calibration = read_table("sev_calibration")
    contrasts = read_table("sev_contrasts")
    choices = read_table("sev_choices")
    tests = read_table("sev_tests")
    population_rows = read_table("sev_population")
    population = population_rows[
        (population_rows.province == "all") & (population_rows.period == "all")
    ].set_index(["population", "zone"])
    refits = read_table("sev_stability")
    stability = refits[refits.base == "interurban"].set_index(["subset", "input", "level"])
    years = read_table("cat_frequency").year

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
    urban = contrasts[contrasts.base == "urban"].set_index(["input", "level"])
    heavy, junction = interurban.loc[HEAVY], interurban.loc[JUNCTION]
    gap = comparison.loc[("road_x_crash_table", "roc_auc_minus_model")]
    town_gap = leads.loc[
        (ZONE_SUBSETS["through_town"], "road_x_crash_table", "roc_auc_minus_model")
    ]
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
    close_groups = model_groups[inside & (model_groups.apply(_inside_by, axis=1) < EDGE)]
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

    # The headline: a heavy vehicle averaged over every fitted crash, in the published model, in
    # its variants and in the refits on each half of the years.
    average_heavy = contrasts[contrasts.base == AVERAGE_BASE].set_index(["input", "level"])
    average_heavy = average_heavy.loc[HEAVY]
    _check(
        1.75 <= float(average_heavy.ratio) <= 2.25 and float(average_heavy.ratio_low) > 1.5,
        "averaged over every fitted crash, a heavy vehicle goes with about twice the estimate",
    )
    # The same average within one kind of road, where the model's terms may differ.
    average_by_zone = {
        zone: contrasts[contrasts.base == base].set_index(["input", "level"]).loc[HEAVY]
        for zone, base in AVERAGE_ZONE_BASES.items()
    }
    _check(
        all(float(row.ratio_low) > 1 for row in average_by_zone.values())
        and float(average_by_zone["urban"].ratio) > float(average_by_zone["interurban"].ratio),
        "averaged over one kind of road, a heavy vehicle goes with a clearly higher estimate on "
        "each, by a higher ratio on urban streets than on interurban roads",
    )
    variants = read_table("sev_sensitivity")
    averages = variants[variants.base == AVERAGE_BASE].set_index("variant").ratio.astype(float)
    period_averages = refits[refits.base == AVERAGE_BASE].set_index("subset").ratio.astype(float)
    average_refits = pd.concat([averages, period_averages.loc[stability_periods]])
    _check(
        len(stability_periods) == 2 and bool(average_refits.between(1.75, 2.25).all()),
        "in every variant and in both periods' refits a heavy vehicle goes with about twice the "
        "estimate, averaged over every crash fitted",
    )
    # The worked examples when one choice is made otherwise.
    from_reference = variants[variants.base == "interurban"]
    variant_heavy = from_reference[
        (from_reference.input == HEAVY[0]) & (from_reference.level == HEAVY[1])
    ].set_index("variant")
    kept_by_name = variant_heavy.loc[KEPT_BY_NAME]
    other_form = variant_heavy.loc[OTHER_SPECIFICATION]
    left_out_ways = variant_heavy.loc[list(LEFT_OUT_HANDLINGS)]
    variant_ratios = from_reference.set_index(["variant", "input", "level"]).ratio.astype(float)
    _check(
        abs(float(variant_heavy.loc[PUBLISHED].ratio) - float(heavy.ratio)) < 1e-9
        and abs(float(variant_heavy.loc[PUBLISHED].base_probability) - base) < 1e-9
        and abs(float(averages[PUBLISHED]) - float(average_heavy.ratio)) < 1e-9,
        "the sensitivity table starts from the published model",
    )

    def moved(variant: str) -> list[tuple[str, str]]:
        """The worked examples whose ratio in ``variant`` lies outside the published interval."""
        return [
            example
            for example in WORKED_EXAMPLES
            if not float(interurban.loc[example].ratio_low)
            <= float(variant_ratios.loc[(variant, *example)])
            <= float(interurban.loc[example].ratio_high)
        ]

    _check(
        moved(OTHER_SPECIFICATION) == [LOW_LIMIT, URBAN_STREET],
        "under the other specification the ratios of a posted limit of 40-50 km/h and of an "
        "urban street, and of no other worked example, lie outside their intervals",
    )
    _check(
        float(other_form.base_probability) < float(interurban.base_probability_low.iloc[0]),
        "under the other specification the reference crash's share lies below its interval",
    )
    _check(
        moved(KEPT_BY_NAME) == [RUN_OFF]
        and float(variant_ratios.loc[(KEPT_BY_NAME, *RUN_OFF)])
        < float(interurban.loc[RUN_OFF].ratio_low),
        "with the left-out crashes kept by their road's name, the ratio of a car running off the "
        "road, and of no other worked example, lies outside its interval, below it",
    )
    # The recorded crashes nearest the reference crash and each example, beside the model's mean
    # for them, and the refits with a term for the reference's kind of collision.
    nearest = read_table("sev_nearest_crashes").set_index(["input", "level"])
    like_reference, like_urban = nearest.loc[REFERENCE], nearest.loc[URBAN_STREET]
    off = [
        example
        for example, row in nearest.iterrows()
        if not float(row.fatal_share_low) <= float(row.model_mean) <= float(row.fatal_share_high)
    ]
    _check(
        off == [REFERENCE, URBAN_STREET]
        and bool((nearest.loc[off].model_mean < nearest.loc[off].fatal_share).all()),
        "the model's mean lies outside the recorded interval for the crashes nearest the "
        "reference and the urban street, below it, and for no other row of the table",
    )
    _check(
        all(
            share_ratio(row.fatal, row.crashes, like_reference.fatal, like_reference.crashes)[2] < 1
            for row in (nearest.loc[HEAD_ON], nearest.loc[RUN_OFF])
        ),
        "in the records, head-on collisions and single cars running off the road were less often "
        "fatal than collisions like the reference, beyond chance",
    )
    # How often the interval of each worked example's ratio holds the model's own ratio, in outcomes
    # drawn from the model and refitted (``severity_model.interval_coverage``).
    coverage = read_table("sev_interval_coverage").set_index(["input", "level"])
    coverage_sets = int(coverage.simulated_sets.iloc[0])
    coverage_street = coverage.loc[URBAN_STREET]
    coverage_others = coverage.drop(index=[REFERENCE, URBAN_STREET]).ratio_coverage
    coverage_shift = np.log(coverage.mean_refitted_ratio / coverage.ratio).drop(index=REFERENCE)
    _check(
        float(coverage_street.ratio_coverage) < 0.93 <= coverage_others.min()
        and coverage_shift.abs().idxmax() == URBAN_STREET
        and float(coverage_street.ratio) < float(coverage_street.mean_refitted_ratio) < 1,
        "in outcomes drawn from the model, the penalty pulls the urban street's ratio towards 1, "
        "more than any other worked example's, and its interval holds the model's own less often "
        "than 95%, while those of the others hold theirs about that often",
    )
    # Each worked example's ratio as the records alone would give it, with its interval.
    recorded_ratios = {
        example: share_ratio(
            nearest.loc[example].fatal,
            nearest.loc[example].crashes,
            like_reference.fatal,
            like_reference.crashes,
        )
        for example in WORKED_EXAMPLES
    }
    _check(
        [
            example
            for example, (recorded, _, _) in recorded_ratios.items()
            if float(interurban.loc[example].ratio) <= recorded
        ]
        == [URBAN_STREET]
        and float(interurban.loc[URBAN_STREET].ratio) > recorded_ratios[URBAN_STREET][1]
        and float(like_urban.model_mean / like_urban.fatal_share)
        < float(like_reference.model_mean / like_reference.fatal_share),
        "every worked example's ratio lies above that of the recorded shares but the urban "
        "street's, which lies below it within chance, that crash being put too low by a larger "
        "factor than the reference",
    )
    with_term = [WITH_FRONT_SIDE_CARS, WITH_FRONT_SIDE_VEHICLES]
    raised = interurban.loc[[HEAD_ON, RUN_OFF, PEDESTRIAN]]
    term_ratios = {
        example: [float(variant_ratios.loc[(name, *example)]) for name in with_term]
        for example in (*raised.index, HEAVY, URBAN_STREET)
    }
    without_rise = [ratio for example in raised.index for ratio in term_ratios[example]]
    _check(
        bool((raised.ratio_low > 1).all())
        and all(set(moved(name)) == set(term_ratios) for name in with_term)
        and all(
            max(ratios) < float(interurban.loc[example].ratio_low)
            for example, ratios in term_ratios.items()
        )
        and min(term_ratios[HEAVY]) > 1
        and len({f"{ratio:.2f}" for ratio in term_ratios[URBAN_STREET]}) == 1,
        "with a term for collisions like the reference, the ratios of a head-on collision, a car "
        "running off the road, a pedestrian struck, a heavy vehicle and an urban street, and of no "
        "other worked example, fall below their intervals, a heavy vehicle's to above 1",
    )
    _check(
        all(abs(float(averages[name] / averages[PUBLISHED]) - 1) < 0.05 for name in with_term),
        "with such a term the ratio averaged over every fitted crash moves by less than a "
        "twentieth",
    )
    # Whether a heavy vehicle's term adds to the other road users' as the model assumes.
    additive = read_table("sev_additivity").set_index(["zone", "vulnerable_user", "units"])
    urban_vulnerable = additive.loc[("urban", True, "any")]
    urban_collisions = additive.loc[("urban", False, "two or more")]
    interurban_additive = additive.loc[("interurban", True, "any")]
    _check(
        float(urban_vulnerable.p_value) < 0.001
        and float(urban_vulnerable.ratio_low) > 2
        and float(urban_collisions.ratio) < float(urban_vulnerable.ratio) / 2
        and float(interurban_additive.p_value) > float(urban_vulnerable.p_value),
        "on urban streets a heavy vehicle goes with a far higher fatal share where a pedestrian, "
        "cyclist, moped or motorcycle is involved and with less than half that ratio in crashes "
        "of two or more vehicles without one, and a term for it improves the fit there more "
        "clearly than on interurban roads",
    )
    _check(
        float(urban_collisions.ratio_low) <= 1 <= float(urban_collisions.ratio_high),
        "in urban crashes of two or more vehicles without such a road user, the fatal shares with "
        "and without a heavy vehicle differ within chance",
    )
    # How many recorded crashes share the reference's light and hours, whatever else they are.
    examples = interurban.loc[list(WORKED_EXAMPLES)]
    fewest_like = int(examples.crashes_like_scenario.min())
    # The same changes from the reference crash on an urban street.
    urban_junction, urban_head_on, urban_limit = (
        urban.loc[example] for example in (JUNCTION, HEAD_ON, LOW_LIMIT)
    )
    _check(
        all(float(r.ratio_low) <= 1 <= float(r.ratio_high) for r in (urban_junction, urban_head_on))
        and float(urban_limit.ratio_low) > 1,
        "on an urban street the model finds no clear difference within a junction or for a "
        "head-on collision, and a higher share at a posted limit of 40-50 km/h",
    )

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
        bool((excluded_share[test_period] >= 1.5 * excluded_share[periods[0]]).all())
        and list(deadlier[deadlier].index) == [newly_outside[0]],
        "the left-out crashes became far commoner in the test years, at least one and a half times "
        "as common in every province, and only in one province were they more often fatal than the "
        "crashes kept",
    )
    # What the owner field records of the interurban crashes: a blank against the outcome, and
    # "other" against it.
    blank, other_owner = (
        population.loc[(f"excluded: owner {name}", "interurban roads")]
        for name in ("blank", "recorded as other")
    )
    file_others = everything_interurban.crashes - everything_interurban.fatal
    _check(
        blank.fatal / everything_interurban.fatal >= 2 * (blank.crashes - blank.fatal) / file_others
        and (other_owner.crashes - other_owner.fatal) / file_others
        >= 2 * other_owner.fatal / everything_interurban.fatal,
        "a blank owner is far commoner on fatal records and an owner recorded as other on "
        "non-fatal ones, each at least twice as common",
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
    _check(
        float(gap.low) > -0.05,
        "the model's lead over the table is modest, below 0.05 in ROC-AUC even at the far end of "
        "its interval",
    )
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
    # The model's lead over that table within each kind of road.
    zone_heavy_gap = {
        name: leads.loc[(f"zone: {name}", "road_x_crash_x_heavy_table", "roc_auc_minus_model")]
        for name in ZONES
    }
    _check(
        float(zone["interurban"].roc_auc) == max(float(z.roc_auc) for z in zone.values())
        and float(zone["interurban"].roc_auc) > float(zone["urban"].roc_auc) > 0.6,
        "the model ranks interurban crashes best, urban ones less well",
    )
    _check(
        float(town_gap.low) < 0 < float(town_gap.high),
        "on roads through towns the crashes are too few to tell whether the model or the table "
        "ranks better",
    )
    _check(
        [name for name, row in zone_heavy_gap.items() if float(row.high) < 0] == ["interurban"]
        and all(float(row.low) < 0 for row in zone_heavy_gap.values()),
        "within a kind of road the model ranks crashes better than the table that also splits by "
        "heavy vehicle beyond chance on interurban roads alone",
    )
    _check(
        float(calc.roc_auc) > max(float(z.roc_auc) for z in zone.values())
        and float(zone["interurban"].prevalence) > 2 * float(zone["urban"].prevalence),
        "the pooled score is above every zone's, and the zones' fatal shares differ widely",
    )
    _check(float(junction.ratio_high) < 1, "a junction goes with a lower share")
    held, unsettled = _stability_lists(stability, stability_periods)
    run_off = [stability.loc[(period, *RUN_OFF)] for period in stability_periods]
    _check(
        unsettled == [RUN_OFF]
        and HEAVY in held
        and float(run_off[0].ratio_low) <= 1 <= float(run_off[0].ratio_high)
        and float(run_off[1].ratio_low) > 1,
        "of the worked examples, only running off the road is clear in one period alone, the "
        "later, above 1; the others, a heavy vehicle's among them, hold in both",
    )
    _check(not misses.empty, "the estimates miss in some provinces and kinds of road")
    _check(
        not any(_end(row, 2) for row in (*misses.itertuples(), rest_of_province, newly_low)),
        "the estimates that lie outside their interval are printed apart from its ends",
    )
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
        not any(name == "road" and level in CODED_SOME_YEARS for name, level in WORKED_EXAMPLES),
        "no worked example uses the motorway or dual-carriageway level",
    )
    recoded = read_table("sev_road_coding").set_index(["input", "level"])
    recoded_base = float(recoded.base_probability.iloc[0])
    # The surface and the lighting, which the file codes unreliably: from one year on, most of the
    # interurban crashes in rain that the model is fitted on are coded as on a dry road.
    coding = read_table("sev_condition_coding").set_index(["check", "year"])
    rain, night = coding.loc[RAIN_CODED_DRY], coding.loc[NIGHT_CODED_DAY]
    dry_share = rain.fitted_coded_so / rain.fitted
    dry_from = int((dry_share > 0.5).idxmax())  # the first such year, or the first of all
    rain_since, night_all = rain.loc[dry_from:].sum(), night.sum()
    _check(
        bool((dry_share.loc[dry_from:] > 0.5).all())
        and bool((dry_share.loc[: dry_from - 1] < 0.1).all())
        and float(rain_since.fitted_coded_so / rain_since.fitted) > 0.75,
        "from one year on the file codes most crashes in rain on interurban roads as on a dry "
        "surface, and hardly any before it",
    )

    def by_outcome(row: pd.Series) -> float:
        """The p-value of Fisher's test that a code is as common on the fatal crashes as on the
        others, among the crashes the model is fitted on."""
        fatal, others = row.fitted_fatal_coded_so, row.fitted_coded_so - row.fitted_fatal_coded_so
        counts = [
            [fatal, row.fitted_fatal - fatal],
            [others, row.fitted - row.fitted_fatal - others],
        ]
        return float(stats.fisher_exact(counts).pvalue)

    _check(
        by_outcome(rain_since) > 0.05 and by_outcome(night_all) > 0.05,
        "neither rain coded as a dry surface nor the night coded as daylight is commoner or rarer "
        "among fatal crashes, beyond chance",
    )
    # What refitting without those two inputs, or with one road coding for every year, does.
    published_ratios = interurban.ratio.astype(float).loc[list(WORKED_EXAMPLES)]
    widths = (interurban.ratio_high - interurban.ratio_low).loc[list(WORKED_EXAMPLES)]
    shifts = {
        "conditions": (
            variant_ratios.loc[WITHOUT_SURFACE_AND_LIGHTING].loc[list(WORKED_EXAMPLES)]
            - published_ratios
        ).abs(),
        "roads": (recoded.ratio.loc[list(WORKED_EXAMPLES)] - published_ratios).abs(),
    }
    _check(
        all(bool((shift < widths / 4).all()) for shift in shifts.values())
        and abs(recoded_base - base) < 0.005
        and abs(float(averages[WITHOUT_SURFACE_AND_LIGHTING] - averages[PUBLISHED])) < 0.05,
        "without the road surface and the lighting, and with one road coding for every year, the "
        "worked examples move far less than their intervals, and so do the reference crash and "
        "the averaged ratio",
    )
    largest_shift = {name: float(shift.max()) for name, shift in shifts.items()}
    # The values read as a reference level because the field was not specified.
    unspecified = read_table("sev_unspecified").set_index("input").loc[ANY_UNSPECIFIED]
    _check(
        int(unspecified.fatal) == 0 and int(unspecified.crashes) < 0.001 * int(fitted_all.crashes),
        "hardly any fitted crash has a value read as a reference level because it was not "
        "specified, and none of them was fatal",
    )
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
            "ROC-AUC, model": [float(model.roc_auc) for _, model, _ in rows],
            "ROC-AUC, table": [float(lookup.roc_auc) for _, _, lookup in rows],
        }
    )
    return table(
        frame,
        f"ROC-AUC of the model and of a table of fatal shares by road and crash type, "
        f"{f.first_test}–{f.last_test}, each year predicted from the years before it. 0.5 is no "
        "better than chance and 1 a perfect ranking.",
        {"Crashes": "int", "Fatal": "int", "ROC-AUC, model": "dec2", "ROC-AUC, table": "dec2"},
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
            "ROC-AUC, model": rows.roc_auc.to_numpy(),
            "ROC-AUC, same model fitted in the test crashes": rows.in_domain_cv_roc_auc.to_numpy(),
            "ROC-AUC, table": rows.table_roc_auc.to_numpy(),
        }
    )
    return table(
        frame,
        "The model tested on a year and on places left out of its fitting. The columns give the "
        "share of the test crashes that were fatal and the model's estimate of it, then the "
        "ROC-AUC of the model, of the same model fitted and cross-validated in the test crashes, "
        "and of the table fitted on the training crashes.",
        {
            "Crashes": "int",
            "Fatal share": "pct",
            "Estimated": "pct",
            "ROC-AUC, model": "dec2",
            "ROC-AUC, same model fitted in the test crashes": "dec2",
            "ROC-AUC, table": "dec2",
        },
    )


def page_severity_models(captions: dict[str, str]) -> str:
    f = _facts()
    body = summary(
        "In Catalonia's crashes with a death or serious injury, a statistical model estimates the "
        "share that were fatal (someone died within 24 hours) from the road, conditions, crash "
        f"type and who was involved. Predicting each of {f.first_test}–{f.last_test} from earlier "
        "years, it matched the overall share and ranked crashes better than a table by road and "
        "crash type, but only moderately well: it rates a fatal crash above a non-fatal one "
        f"{_fmt_pct(f.calc.roc_auc, 0)} of the time. A heavy vehicle involved goes with about "
        "twice the fatal share, averaged over the crashes recorded."
    )

    body += '<h2 id="heavy-vehicles">Crashes involving a heavy vehicle: about twice the fatal share</h2>'
    body += (
        f"<p>Averaged over the {_fmt_int(f.fitted_all.crashes)} crashes it is fitted on, each as "
        "recorded but for the heavy vehicle, the model's estimated fatal share with a truck or "
        f"bus involved is {float(f.average_heavy.ratio):.2f} times its estimate without one (95% "
        f"interval {float(f.average_heavy.ratio_low):.2f}–"
        f"{float(f.average_heavy.ratio_high):.2f}). It is about twice in every version of the "
        f"model tried, from {f.average_refits.min():.2f} to {f.average_refits.max():.2f} times: "
        f"with further terms, {OTHER_FORM_WORDS[f.rejected]}, without the road surface and the "
        "lighting, with the crashes the model leaves out kept, and refitted on "
        f"{f.first_period} or on {f.second_period} alone.</p>"
        "<p>By kind of road the averaged ratio is "
        f"{_ratio_text(f.average_by_zone['urban'])} on urban streets, "
        f"{_ratio_text(f.average_by_zone['interurban'])} on interurban roads and "
        f"{_ratio_text(f.average_by_zone['through_town'])} on roads through towns, where the "
        "published model gives the provincial average instead. On urban streets the records show a "
        "clear excess only where a pedestrian, a cyclist or a rider was involved "
        '(<a href="#other-choices">below</a>).</p>'
        "<p>Each average changes the heavy vehicle alone and keeps the recorded number of vehicles "
        "and pedestrians, so it also reads the model's term in crashes that could not hold one more, "
        "such as those of one car: it shows what the model's terms do, not a crash that can "
        "happen.</p>"
    )
    body += (
        "<p>The table below starts from one crash on a regional road and changes one circumstance "
        "at a time. Beside each estimate stand the records: the share that was fatal among the "
        "crashes of the same kind, and the model's mean estimate for those crashes. Each changed "
        f"circumstance was recorded on at least {_fmt_int(f.fewest_like)} crashes in clear "
        "daylight between 10:00 and 13:59, as in the reference crash, whatever their crash type "
        "and road users.</p>"
    )
    body += _examples_table(f.contrasts, f.nearest)
    body += (
        "<p>The model puts the reference crash too low: of the "
        f"{_fmt_int(f.like_reference.crashes)} recorded collisions like it "
        f"{_fmt_pct(f.like_reference.fatal_share)} were fatal, against a mean estimate of "
        f"{_fmt_pct(f.like_reference.model_mean)}. That raises the ratios to it, and all but the "
        "urban street's lie above those of the recorded shares. The model puts the crash on an "
        "urban street too low by a larger factor "
        f"({_fmt_pct(f.like_urban.fatal_share)} of {_fmt_int(f.like_urban.crashes)} recorded, "
        f"{_fmt_pct(f.like_urban.model_mean)} estimated), so its ratio lies below, though the gap "
        "is within chance. In the records, head-on collisions and single cars running off the road "
        "were fatal less often than collisions like the reference, not more.</p>"
    )
    body += (
        "<p>With terms for such collisions added to the model, "
        f"{_words(len(f.term_ratios))} of the table's ratios fall below their intervals: those of a "
        "head-on collision, a car running off the road and a pedestrian struck, from "
        f"{float(f.raised.ratio.min()):.2f}–{float(f.raised.ratio.max()):.2f} to "
        f"{min(f.without_rise):.2f}–{max(f.without_rise):.2f}; a heavy vehicle's, from "
        f"{float(f.heavy.ratio):.2f} to "
        f"{' or '.join(f'{ratio:.2f}' for ratio in f.term_ratios[HEAVY])}, depending on the terms; "
        f"and an urban street's, from {float(f.interurban.loc[URBAN_STREET].ratio):.2f} to "
        f"{f.term_ratios[URBAN_STREET][0]:.2f}. The published model has no such terms: they were "
        "found on every year, the test years included, so none is left to test them on. The "
        "average over all crashes hardly depends on them ("
        f"{' or '.join(f'{float(f.averages[name]):.2f}' for name in f.with_term)} with them, "
        f"{float(f.average_heavy.ratio):.2f} without).</p>"
    )
    body += '<h3 id="other-choices">What else moves these estimates</h3>'
    body += (
        "<p>From the interurban reference crash, one within a junction carries "
        f"{float(f.junction.ratio):.2f} times the share of one between junctions. From the same "
        "crash on an urban street the model finds no clear difference within a junction "
        f"({_ratio_text(f.urban_junction, ', ')}) or for a head-on collision "
        f"({_ratio_text(f.urban_head_on, ', ')}), and a higher share at a posted limit of "
        "40–50 km/h than where the generic limit applied "
        f"({_ratio_text(f.urban_limit, ', ')}).</p>"
        f"<p>Refitted separately on {f.first_period} and on {f.second_period}, "
        f"{_words(len(f.held))} of the "
        f"{_words(len(EXAMPLES))} ratios in the table keep an interval on the same side of 1. "
        "That of a car running off the road is clear only in the later years, at "
        f"{_ratio_text(f.run_off[0])} and then {_ratio_text(f.run_off[1])}.</p>"
    )
    other_words = SPECIFICATION_WORDS[_other(str(f.published.specification))]
    reference = f.interurban.iloc[0]

    def ratio_in(variant: str, example: tuple[str, str]) -> str:
        return f"{float(f.variant_ratios.loc[(variant, *example)]):.2f}"

    body += (
        "<p>The estimates' intervals cover only the uncertainty of the model's coefficients, for "
        "the choices it was built with, and some of those choices move the estimates. The "
        f"{other_words} predicted {f.published.validation_years.replace('-', '–')}, the years "
        "used to choose between the two, "
        + ("less well" if f.clear["specification"] else "slightly less well")
        + f", {f.chance['specification']}. It puts the reference crash at "
        f"{_fmt_pct(f.other_form.base_probability)}, below its interval "
        f"({_range(reference.base_probability_low, reference.base_probability_high)}), and two "
        "ratios outside theirs: "
        f"{ratio_in(OTHER_SPECIFICATION, URBAN_STREET)} instead of "
        f"{float(f.interurban.loc[URBAN_STREET].ratio):.2f} on an urban street, and "
        f"{ratio_in(OTHER_SPECIFICATION, LOW_LIMIT)} instead of "
        f"{float(f.interurban.loc[LOW_LIMIT].ratio):.2f} at a posted limit of 40–50 km/h.</p>"
        "<p>The penalty that steadies the model also pulls its terms towards no difference, most "
        f"on an urban street. In {_fmt_int(f.coverage_sets)} sets of outcomes drawn from the model "
        "itself, each refitted, that row's ratio averaged "
        f"{float(f.coverage_street.mean_refitted_ratio):.2f} where the model's own is "
        f"{float(f.coverage_street.ratio):.2f}, and its 95% interval held the model's own in "
        f"{_fmt_int(round(f.coverage_sets * f.coverage_street.ratio_coverage))} of them. Those of "
        "the other rows held theirs in "
        f"{_fmt_int(round(f.coverage_sets * f.coverage_others.min()))}–"
        f"{_fmt_int(round(f.coverage_sets * f.coverage_others.max()))}.</p>"
    )
    body += (
        f"<p>The model also leaves out {_fmt_int(f.excluded.crashes)} crashes on conventional "
        "roads whose owner is recorded as “other” or left blank, a choice made after results on "
        "every year had been seen. Kept, with their network read from the road's name, they would "
        f"put the reference crash at {_fmt_pct(f.kept_by_name.base_probability)} and the same "
        f"crash with a heavy vehicle at {_fmt_pct(f.kept_by_name.probability)} (ratio "
        f"{float(f.kept_by_name.ratio):.2f}), and the ratio of a car running off the road at "
        f"{ratio_in(KEPT_BY_NAME, RUN_OFF)}, below its interval. Kept in any of the "
        f"{_words(len(f.left_out_ways))} ways tried, the reference crash lies between "
        f"{_fmt_pct(f.left_out_ways.base_probability.min())} and "
        f"{_fmt_pct(f.left_out_ways.base_probability.max())}.</p>"
    )
    vulnerable, collisions = f.urban_vulnerable, f.urban_collisions
    body += (
        "<p>The model adds a heavy vehicle's term to those of the other road users involved. "
        "On urban streets the records do not bear that out. With a pedestrian, cyclist, moped "
        f"or motorcycle involved, {_fmt_pct(vulnerable.share_with_heavy_vehicle)} of "
        "crashes with a truck or bus were fatal against "
        f"{_fmt_pct(vulnerable.share_without_heavy_vehicle)} of those without one; in crashes of "
        "two or more vehicles with no such road user, "
        f"{_fmt_pct(collisions.share_with_heavy_vehicle)} ("
        + _range(collisions.share_with_heavy_vehicle_low, collisions.share_with_heavy_vehicle_high)
        + f") against {_fmt_pct(collisions.share_without_heavy_vehicle)} ("
        + _range(
            collisions.share_without_heavy_vehicle_low,
            collisions.share_without_heavy_vehicle_high,
        )
        + "), a difference within chance.</p>"
        "<p>A term for a heavy vehicle together with such a road user improves the fit on urban "
        f"streets ({_p(vulnerable.p_value)})"
        + (
            f" and, less clearly, on interurban roads ({_p(f.interurban_additive.p_value)})"
            if float(f.interurban_additive.p_value) < 0.05
            else f" but not clearly on interurban roads ({_p(f.interurban_additive.p_value)})"
        )
        + ".</p>"
    )
    body += evidence_note(
        "These compare crashes that had already killed or seriously injured someone: a smaller "
        "estimated fatal share within a junction does not make junctions safer, as they may bring "
        "more crashes that are less often fatal. A posted limit is not a speed. Each figure is "
        "an association in police records, not the effect of changing a road or a vehicle. "
        'All injury crashes in Spain are on <a href="severity.html">Crash circumstances in '
        "Spain</a>."
    )

    body += '<h2 id="ranking">It ranks crashes better than a table, but only moderately</h2>'
    body += (
        "<p>Each year was predicted by a model whose settings and coefficients came only from "
        "the years before it. The benchmark is a two-way table of the fatal share of each road "
        "and crash type, fitted on the same years. Over the "
        f"{_fmt_int(f.calc.n)} crashes of {f.first_test}–{f.last_test} the model's ROC-AUC, the "
        "chance that it rates a fatal crash above a non-fatal one, each picked at random, is "
        f"{_auc(f.calc.roc_auc)} and the table's {_auc(f.tab.roc_auc)} (the table below); the "
        f"model's lead is {_auc_gap(-f.gap.high)}–{_auc_gap(-f.gap.low)} (95% interval), "
        f"{f.ahead_text}.</p>"
        "<p>Against a table that also splits by whether a heavy vehicle was involved, which the "
        "model associates with about twice the fatal share, the lead is smaller, "
        f"{_auc_gap(-f.heavy_gap.high)}–{_auc_gap(-f.heavy_gap.low)} (95% interval), "
        f"{f.ahead_heavy_text}. Two choices were set after earlier results on these years had "
        "been seen: which settings to try, a starting level for each province among them, and "
        "leaving out crashes on conventional roads with an unnamed owner.</p>"
        "<p>Within one kind of road the ranking is harder, because the kind of road alone "
        "separates many fatal crashes from the rest: the model ranks interurban crashes best "
        f"({_auc(f.zone['interurban'].roc_auc)}) and urban ones less well "
        f"({_auc(f.zone['urban'].roc_auc)}). On roads through towns it reaches "
        f"{_auc(f.zone['through_town'].roc_auc)} and the table "
        f"{_auc(f.zone_table['through_town'].roc_auc)}, but the "
        f"{_fmt_int(f.zone['through_town'].n)} crashes there, "
        f"{_fmt_int(f.zone['through_town'].positives)} of them fatal, are too few to tell which "
        "ranks better: the model's lead lies between "
        f"{_auc_gap(-f.town_gap.high)} and {_auc_gap(-f.town_gap.low)} (95% interval).</p>"
        "<p>Against the table that also splits by heavy vehicle, the lead within one kind of road "
        "is clear only on interurban roads "
        f"({_auc_gap(-f.zone_heavy_gap['interurban'].high)}–"
        f"{_auc_gap(-f.zone_heavy_gap['interurban'].low)}, 95% interval). On urban streets it lies "
        f"between {_auc_gap(-f.zone_heavy_gap['urban'].high)} and "
        f"{_auc_gap(-f.zone_heavy_gap['urban'].low)} and on roads through towns between "
        f"{_auc_gap(-f.zone_heavy_gap['through_town'].high)} and "
        f"{_auc_gap(-f.zone_heavy_gap['through_town'].low)}, so the records cannot tell there "
        "which ranks better.</p>"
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
        "95% interval of the share observed"
        + "".join(
            f", that of the model's {_ordinal(int(row.group))} group just inside it "
            f"({_estimate_text(row.rename({'observed': 'prevalence'}), ', ')})"
            for _, row in f.close_groups.iterrows()
        )
        + ".",
        captions,
    )
    body += (
        "<p>In each tenth of the crashes, ranked by the model's estimate, the mean estimate lies "
        "inside the 95% interval of the share observed "
        f"(Figure {figure_ref('sev1_predicted_observed')})"
        + "".join(
            f", in the {_ordinal(int(row.group))} only just "
            f"({_estimate_text(row.rename({'observed': 'prevalence'}), ', ')})"
            for _, row in f.close_groups.iterrows()
        )
        + ". "
        f"Over all the years the model estimated {_fmt_pct(f.calc.mean_predicted)} fatal, "
        f"and {_fmt_pct(f.calc.prevalence)} were "
        f"({_range(f.calc.observed_low, f.calc.observed_high)}); its calibration slope is "
        f"{_fmt_dec(f.slope, 2)} (95% interval {_fmt_dec(f.calc.calibration_slope_low, 2)}–"
        f"{_fmt_dec(f.calc.calibration_slope_high, 2)}), where 1 means the estimates spread as "
        "widely as the outcomes."
        + (
            f" The mean estimate fell outside the observed interval in {_join(f.miss_years)}."
            if f.miss_years
            else ""
        )
        + "</p><p>By province and kind of road the estimates were less close. The mean estimate "
        "fell outside the 95% interval of the observed share "
        + _join([_miss_text(row) for row in f.misses.itertuples()])
        + ", so an estimate for those roads should not be taken at face value."
        + (
            f" It lay {_join([_edge_text(row) for row in f.edge.itertuples()])}."
            if not f.edge.empty
            else ""
        )
        + (
            "</p><p>The urban miss in the province of Barcelona lies outside the city: on "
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
        f"often in the other {_words(len(f.test_all) - 1)}.</p>"
        "<p>Scored with them too, whether their "
        "network is read from the road's name or all of them are put on the regional network, "
        "the same yearly estimates fall inside the observed interval on interurban roads in the "
        f"province{'s' if len(resolved) > 1 else ''} of {_join(resolved)}. In the province of "
        f"{f.newly_outside[0]} they fall {_position(f.newly_low)} under the first rule "
        f"({_estimate_text(f.newly_low, ', ')}) and {_position(f.newly_regional)} under the "
        f"second ({_fmt_pct(f.newly_regional.mean_predicted, _digits(f.newly_regional))}).</p>"
        "<p>Offered no starting level for each province, the same rule reaches the same ROC-AUC to "
        f"two decimals ({_auc(f.flat.roc_auc)}) but its estimates miss in "
        f"{_words(len(f.flat_misses))} of the "
        f"{_words(len(f.cells))} province-and-road groups instead of {_words(len(f.misses))}."
        "</p>"
    )

    body += '<h2 id="tested-within-catalonia">Tested only within Catalonia</h2>'
    body += (
        "<p>No other source records all the model's inputs (the records of DGT, Spain's traffic "
        "authority, lack the posted limit and the kinds of vehicle involved), so it has been "
        "tested only on crashes from the same file: the last year, fitted on the years before it, "
        "each province left out of the fitting in turn, and Barcelona city fitted on the rest of "
        "Catalonia. In every test it ranked the held-out crashes better than the table by road "
        "and crash type did (the table below), and "
        f"Figure {figure_ref('sev2_held_out')} draws its ROC-AUC with a 95% interval.</p>"
        f"<p>It estimated the fatal share of the last year, {f.later.test_domain}, at "
        f"{_fmt_pct(f.later.mean_predicted)}, against {_fmt_pct(f.later.test_prevalence)} "
        f"observed, but its estimate missed for {_join(list(f.left_out_misses.index))} left out "
        "in turn, and fitted without Barcelona city it put the city's fatal share too low "
        f"({_fmt_pct(f.city.mean_predicted)} estimated against "
        f"{_fmt_pct(f.city.test_prevalence)} observed). The model should not be used for a place "
        "it was not fitted on.</p>"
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
        "The model describes crashes with a death or serious injury recorded in Catalonia in "
        f"{f.first_year}–{f.last_year}, without those on conventional roads whose owner is "
        "recorded as “other” or left blank. Its estimates are shares of such crashes, not the "
        "chance that a person in a crash dies. “Fatal” means a death within 24 hours, the Catalan "
        "definition; Spain's official figures count deaths within 30 days.",
        "Later deaths are commoner after urban and pedestrian crashes: in DGT's records "
        f"for the four provinces in {str(f.late_street.years).replace('-', '–')}, "
        f"{_fmt_pct(f.late_street.share_fatal_within_24h, 0)} of crashes on urban streets with "
        "a death within 30 days had one within 24 hours, and "
        f"{_fmt_pct(f.late_pedestrian.share_fatal_within_24h, 0)} of those in which a pedestrian "
        f"was struck, against {_fmt_pct(f.late_interurban.share_fatal_within_24h, 0)} on "
        "interurban roads.",
        "A count within 30 days would therefore raise the fatal share of urban "
        "and pedestrian crashes proportionally more than that of interurban ones: among those "
        "records' crashes with a death or serious injury within 24 hours it is "
        f"{_fmt_dec(f.rise['street'], 2)} times the 24-hour share on urban "
        f"streets and {_fmt_dec(f.rise['pedestrian'], 2)} times for crashes in which a "
        f"pedestrian was struck, against {_fmt_dec(f.rise['interurban'], 2)} times on "
        "interurban roads.",
        "The file codes some of the inputs unreliably. Of the crashes the model is fitted on, "
        f"{_fmt_int(f.rain_since.fitted_coded_so)} of the {_fmt_int(f.rain_since.fitted)} in rain "
        f"on interurban roads since {f.dry_from} are coded as on a dry surface, and "
        f"{_fmt_int(f.night_all.fitted_coded_so)} of the {_fmt_int(f.night_all.fitted)} between "
        "01:00 and 04:59 as in daylight.",
        "In most years crashes on motorways and dual carriageways are coded as on conventional "
        "roads, so what the model reads as a regional road, as in the reference crash, includes "
        "some of them. Refitted without the surface and the lighting, or with every "
        "year's roads coded alike, the ratios in the first table move by at most "
        f"{f.largest_shift['conditions']:.2f} and {f.largest_shift['roads']:.2f} "
        '(<a href="data.html#how-the-model-was-built">how the model was built</a>).',
    )
    body += downloads(
        [
            (
                "sev_contrasts",
                "one circumstance changed at a time, with the number of recorded crashes with each",
            ),
            (
                "sev_nearest_crashes",
                "the recorded crashes nearest each worked example beside the model's mean",
            ),
            (
                "sev_interval_coverage",
                "how often the worked examples' intervals hold the model's own values",
            ),
            ("sev_sensitivity", "the contrasts when one choice is made otherwise"),
            ("sev_additivity", "heavy vehicles with and without a vulnerable road user"),
            ("sev_stability", "the contrasts on earlier and later years"),
            (
                "sev_condition_coding",
                "how the file codes the road surface and the lighting, by year",
            ),
            ("sev_coefficients", "coefficients and bootstrap standard errors"),
            ("sev_rolling_scores", "scores by year, zone, province and Barcelona city"),
            (
                "sev_comparison",
                "differences between the model, the trees and the two tables, and by kind of road",
            ),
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
    average = float(f.averages[PUBLISHED])
    without_conditions = float(f.averages[WITHOUT_SURFACE_AND_LIGHTING])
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
        f"most {f.largest_shift['roads']:.2f}, far less than the widths of their intervals, and "
        f"the reference crash's estimated fatal share from {_fmt_pct(f.base)} to "
        f'{_fmt_pct(f.recoded_base)} (<a href="tables/sev_road_coding.csv">contrasts refitted '
        "with one coding</a>).</p>"
        "<p>The file also codes the road surface and the lighting unreliably, and differently "
        'from one year to another (<a href="#coding-breaks">coding breaks</a>). Unlike the owner '
        "of a road, neither is clearly miscoded more often on fatal crashes or on the others. "
        f"Of the fitted crashes in rain on interurban roads since {f.dry_from}, "
        f"{_fmt_int(f.rain_since.fitted_fatal_coded_so)} of the "
        f"{_fmt_int(f.rain_since.fitted_fatal)} fatal ones and "
        f"{_fmt_int(f.rain_since.fitted_coded_so - f.rain_since.fitted_fatal_coded_so)} of the "
        f"{_fmt_int(f.rain_since.fitted - f.rain_since.fitted_fatal)} others are coded as on a dry "
        "surface; of the fitted crashes between 01:00 and 04:59, "
        f"{_fmt_int(f.night_all.fitted_fatal_coded_so)} of the "
        f"{_fmt_int(f.night_all.fitted_fatal)} fatal ones and "
        f"{_fmt_int(f.night_all.fitted_coded_so - f.night_all.fitted_fatal_coded_so)} of the "
        f"{_fmt_int(f.night_all.fitted - f.night_all.fitted_fatal)} others are coded as in "
        "daylight. "
        'Both differences are within chance (<a href="tables/sev_condition_coding.csv">coding by '
        "year</a>). The model "
        "therefore reads both fields. Refitted without them, its averaged ratio for a heavy "
        "vehicle "
        + (
            f"stays at {average:.2f}"
            if f"{average:.2f}" == f"{without_conditions:.2f}"
            else f"goes from {average:.2f} to {without_conditions:.2f}"
        )
        + ", and the ratios of the worked examples move by at most "
        f"{f.largest_shift['conditions']:.2f}.</p>"
        "<p>A value the file gives as not specified is read as its field's reference level "
        "(daylight, fine weather or a dry surface), or as “other” for the crash type, and a "
        "posted limit that cannot be right as the generic limit. "
        f"{_fmt_int(f.unspecified.crashes)} of the {_fmt_int(f.fitted_all.crashes)} crashes have "
        "such a value, none of them fatal, too few to estimate a term of their own "
        '(<a href="tables/sev_unspecified.csv">values not specified</a>). The file counts heavy '
        "vehicles without defining them: the model page reads them as trucks and buses.</p>"
        "<p>A more flexible method, gradient-boosted trees, ranked crashes "
        f"{f.trees_compared} ({_auc(f.trees.roc_auc)}) but gives no interval for an estimate and "
        f"cannot be read term by term, so the logistic model is the one published. The method "
        f'is described in the <a href="{MODEL_DOC}">model note</a>.</p>'
    )
