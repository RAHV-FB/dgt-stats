"""The driver risk comparison: car drivers of two age groups, or men and women, side by side.

Question: how often private-car drivers of one group are involved in injury crashes, or die in
them, compared with another group. Population: drivers of private cars in Spain (taxis and
ride-hailing cars excluded). Unit: the driver involved in an injury crash.

Two kinds of result are kept apart. Rates per licence holder and deaths per 1,000 drivers
involved are observed: counts of drivers in DGT's statistical tables over licence holders or over
the drivers involved, with 95% intervals for chance in the counts alone. Rates per kilometre are
estimates: DGT records no distance by the driver's age, so the kilometres come from travel
surveys (the average of the Barcelona and Madrid age profiles). Each is shown as the drivers page
shows it (``risk_national_ranges``, formatted by :func:`dgt_stats.site.numbers.per_km_ratio`):
with its 95% sampling interval, the range across the alternative assumptions, and what the two
together establish against drivers aged 45-64, or for men against women (:func:`verdict`, one rule
for both), the interval read at the precision its Monte Carlo errors allow
(:func:`dgt_stats.site.numbers.side_of_one`). The figures for 65-74 and 75 and over also carry the
condition they rest on, the Madrid survey's split of the 65-and-over kilometres at 75. The tool
offers no choice of assumptions; the methodology page sets them out.

The ratio of men to women at 18 and over is crude: it also reflects the different ages of the two.
The ratio at equal age stands beside it on every measure, as on the drivers page.
Involvement counts every driver in a crash, whoever caused it; it does not measure
responsibility.
"""

from __future__ import annotations

import math

import pandas as pd
from scipy import stats

from dgt_stats import driver_risk, edm2018
from dgt_stats.exposure_risk import national, ranges
from dgt_stats.site.components import DOWNLOADS_MARKER, esc, read_table
from dgt_stats.site.drivers import WORDS
from dgt_stats.site.numbers import (
    ABOVE,
    BELOW,
    INCLUDES,
    REACHES,
    _driver_numbers,
    end_reach,
    mc_digits,
    mc_interval,
    per_km_ratio,
    side_of_one,
)
from dgt_stats.site.tool_frame import tool_page

Z = stats.norm.ppf(0.975)
AGE_LABELS = {
    "18-29": "18–29",
    "30-44": "30–44",
    "45-64": "45–64",
    "65+": "65 and over",
    "65-74": "65–74",
    "75+": "75 and over",
}
REFERENCE = "45-64"
# How closely the tool's intervals of deaths once involved must match the linked table's: they
# differ only by the normal quantile, exact here and 1.96 there, a few parts in a million.
PAIR_TOLERANCE = 1e-4
# The level of the test of one ratio of men to women for every pooled year, below which the years'
# own ratios stand in place of the interval.
YEARS_APART_LEVEL = 0.05
PROFILE_GROUPS = ("18-29", "30-44", "45-64", "65+")
ADULT_LABEL = "18 and over"
# The age groups whose ratio of men to women per km the tool's text reads, and so the ones its
# chart draws, by measure: of deaths per km it reads the ratio at 18 and over alone.
SEX_AGES = {"involved_per_km": PROFILE_GROUPS, "killed_per_km": ()}
# The groups whose kilometres split the 65-and-over kilometres at 75 as the Madrid survey does.
SPLIT_GROUPS = ("65-74", "75+")
# Groups made of others: 65 and over is the drivers aged 65-74 and 75 and over together.
PARTS = {"65+": SPLIT_GROUPS}
# The per-km measures: the measure's name in ``risk_national_ranges``, its ratio's columns in
# ``risk_national_rates`` and what the drivers did.
PER_KM = {
    "involved_per_km": ("involved per km", "involved_ratio", "were involved in injury crashes"),
    "killed_per_km": ("killed per km", "killed_ratio", "were killed"),
}
# What a ratio per km establishes, of an age group to drivers aged 45-64 or of men to women
# (:func:`verdict`).
HIGHER, LOWER = "higher under every assumption", "lower under every assumption"
SUGGESTED_HIGHER, SUGGESTED_LOWER = "higher, only suggested", "lower, only suggested"
INDISTINCT, UNSETTLED = "cannot be told apart", "not established"


def _check(holds: bool, claim: str) -> None:
    if not holds:
        raise ValueError(f"driver risk comparison: the tables no longer support: {claim}")


def verdict(row: pd.Series, se_low: float, se_high: float, part_crosses: bool = False) -> str:
    """What a ratio per km establishes against its reference: for an age group, a row of
    ``risk_national_ranges`` against drivers aged 45-64; for men, their ratio to women
    (:func:`sex_ratio`). ``se_low`` and ``se_high`` are the Monte Carlo errors of its sampling
    interval's ends. The two cannot be told apart when the interval includes 1 or reaches it, an
    end lying within :data:`~dgt_stats.site.numbers.MC_MARGIN` errors of 1
    (:func:`side_of_one`); the group is higher (or lower) when the interval lies clear above (or
    below) 1 and so does the range under every other assumption, but only suggested so when the
    sampling error of the profile that gives the range's end nearest 1, which the range leaves
    out, takes that end to 1 (``part_crosses``, :func:`dgt_stats.site.numbers.end_reach` and
    :func:`dgt_stats.exposure_risk.ranges.sex_end_reach`, one rule for every measure and group);
    otherwise the difference is not established, since the interval excludes 1 but the range does
    not."""
    side = side_of_one(row.ratio_low, row.ratio_high, se_low, se_high)
    if side in (INCLUDES, REACHES):
        return INDISTINCT
    if side == ABOVE and float(row.range_min) > 1:
        return SUGGESTED_HIGHER if part_crosses else HIGHER
    if side == BELOW and float(row.range_max) < 1:
        return SUGGESTED_LOWER if part_crosses else LOWER
    return UNSETTLED


def _sentence(
    group: str, value: float, ratio: str, verb: str, reading: str, conditional: bool = False
) -> str:
    """The headline for one group's ratio per km, worded by what the ratio establishes. A
    conditional figure (65-74 and 75 and over, on a split of the 65-and-over kilometres) whose
    direction holds under every assumption tested gives that direction, not its size, which
    depends on the split; a direction only suggested is said to be, with no size either."""
    who = f"drivers aged {AGE_LABELS[group]}"
    reference = f"drivers aged {AGE_LABELS[REFERENCE]}"
    estimate = f"the estimate is {ratio} times the {AGE_LABELS[REFERENCE]} rate"
    if reading in (SUGGESTED_HIGHER, SUGGESTED_LOWER):
        more = "more" if reading == SUGGESTED_HIGHER else "less"
        return (
            f"Per kilometre driven, the data only suggest that {who} {verb} {more} often than "
            f"{reference}, by an amount not established: {estimate}."
        )
    if reading in (HIGHER, LOWER) and conditional:
        more = "more" if reading == HIGHER else "less"
        return (
            f"Per kilometre driven, {who} {verb} {more} often than {reference} under every "
            f"assumption tested, by an amount not established: {estimate}."
        )
    if reading in (HIGHER, LOWER):
        return f"Per kilometre driven, {who} {verb} {ratio} times as often as {reference}."
    if reading == INDISTINCT:
        return (
            f"Per kilometre driven, {who} cannot be told apart from {reference} in how often "
            f"they {verb}: {estimate}."
        )
    more = "more" if value > 1 else "less"
    return (
        f"Per kilometre driven, whether {who} {verb} {more} often than {reference} is not "
        f"established: {estimate}."
    )


def _detail(
    group: str, shown: dict[str, object], reading: str, side: str, profile: str | None = None
) -> str:
    """The interval and the range of one group's ratio per km, and which of them includes 1. An
    interval with an end within Monte Carlo error of 1 (``side``, :func:`side_of_one`) is said
    only to reach 1: which side of 1 that end lies on is not settled. A direction only suggested
    names the profile its range's end nearest 1 comes from (``profile``)."""
    sampling = f"95% sampling interval {shown['interval']}"
    if reading == INDISTINCT:
        sampling += ", which includes 1" if side == INCLUDES else ", which reaches 1"
    spread = f"range under other assumptions {shown['range']}"
    if reading == UNSETTLED:
        spread += ", which includes 1"
    elif reading in (HIGHER, LOWER):
        side = "above" if reading == HIGHER else "below"
        spread += f", {side} the {AGE_LABELS[REFERENCE]} rate under every assumption tested"
    elif reading in (SUGGESTED_HIGHER, SUGGESTED_LOWER):
        above = reading == SUGGESTED_HIGHER
        spread += (
            f", {'above' if above else 'below'} the {AGE_LABELS[REFERENCE]} rate under every "
            "assumption tested, but "
            + ranges.lowest_text([(AGE_LABELS[group], str(profile))], above=above)
        )
    return f"{AGE_LABELS[group]}: {sampling}; {spread}."


def _condition() -> str:
    """The assumption that the figures for 65-74 and 75 and over rest on: the Madrid survey's
    ratio of kilometres per resident at 75 and over to 65-74 (``national.REFERENCE_SPLIT``), so
    it is about people of those ages, not about licence holders."""
    return (
        f"The figures for {AGE_LABELS['65-74']} and {AGE_LABELS['75+']} hold only if people aged "
        f"75 and over in Spain in {national.YEAR} drive as much less than those aged 65–74 as in "
        f"Madrid in {edm2018.SURVEY_YEAR}: the Barcelona-area survey's public files group "
        "everyone aged 65 and over, so the split at 75 comes from Madrid's survey."
    )


def _poisson(count: float, exposure: float, scale: float) -> list[float]:
    """An exact 95% interval for a rate of ``count`` events over ``exposure``, times ``scale``."""
    low = stats.chi2.ppf(0.025, 2 * count) / 2 if count > 0 else 0.0
    high = stats.chi2.ppf(0.975, 2 * count + 2) / 2
    return [low / exposure * scale, high / exposure * scale]


def _ratio(a: float, b: float, se: float) -> list[float]:
    """A ratio and its 95% interval from the standard error of its logarithm."""
    value = a / b
    return [value, value * math.exp(-Z * se), value * math.exp(Z * se)]


def _errors(
    numbers: dict[str, object], measure_id: str, group: str, row: pd.Series
) -> tuple[float, float]:
    """The Monte Carlo errors of the ends of one group's sampling interval per km: from
    ``risk_older_split`` (the Madrid split) for 65-74 and 75 and over, from
    ``risk_national_rates`` for the other groups. The interval they come with must be the one
    ``risk_national_ranges`` gives (``row``)."""
    measure, rates_column, _ = PER_KM[measure_id]
    if group in SPLIT_GROUPS:
        source, column, error = numbers["older"].loc[group], "ratio", "mc_se"
    else:
        source, column = numbers["central"].loc[group], rates_column
        error = f"{rates_column}_mc_se"
    _check(
        all(
            math.isclose(float(source[f"{column}_{end}"]), float(row[f"ratio_{end}"]), rel_tol=1e-6)
            for end in ("low", "high")
        ),
        f"the sampling interval of {AGE_LABELS[group]} ({measure}) in the ranges is the one its "
        "Monte Carlo errors are read with",
    )
    return float(source[f"{error}_low"]), float(source[f"{error}_high"])


def _per_km(numbers: dict[str, object], measure_id: str, groups: tuple[str, ...]) -> dict:
    """One per-km measure for ``groups``: each group's central estimate (the average of the
    Barcelona and Madrid age profiles; for 65-74 and 75 and over with the Madrid split), its 95%
    sampling interval and its range across the alternative assumptions, printed as the drivers
    page prints them, with the sentences that say what they establish (:func:`verdict`, the
    interval read with its Monte Carlo errors, :func:`_errors`)."""
    measure, _, verb = PER_KM[measure_id]
    table = numbers["ranges"]
    rows = table[table.measure == measure].set_index("group")
    out: dict[str, dict] = {}
    for group in groups:
        if group == REFERENCE:
            out[group] = {"label": AGE_LABELS[group], "value": 1.0, "low": None, "high": None}
            continue
        row = rows.loc[group]
        shown = per_km_ratio(numbers, group, measure)
        se_low, se_high = _errors(numbers, measure_id, group, row)
        side = side_of_one(row.ratio_low, row.ratio_high, se_low, se_high)
        end = end_reach(numbers, group, measure)
        reading = verdict(row, se_low, se_high, end is not None and bool(end["crosses"]))
        out[group] = {
            "label": AGE_LABELS[group],
            "value": float(row.ratio),
            "low": float(row.ratio_low),
            "high": float(row.ratio_high),
            "range_low": float(row.range_min),
            "range_high": float(row.range_max),
            "ratio": shown["ratio"],
            "interval": shown["interval"],
            "range": shown["range"],
            "verdict": reading,
            "sentence": _sentence(
                group, float(row.ratio), str(shown["ratio"]), verb, reading, group in SPLIT_GROUPS
            ),
            "detail": _detail(group, shown, reading, side, end and str(end["profile"])),
            "conditional": group in SPLIT_GROUPS,
        }
    return out


def _age_measures() -> list[dict[str, object]]:
    numbers = _driver_numbers()
    involved_per_km = _per_km(numbers, "involved_per_km", (*PROFILE_GROUPS, *SPLIT_GROUPS))
    killed_per_km = _per_km(numbers, "killed_per_km", PROFILE_GROUPS)
    severity = read_table("risk_severity_and_licences").set_index("group")
    per_licence, killed_per_licence, killed_per_involved = {}, {}, {}
    for group, row in severity.iterrows():
        holders, involved, killed = (
            float(row.b_licence_holders),
            float(row.involved),
            float(row.killed),
        )
        per_licence[group] = {
            "label": AGE_LABELS[group],
            "value": involved / holders * 1000,
            "ci": _poisson(involved, holders, 1000),
            "counts": [involved, holders],
        }
        killed_per_licence[group] = {
            "label": AGE_LABELS[group],
            "value": killed / holders * 1_000_000,
            "ci": _poisson(killed, holders, 1_000_000),
            "counts": [killed, holders],
        }
        killed_per_involved[group] = {
            "label": AGE_LABELS[group],
            "value": float(row.killed_per_1000_involved),
            "ci": [
                float(row.killed_per_1000_involved_low),
                float(row.killed_per_1000_involved_high),
            ],
            "counts": [killed, involved],
        }
    # The deaths once involved of each group against 45-64, with the interval of the linked table,
    # which the drivers page prints.
    killed_pairs = _pairs(killed_per_involved)
    _check(
        all(
            math.isclose(shown, float(row[column]), rel_tol=PAIR_TOLERANCE)
            for group, row in severity.iterrows()
            if group != REFERENCE
            for shown, column in zip(
                killed_pairs[f"{group}|{REFERENCE}"],
                ("killed_ratio_to_45_64", "killed_ratio_low", "killed_ratio_high"),
            )
        ),
        "the ratios of deaths once involved to drivers aged 45-64, and their intervals, are those "
        "of the table the tool links",
    )
    # Each measure has a short name for the menu, which its closed select shows whole on a phone
    # and beside the chart (``tests/test_tools_browser.py`` measures them), and the full name the
    # chart carries.
    return [
        {
            "id": "involved_per_km",
            "label": "Involved in injury crashes, per km driven",
            "menu": "Involved, per km driven",
            "kind": "estimate",
            "groups": involved_per_km,
            "condition": _condition(),
        },
        {
            "id": "killed_per_km",
            "label": "Killed, per km driven",
            "menu": "Killed, per km driven",
            "kind": "estimate",
            "groups": killed_per_km,
        },
        {
            "id": "involved_per_licence",
            "label": "Involved in injury crashes, per 1,000 car-licence holders",
            "menu": "Involved, per 1,000 licences",
            "kind": "observed",
            "scale": "per 1,000 car-licence holders",
            "decimals": 2,
            "groups": per_licence,
            "pairs": _pairs(per_licence),
        },
        {
            "id": "killed_per_licence",
            "label": "Killed, per million car-licence holders",
            "menu": "Killed, per million licences",
            "kind": "observed",
            "scale": "per million car-licence holders",
            "decimals": 1,
            "groups": killed_per_licence,
            "pairs": _pairs(killed_per_licence),
        },
        {
            "id": "killed_per_involved",
            "label": "Killed, per 1,000 drivers involved in an injury crash",
            "menu": "Killed, per 1,000 involved",
            "kind": "observed",
            "scale": "per 1,000 drivers involved",
            "decimals": 1,
            "groups": killed_per_involved,
            "pairs": killed_pairs,
        },
    ]


def _pairs(groups: dict[str, dict]) -> dict[str, list[float]]:
    """The ratio of every group's rate to every other's, with a 95% interval from the standard
    error of its logarithm. The counts of drivers involved or killed are Poisson over what they are
    a rate of, licence holders or drivers involved, so for two groups with no driver in common the
    variance is 1/x_a + 1/x_b: the interval of ``risk_severity_and_licences`` for deaths once
    involved. A group made of others (:data:`PARTS`) shares their drivers: 65 and over against
    65-74 or 75 and over takes the variance by the delta method over the parts, which share none
    (1/x_part - 1/x_whole)."""
    for whole, parts in PARTS.items():
        for k, name in enumerate(("events", "exposures")):
            _check(
                math.isclose(
                    groups[whole]["counts"][k], sum(groups[part]["counts"][k] for part in parts)
                ),
                f"the {name} of {whole} are the sum of those of {', '.join(parts)}",
            )
    atoms = {group: PARTS.get(group, (group,)) for group in groups}
    out = {}
    for a, ga in groups.items():
        for b, gb in groups.items():
            if a == b:
                continue
            xa, xb = ga["counts"][0], gb["counts"][0]
            # The derivative of log(x_a / x_b) by each part's count, squared, times that count's
            # variance, the count itself: 1/x_a + 1/x_b when the groups share no part.
            se = math.sqrt(
                sum(
                    ((atom in atoms[a]) / xa - (atom in atoms[b]) / xb) ** 2
                    * groups[atom]["counts"][0]
                    for atom in dict.fromkeys((*atoms[a], *atoms[b]))
                )
            )
            out[f"{a}|{b}"] = _ratio(ga["value"], gb["value"], se)
    return out


def _years_apart(row: pd.Series, of: str, test: str) -> str:
    """The lowest and the highest of the pooled years' own ratios of men to women (a row of
    ``drivers_sex_ratios``), as the tool prints them in place of the 95% interval where the years
    differ by more than chance in the counts; empty where they do not, or were not compared. The
    drivers page follows the same rule."""
    if not float(row[test]) < YEARS_APART_LEVEL:
        return ""
    return (
        f"{float(row[f'{of}_lowest_year']):.2f} to {float(row[f'{of}_highest_year']):.2f} in the "
        f"{WORDS[len(driver_risk.SEX_POOL_YEARS)]} years"
    )


def _sex_measures() -> dict[str, object]:
    rates = read_table("drivers_sex_rates")
    rates = rates[rates.scope == "car"]
    ratios = read_table("drivers_sex_ratios")
    ratios = ratios[ratios.scope == "car"].set_index(["band", "measure"])
    bands = list(dict.fromkeys(rates.band))
    bands = [band for band in bands if band == national.ADULT] + [
        band for band in bands if band != national.ADULT
    ]
    compared = ratios.index[ratios.ratio_age_adjusted.notna()].get_level_values("band")
    _check(
        set(compared) == {national.ADULT},
        "men and women are compared at equal age at 18 and over, where the ages are together",
    )
    columns = {
        "involved_per_licence": "involved_per_1000_licences",
        "killed_per_licence": "deaths_per_million_licences",
        "killed_per_involved": "deaths_per_1000_involved",
    }
    observed = {}
    for key, column in columns.items():
        by_band = {}
        for band in bands:
            pair = rates[rates.band == band].set_index("sex")
            ratio = ratios.loc[(band, column)]
            by_band[band] = {
                "label": str(pair.band_label.iloc[0]),
                "men": [
                    float(pair.loc["male", c]) for c in (column, f"{column}_low", f"{column}_high")
                ],
                "women": [
                    float(pair.loc["female", c])
                    for c in (column, f"{column}_low", f"{column}_high")
                ],
                "ratio": [float(ratio.ratio), float(ratio.low), float(ratio.high)],
            }
            apart = _years_apart(ratio, "ratio", "homogeneity_p")
            if apart:
                by_band[band]["years_apart"] = apart
        adult = ratios.loc[(national.ADULT, column)]
        by_band[national.ADULT]["equal_age"] = _equal_age(
            f"{float(adult.ratio):.2f}",
            f"{float(adult.ratio_age_adjusted):.2f}",
            _years_apart(adult, "age_adjusted", "age_adjusted_homogeneity_p")
            or f"95% interval {float(adult.age_adjusted_low):.2f}–"
            f"{float(adult.age_adjusted_high):.2f}",
        )
        observed[key] = by_band
    by_age = read_table("risk_sex_per_km_by_age")
    km = {key: _sex_per_km(by_age, key) for key in PER_KM}
    years = str(rates.years.iloc[0]).replace("-", "–")
    return {"bands": bands, "observed": observed, "per_km": km, "years": years}


def _equal_age(crude: str, ratio: str, detail: str) -> str:
    """The sentences that say the ratio of men to women at 18 and over is crude and give it at
    equal age, both as printed."""
    _check(
        crude != ratio,
        "the different ages of men and women at 18 and over move each ratio of men to women",
    )
    return (
        "This ratio is crude: it also reflects the different ages of men and women. At equal age "
        f"it is {ratio} ({detail})."
    )


def sex_ratio(
    by_age: pd.DataFrame, measure_id: str, group: str, kind: str = "crude"
) -> dict[str, object]:
    """Men's rate per km against women's in ``group`` on the central profile (``by_age``,
    ``risk_sex_per_km_by_age``), crude or at equal age (``kind``, a key of
    :data:`dgt_stats.exposure_risk.ranges.SEX_RATIO_COLUMNS`): the ratio, its 95% sampling interval
    and its range across the regional profiles, as numbers and as printed, at the precision the
    interval's Monte Carlo errors support; where the interval lies against 1 (``side``), the end
    of the range nearest 1 (``end``, :func:`dgt_stats.exposure_risk.ranges.sex_end_reach`) and
    what the ratio establishes (``verdict``), by the rule of the age groups (:func:`verdict`)."""
    measure = PER_KM[measure_id][0]
    column, interval, error, span = ranges.SEX_RATIO_COLUMNS[kind]
    central = by_age[by_age.profile == national.CENTRAL_METHOD].set_index(["measure", "group"])
    row = central.loc[(measure, group)]
    ends = (float(row[f"{interval}_low"]), float(row[f"{interval}_high"]))
    errors = (float(row[f"{error}_low"]), float(row[f"{error}_high"]))
    spread = (float(row[f"{span}_low"]), float(row[f"{span}_high"]))
    end = ranges.sex_end_reach(by_age, measure, group, kind)
    digits = mc_digits(*errors)
    against = pd.Series(
        dict(zip(("ratio_low", "ratio_high", "range_min", "range_max"), (*ends, *spread)))
    )
    return {
        "ratio": float(row[column]),
        "low": ends[0],
        "high": ends[1],
        "range_low": spread[0],
        "range_high": spread[1],
        "shown": f"{float(row[column]):.{digits}f}",
        "interval": mc_interval(*ends, *errors),
        "range": f"{spread[0]:.{digits}f}–{spread[1]:.{digits}f}",
        "side": side_of_one(*ends, *errors),
        "end": end,
        "verdict": verdict(against, *errors, end is not None and bool(end["crosses"])),
    }


# What the data file holds of each ratio of men to women per km: its numbers, for the chart, and
# the same as printed, for the chart's table, with what the ratio establishes.
SEX_NUMBERS = ("ratio", "low", "high", "range_low", "range_high")
SEX_TEXTS = ("shown", "interval", "range", "verdict")


def _sex_per_km(by_age: pd.DataFrame, measure_id: str) -> dict[str, object]:
    """Men against women on one per-km measure: the sentence and the detail for 18 and over, crude
    and at equal age, what the text says by age, and the rows of the chart and its table, which
    are the ratios the text reads (:data:`SEX_AGES`)."""
    crude = sex_ratio(by_age, measure_id, national.ADULT)
    equal = sex_ratio(by_age, measure_id, national.ADULT, "equal age")
    ages = {group: sex_ratio(by_age, measure_id, group) for group in SEX_AGES[measure_id]}
    out = {
        "sentence": _sex_sentence(crude, PER_KM[measure_id][2]),
        "detail": f"{_sex_detail(crude)}. "
        + _equal_age(str(crude["shown"]), str(equal["shown"]), _sex_detail(equal, short=True)),
    }
    if ages:
        out["by_age"] = _sex_by_age(ages)
    rows = {ADULT_LABEL: crude, f"{ADULT_LABEL}, at equal age": equal} | {
        AGE_LABELS[group]: shown for group, shown in ages.items()
    }
    out["rows"] = [
        {"label": label} | {field: shown[field] for field in (*SEX_NUMBERS, *SEX_TEXTS)}
        for label, shown in rows.items()
    ]
    return out


def _sex_by_age(ages: dict[str, dict[str, object]]) -> str:
    """What the tool says by age beside the ratio at 18 and over: the central estimate puts men
    above women at 18-29 and below them at 30-44 and 45-64, and its interval at 65 and over
    includes 1; at every age the range across the regional profiles includes 1, so no age shows a
    difference on every profile."""
    young, *middle, older = ages.values()
    _check(
        tuple(ages) == PROFILE_GROUPS
        and young["side"] == ABOVE
        and all(shown["side"] == BELOW for shown in middle),
        "men aged 18-29 lie above women and men aged 30-64 below them on the central estimate",
    )
    _check(
        older["side"] == INCLUDES,
        "the interval of men against women at 65 and over includes 1 on the central estimate",
    )
    _check(
        all(float(shown["range_low"]) < 1 < float(shown["range_high"]) for shown in ages.values()),
        "every age's range across the regional profiles includes 1 for men against women",
    )
    spans = [f"{shown['range']} at {AGE_LABELS[group]}" for group, shown in ages.items()]
    return (
        f"By age, the central estimate puts men above women at 18–29, at {young['shown']} times "
        f"their rate per kilometre (95% sampling interval {young['interval']}), and below them at "
        f"30–44 and 45–64, at {middle[0]['shown']} and {middle[1]['shown']} times "
        f"({middle[0]['interval']} and {middle[1]['interval']}). At 65 and over it is "
        f"{older['shown']} times, with an interval that includes 1 ({older['interval']}). Every "
        f"age's range across the regional profiles includes 1: {', '.join(spans[:-1])} and "
        f"{spans[-1]}."
    )


def _sex_sentence(shown: dict[str, object], verb: str) -> str:
    """The headline for men against women per km at 18 and over, worded by what the ratio
    establishes, as the age groups' is (:func:`_sentence`)."""
    reading = shown["verdict"]
    estimate = f"the estimate for men is {shown['shown']} times women's rate"
    if reading in (HIGHER, LOWER):
        return f"Per kilometre driven, men {verb} {shown['shown']} times as often as women."
    if reading in (SUGGESTED_HIGHER, SUGGESTED_LOWER):
        more = "more" if reading == SUGGESTED_HIGHER else "less"
        return (
            f"Per kilometre driven, the data only suggest that men {verb} {more} often than "
            f"women, by an amount not established: {estimate}."
        )
    if reading == INDISTINCT:
        return (
            "Per kilometre driven, men and women cannot be told apart in how often they "
            f"{verb}: {estimate}."
        )
    more = "more" if float(shown["ratio"]) > 1 else "less"
    return (
        f"Per kilometre driven, whether men {verb} {more} often than women is not established: "
        f"{estimate}."
    )


def _sex_detail(shown: dict[str, object], short: bool = False) -> str:
    """The interval and the range of a ratio of men to women per km, and which of them includes
    1. An interval with an end within Monte Carlo error of 1 is said only to reach 1. A direction
    only suggested names the profile its range's end nearest 1 comes from. ``short`` leaves out
    what the range is taken across, where the text has just said it."""
    sampling = f"95% sampling interval {shown['interval']}"
    sampling += {INCLUDES: ", which includes 1", REACHES: ", which reaches 1"}.get(
        str(shown["side"]), ""
    )
    spread = f"range{'' if short else ' across the regional profiles'} {shown['range']}"
    end = shown["end"]
    if end is None:
        spread += ", which includes 1"
    else:
        above = float(shown["range_low"]) > 1
        spread += f", {'above' if above else 'below'} 1 under every profile"
        if end["crosses"]:
            profile = [(ADULT_LABEL, str(end["profile"]))]
            spread += f", but {ranges.lowest_text(profile, above=above)}"
    return f"{sampling}; {spread}"


def driver_data() -> dict[str, object]:
    return {
        "year": national.YEAR,
        "reference": REFERENCE,
        "ages": list(AGE_LABELS),
        "age_labels": AGE_LABELS,
        "parts": {whole: list(parts) for whole, parts in PARTS.items()},
        "age": _age_measures(),
        "sex": _sex_measures(),
    }


def data_files() -> dict[str, object]:
    return {"driver-risk.json": driver_data()}


def _field(name: str, label: str, hidden: bool = False) -> str:
    return (
        f'<div class="tool-field" data-field="{name}"{" hidden" if hidden else ""}>'
        f'<label for="driver-{name}">{label}</label>'
        f'<select id="driver-{name}" name="{name}"></select></div>'
    )


# The result tables the tool's data are computed from, linked on its page.
DATA_TABLES = (
    ("risk_national_ranges", "per kilometre by age, with ranges"),
    ("risk_national_rates", "per kilometre by age, every profile"),
    ("risk_older_split", "65–74 and 75 and over"),
    ("risk_severity_and_licences", "per car-licence holder and once involved, by age"),
    ("drivers_sex_rates", "men and women by age band"),
    ("drivers_sex_ratios", "men against women by age band"),
    ("risk_sex_per_km_by_age", "men against women per kilometre, by age"),
)


def page_driver_risk(captions: dict[str, str]) -> str:
    del captions
    tool = (
        '<section class="tool" data-tool="driver-risk" data-src="tools/driver-risk.json" '
        'aria-label="Driver risk comparison" hidden><div class="tool-layout">'
        '<form class="tool-controls" data-controls>'
        '<fieldset><legend>Comparison</legend><div class="tool-fields">'
        + _field("mode", "Compare by")
        + _field("measure", "Measure")
        + "</div></fieldset>"
        '<fieldset data-groups><legend>Groups</legend><div class="tool-fields">'
        + _field("a", "Group A")
        + _field("b", "Group B")
        + _field("band", "Age band", hidden=True)
        + "</div></fieldset>"
        '<div class="tool-actions"><button type="button" data-reset>Reset</button></div>'
        "</form>"
        '<div class="tool-result" data-result>'
        '<p class="tool-headline" data-headline></p>'
        '<p class="tool-meaning" data-detail></p>'
        '<div class="tool-chart" data-chart></div>'
        '<p class="tool-note" data-note></p>'
        "</div></div>"
        '<p class="visually-hidden" role="status" aria-live="polite" data-status></p>'
        "</section>"
    )
    notes = (
        "<p>Involvement counts every driver in an injury crash, whoever caused it: it does not "
        "measure responsibility, which the public records do not hold. Deaths per driver "
        "involved say how often a crash kills the driver, not how often drivers crash. The ratio "
        "of men to women at 18 and over is given crude and at equal age, which compares them "
        "within each age group.</p>"
        "<p>Rates per licence holder and per driver involved are observed counts, with 95% "
        "intervals that allow for chance in the counts only, not for differences between years. "
        "Where the ratio of men to women differs between the pooled years by more than that "
        "chance, the lowest and the highest year stand in place of its interval. The group "
        "65 and over includes 65–74 and 75 and over, and the intervals of its comparisons with them "
        "allow for the drivers counted in both. The drivers counted per licence holder include "
        "those with a foreign licence or none, who are not among the licence holders.</p>"
        "<p>Rates per kilometre are estimates: the kilometres driven by each age come from travel "
        "surveys. "
        "Each age group's rate per kilometre, as a ratio to that of drivers aged 45–64, is shown "
        "with its 95% sampling interval, which allows only for chance, and its range under other "
        "assumptions, the lowest and highest ratio when the kilometres are estimated in the other "
        "ways tested; the figures for 65–74 and 75 and over also rest on the Madrid survey's "
        "split of the 65-and-over kilometres at 75. The "
        '<a href="drivers.html">drivers page</a> sets out what they show, and the '
        '<a href="data.html">methodology page</a> the method.</p>'
        "<p>The tool's numbers come from these tables (CSV): "
        + ", ".join(f'<a href="tables/{name}.csv">{esc(label)}</a>' for name, label in DATA_TABLES)
        + f'. The <a href="{DOWNLOADS_MARKER}">downloads page</a> says what each of their '
        "columns holds and on what terms they and the tool's data may be reused.</p>"
    )
    return tool_page(
        "driver-risk",
        "Driver risk comparison",
        "Car drivers of two age groups, or men and women, side by side: involvement in injury "
        "crashes and deaths per licence holder, per driver involved and per kilometre driven.",
        tool,
        notes,
        ("tools/driver-risk.js",),
    )
