"""The driver risk comparison: car drivers of two age groups, or men and women, side by side.

Question: how often private-car drivers of one group are involved in injury crashes, or die in
them, compared with another group. Population: drivers of private cars in Spain (taxis and
ride-hailing cars excluded). Unit: the driver involved in an injury crash.

Two kinds of result are kept apart. Rates per licence holder and deaths per 1,000 drivers
involved are observed: counts of drivers in DGT's crash records over licence holders or over the
drivers involved, with 95% intervals for chance variation in the counts. Rates per kilometre are
estimates: DGT records no distance by the driver's age, so the kilometres come from travel
surveys (the average of the Barcelona and Madrid age profiles). Each is shown as the drivers page
shows it (``risk_national_ranges``, formatted by :func:`dgt_stats.site.numbers.per_km_ratio`):
with its 95% sampling interval, the range across the alternative assumptions, and what the two
together establish against drivers aged 45-64 (:func:`verdict`), the interval read at the
precision its Monte Carlo errors allow (:func:`dgt_stats.site.numbers.side_of_one`). The figures
for 65-74 and 75 and over also carry the condition they rest on, the Madrid survey's split of
the 65-and-over kilometres at 75. The tool offers no choice of assumptions; the methodology page
sets them out.
Involvement counts every driver in a crash, whoever caused it; it does not measure
responsibility.
"""

from __future__ import annotations

import math

import pandas as pd
from scipy import stats

from dgt_stats import edm2018
from dgt_stats.exposure_risk import national, ranges
from dgt_stats.site.components import DOWNLOADS_MARKER, esc, read_table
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
PROFILE_GROUPS = ("18-29", "30-44", "45-64", "65+")
# Men against women per km: what the drivers did, and what a ratio establishes
# (:func:`sex_reading`).
SEX_VERBS = {"involved_per_km": "were involved in injury crashes", "killed_per_km": "were killed"}
SEX_HIGHER, SEX_LOWER = "higher under every regional profile", "lower under every regional profile"
SEX_INDISTINCT, SEX_UNSETTLED = "cannot be told apart", "not established"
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
# What a per-km ratio to drivers aged 45-64 establishes (:func:`verdict`).
HIGHER, LOWER = "higher under every assumption", "lower under every assumption"
SUGGESTED_HIGHER, SUGGESTED_LOWER = "higher, only suggested", "lower, only suggested"
INDISTINCT, UNSETTLED = "cannot be told apart", "not established"


def _check(holds: bool, claim: str) -> None:
    if not holds:
        raise ValueError(f"driver risk comparison: the tables no longer support: {claim}")


def verdict(row: pd.Series, se_low: float, se_high: float, part_crosses: bool = False) -> str:
    """What a row of ``risk_national_ranges`` establishes against drivers aged 45-64, given the
    Monte Carlo errors of its sampling interval's ends (``se_low``, ``se_high``): the group cannot
    be told apart from them when the interval includes 1 or reaches it, an end lying within
    :data:`~dgt_stats.site.numbers.MC_MARGIN` errors of 1 (:func:`side_of_one`); it is higher (or
    lower) when the interval lies clear above (or below) 1 and so does the range under every
    other assumption, but only suggested so when the sampling error of the profile that gives the
    range's end nearest 1, which the range leaves out, takes that end to 1 (``part_crosses``,
    :func:`dgt_stats.site.numbers.end_reach`, one rule for every group); otherwise the difference
    is not established, since the interval excludes 1 but the range does not."""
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
    ranges = numbers["ranges"]
    ranges = ranges[ranges.measure == measure].set_index("group")
    out: dict[str, dict] = {}
    for group in groups:
        if group == REFERENCE:
            out[group] = {"label": AGE_LABELS[group], "value": 1.0, "low": None, "high": None}
            continue
        row = ranges.loc[group]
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
    return [
        {
            "id": "involved_per_km",
            "label": "Involved in injury crashes, per km driven",
            "kind": "estimate",
            "groups": involved_per_km,
            "condition": _condition(),
        },
        {
            "id": "killed_per_km",
            "label": "Killed, per km driven",
            "kind": "estimate",
            "groups": killed_per_km,
        },
        {
            "id": "involved_per_licence",
            "label": "Involved in injury crashes, per 1,000 car-licence holders",
            "kind": "observed",
            "scale": "per 1,000 car-licence holders",
            "decimals": 2,
            "groups": per_licence,
            "pairs": _pairs(per_licence, poisson=True),
        },
        {
            "id": "killed_per_licence",
            "label": "Killed, per million car-licence holders",
            "kind": "observed",
            "scale": "per million car-licence holders",
            "decimals": 1,
            "groups": killed_per_licence,
            "pairs": _pairs(killed_per_licence, poisson=True),
        },
        {
            "id": "killed_per_involved",
            "label": "Killed, per 1,000 drivers involved in an injury crash",
            "kind": "observed",
            "scale": "per 1,000 drivers involved",
            "decimals": 1,
            "groups": killed_per_involved,
            "pairs": _pairs(killed_per_involved, poisson=False),
        },
    ]


def _pairs(groups: dict[str, dict], poisson: bool) -> dict[str, list[float]]:
    """The ratio of every group's rate to every other's, with a 95% interval from the standard
    error of its logarithm. Counts are Poisson over fixed licence holders (``poisson``) or
    binomial among the drivers involved. For two groups with no driver in common the variance is
    1/x_a + 1/x_b, or 1/x_a - 1/n_a + 1/x_b - 1/n_b (Katz's, for a ratio of two proportions). A
    group made of others (:data:`PARTS`) shares their drivers: 65 and over against 65-74 or 75
    and over takes the variance by the delta method over the parts, which share none (for
    Poisson counts, 1/x_part - 1/x_whole)."""
    for whole, parts in PARTS.items():
        for k, name in enumerate(("events", "exposure")):
            _check(
                math.isclose(
                    groups[whole]["counts"][k], sum(groups[part]["counts"][k] for part in parts)
                ),
                f"the {name} of {whole} are the sum of those of {', '.join(parts)}",
            )
    atoms = {group: PARTS.get(group, (group,)) for group in groups}

    def variance(atom: str) -> float:
        events, total = groups[atom]["counts"]
        return events if poisson else events * (1 - events / total)

    out = {}
    for a, ga in groups.items():
        for b, gb in groups.items():
            if a == b:
                continue
            (xa, na), (xb, nb) = ga["counts"], gb["counts"]
            if set(atoms[a]) & set(atoms[b]):
                se = math.sqrt(
                    sum(
                        ((1 / xa if atom in atoms[a] else 0) - (1 / xb if atom in atoms[b] else 0))
                        ** 2
                        * variance(atom)
                        for atom in dict.fromkeys((*atoms[a], *atoms[b]))
                    )
                )
            elif poisson:
                se = math.sqrt(1 / xa + 1 / xb)
            else:
                se = math.sqrt(1 / xa - 1 / na + 1 / xb - 1 / nb)
            out[f"{a}|{b}"] = _ratio(ga["value"], gb["value"], se)
    return out


def _sex_measures() -> dict[str, object]:
    rates = read_table("drivers_sex_rates")
    rates = rates[rates.scope == "car"]
    ratios = read_table("drivers_sex_ratios")
    ratios = ratios[ratios.scope == "car"].set_index(["band", "measure"])
    bands = list(dict.fromkeys(rates.band))
    bands = [band for band in bands if band == "18+"] + [band for band in bands if band != "18+"]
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
        observed[key] = by_band
    by_age = read_table("risk_sex_per_km_by_age")
    by_age = by_age[by_age.profile == national.CENTRAL_METHOD].set_index(["measure", "group"])
    km = {}
    for key, measure in (
        ("involved_per_km", "involved per km"),
        ("killed_per_km", "killed per km"),
    ):
        row = by_age.loc[(measure, national.ADULT)]
        shown = _sex_per_km(row)
        reading = sex_reading(row)
        km[key] = shown | {
            "sentence": _sex_sentence(shown, SEX_VERBS[key], reading),
            "detail": _sex_detail(shown, reading),
            "groups": {
                group: {"label": AGE_LABELS[group]} | _sex_per_km(by_age.loc[(measure, group)])
                for group in PROFILE_GROUPS
            },
        }
    # The tool states beside the ratio at 18 and over what it shows by age: the central estimate
    # puts men above women at 18-29 and below them at 30-44 and 45-64, but at every age the range
    # across the regional profiles includes 1, so no age shows a difference on every profile.
    young = by_age.loc[("involved per km", "18-29")]
    middle = [by_age.loc[("involved per km", group)] for group in ("30-44", "45-64")]
    if not (
        sex_reading(young) == SEX_UNSETTLED
        and float(young.ratio_low) > 1
        and all(sex_reading(row) == SEX_UNSETTLED and float(row.ratio_high) < 1 for row in middle)
    ):
        raise ValueError(
            "driver risk tool: the tables no longer show men aged 18-29 above women and men aged "
            "30-64 below them on the central estimate only, every range including 1"
        )
    groups = km["involved_per_km"]["groups"]
    shown, ages = groups["18-29"], [groups[g] for g in ("30-44", "45-64")]
    km["involved_per_km"]["by_age"] = (
        f"By age, the central estimate puts men above women at 18–29, at {shown['shown']} times "
        f"their rate per kilometre (95% sampling interval {shown['interval']}), and below them at "
        f"30–44 and 45–64, at {ages[0]['shown']} and {ages[1]['shown']} times "
        f"({ages[0]['interval']} and {ages[1]['interval']}), but every age's range across the "
        f"regional profiles includes 1: {shown['range']}, {ages[0]['range']} and "
        f"{ages[1]['range']}."
    )
    years = str(rates.years.iloc[0]).replace("-", "–")
    return {"bands": bands, "observed": observed, "per_km": km, "years": years}


def _sex_per_km(row: pd.Series) -> dict[str, object]:
    """Men against women per km in one row of ``risk_sex_per_km_by_age`` (the central profile):
    the ratio, its 95% sampling interval and the range across the regional profiles, printed at
    the precision the interval's Monte Carlo errors support."""
    digits = mc_digits(row.mc_se_low, row.mc_se_high)
    return {
        "ratio": float(row.ratio_men_to_women),
        "shown": f"{float(row.ratio_men_to_women):.{digits}f}",
        "interval": mc_interval(row.ratio_low, row.ratio_high, row.mc_se_low, row.mc_se_high),
        "low": float(row.ratio_low),
        "high": float(row.ratio_high),
        "range": f"{float(row.range_low):.{digits}f}–{float(row.range_high):.{digits}f}",
        "range_low": float(row.range_low),
        "range_high": float(row.range_high),
    }


def sex_reading(row: pd.Series) -> str:
    """What a row of ``risk_sex_per_km_by_age`` establishes about men against women per km: they
    cannot be told apart when the 95% sampling interval includes 1; men are higher (or lower)
    when the interval and the range across the regional profiles lie above (or below) 1;
    otherwise the difference is not established, since the interval excludes 1 but the range
    does not."""
    if float(row.ratio_low) <= 1 <= float(row.ratio_high):
        return SEX_INDISTINCT
    if float(row.range_low) > 1:
        return SEX_HIGHER
    if float(row.range_high) < 1:
        return SEX_LOWER
    return SEX_UNSETTLED


def _sex_sentence(shown: dict[str, object], verb: str, reading: str) -> str:
    """The headline for men against women per km at 18 and over, worded by what the ratio
    establishes (:func:`sex_reading`)."""
    estimate = f"the estimate for men is {shown['shown']} times women's rate"
    if reading in (SEX_HIGHER, SEX_LOWER):
        return f"Per kilometre driven, men {verb} {shown['shown']} times as often as women."
    if reading == SEX_INDISTINCT:
        return (
            "Per kilometre driven, men and women cannot be told apart in how often they "
            f"{verb}: {estimate}."
        )
    more = "more" if float(shown["ratio"]) > 1 else "less"
    return (
        f"Per kilometre driven, whether men {verb} {more} often than women is not established: "
        f"{estimate}."
    )


def _sex_detail(shown: dict[str, object], reading: str) -> str:
    """The interval and the range of men against women per km, and which of them includes 1."""
    sampling = f"95% sampling interval {shown['interval']}"
    if reading == SEX_INDISTINCT:
        sampling += ", which includes 1"
    spread = f"range across the regional profiles {shown['range']}"
    if reading == SEX_UNSETTLED:
        spread += ", which includes 1"
    elif reading in (SEX_HIGHER, SEX_LOWER):
        spread += f", {'above' if reading == SEX_HIGHER else 'below'} 1 under every profile"
    return f"{sampling}; {spread}."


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
        '<fieldset><legend>Compare</legend><div class="tool-fields">'
        + _field("mode", "Compare")
        + _field("measure", "Measure")
        + "</div></fieldset>"
        '<fieldset><legend>Groups</legend><div class="tool-fields">'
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
        "involved say how often a crash kills the driver, not how often drivers crash.</p>"
        "<p>Rates per licence holder and per driver involved are observed counts, with 95% "
        "intervals for chance variation; 65 and over includes 65–74 and 75 and over, and the "
        "intervals of its comparisons with them allow for the drivers counted in both. Rates per "
        "kilometre are estimates: the kilometres driven by each age come from travel surveys. "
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
