"""The driver risk comparison: car drivers of two age groups, or men and women, side by side.

Question: how often private-car drivers of one group are involved in injury crashes, or die in
them, compared with another group. Population: drivers of private cars in Spain (taxis and
ride-hailing cars excluded). Unit: the driver involved in an injury crash.

Two kinds of result are kept apart. Rates per licence holder and deaths per 1,000 drivers
involved are observed: counts of drivers in DGT's crash records over licence holders or over the
drivers involved, with 95% intervals for chance variation in the counts. Rates per kilometre are
estimates: DGT records no distance by the driver's age, so the kilometres come from travel
surveys (the average of the Barcelona and Madrid age profiles; ``risk_national_rates``,
``risk_older_split``), each shown with its 95% sampling interval. The tool offers no choice of
assumptions: the drivers page says once how far the estimates depend on them, and the methodology
page sets them out. Involvement counts every driver in a crash, whoever caused it; it does not
measure responsibility.
"""

from __future__ import annotations

import math

import pandas as pd
from scipy import stats

from dgt_stats.exposure_risk import national
from dgt_stats.site.components import read_table
from dgt_stats.site.numbers import joint_interval, mc_digits, mc_interval, rate_interval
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
SPLIT_GROUPS = ("65-74", "75+")


def _poisson(count: float, exposure: float, scale: float) -> list[float]:
    """An exact 95% interval for a rate of ``count`` events over ``exposure``, times ``scale``."""
    low = stats.chi2.ppf(0.025, 2 * count) / 2 if count > 0 else 0.0
    high = stats.chi2.ppf(0.975, 2 * count + 2) / 2
    return [low / exposure * scale, high / exposure * scale]


def _ratio(a: float, b: float, se: float) -> list[float]:
    """A ratio and its 95% interval from the standard error of its logarithm."""
    value = a / b
    return [value, value * math.exp(-Z * se), value * math.exp(Z * se)]


def _estimate(value: float, low: float | None, high: float | None, interval: str | None) -> dict:
    return {"value": value, "low": low, "high": high, "interval": interval}


def _per_km(rates: pd.DataFrame, column: str) -> dict[str, object]:
    """One per-km measure for the four age groups: the central estimate (the average of the
    Barcelona and Madrid age profiles) with its 95% sampling interval."""
    groups = {}
    for group in PROFILE_GROUPS:
        row = rates.loc[group]
        reference = group == REFERENCE
        groups[group] = {"label": AGE_LABELS[group]} | _estimate(
            float(row[column]),
            None if reference else float(row[f"{column}_low"]),
            None if reference else float(row[f"{column}_high"]),
            None if reference else rate_interval(row, column),
        )
    return groups


def _age_measures() -> list[dict[str, object]]:
    rates = read_table("risk_national_rates")
    rates = rates[rates.method == national.CENTRAL_METHOD].set_index("group")
    involved_per_km = _per_km(rates, "involved_ratio")
    killed_per_km = _per_km(rates, "killed_ratio")
    # Ages 65-74 and 75 and over: the 65-and-over kilometres split as in Madrid's survey.
    split = read_table("risk_older_split")
    conditional = split[
        (split.profile == national.CENTRAL_METHOD) & (split.assumption == national.REFERENCE_SPLIT)
    ].set_index("group")
    for group in SPLIT_GROUPS:
        row = conditional.loc[group]
        involved_per_km[group] = {"label": AGE_LABELS[group]} | _estimate(
            float(row.ratio_to_45_64),
            float(row.ratio_low),
            float(row.ratio_high),
            joint_interval(row),
        )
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
    """The ratio of every group's rate to every other's, with a 95% interval: for rates over a
    fixed exposure (licence holders) from the event counts alone; for shares of the drivers
    involved from both counts of each share."""
    out = {}
    for a, ga in groups.items():
        for b, gb in groups.items():
            if a == b:
                continue
            (xa, na), (xb, nb) = ga["counts"], gb["counts"]
            if poisson:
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
    # The ratio at 18 and over hides a difference by age, which the tool states beside it: men
    # aged 18-29 are involved more often under every regional profile, while at 30-44 and 45-64
    # the central estimate is below 1 but the range includes 1.
    young = by_age.loc[("involved per km", "18-29")]
    middle = [by_age.loc[("involved per km", group)] for group in ("30-44", "45-64")]
    if not (
        sex_reading(young) == SEX_HIGHER
        and all(sex_reading(row) == SEX_UNSETTLED and float(row.ratio_high) < 1 for row in middle)
    ):
        raise ValueError(
            "driver risk tool: the tables no longer show men aged 18-29 involved more often per "
            "km under every regional profile, and men aged 30-64 less often on the central "
            "estimate only"
        )
    groups = km["involved_per_km"]["groups"]
    shown, ages = groups["18-29"], [groups[g] for g in ("30-44", "45-64")]
    km["involved_per_km"]["by_age"] = (
        f"By age, men aged 18–29 were involved {shown['shown']} times as often as women per "
        f"kilometre (95% sampling interval {shown['interval']}; range {shown['range']}). At "
        f"30–44 and 45–64 the estimates are {ages[0]['shown']} and {ages[1]['shown']} times "
        f"women's rate (95% sampling intervals {ages[0]['interval']} and {ages[1]['interval']}), "
        f"but the ranges, {ages[0]['range']} and {ages[1]['range']}, include 1."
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
        "intervals for chance variation. Rates per kilometre are estimates: the kilometres "
        "driven by each age come from travel surveys, with a 95% sampling interval. How much "
        'they depend on the surveys is on the <a href="drivers.html">drivers page</a>, and the '
        'method on the <a href="data.html">methodology page</a>.</p>'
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
