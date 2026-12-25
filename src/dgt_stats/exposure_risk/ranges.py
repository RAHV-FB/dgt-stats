"""How far the ratios between ages move under the alternative assumptions.

The published estimate (:func:`dgt_stats.exposure_risk.national.rates`, :func:`older_split`)
gives each age group's involvement per kilometre against drivers aged 45-64, with a 95%
sampling interval. :func:`ranges` adds the lowest and highest ratio under the alternative
assumptions, each computed around that estimate:

* the regional profile: the Barcelona-area survey alone, the Madrid survey alone, the Barcelona
  area, the Madrid survey or both carrying driving per licence holder instead of per resident
  (the provinces of Barcelona and Madrid are among the three of Spain's provinces with the lowest
  licence holding at 18-29 against 45-64), and each part of the province alone;
* the age mix of the kilometres the survey's working days do not cover (weekends and public
  holidays, and the remainder of DGT's total, :mod:`dgt_stats.exposure_risk.coverage`);
* the split of the 65-and-over kilometres between 65-74 and 75 and over
  (:data:`dgt_stats.exposure_risk.national.SPLITS`);
* the treatment of trip distances in the Barcelona-area survey
  (:func:`dgt_stats.emef.exposure.trip_km_variants`: unbanded trips bounded at another speed,
  capped, unbounded or left out, the car leg of multimodal trips counted as nothing or in full,
  fixed band midpoints, a road distance bounded by speed);
* the age of the drivers whose age is not recorded: all of them in one of the four age groups.

The first three are crossed (every combination). The distance treatments and the unrecorded ages
are varied alone, around the central estimate: assigning all the unrecorded ages to one group in
every combination would compound an extreme, and so would the extreme distance treatments
(unbanded trips left out, or at the model's mean with no bound, an extrapolation beyond the
longest banded trips). A range is the spread of the alternatives tried, not a confidence interval
and not a bound: other choices would widen it. It leaves out each alternative's own sampling
error; :func:`end_reach` gives that of the end nearest 1, by one rule for every measure, profile
and age group (:func:`sex_end_reach` for men against women), and where it takes that end to 1 a
direction is only suggested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dgt_stats.emef import exposure
from dgt_stats.exposure_risk import coverage, national

GROUPS = national.GROUPS
REFERENCE = national.REFERENCE
OLDER = national.OLDER
# The measures per km, by the name the ranges give them, with the count each is a rate of: the
# column of the counts and the start of the measure's columns in :func:`national.rates`.
MEASURES = {"involved per km": "involved", "killed per km": "killed"}
CENTRAL_PROFILE = "central average of the Barcelona and Madrid surveys"
BARCELONA_PROFILE = "Barcelona-area survey alone"
MADRID_PROFILE = "Madrid survey alone"
BARCELONA_LICENCE_PROFILE = "Barcelona area per licence holder"
MADRID_LICENCE_PROFILE = "Madrid survey per licence holder"
BOTH_LICENCE_PROFILE = "both surveys per licence holder"
# The men-against-women rows of :func:`ranges` vary the regional profile alone, and name no one
# alternative as producing their ends.
OTHER_PROFILES = "other regional profiles"
MIX_LABELS = {
    coverage.WORKING_DAY_MIX: "working-day mix",
    national.EMEF_WEEKEND_PROXY: "EMEF weekend stays",
    national.MOVILIA_WEEKEND: "MOVILIA weekend trips",
    coverage.LONG_DISTANCE_MIX: "MOVILIA long journeys",
}
SPLIT_LABELS = {
    national.REFERENCE_SPLIT: "Madrid km per resident",
    national.LICENCE_SPLIT: "Madrid km per licence holder",
    national.EQUAL_SPLIT: "equal km per licence holder",
    national.MEN_PATTERN_SPLIT: "Madrid men's km per licence holder for both sexes",
    national.COHORT_SPLIT: f"Madrid km per resident moved to {national.YEAR} licence holding",
}


def part_alone(area: str) -> str:
    """The name of the profile of one part of the province of Barcelona alone, as the labels of
    the alternatives (and the ends of the ranges) give it."""
    return area[0].upper() + area[1:] + " alone"


# Every regional profile of :func:`profiles`, by the name the labels of the alternatives (and the
# ends of the ranges) give it, with the method under which :func:`national.rates`
# (``risk_national_rates``) gives that profile's own ratios and their 95% sampling intervals.
PROFILE_METHODS: dict[str, str] = {
    CENTRAL_PROFILE: national.CENTRAL_METHOD,
    BARCELONA_PROFILE: national.BARCELONA_METHOD,
    MADRID_PROFILE: national.MADRID_METHOD,
    BARCELONA_LICENCE_PROFILE: national.LICENCE_METHOD,
    MADRID_LICENCE_PROFILE: national.MADRID_LICENCE_METHOD,
    BOTH_LICENCE_PROFILE: national.AVERAGE_LICENCE_METHOD,
    **{part_alone(area): national.part_method(area) for area in exposure.AREAS},
}
# How the pages name each profile in a sentence; a part of the province alone is named as such.
PROFILE_TEXT: dict[str, str] = {
    CENTRAL_PROFILE: "the average of the two surveys",
    BARCELONA_PROFILE: "the Barcelona-area survey alone",
    MADRID_PROFILE: "the Madrid survey alone",
    BARCELONA_LICENCE_PROFILE: "the Barcelona-area survey carried per licence holder",
    MADRID_LICENCE_PROFILE: "the Madrid survey carried per licence holder",
    BOTH_LICENCE_PROFILE: "both surveys carried per licence holder",
    **{part_alone(area): "one part of the Barcelona area alone" for area in exposure.AREAS},
}


def profiles() -> dict[str, dict]:
    """The central profile and every alternative regional profile: each survey alone, the
    Barcelona area, the Madrid survey and both carrying driving per licence holder instead of per
    resident, and each part of the province alone."""
    out = {
        CENTRAL_PROFILE: national.average_profile(),
        BARCELONA_PROFILE: national.emef_profile(),
        MADRID_PROFILE: national.edm_profile(),
        BARCELONA_LICENCE_PROFILE: national.licence_calibrated(national.emef_profile()),
        MADRID_LICENCE_PROFILE: national.licence_calibrated(
            national.edm_profile(), national.MADRID_PROVINCE
        ),
        BOTH_LICENCE_PROFILE: national.average_profile(per_licence=True),
    }
    for area in exposure.AREAS:
        out[part_alone(area)] = national.emef_profile(area)
    if set(out) != set(PROFILE_METHODS) or set(out) != set(PROFILE_TEXT):
        raise ValueError("ranges: every profile needs its method in the rates and its name")
    return out


def profile_of(label: str) -> str:
    """The regional profile an alternative rests on (``label``, as ``range_min_from`` or
    ``range_max_from`` print it): the profile its label starts with, or the central profile, which
    every alternative that names no other keeps (another age mix for the kilometres the survey
    does not cover, another split at 75, another treatment of trip distances, or the drivers of
    unrecorded age placed in one group). The men-against-women rows name no single alternative."""
    if label == OTHER_PROFILES:
        raise ValueError("ranges: the men-against-women ranges name no single profile")
    first = label.split("; ")[0]
    return first if first in PROFILE_METHODS else CENTRAL_PROFILE


def end_reach(row: pd.Series, rates: pd.DataFrame) -> dict[str, object] | None:
    """The end nearest 1 of a range per km (``row``, a row of :func:`ranges`) when every
    alternative puts the ratio on one side of 1, with the sampling error of the profile it rests
    on (:func:`profile_of`), which the range leaves out, as it leaves out every alternative's.

    Returns the profile (``profile``), the end (``end``) and ``reach``: the end scaled by the
    relative 95% sampling interval of that profile's own ratio of the row's measure, involvement
    or deaths per km, at the same ages (``rates``, :func:`national.rates`; at 65 and over for
    65-74 and 75 and over, which the rates do not split), with the Monte Carlo error of that
    scaled end (``reach_mc_se``). Where ``reach`` lies on the other side of 1 (``crosses``), the
    profile's own sampling error takes the end to 1, and the direction is only suggested;
    otherwise it holds under every assumption tested. The rule is the same for every measure,
    profile and age group. Chance in the counts is common to every alternative, so it bears on the
    end nearest 1 as on the central estimate: each measure is read with the interval of its own
    counts, which for deaths, far fewer than the drivers involved, is much the wider. None when
    the range includes 1."""
    if float(row.range_min) > 1:
        end, label, side = float(row.range_min), str(row.range_min_from), "low"
    elif float(row.range_max) < 1:
        end, label, side = float(row.range_max), str(row.range_max_from), "high"
    else:
        return None
    profile = profile_of(label)
    group = row["group"] if "group" in row.index else row.name
    ages = "65+" if group in OLDER else group
    own = rates[(rates.method == PROFILE_METHODS[profile]) & (rates.group == ages)].iloc[0]
    ratio = f"{MEASURES[row.measure]}_ratio"
    scale = end / float(own[ratio])
    return _reach(
        profile,
        end,
        float(own[f"{ratio}_{side}"]) * scale,
        float(own[f"{ratio}_mc_se_{side}"]) * scale,
    )


def _reach(profile: str, end: float, reach: float, error: float) -> dict[str, object]:
    """An end of a range beside where its profile's own sampling error takes it."""
    return {
        "profile": profile,
        "end": end,
        "reach": reach,
        "reach_mc_se": error,
        "crosses": reach < 1 if end > 1 else reach > 1,
    }


# The columns of :func:`national.sex_per_km_by_age` that hold the ratio of men to women, crude and
# at equal age: the ratio, and the start of its interval's, the interval's Monte Carlo errors' and
# its range's.
SEX_RATIO_COLUMNS = {
    "crude": ("ratio_men_to_women", "ratio", "mc_se", "range"),
    "equal age": (
        "ratio_age_adjusted",
        "age_adjusted",
        "age_adjusted_mc_se",
        "age_adjusted_range",
    ),
}


def sex_end_reach(
    by_age: pd.DataFrame, measure: str, group: str, kind: str = "crude"
) -> dict[str, object] | None:
    """:func:`end_reach` for men against women per km (``by_age``,
    :func:`national.sex_per_km_by_age`), whose range is the spread of the regional profiles alone:
    the end nearest 1 is one profile's own ratio, and ``reach`` the near end of that profile's own
    95% sampling interval of the same measure and group. ``kind`` is a key of
    :data:`SEX_RATIO_COLUMNS`: the crude ratio, or the ratio at equal age. None when the range
    includes 1."""
    ratio, interval, error, span = SEX_RATIO_COLUMNS[kind]
    rows = by_age[(by_age.measure == measure) & (by_age.group == group)].set_index("profile")
    central = rows.loc[national.CENTRAL_METHOD]
    others = rows.drop(index=national.CENTRAL_METHOD)[ratio]
    if float(central[f"{span}_low"]) > 1:
        method, end, side = others.idxmin(), float(central[f"{span}_low"]), "low"
    elif float(central[f"{span}_high"]) < 1:
        method, end, side = others.idxmax(), float(central[f"{span}_high"]), "high"
    else:
        return None
    own = rows.loc[method]
    if not np.isclose(end, float(own[ratio]), rtol=1e-9):
        raise ValueError(f"ranges: men against women at {group}: the range is not its profiles'")
    (profile,) = (name for name, known in PROFILE_METHODS.items() if known == method)
    return _reach(profile, end, float(own[f"{interval}_{side}"]), float(own[f"{error}_{side}"]))


def lowest_text(ends: list[tuple[str, str]], above: bool = True) -> str:
    """Why a direction is only suggested at the age groups of ``ends``: each group's label as the
    pages print it, with the profile its range's end nearest 1 comes from (:func:`end_reach`).
    For one group, 'the lowest comes from the Madrid survey carried per licence holder, whose own
    sampling error, left out of the range, takes it to 1'; for several, 'at each age the lowest
    comes from a profile whose own sampling error, left out of the range, takes it to 1 (...)',
    naming each. ``above`` False words it for ranges below 1."""
    end = "lowest" if above else "highest"
    error = "own sampling error, left out of the range, takes it to 1"
    if len(ends) == 1:
        return f"the {end} comes from {PROFILE_TEXT[ends[0][1]]}, whose {error}"
    named = "; ".join(f"{PROFILE_TEXT[profile]} at {label}" for label, profile in ends)
    return f"at each age the {end} comes from a profile whose {error} ({named})"


def _ratios(
    counts: pd.DataFrame, shares: pd.Series, older: float, killed: bool = False
) -> dict[str, float]:
    """Ratios to 45-64 of involvement (or deaths) per km at every age, from the counts, the km
    shares of the four groups and the 75+ share of the 65+ km."""
    column = "killed" if killed else "involved"
    reference = float(counts.loc[REFERENCE, column]) / float(shares[REFERENCE])
    out = {
        group: float(counts.loc[group, column]) / float(shares[group]) / reference
        for group in GROUPS
    }
    for group, part in (("65-74", 1 - older), ("75+", older)):
        out[group] = float(counts.loc[group, column]) / (part * float(shares["65+"])) / reference
    return out


def _label(profile: str, non_working: str, remainder: str, split: str) -> str:
    """What differs from the central estimate in one combination."""
    parts = []
    if profile != CENTRAL_PROFILE:
        parts.append(profile)
    if non_working != coverage.WORKING_DAY_MIX:
        parts.append(f"weekends and holidays: {MIX_LABELS[non_working]}")
    if remainder != coverage.WORKING_DAY_MIX:
        parts.append(f"remainder: {MIX_LABELS[remainder]}")
    if split != national.REFERENCE_SPLIT:
        parts.append(f"split at 75: {SPLIT_LABELS[split]}")
    return "; ".join(parts) or "central"


def alternatives() -> pd.DataFrame:
    """Every combination of regional profile, age mix of the uncovered kilometres and split at
    75, and every treatment of trip distances and every placement of the unrecorded ages around
    the central estimate, with the ratios to 45-64 of involvement and deaths per km at every
    age."""
    counts = national.drivers_involved().set_index("group")
    splits = national._older_ratios()
    rows = []

    def record(label: str, shares: pd.Series, older: float, how: str, extra=None) -> None:
        involved = _ratios(extra if extra is not None else counts, shares, older)
        killed = _ratios(extra if extra is not None else counts, shares, older, killed=True)
        rows.append({"label": label, "how": how, "measure": "involved per km"} | involved)
        rows.append({"label": label, "how": how, "measure": "killed per km"} | killed)

    for name, profile in profiles().items():
        km, _ = national.national_km(profile)
        base = km / km.sum()
        for split, ratios in splits.items():
            older_km = national._split_older(profile, ratios)
            older = older_km["75+"] / sum(older_km.values())
            for non_working in coverage.NON_WORKING_MIXES:
                for remainder in coverage.REMAINDER_MIXES:
                    shares = coverage.structure_shares(base, non_working, remainder)
                    record(
                        _label(name, non_working, remainder, split),
                        shares,
                        float(older),
                        "combination",
                    )
    # The treatments of trip distances, one at a time, around the central estimate: the Barcelona
    # half of the central profile under each treatment, everything else as in the estimate.
    for name in exposure.trip_variant_names():
        profile = national.average_profile(column=name)
        km, _ = national.national_km(profile)
        older_km = national._split_older(profile, splits[national.REFERENCE_SPLIT])
        record(
            f"trip distances: {name}",
            km / km.sum(),
            float(older_km["75+"] / sum(older_km.values())),
            "distance treatment",
        )
    # The unrecorded ages, one assumption at a time, around the central estimate. Those put in
    # the 65-and-over group are split between 65-74 and 75+ as the recorded drivers are.
    profile = national.average_profile()
    km, _ = national.national_km(profile)
    base = km / km.sum()
    older_km = national._split_older(profile, splits[national.REFERENCE_SPLIT])
    older = float(older_km["75+"] / sum(older_km.values()))
    unknown = counts.loc["unknown", ["involved", "killed"]]
    for assigned in GROUPS:
        moved = counts.copy()
        moved.loc[assigned, ["involved", "killed"]] += unknown
        if assigned == "65+":
            for group in OLDER:
                part = (
                    counts.loc[group, ["involved", "killed"]]
                    / counts.loc["65+", ["involved", "killed"]]
                )
                moved.loc[group, ["involved", "killed"]] += unknown * part
        record(
            f"unrecorded ages all in {assigned.replace('16-29', '18-29')}",
            base,
            older,
            "unrecorded age",
            extra=moved,
        )
    return pd.DataFrame(rows)


def end_text(value: float) -> str:
    """A ratio printed to one decimal, or to two where one decimal would print 1.0 for a ratio that
    is not 1 to two decimals: a range end of 0.95 lies below 1, and printed as 1.0 it would read as
    touching it."""
    one, two = f"{float(value):.1f}", f"{float(value):.2f}"
    return two if one == "1.0" and two != "1.00" else one


def span_text(low: float, high: float) -> str:
    """A range or interval of ratios, ``low–high``, each end printed by :func:`end_text`."""
    return f"{end_text(low)}–{end_text(high)}"


def _end(frame: pd.DataFrame, group: str, which: str) -> tuple[float, str]:
    index = frame[group].idxmin() if which == "min" else frame[group].idxmax()
    return float(frame.loc[index, group]), str(frame.loc[index, "label"])


def ranges(rates: pd.DataFrame, older: pd.DataFrame, sex: pd.DataFrame) -> pd.DataFrame:
    """The compact table of ranges: for each measure and age group, the central ratio to
    drivers aged 45-64, its 95% sampling interval, and the lowest and highest ratio under the
    alternatives (with what produces each end), and the same for men against women, where the ratio
    is of men's rate to women's.

    ``rates`` is :func:`national.rates`, ``older`` is :func:`national.older_split` and ``sex`` is
    :func:`national.sex_per_km`."""
    grid = alternatives()
    central = rates[rates.method == national.CENTRAL_METHOD].set_index("group")
    split = older[
        (older.profile == national.CENTRAL_METHOD) & (older.assumption == national.REFERENCE_SPLIT)
    ].set_index("group")
    rows = []
    for measure, column in MEASURES.items():
        part = grid[grid.measure == measure]
        for group in (*GROUPS, *OLDER):
            if column == "killed" and group in OLDER:
                continue
            if group in OLDER:
                ratio, low, high = (
                    split.loc[group, c] for c in ("ratio_to_45_64", "ratio_low", "ratio_high")
                )
            else:
                row = central.loc[group]
                ratio = row[f"{column}_ratio"]
                low, high = row[f"{column}_ratio_low"], row[f"{column}_ratio_high"]
            lowest, lowest_from = _end(part, group, "min")
            highest, highest_from = _end(part, group, "max")
            rows.append(
                {
                    "measure": measure,
                    "group": group,
                    "ratio": float(ratio),
                    "ratio_low": float(low),
                    "ratio_high": float(high),
                    "range_min": lowest,
                    "range_max": highest,
                    "range_min_from": lowest_from,
                    "range_max_from": highest_from,
                }
            )
    out = pd.DataFrame(rows)
    # Every ratio of the table lies inside its range, and the central combination is the
    # published estimate.
    inside = (out.range_min <= out.ratio + 1e-9) & (out.ratio <= out.range_max + 1e-9)
    if not inside.all():
        raise ValueError(f"ranges: central ratio outside its range:\n{out[~inside]}")
    centre = grid[grid.label == "central"]
    for measure, column in MEASURES.items():
        # The older groups' centre is the conditional estimate on the Madrid split
        # (:func:`national.older_split`), published for involvement only.
        for group in (*GROUPS, *(OLDER if column == "involved" else ())):
            published = float(out[(out.measure == measure) & (out.group == group)].ratio.iloc[0])
            found = float(centre[centre.measure == measure][group].iloc[0])
            if not np.isclose(found, published, rtol=1e-9):
                raise ValueError(f"ranges: central combination differs from the rates: {group}")
    men = pd.DataFrame(
        {
            "measure": sex.measure,
            "group": "men to women",
            "ratio": sex.ratio_men_to_women,
            "ratio_low": sex.ratio_low,
            "ratio_high": sex.ratio_high,
            "range_min": sex.range_low,
            "range_max": sex.range_high,
            "range_min_from": OTHER_PROFILES,
            "range_max_from": OTHER_PROFILES,
        }
    )
    return pd.concat([out, men], ignore_index=True)
