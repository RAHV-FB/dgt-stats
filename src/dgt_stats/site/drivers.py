"""Driver age and sex: how often car drivers are involved in crashes for the distance they drive,
and how often a crash kills the driver.

The opening states the results in the order of how firmly they are known; the sections take
involvement per kilometre first, then deaths once involved, then men against women. Deaths once involved, by
age, are counted in DGT's statistical tables and need no estimate of distance. Involvement per
kilometre by age is an estimate whose size depends on assumptions, and whose direction holds under
all of them at 18-29 only (at 30-44 and 75 and over the sampling error of the lowest alternative,
which the ranges leave out, takes it to 1), so every ratio is printed with its 95% sampling
interval and the range across the alternative assumptions tested (``risk_national_ranges``); the
conditional estimate for 75 and over is printed only with its condition. Men against women comes
last, in the same order: killed and involved per licence holder and killed once involved, which are
counted, then per kilometre, where neither sex is shown to be involved more often.
``technical_notes`` gives the methodology page the rest: what is measured, how the kilometres by
age were estimated from the EMEF working-day survey and the Madrid household survey
(``scripts/exposure_risk.py``; ``docs/DRIVER_AGE_EXPOSURE.md``), what DGT's kilometres are made of,
what the ranges span, the separate comparison inside Barcelona and the caveat on drivers aged 75
and over.

Every number is read from the ``risk_*``, ``emef_*`` and ``drivers_sex_*`` tables, and many
sentences of the page and its notes are checked against them (``_facts``) before either is written.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from dgt_stats import driver_risk, edm2018, risk_trends
from dgt_stats.emef import exposure, publication
from dgt_stats.emef import variables as emef_variables
from dgt_stats.exposure_risk import barcelona as city_design
from dgt_stats.exposure_risk import calendar as day_calendar
from dgt_stats.exposure_risk import national
from dgt_stats.exposure_risk import ranges as alternatives
from dgt_stats.io_exposure import CENSUS_B_TABLE_YEARS
from dgt_stats.site.components import (
    _fmt_dec,
    _fmt_pct,
    _join,
    _signed_pct,
    definition_link,
    downloads,
    figure,
    figure_ref,
    limitation,
    read_table,
    render_page,
    summary,
    table,
)
from dgt_stats.site.numbers import (
    ABOVE,
    INCLUDES,
    MC_MARGIN,
    REACHES,
    _driver_numbers,
    _sex_numbers,
    end_reach,
    joint_interval,
    mc_interval,
    per_km_ratio,
    side_of_one,
)

# The drivers of recorded age who left the scene are compared with the others on their share under
# this age, with Fisher's exact test, two-sided; they are said to be younger when the test passes
# at ``YOUNGER_LEVEL``.
YOUNGER_THAN = 45
YOUNGER_LEVEL = 0.05
# How far down Spain's ranking of young licence holding (lowest first) the two surveys' provinces
# may stand for the page to say they come from where young adults hold licences least often.
LOWEST_PROVINCES = {2: "two", 3: "three"}

REFERENCE = "45-64"
YEAR = national.YEAR
CITY_YEAR = city_design.YEAR
SURVEY_YEARS = f"{min(exposure.CONTEMPORARY_YEARS)}–{max(exposure.CONTEMPORARY_YEARS)}"
GROUPS = ("18-29", "30-44", "45-64", "65+")
LABELS = {
    "18-29": "18–29",
    "30-44": "30–44",
    "45-64": "45–64",
    "65+": "65 and over",
    "65-74": "65–74",
    "75+": "75 and over",
}
CRTM_URL = "https://www.crtm.es"
EXPOSURE_DOC = "https://github.com/RAHV-FB/dgt-stats/blob/main/docs/DRIVER_AGE_EXPOSURE.md"
# The sections of the methodology page that hold this page's technical notes.
NOTES_ANCHOR = "drivers-per-km"
OLDER_NOTES_ANCHOR = "drivers-75-and-over"
# The age groups at 65 and over whose ratios per km the page reads.
OLDER_ROWS = ("65+", "65-74", "75+")
# Counts the notes give in words.
WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def _check(holds: bool, claim: str) -> None:
    if not holds:
        raise ValueError(f"drivers page: the tables no longer support: {claim}")


def _pair(low: float, high: float, digits: int = 1) -> str:
    return f"{float(low):.{digits}f}–{float(high):.{digits}f}"


def _interval(row: pd.Series, digits: int, kind: str = "ratio") -> str:
    """The 95% sampling interval of a row of ``risk_sex_per_km_by_age``, at the precision its
    Monte Carlo errors support or at ``digits`` if that is coarser: the crude ratio's or, with
    ``kind="age_adjusted"``, that of the ratio at equal age."""
    if kind == "age_adjusted":
        ends = ("age_adjusted_low", "age_adjusted_high")
        errors = ("age_adjusted_mc_se_low", "age_adjusted_mc_se_high")
    else:
        ends, errors = ("ratio_low", "ratio_high"), ("mc_se_low", "mc_se_high")
    return mc_interval(*(row[c] for c in ends), *(row[c] for c in errors), digits)


def _same_sex(row: pd.Series) -> str:
    """'3.0 (2.3–4.0)': a group's ratio of deaths once involved to drivers aged 45-64's between
    drivers of the same sex, with its 95% interval (a row of ``risk_severity_and_licences``)."""
    return (
        f"{float(row.killed_ratio_same_sex):.1f} "
        f"({_pair(row.killed_ratio_same_sex_low, row.killed_ratio_same_sex_high)})"
    )


def _detail(estimate: dict, long: bool = False) -> str:
    """'(95% sampling interval 2.5–2.9; range 1.5–3.6)', the interval and the range beside a
    ratio; ``long`` names the range as the one under other assumptions."""
    name = "range under other assumptions" if long else "range"
    return f"(95% sampling interval {estimate['interval']}; {name} {estimate['range']})"


def _facts() -> SimpleNamespace:
    """Every figure the page and its technical notes quote, read from the tables, with the checks
    that the sentences built on them still hold."""
    numbers = _driver_numbers()
    central, older, severity = numbers["central"], numbers["older"], numbers["severity"]
    involved = numbers["involved_ranges"]
    # The working-day comparison inside Barcelona: every count of its drivers, and the central one.
    city_all = read_table("risk_barcelona_rates")
    city = city_all[city_all.numerator == city_all.numerator.iloc[0]]
    killed_ranges = numbers["ranges"][numbers["ranges"].measure == "killed per km"].set_index(
        "group"
    )
    per_km = {g: per_km_ratio(numbers, g) for g in (*GROUPS, "65-74", "75+")}
    rates = read_table("risk_national_rates").set_index(["method", "group"])
    numerator = read_table("risk_national_numerator").set_index("group")
    shares = read_table("risk_national_shares")
    parts = read_table("risk_coverage").set_index("component")
    employment = read_table("emef_employment_benchmark")
    emef_choices = read_table("emef_sensitivity").set_index("variant")
    sex = _sex_numbers()
    sex_ratios, sex_rates = sex["ratios"], sex["rates"]
    licence_class = read_table("drivers_sex_licence_class").set_index(
        ["denominator", "band", "measure"]
    )
    # Men against women per km: every profile, by age group and at 18 and over.
    sex_by_age = read_table("risk_sex_per_km_by_age")
    sex_km = sex_by_age[sex_by_age.profile == national.CENTRAL_METHOD].set_index(
        ["measure", "group"]
    )
    sex_profiles = sex_by_age[
        (sex_by_age.group == national.ADULT) & (sex_by_age.measure == "involved per km")
    ].set_index("profile")
    sex_years = str(sex_rates.years.iloc[0]).replace("-", "–")
    men_share = float(sex_km.loc[("involved per km", national.ADULT), "men_share_of_km"])
    killed = {g: float(severity.loc[g, "killed_per_1000_involved"]) for g in severity.index}
    unknown_share = float(numerator.unknown_share.iloc[0])
    under_18 = int(numerator.loc[national.UNDER_18, "involved"])
    # The rates leave the drivers of unrecorded age out of the involved and the killed alike, so
    # each count's own share is what its rates lose.
    known, unrecorded = numerator.loc[list(GROUPS)].sum(), numerator.loc["unknown"]
    unknown_killed_share = float(unrecorded.killed / (known.killed + unrecorded.killed))
    # Within the table's precision; a share over other groups would differ by far more.
    _check(
        abs(float(unrecorded.involved / (known.involved + unrecorded.involved)) - unknown_share)
        < 1e-6,
        "the share of drivers of unrecorded age is taken over the same groups as the rates",
    )
    working, non_working = national.working_days(YEAR)
    # The two surveys' provinces and Spain's young licence holding, and both surveys carried per
    # licence holder.
    licence = read_table("risk_licence_18_29").set_index("place")
    source_provinces = licence.loc[[national.BARCELONA_PROVINCE, national.MADRID_PROVINCE]]
    per_licence = rates.loc[(national.AVERAGE_LICENCE_METHOD, "18-29")]
    _check(
        int(source_provinces["rank"].max()) in LOWEST_PROVINCES
        and bool(
            (
                source_provinces.ratio_18_29_to_45_64 < licence.loc["Spain"].ratio_18_29_to_45_64
            ).all()
        )
        and float(per_licence.involved_ratio) < float(central.loc["18-29", "involved_ratio"])
        and float(per_licence.involved_ratio_high) < float(central.loc["18-29", "involved_ratio"]),
        "the two surveys' provinces are among Spain's two or three provinces with the lowest young "
        "licence holding relative to 45-64, and carried per licence holder the surveys put the "
        "18-29 ratio below "
        "the estimate",
    )
    # Drivers of unrecorded age: many left the scene, and those of recorded age who did were
    # younger than the others, on the share under ``YOUNGER_THAN``, tested.
    fled = read_table("risk_fled_drivers").set_index("band")
    recorded = fled.drop(index="unknown")
    fled_recorded_share = float(recorded.fled.sum() / recorded.involved.sum())
    younger = [
        band
        for band in recorded.index
        if "-" in str(band) and int(str(band).split("-")[1]) < YOUNGER_THAN
    ]
    stayed = recorded.involved - recorded.fled
    fled_younger, fled_all = int(recorded.fled[younger].sum()), int(recorded.fled.sum())
    stayed_younger, stayed_all = int(stayed[younger].sum()), int(stayed.sum())
    fled_younger_share = fled_younger / fled_all
    involved_younger_share = float(recorded.involved[younger].sum() / recorded.involved.sum())
    fled_p = float(
        stats.fisher_exact(
            [
                [fled_younger, fled_all - fled_younger],
                [stayed_younger, stayed_all - stayed_younger],
            ]
        )[1]
    )
    young_unrecorded = float(central.loc["18-29", "involved_ratio"]) * (
        float(numerator.loc["18-29", "involved"] + numerator.loc["unknown", "involved"])
        / float(numerator.loc["18-29", "involved"])
    )
    _check(
        float(fled.loc["unknown", "fled_share"]) > 10 * fled_recorded_share
        and bool(younger)
        and all(
            int(str(band).rstrip("+").split("-")[0]) >= YOUNGER_THAN
            for band in recorded.index
            if band not in younger
        )
        and fled_younger_share > involved_younger_share
        and fled_p < YOUNGER_LEVEL
        and young_unrecorded < float(involved.loc["18-29", "range_max"]),
        "drivers of unrecorded age left the scene far more often than the others, those of "
        f"recorded age who fled were more often under {YOUNGER_THAN} than the others, by a "
        "two-sided Fisher test, and all of them at 18-29 stays inside the range",
    )
    # The splits at 75 that test Madrid's own pattern: women's fall as men's, and licence holding
    # moved from 2018 to the year of the rates.
    split_table = read_table("risk_older_split")
    split_table = split_table[split_table.profile == national.CENTRAL_METHOD]
    men_pattern = split_table[
        (split_table.assumption == national.MEN_PATTERN_SPLIT) & (split_table.group == "75+")
    ].iloc[0]
    cohort = split_table[
        (split_table.assumption == national.COHORT_SPLIT) & (split_table.group == "75+")
    ].iloc[0]
    reference_split = split_table[
        (split_table.assumption == national.REFERENCE_SPLIT) & (split_table.group == "75+")
    ].iloc[0]
    licence_growth = {
        sex: float(cohort[f"ratio_75_to_65_74_{sex}"] / reference_split[f"ratio_75_to_65_74_{sex}"])
        - 1
        for sex in ("male", "female")
    }
    # Madrid's km per licence holder at 75 and over against 65-74, by sex, with its interval and the
    # drivers it rests on; the licence split's ratio over licence holding's (the equal split's).
    holder = read_table("risk_older_per_licence_holder").set_index("sex")
    licence_split, equal_split = (
        split_table[(split_table.assumption == split) & (split_table.group == "75+")].iloc[0]
        for split in (national.LICENCE_SPLIT, national.EQUAL_SPLIT)
    )
    per_holder = {
        sex: float(
            licence_split[f"ratio_75_to_65_74_{sex}"] / equal_split[f"ratio_75_to_65_74_{sex}"]
        )
        for sex in ("male", "female")
    }
    men_holder, women_holder = holder.loc["male"], holder.loc["female"]
    _check(
        all(
            abs(per_holder[sex] / float(holder.loc[sex, "ratio_per_dgt_holder"]) - 1) < 1e-6
            for sex in per_holder
        )
        and 0.4 < per_holder["male"] < 0.6
        and float(men_holder.ratio_high) < 1
        and float(women_holder.ratio_low) < 1 < float(women_holder.ratio_high),
        "per licence holder, Madrid's men aged 75 and over drive about half as far as those aged "
        "65-74, clearly less, while its women's interval includes 1, so the survey cannot tell "
        "whether their driving falls at all",
    )
    # Licence holders per resident at 75 and over against 65-74, in Spain (the equal split's ratio
    # of kilometres per resident is that of licence holders) and in the province of Madrid.
    licence_fall = {
        sex: (
            float(equal_split[f"ratio_75_to_65_74_{sex}"]),
            float(holder.loc[sex, "dgt_prevalence_ratio"]),
        )
        for sex in ("male", "female")
    }
    every_split = read_table("risk_older_split")
    every_split = every_split[every_split.group == "75+"].pivot(
        index="profile", columns="assumption", values="ratio_to_45_64"
    )
    _check(
        abs(float(licence_split.ratio_to_45_64 / reference_split.ratio_to_45_64) - 1) < 0.05,
        "Madrid's kilometres per licence holder applied to Spain's licence holders change the "
        "75-and-over estimate little, by less than a twentieth",
    )
    _check(
        all(abs(spain / madrid - 1) < 0.1 for spain, madrid in licence_fall.values()),
        "licence holding falls from 65-74 to 75 and over about as much in the province of Madrid "
        "as in Spain, within a tenth for men and for women",
    )
    _check(
        set(every_split.columns) == set(national.SPLITS)
        and bool((every_split.idxmin(axis=1) == national.EQUAL_SPLIT).all()),
        "equal kilometres per licence holder at 65-74 and at 75 and over give the lowest ratio at "
        "75 and over of every split, under every profile",
    )
    _check(
        float(men_pattern.ratio_to_45_64) > float(older.loc["75+", "ratio_to_45_64"])
        and alternatives.SPLIT_LABELS[national.MEN_PATTERN_SPLIT]
        in str(involved.loc["75+", "range_max_from"])
        and float(involved.loc["75+", "range_min"])
        < float(cohort.ratio_to_45_64)
        < float(older.loc["75+", "ratio_to_45_64"])
        and min(licence_growth.values()) > 0,
        "women's km per licence holder falling as men's raises the 75+ estimate and sets the top "
        "of its range; licence holding at 75 and over has grown faster than at 65-74 since the "
        "Madrid survey, "
        "and moving Madrid's ratio forward with it lowers the estimate, inside the range",
    )

    # What the opening and the section on involvement per km claim about each age group.
    _check(
        float(central.loc["18-29", "involved_ratio_low"]) > 2
        and float(involved.loc["18-29", "range_min"]) > 1.2,
        "drivers aged 18-29 are involved more often per km than 45-64, clearly: the sampling "
        "interval is above 2 and every alternative above 1.2",
    )
    _check(
        float(central.loc["30-44", "involved_ratio_low"]) > 1
        and float(involved.loc["30-44", "range_min"]) > 1
        and float(central.loc["30-44", "involved_ratio"])
        < float(central.loc["18-29", "involved_ratio_low"]),
        "at 30-44 the sampling interval and every alternative lie above 1, and the estimate below "
        "18-29's",
    )
    # One rule for every age group: the direction holds under every assumption tested where every
    # alternative lies on one side of 1 and the sampling error of the profile that gives the end
    # nearest 1, which the range leaves out, does not take that end to 1 (:func:`end_reach`).
    # It holds at 18-29. At 30-44 the lowest alternative is the Madrid survey carried per
    # licence holder, whose own interval reaches 1, and at 75 and over, on the splits of the
    # 65-and-over kilometres at 75, it comes from one part of the Barcelona area alone, whose
    # sampling error takes it below 1: there the direction is only suggested. At 65 and over
    # taken together and at 65-74 the ranges include 1.
    one_side = [
        g
        for g in ("18-29", "30-44", *OLDER_ROWS)
        if float(involved.loc[g, "range_min"]) > 1 or float(involved.loc[g, "range_max"]) < 1
    ]
    ends = {g: end_reach(numbers, g) for g in one_side}
    suggested = [g for g in one_side if ends[g]["crosses"]]
    robust = [g for g in one_side if g not in suggested]
    unsettled = [g for g in OLDER_ROWS if g not in one_side]
    _check(
        robust == ["18-29"]
        and suggested == ["30-44", "75+"]
        and all(float(ends[g]["end"]) > 1 for g in suggested)
        and unsettled == ["65+", "65-74"]
        and all(
            float(involved.loc[g, "range_min"]) < 1 < float(involved.loc[g, "range_max"])
            for g in unsettled
        ),
        "the direction holds under every alternative at 18-29, above 45-64; at 30-44 and at 75 "
        "and over every alternative lies above 1 but the range's lower end comes from a profile "
        "whose own sampling interval takes it to 1; at 65 and over taken together and at 65-74 "
        "the ranges include 1",
    )
    # Deaths per km, by the same rule, read with each profile's own interval of deaths per km: the
    # notes state the 65-and-over ratio as a fact, and the driver risk comparison reads every
    # group's. At 18-29 every alternative lies above 1 too, but the lowest comes from one part of
    # the Barcelona area alone, whose sampling error takes it below 1.
    killed_one_side = [
        g
        for g in ("18-29", "30-44", "65+")
        if float(killed_ranges.loc[g, "range_min"]) > 1
        or float(killed_ranges.loc[g, "range_max"]) < 1
    ]
    killed_ends = {g: end_reach(numbers, g, "killed per km") for g in killed_one_side}
    _check(
        killed_one_side == ["18-29", "65+"]
        and all(float(end["end"]) > 1 for end in killed_ends.values())
        and [g for g in killed_one_side if killed_ends[g]["crosses"]] == ["18-29"],
        "deaths per km hold above 45-64 at 65 and over under every alternative, and are only "
        "suggested above it at 18-29, where the range's lower end comes from a profile whose own "
        "sampling interval of deaths takes it to 1",
    )
    # No reading rests on Monte Carlo error: every end that the profile's sampling error leaves
    # on its side of 1 stands clear of 1 by MC_MARGIN errors of the scaled end, and so does the
    # end of deaths per km at 18-29, which it takes to the other side.
    _check(
        all(
            abs(float(end["reach"]) - 1) >= MC_MARGIN * float(end["reach_mc_se"])
            for end in (*ends.values(), *killed_ends.values())
            if not end["crosses"] or end is killed_ends["18-29"]
        ),
        "every range end read as holding, and that of deaths per km at 18-29, stands clear of 1 "
        "by its Monte Carlo error",
    )
    # At 30-44 the lowest alternative is that profile alone, as published in the rates, so the
    # page can give the profile's own interval.
    middle_end = ends["30-44"]
    middle_own = rates.loc[(alternatives.PROFILE_METHODS[middle_end["profile"]], "30-44")]
    _check(
        str(involved.loc["30-44", "range_min_from"]) == middle_end["profile"]
        and np.isclose(float(middle_own.involved_ratio), float(middle_end["end"]), rtol=1e-9)
        and float(middle_own.involved_ratio_low) < 1 < float(middle_own.involved_ratio),
        "the lowest alternative at 30-44 is one profile alone, whose own sampling interval "
        "reaches 1",
    )
    oldest_end = ends["75+"]
    # The interval lies above 1 when its lower end stands clear of 1 by more than its Monte
    # Carlo error: the rule by which the driver risk comparison reads the same figure.
    split_65_74, split_75 = older.loc["65-74"], older.loc["75+"]

    def side(row: pd.Series) -> str:
        return side_of_one(row.ratio_low, row.ratio_high, row.mc_se_low, row.mc_se_high)

    _check(
        side(split_65_74) == ABOVE
        and float(involved.loc["65-74", "range_min"])
        < 1
        < float(involved.loc["65-74", "range_max"]),
        "for drivers aged 65-74 a difference from 45-64 is not established: the sampling "
        "interval lies above 1, but the range is on both sides of it",
    )
    _check(
        side(split_75) == ABOVE
        and 1 < float(involved.loc["75+", "range_min"]) < 1.5
        and float(involved.loc["75+", "range_max"]) > 2 * float(involved.loc["75+", "range_min"])
        and oldest_end["reach"] < 1 < oldest_end["end"]
        and oldest_end["profile"] in alternatives.PROFILE_TEXT
        and alternatives.PROFILE_TEXT[oldest_end["profile"]].startswith("one part of"),
        "for drivers aged 75 and over, conditional on the splits at 75, the sampling interval "
        "and the range lie above 1, the range from not far above 1 to more than twice that; its "
        "lower end comes from one part of the Barcelona area alone, whose own sampling interval "
        "takes it below 1, so the direction is only suggested and the size not established",
    )
    _check(
        float(involved.loc["65+", "range_min"]) < 1 < float(central.loc["65+", "involved_ratio"]),
        "the range for 65 and over includes 1 although the estimate is above it",
    )
    # Each survey alone against their average. The average's sampling interval is narrower than
    # either survey's; at 30-44 and 65 and over the two surveys differ by more than their
    # intervals allow (a z test on the log ratio, the two surveys being independent samples; it
    # is conservative, since both intervals carry the same crash counts' chance variation), the
    # average's interval contains neither, and the range contains both.
    surveys = {
        name: rates.xs(method, level="method")
        for name, method in (
            ("Barcelona", national.BARCELONA_METHOD),
            ("Madrid", national.MADRID_METHOD),
            ("average", national.CENTRAL_METHOD),
        )
    }

    def _log_se(row: pd.Series) -> float:
        return float(np.log(row.involved_ratio_high / row.involved_ratio_low)) / (2 * 1.959964)

    survey_gap = {
        g: float(
            np.log(
                surveys["Barcelona"].loc[g, "involved_ratio"]
                / surveys["Madrid"].loc[g, "involved_ratio"]
            )
        )
        / float(np.hypot(_log_se(surveys["Barcelona"].loc[g]), _log_se(surveys["Madrid"].loc[g])))
        for g in ("18-29", "30-44", "65+")
    }
    apart = [g for g, z in survey_gap.items() if abs(z) > 1.959964]
    _check(
        all(
            _log_se(surveys["average"].loc[g]) < _log_se(surveys[name].loc[g])
            for g in ("18-29", "30-44", "65+")
            for name in ("Barcelona", "Madrid")
        )
        and apart == ["30-44", "65+"]
        and all(
            not (
                surveys["average"].loc[g, "involved_ratio_low"]
                <= surveys[name].loc[g, "involved_ratio"]
                <= surveys["average"].loc[g, "involved_ratio_high"]
            )
            and involved.loc[g, "range_min"]
            <= surveys[name].loc[g, "involved_ratio"]
            <= involved.loc[g, "range_max"]
            for g in apart
            for name in ("Barcelona", "Madrid")
        ),
        "the average's sampling interval is narrower than either survey's; at 30-44 and 65 and "
        "over the surveys differ by more than chance, and the average's interval contains "
        "neither survey's estimate while the range contains both",
    )
    # Until the profile changed, the site published the Barcelona-area profile's estimates; the
    # technical documentation (DRIVER_AGE_EXPOSURE.md) says they lie inside the ranges, so no
    # reading of the page depends on the change.
    split_all = read_table("risk_older_split")
    barcelona_older = split_all[
        (split_all.profile == national.BARCELONA_METHOD)
        & (split_all.assumption == national.REFERENCE_SPLIT)
    ].set_index("group")
    earlier = {
        "18-29": float(surveys["Barcelona"].loc["18-29", "involved_ratio"]),
        "75+": float(barcelona_older.loc["75+", "ratio_to_45_64"]),
    }
    _check(
        all(
            float(involved.loc[g, "range_min"]) <= value <= float(involved.loc[g, "range_max"])
            for g, value in earlier.items()
        ),
        "the estimates published before the change of profile lie inside the ranges",
    )
    # Deaths once involved: the older groups above 45-64, 75 and over most.
    _check(
        float(severity.loc["75+", "killed_ratio_low"]) > 1
        and float(severity.loc["65-74", "killed_ratio_low"]) > 1
        and severity.killed_per_1000_involved.idxmax() == "75+",
        "drivers aged 65-74 and 75 and over die more often once involved than drivers aged "
        "45-64, and 75 and over most often",
    )
    # The same comparison between drivers of the same sex: lower, since more of the older drivers
    # involved are men, who die more often once involved, but still clearly above 1 and highest at
    # 75 and over.
    _check(
        all(
            float(severity.loc[g, "killed_ratio_same_sex_low"]) > 1
            and float(severity.loc[g, "killed_ratio_same_sex"])
            < float(severity.loc[g, "killed_ratio_to_45_64"])
            and float(severity.loc[g, "men_share_of_involved"])
            > float(severity.loc[REFERENCE, "men_share_of_involved"])
            for g in ("65-74", "75+")
        )
        and float(severity.loc["75+", "killed_ratio_same_sex_low"]) > 2
        and float(severity.loc["75+", "killed_ratio_same_sex"])
        > float(severity.loc["65-74", "killed_ratio_same_sex"]),
        "between drivers of the same sex, 65-74 and 75 and over die more often once involved than "
        "45-64 (75 and over far more often), a little less than in the crude ratio, as more of "
        "the older drivers involved are men",
    )
    # How much of the injury crashes of drivers aged 75 and over would have to be missing from
    # the records, with none missing at 45-64, for their ratio of deaths once involved to fall to 2.
    missing_for_two = 1 - 2 / float(severity.loc["75+", "killed_ratio_to_45_64"])
    _check(0.25 < missing_for_two < 0.75, "a large share of crashes would have to be missing")
    # Deaths per km at 65 and over are involvement per km times deaths once involved, which needs no
    # kilometres and so is the same under every alternative: most of the excess comes from it where
    # it is above every ratio of involvement.
    once_65 = float(severity.loc["65+", "killed_ratio_to_45_64"])
    _check(
        np.isclose(
            float(central.loc["65+", "killed_ratio"]),
            float(central.loc["65+", "involved_ratio"]) * once_65,
            rtol=1e-6,
        ),
        "at 65 and over the ratio of deaths per km is that of involvement per km times that of "
        "deaths once involved",
    )
    _check(
        once_65 > float(involved.loc["65+", "range_max"]),
        "at 65 and over the ratio of deaths once involved is above that of involvement per km "
        "under every alternative",
    )
    _check(
        float(severity.loc["75+", "killed_ratio_low"]) > 2,
        "a crash is far more often fatal for drivers aged 75 and over than for those aged 45-64 "
        "(the interval of the ratio of deaths once involved lies above 2), with no kilometres",
    )
    # Men and women.
    car = sex_ratios.xs("car", level="scope")
    adult = car.xs("18+", level="band")
    bands = car.drop(index="18+", level="band")
    involved_sex = sex_km.loc[("involved per km", national.ADULT)]
    killed_sex = sex_km.loc[("killed per km", national.ADULT)]
    young_sex = sex_km.loc[("involved per km", "18-29")]
    middle_sex = [sex_km.loc[("involved per km", g)] for g in ("30-44", "45-64")]
    older_sex = sex_km.loc[("involved per km", "65+")]
    _check(
        float(adult.low.min()) > 1
        and float(adult.age_adjusted_low.min()) > 1
        and bool((bands.low > 1).all())
        and float(involved_sex.range_low) < 1 < float(involved_sex.range_high)
        and float(involved_sex.age_adjusted_range_low)
        < 1
        < float(involved_sex.age_adjusted_range_high)
        and float(killed_sex.range_low) > 1.5,
        "men are higher than women per licence holder and once involved in every age band and "
        "at equal age; per km the range for involvement spans 1, crude and at equal age, while "
        "men are killed far more often",
    )
    killed_licence = adult.loc["deaths_per_million_licences"]
    _check(
        float(killed_licence.low) > 2 and float(killed_licence.age_adjusted_low) > 2,
        "men are killed far more often than women per car-licence holder: both intervals, crude and "
        "at equal age, lie above 2",
    )
    # The pooled years' ratios of involvement per licence holder differ by more than chance in the
    # counts, so the page prints the lowest and the highest year's in place of a 95% interval.
    by_year = car.xs(driver_risk.YEARLY_MEASURE, level="measure")
    over_years = by_year.loc[driver_risk.ADULT_BAND]
    _check(
        float(by_year.ratio_lowest_year.min()) > 1
        and float(over_years.age_adjusted_lowest_year) > 1
        and over_years.ratio_lowest_year < over_years.ratio < over_years.ratio_highest_year
        and over_years.age_adjusted_lowest_year
        < over_years.ratio_age_adjusted
        < over_years.age_adjusted_highest_year
        and max(over_years.homogeneity_p, over_years.age_adjusted_homogeneity_p) < 0.05,
        "men are involved more often than women per licence holder in each of the pooled years, in "
        "every age band and at equal age; at 18 and over those years' ratios differ by more than "
        "chance in the counts, crude and at equal age, and the pooled ratio lies between them",
    )
    # Those yearly values run over less than a 95% interval that allows for their scatter would, by
    # the rule of the vehicle and speed ratios, and the page gives that interval beside them.
    widened = [
        driver_risk.widened_interval(
            *(float(over_years[c]) for c in (ratio, high, dispersion, "df"))
        )
        for ratio, high, dispersion in (
            ("ratio", "high", "dispersion"),
            ("ratio_age_adjusted", "age_adjusted_high", "age_adjusted_dispersion"),
        )
    ]
    yearly = [
        (over_years[f"{of}_lowest_year"], over_years[f"{of}_highest_year"])
        for of in ("ratio", "age_adjusted")
    ]
    _check(
        all(
            1 < low < lowest and highest < high
            for (low, high), (lowest, highest) in zip(widened, yearly, strict=True)
        ),
        "the lowest and the highest year's ratios of men's involvement per licence holder to "
        "women's lie inside the 95% interval widened for the scatter between years, which lies "
        "above 1, crude and at equal age",
    )
    # Men killed per km under every regional profile, by the rule the ages follow
    # (:func:`dgt_stats.exposure_risk.ranges.sex_end_reach`): the profile that gives the lowest
    # ratio has its own 95% interval of that ratio above 1, clear of its Monte Carlo error.
    sex_end = alternatives.sex_end_reach(sex_by_age, "killed per km", national.ADULT)
    _check(
        sex_end is not None
        and float(sex_end["end"]) > 1
        and float(sex_end["reach"]) - 1 >= MC_MARGIN * float(sex_end["reach_mc_se"]),
        "men are killed more often per km under every regional profile, and the sampling error "
        "of the profile that gives the lowest ratio leaves it above 1",
    )
    # By age the central estimate puts men above women at 18-29 and below them at 30-44 and
    # 45-64, and its interval at 65 and over includes 1; at every age the regional profiles give
    # both sides of 1. The lowest at 18-29 is Barcelona city's.
    young_low_from = (
        sex_by_age[
            (sex_by_age.measure == "involved per km")
            & (sex_by_age.group == "18-29")
            & (sex_by_age.profile != national.CENTRAL_METHOD)
        ]
        .set_index("profile")
        .ratio_men_to_women.idxmin()
    )
    _check(
        float(involved_sex.ratio_high) < float(over_years.ratio_lowest_year)
        and float(young_sex.ratio_low) > 1
        and young_low_from == f"C: EMEF, {list(exposure.AREAS)[0]}"
        and all(float(row.ratio_high) < 1 for row in middle_sex)
        and side(older_sex) == INCLUDES,
        "per km men are involved less often than per licence holder; on the central estimate "
        "men aged 18-29 more often than women and men aged 30-44 and 45-64 less often, with an "
        "interval that includes 1 at 65 and over; the lowest at 18-29 is Barcelona city's alone",
    )
    _check(
        [group for measure, group in sex_km.index if measure == "involved per km"]
        == [*GROUPS, national.ADULT]
        and all(
            float(row.range_low) < 1 < float(row.range_high)
            for row in (young_sex, *middle_sex, older_sex)
        ),
        "at every age the range across the regional profiles includes 1 for men against women "
        "involved per km",
    )
    # Crude and at equal age: men licence holders and men involved are older than women, which
    # lowers the crude ratio per licence holder and raises the crude ratio once involved.
    rates_car = sex_rates.xs("car", level="scope")

    def older_share(column: str, sex: str) -> float:
        part = rates_car.xs(sex, level="sex")[column]
        return float(part[["65-74", "75+"]].sum() / part.drop(index="18+").sum())

    # Named apart from ``per_licence`` above, the 18-29 estimate carried per licence holder.
    sex_per_licence = adult.loc["involved_per_1000_licences"]
    once = adult.loc["deaths_per_1000_involved"]
    _check(
        older_share("licence_holder_years", "male") > older_share("licence_holder_years", "female")
        and older_share("drivers_involved", "male") > older_share("drivers_involved", "female")
        and float(sex_per_licence.ratio_age_adjusted) > float(sex_per_licence.ratio)
        and float(once.ratio_age_adjusted) < float(once.ratio),
        "men licence holders and men involved are older than women: at equal age the ratio per "
        "licence holder is higher and the ratio once involved lower than the crude ones",
    )
    # Once involved, the ratio is highest at 18-24 and lowest at 65-74: the text names both.
    once_bands = bands.xs("deaths_per_1000_involved", level="measure")
    once_high, once_low = once_bands.ratio.idxmax(), once_bands.ratio.idxmin()
    # Within the Barcelona-area survey, men drive a smaller share of the car kilometres the
    # farther from the city, and men's involvement per km relative to women's rises; carried per
    # licence holder, both surveys give a higher ratio than the central estimate.
    rings = [sex_profiles.loc[f"C: EMEF, {area}"] for area in exposure.AREAS]
    calibrated = [
        float(sex_profiles.loc[name, "ratio_men_to_women"])
        for name in (national.LICENCE_METHOD, national.MADRID_LICENCE_METHOD)
    ]
    _check(
        all(a.men_share_of_km > b.men_share_of_km for a, b in zip(rings, rings[1:]))
        and all(a.ratio_men_to_women < b.ratio_men_to_women for a, b in zip(rings, rings[1:]))
        and float(rings[0].ratio_men_to_women) == float(involved_sex.range_low)
        and float(rings[-1].ratio_men_to_women) == float(involved_sex.range_high)
        and min(calibrated) > float(involved_sex.ratio_men_to_women),
        "farther from Barcelona men drive a smaller share of the kilometres and the ratio rises, "
        "from the lowest of the range to the highest; per licence holder both surveys give more "
        "than the central estimate",
    )
    # Counting licence holders of any class for car drivers instead of car-licence holders.
    any_class = licence_class.xs(driver_risk.ANY_LICENCE, level="denominator")
    car_class = licence_class.xs(driver_risk.CAR_LICENCE, level="denominator")
    holding = {
        sex: float(car_class.loc[("75+", "involved_per_1000_licences"), f"holder_years_{sex}"])
        / float(any_class.loc[("75+", "involved_per_1000_licences"), f"holder_years_{sex}"])
        for sex in ("men", "women")
    }
    lowered = car_class.ratio / any_class.ratio.reindex(car_class.index) - 1
    _check(
        bool((lowered > 0).all())
        and lowered.xs("involved_per_1000_licences", level="measure").idxmax() == "75+"
        and holding["men"] < holding["women"],
        "counting holders of a licence of any class would lower every ratio per licence holder, "
        "most at 75 and over, where fewer of the men than of the women hold a car licence",
    )
    motor = sex_ratios.loc[("motor", "18+", "deaths_per_million_licences")]
    _check(
        all(
            float(sex_ratios.loc[("motor", "18+", m), "low"]) > float(adult.loc[m, "high"])
            for m in driver_risk.PER_LICENCE_MEASURES
        )
        and float(sex_ratios.loc[("motor", "18+", driver_risk.YEARLY_MEASURE), "ratio_lowest_year"])
        > float(over_years.ratio_highest_year),
        "across all motor-vehicle drivers the gaps between men and women per licence holder are "
        "wider than among car drivers",
    )
    # The distance model against the straight-line distance itself, which the trip files give
    # from 2025 and the model never reads: close in every band under 100 km, too high in the
    # open band over 100 km, and within a few percent over all bands, at every age.
    validation = read_table("emef_band_validation")
    every_age = validation[validation.age4 == exposure.ALL_AGES].set_index("distance_band")
    open_band = every_age.loc[exposure.BAND_LABELS[max(exposure.BAND_LABELS)]]
    closed = every_age.drop(index=[open_band.name, exposure.ALL_BANDS])
    all_bands = every_age.loc[exposure.ALL_BANDS]
    age_gap = (
        validation[
            (validation.distance_band == exposure.ALL_BANDS)
            & (validation.age4 != exposure.ALL_AGES)
        ].model_to_measured
        - 1
    )
    closed_gap = float((closed.model_to_measured - 1).abs().max())
    _check(
        bool(validation.model_to_measured.notna().sum() >= 0.6 * len(validation))
        and closed_gap < 0.1
        and float(open_band.model_to_measured) > 1.2
        and int(open_band.sample_trips) >= publication.MIN_SAMPLE_OBSERVATIONS
        and 0 < float(all_bands.model_to_measured) - 1 < 0.05
        and float(age_gap.min()) < 0 < float(age_gap.max())
        and float(age_gap.abs().max()) < 0.05,
        "against the straight-line distance itself, the band model is within a tenth of it in "
        "every band under 100 km, too high over 100 km, a little high over all bands, and within "
        "a twentieth at every age, above at some and below at others",
    )
    # The two surveys' shares of the kilometres, side by side at each age. The widest gap in points
    # is at 30-44; relative to the size of the share, it is at 65 and over.
    share_of = shares.set_index(["method", "group"]).share_of_km
    survey_shares = {
        g: tuple(
            float(share_of[(method, g)])
            for method in (national.BARCELONA_METHOD, national.MADRID_METHOD)
        )
        for g in GROUPS
    }
    disagreement = {g: abs(float(np.log(a / b))) for g, (a, b) in survey_shares.items()}
    _check(
        max(disagreement, key=disagreement.__getitem__) == "65+",
        "relative to the size of the share, the two surveys' shares of the kilometres differ most "
        "at 65 and over",
    )
    # The kilometres the survey covers, and the employed share of its older respondents.
    covered = float(parts.loc["working days", "share_least_explained"])
    _check(0.45 < covered < 0.55, "the survey's working days cover about half of DGT's km")
    # The ranges weight the parts only as at the setting that explains least
    # (:func:`dgt_stats.exposure_risk.coverage.scenario_weights`).
    remainder, holidays = parts.loc["remainder (not explained)"], parts.loc["non-working days"]
    _check(
        remainder.share_least_explained > max(remainder.share_most_explained, 0)
        and 0 < holidays.share_least_explained < holidays.share_most_explained,
        "the setting that explains least gives the remainder its larger share and the weekends "
        "and holidays their smaller one",
    )
    # DGT's car kilometres for the year come from its latest exercise, an exercise of its own: made
    # by a new method, or, for cars, by refitting the car model of the latest new method to the
    # year's inspections. The step in its car mean from the exercise before mixes any change in
    # driving with that change or that refit.
    exercises = read_table("risk_km_crosscheck").set_index("year")
    _check(
        int(exercises.index.max()) == YEAR
        and not bool(exercises.loc[YEAR, "comparable_with_year_before"]),
        "DGT's kilometres for the year are its latest exercise, made unlike the year before's",
    )
    method_step = float(exercises.loc[YEAR, "car_mean_change"])
    # The first exercise made by a new method, which DGT says changed some values; any later one
    # extends that method.
    first_new_method = min(
        int(year)
        for year, comparable in exercises.comparable_with_year_before.astype(bool).items()
        if year > exercises.index.min() and not comparable
    )
    # A later exercise of that method is described as its report gives it, in the words the other
    # pages read (``risk_trends.KM_LATER_EXERCISES``): its car model refitted, every other vehicle
    # type's with other variables.
    _check(
        YEAR == first_new_method or YEAR in risk_trends.KM_LATER_EXERCISES,
        "a later exercise of DGT's new kilometre method has its description",
    )
    later_exercise = (
        risk_trends.KM_LATER_EXERCISES[YEAR][0] if YEAR in risk_trends.KM_LATER_EXERCISES else ""
    )
    survey = employment[employment.source.str.startswith("EMEF")].set_index("year")
    census = float(employment[employment.source.str.startswith("census")].employed_share.iloc[0])
    recent = survey.loc[list(exposure.CONTEMPORARY_YEARS), "employed_share"]
    _check(
        bool((recent > 1.3 * census).all()),
        "the survey's employed share at 65+ exceeds the census share in the contemporary years",
    )
    level_65 = "km_per_resident_65+"
    employment_effect = 1 - float(
        emef_choices.loc["older sample", level_65] / emef_choices.loc["central", level_65]
    )
    # The working-day comparison in Barcelona: each of the three counts under every version of the
    # kilometres (the three the table shows and the two more the notes give).
    older_by = {
        name: part.set_index("denominator")
        for name, part in city_all[city_all.age4 == "65+"].groupby("numerator", sort=False)
    }
    city_older = older_by[city_design.NUMERATORS[0]]
    city_65 = city_older.loc[list(city_design.VERSIONS)]
    more_versions = city_older.loc[list(city_design.MORE_VERSIONS)]
    middle = city_older.loc[city_design.VERSIONS[1]]
    city_young = city[(city.age4 == "18-29") & city.denominator.isin(city_design.VERSIONS)]
    _check(
        bool((city[city.age4 == "18-29"].ratio_to_45_64 > 1.8).all()),
        "in Barcelona on working days, drivers aged 18-29 are at about twice the 45-64 rate or "
        "more under every version of the kilometres",
    )
    # The first and last versions bound the residents' kilometres inside the city, not the ratio:
    # drivers aged 45-64 make more of their city driving on crossing trips (at every cap), so
    # counting none of each crossing trip gives the older drivers the lowest ratio, and the
    # highest comes from a version between the two extremes.
    km = city.pivot(index="denominator", columns="age4", values="billion_km")
    internal = km.loc[city_design.VERSIONS[0]]
    crossing_share = 1 - internal / km.drop(index=city_design.VERSIONS[0])
    _check(
        city_older.ratio_to_45_64.idxmin() == city_design.VERSIONS[0]
        and city_older.ratio_to_45_64.idxmax()
        not in (city_design.VERSIONS[0], city_design.VERSIONS[-1])
        and bool((crossing_share["45-64"] > crossing_share["65+"]).all()),
        "in Barcelona, counting none of each crossing trip gives the older drivers the lowest "
        "ratio, as drivers aged 45-64 make more of their city km on crossing trips, and neither "
        "extreme gives the highest",
    )
    young_respondents = int(
        city.set_index(["denominator", "age4"]).loc[
            (city_design.VERSIONS[0], "18-29"), "respondents_with_km"
        ]
    )
    _check(
        young_respondents < 100,
        "the inside-city version of Barcelona's kilometres rests at 18-29 on few respondents",
    )
    # The trip motive the police recorded, and the two other counts.
    by_age = city[city.denominator == city_design.VERSIONS[0]].set_index("age4")
    motive_unknown = float(
        (by_age.motive_not_recorded_share * by_age.drivers_involved).sum()
        / by_age.drivers_involved.sum()
    )
    motive_unknown_65 = float(by_age.loc["65+", "motive_not_recorded_share"])
    _check(
        0.4 < motive_unknown < 0.6 and bool((by_age.motive_not_recorded_share > 0.4).all()),
        "the police recorded no trip motive for about half of the drivers of known age, and for "
        "more than two in five in every age group",
    )
    on_duty = older_by[city_design.NUMERATORS[1]]
    refused = older_by[city_design.NUMERATORS[2]]
    _check(
        bool((on_duty.ratio_to_45_64 > city_older.ratio_to_45_64.reindex(on_duty.index)).all()),
        "leaving out the drivers recorded as on duty raises the older drivers' ratio in Barcelona "
        "under every version of the kilometres",
    )
    on_duty_top = on_duty.loc[on_duty.ratio_to_45_64.idxmax()]
    # Every interval at 65+ under every count and version includes 1 or reaches it (an end within
    # MC_MARGIN Monte Carlo errors of 1, which the notes call starting at 1.0, as it prints),
    # except the highest, with the on-duty drivers left out, whose lower end lies clear above 1.
    # The notes say so beside that interval.
    every_older = city_all[city_all.age4 == "65+"].set_index(["numerator", "denominator"])
    others = every_older.drop(index=(city_design.NUMERATORS[1], on_duty_top.name))
    _check(
        all(
            side(row) == INCLUDES
            or (side(row) == REACHES and joint_interval(row).startswith("1.0–"))
            for _, row in others.iterrows()
        )
        and side(on_duty_top) == ABOVE,
        "in Barcelona, every interval at 65+ under every count and version includes 1 or starts "
        "at 1.0, except the highest, with the on-duty drivers left out, which lies above 1",
    )
    refused_drop = city_older.ratio_to_45_64.reindex(refused.index) - refused.ratio_to_45_64
    _check(
        bool((refused_drop > 0).all()),
        "leaving out the crashes whose only casualties refused care lowers the older drivers' "
        "ratio in Barcelona under every version of the kilometres",
    )
    # The latest edition alone, the crashes' year, as a sensitivity: a third of the sample, so
    # the inside-city version at 18-29 falls below the survey's minimum and is left empty.
    latest = read_table("risk_barcelona_latest_survey")
    latest_year = int(latest.survey_year.iloc[0])
    latest_older = latest[latest.age4 == "65+"].set_index("denominator")
    latest_top = latest_older.loc[latest_older.ratio_to_45_64.idxmax()]
    empty = latest[latest.suppressed]
    # That edition alone raises the older drivers' ratio above its value on the editions pooled,
    # in every version of the kilometres, so the notes say so beside it.
    pooled_older = city_older.ratio_to_45_64
    _check(
        set(latest.numerator) == {city_design.NUMERATORS[0]}
        and set(latest_older.index) == set(pooled_older.index)
        and bool((latest_older.ratio_to_45_64 > pooled_older.reindex(latest_older.index)).all()),
        "on the latest edition alone the older drivers' ratio in Barcelona is higher in every "
        "version of the kilometres than on the editions pooled",
    )
    _check(
        latest_year == max(exposure.CONTEMPORARY_YEARS) == CITY_YEAR
        and list(empty.age4) == ["18-29"]
        and list(empty.denominator) == [city_design.VERSIONS[0]]
        and int(empty.respondents_with_km.iloc[0]) < publication.MIN_SAMPLE_OBSERVATIONS
        and not bool(latest_older.suppressed.any())
        and latest_top.name == city_design.VERSIONS[-1]
        and side(latest_top) == ABOVE
        and all(
            side(row) == INCLUDES
            or (side(row) == REACHES and joint_interval(row).startswith("1.0–"))
            for name, row in latest_older.iterrows()
            if name != city_design.VERSIONS[-1]
        ),
        "on the latest survey edition alone, the crashes' year, only the inside-city version at "
        "18-29 falls below the survey's minimum; at 65 and over the highest ratio, counting "
        "crossing trips in full, has an interval above 1, and the other versions' include 1 or "
        "start at 1.0",
    )
    return SimpleNamespace(**locals())


def _p_value(p: float) -> str:
    """A p-value as the notes print it, in HTML: 'p &lt; 0.001', or to three decimals."""
    return "p &lt; 0.001" if p < 0.001 else f"p = {p:.3f}"


def lowest_licence_provinces(f: SimpleNamespace) -> str:
    """'the two provinces' or 'two of the three provinces': where the two surveys' provinces stand
    among Spain's when ranked by licence holding at 18-29 relative to 45-64, lowest first."""
    last = int(f.source_provinces["rank"].max())
    return "the two provinces" if last == 2 else f"two of the {LOWEST_PROVINCES[last]} provinces"


def _young_licence(f: SimpleNamespace) -> str:
    """'0.61 times as often in both, against 0.69 in Spain': licence holding at 18-29 over 45-64 in
    the two surveys' provinces and in Spain, each over the residents of those ages."""
    ratios = [
        f"{float(f.licence.loc[code, 'ratio_18_29_to_45_64']):.2f}"
        for code in (national.BARCELONA_PROVINCE, national.MADRID_PROVINCE)
    ]
    both = (
        f"{ratios[0]} times as often in both"
        if ratios[0] == ratios[1]
        else (f"{ratios[0]} and {ratios[1]} times as often")
    )
    return f"{both}, against {float(f.licence.loc['Spain', 'ratio_18_29_to_45_64']):.2f} in Spain"


def _lowest(f: SimpleNamespace, groups: list[str]) -> str:
    """Why the direction is only suggested at ``groups``: the profile each one's lowest
    alternative comes from, whose own sampling error takes it to 1 (:func:`ranges.lowest_text`)."""
    return alternatives.lowest_text([(LABELS[g], str(f.ends[g]["profile"])) for g in groups])


def _per_km_alt(f: SimpleNamespace) -> str:
    """The text of the chart of involvement per kilometre, for a reader who cannot see it."""
    shown = ("18-29", "30-44", "65-74", "75+")
    rows = [
        f"{LABELS[g]} {f.per_km[g]['ratio']} (sampling interval {f.per_km[g]['interval']}, "
        f"range {f.per_km[g]['range']})"
        for g in shown
    ]
    # As the caption says: where the range includes 1, a difference is not established.
    unsettled = _join(
        [f"at {LABELS[g]}" for g in shown if f.per_km[g]["low"] < 1 < f.per_km[g]["high"]]
    )
    settled = (
        f" {unsettled[0].upper()}{unsettled[1:]} the range includes 1, so a difference from "
        "45–64 is not established."
        if unsettled
        else ""
    )
    # Where every alternative lies above 1 but the sampling error of the profile the lowest comes
    # from takes it to 1, a higher rate is only suggested.
    groups = [g for g in shown if g in f.suggested]
    hinted = _join([f"at {LABELS[g]}" for g in groups])
    if hinted:
        settled += (
            f" {hinted[0].upper()}{hinted[1:]} every alternative lies above 1, but "
            f"{_lowest(f, groups)}, so a higher rate is only suggested."
        )
    return (
        f"Dot chart of car drivers involved in injury crashes per kilometre in {YEAR}, as ratios "
        "to drivers aged 45–64 (the reference, 1), on a log scale, each with its 95% sampling "
        "interval as a line and the range across alternative assumptions as a band behind it: "
        + "; ".join(rows)
        + ". The dots for 65–74 and 75 and over are hollow: those figures are conditional on "
        f"Madrid's {edm2018.SURVEY_YEAR} split of the 65-and-over kilometres at 75." + settled
    )


def _ratio_table(f: SimpleNamespace) -> str:
    rows = []
    for group in (*GROUPS, "65-74", "75+"):
        shown = f.per_km[group]
        reference = group == REFERENCE
        count = f.numerator.loc[group, "involved"]
        rows.append(
            {
                "Age": LABELS[group] + (" (measured)" if group == "65+" else ""),
                "Drivers involved": count,
                "Times the 45–64 rate": "1 (reference)" if reference else shown["ratio"],
                "95% sampling interval": "" if reference else shown["interval"],
                "Range under other assumptions": "" if reference else shown["range"],
            }
        )
    return table(
        pd.DataFrame(rows),
        f"Car drivers involved in injury crashes per kilometre driven, by age, Spain, {YEAR}, as "
        "a multiple of the rate of drivers aged 45–64. The kilometres by age are estimated from "
        "two travel surveys; the 65–74 and 75-and-over rows split the 65-and-over kilometres as "
        "Madrid's survey does. The 95% sampling interval allows only for chance in the surveys "
        "and the crash counts. The range is the lowest and highest ratio under the alternative "
        "assumptions listed in the technical notes.",
        {"Drivers involved": "int"},
        data=("risk_national_ranges", "the ratios, intervals and ranges"),
    )


def _check_time_at_the_wheel() -> None:
    """The limits name time at the wheel as another measure of exposure, by which the ratios would
    differ: by the EMEF's estimates the minutes driven per kilometre differ between the ages and
    between men and women."""
    driving = read_table("emef_exposure_contemporary").set_index(["sex", "age4"])
    pace = driving.minutes_per_resident / driving.km_per_resident
    _check(
        float(pace["all", "45-64"]) > 1.05 * float(pace["all", "16-29"])
        and float(pace["female", "16+"]) > 1.05 * float(pace["male", "16+"]),
        "in the Barcelona-area survey the minutes driven per kilometre differ by age and sex",
    )


def page_drivers(captions: dict[str, str]) -> str:
    f = _facts()
    young, middle = f.per_km["18-29"], f.per_km["30-44"]
    k = f.severity
    oldest, men_killed = k.loc["75+"], f.killed_licence

    # The two results that are counted, then the one that rests on estimated kilometres. The
    # figures and the reasons for the groups whose direction is only suggested or not established
    # are in the table and the list of the first section.
    body = summary(
        f"In {YEAR}, car drivers aged 75 and over in an injury crash died "
        f"{float(oldest.killed_ratio_to_45_64):.1f} times as often as drivers aged 45–64 (95% "
        f"interval {_pair(oldest.killed_ratio_low, oldest.killed_ratio_high)}). Per car-licence "
        f"holder, male drivers were killed {float(men_killed.ratio):.1f} times as often as female "
        f"drivers in {f.sex_years} ({_pair(men_killed.low, men_killed.high)}). Per kilometre, "
        f"drivers aged 18–29 were involved in injury crashes {young['ratio']} times as often as "
        f"drivers aged 45–64 {_detail(young, long=True)}, whoever caused them. At "
        f"{_join([LABELS[g] for g in f.suggested])} a higher rate is only suggested; at 65–74 a "
        "difference is not established."
    )

    # ------------------------------------------------------------------- per kilometre
    body += (
        '<h2 id="involvement-in-crashes-per-kilometre-driven">'
        "Crashes per kilometre: clearly higher at 18–29 than at 45–64</h2>"
        f"<p>Per kilometre, drivers aged {_join([LABELS[g] for g in f.robust])} were involved in "
        "injury crashes more often than drivers aged 45–64 under every assumption tested. A "
        f"higher rate is only suggested at {_join([LABELS[g] for g in f.suggested])}, and a "
        "difference is not established at 65–74 or at 65 and over taken together (the table "
        f"below and Figure {figure_ref('dr1_involved_per_km')}).</p>"
        "<p>No source counts kilometres by the driver's age in Spain, so they are estimated. "
        "DGT, Spain's traffic authority, estimates the kilometres driven by cars; they are shared "
        "out here by age with the average of two travel surveys' age profiles, the Barcelona area's "
        f"({SURVEY_YEARS}) and Madrid's ({edm2018.SURVEY_YEAR}) "
        f'(<a href="data.html#{NOTES_ANCHOR}">method</a>).</p>'
        "<p>The size of each difference depends on assumptions, so each ratio is given with its "
        f"95% {definition_link('Sampling interval')} and the "
        f"{definition_link('Range under other assumptions')}: "
        "the lowest and highest ratio when another region's profile stands for Spain, the "
        "kilometres the survey does not cover are given another age mix, the 65-and-over "
        "kilometres are split another way, the survey's trip distances are estimated another "
        "way, or the drivers of unrecorded age are placed in one age group.</p>"
    )
    body += _ratio_table(f)
    body += (
        "<ul>"
        f"<li><strong>18–29</strong>: clearly above the 45–64 rate, {young['ratio']} times, and "
        f"above it under every alternative (range {young['range']}). Both surveys come from "
        f"{lowest_licence_provinces(f)} where young adults hold car licences least often relative "
        "to those aged 45–64, so the estimate more likely errs high than low "
        f'(<a href="data.html#{NOTES_ANCHOR}">why</a>).</li>'
        f"<li><strong>30–44</strong>: {middle['ratio']} times the 45–64 rate, and above it under "
        f"every alternative (range {_pair(middle['low'], middle['high'], 2)}), but the lowest, "
        f"{float(f.middle_end['end']):.2f}, comes from "
        f"{alternatives.PROFILE_TEXT[f.middle_end['profile']]}, whose own 95% sampling interval, "
        f"{_pair(f.middle_own.involved_ratio_low, f.middle_own.involved_ratio_high, 2)}, reaches "
        "1 and is left out of the range, so the direction is only suggested.</li>"
        f"<li><strong>65–74</strong>: not established. The estimate, "
        f"{f.per_km['65-74']['ratio']} times, has a sampling interval above 1 "
        f"({f.per_km['65-74']['interval']}) but a range of {f.per_km['65-74']['range']}, which "
        "includes 1; like the one for 75 and over, it rests on the Madrid survey's split of the "
        "65-and-over kilometres at 75.</li>"
        "<li><strong>75 and over</strong>: every alternative tried lies above the 45–64 rate "
        f"(range {f.per_km['75+']['range']}), but {_lowest(f, ['75+'])}, so the direction is "
        "only suggested. The estimate, "
        f"{f.per_km['75+']['ratio']} times, is a "
        f"{definition_link('Conditional estimate', 'conditional estimate')}: it holds only if "
        f"people aged 75 and over in Spain in {YEAR} drive as much less than those aged 65–74 as "
        f"in Madrid in {edm2018.SURVEY_YEAR}, because the Barcelona-area survey's public files "
        "group everyone aged 65 and over; the range takes in the other splits tried "
        f'(<a href="data.html#{OLDER_NOTES_ANCHOR}">why</a>). Madrid survey data, processed: '
        f'<a href="{CRTM_URL}">Powered by CRTM</a>.</li>'
        "</ul>"
    )
    body += figure("dr1_involved_per_km", _per_km_alt(f), captions)
    body += (
        "<p>Compare any two age groups, or men and women, in the "
        '<a href="driver-risk.html">driver risk comparison</a>.</p>'
    )

    # ------------------------------------------------------------------- deaths once involved
    kill = f.killed
    body += (
        '<h2 id="deaths-once-a-crash-has-happened">'
        "Deaths once a crash has happened: highest at 75 and over</h2>"
        "<p>Counted directly in DGT's statistical tables, with no kilometres, "
        f"{kill['75+']:.1f} of every 1,000 car drivers "
        f"aged 75 and over involved in an injury crash in {YEAR} died within 30 days, and "
        f"{kill['65-74']:.1f} at 65–74, against {kill[REFERENCE]:.1f} at 45–64 (Figure "
        f"{figure_ref('dr2_killed_per_involved')}): "
        f"{float(k.loc['75+', 'killed_ratio_to_45_64']):.1f} times the 45–64 rate at 75 and over "
        f"(95% interval {_pair(k.loc['75+', 'killed_ratio_low'], k.loc['75+', 'killed_ratio_high'])}) "
        f"and {float(k.loc['65-74', 'killed_ratio_to_45_64']):.1f} times at 65–74 "
        f"({_pair(k.loc['65-74', 'killed_ratio_low'], k.loc['65-74', 'killed_ratio_high'])}).</p>"
        "<p>Between drivers of the same sex, men against men and women against women, the ratios "
        f"are lower: {_same_sex(k.loc['75+'])} at 75 and over and {_same_sex(k.loc['65-74'])} at "
        f"65–74, as {_fmt_pct(float(k.loc['75+', 'men_share_of_involved']), 0)} of the drivers "
        "aged 75 and over involved were men, against "
        f"{_fmt_pct(float(k.loc[REFERENCE, 'men_share_of_involved']), 0)} at 45–64, and men die "
        "more often once involved.</p>"
        "<p>The rate counts only the driver's own death, so it does not show whether older "
        "drivers' crashes are more dangerous to others; like involvement, it does not show who "
        "caused a crash. It covers injury crashes recorded by the police, and DGT's tables do "
        "not cross the driver's age with the type of crash, the vehicle's age or seat-belt use, "
        "so the ratio cannot be adjusted for them.</p>"
        "<p>If the records missed more of older drivers' non-fatal injury crashes than of younger "
        "drivers', the ratio would be too high. For "
        f"{float(k.loc['75+', 'killed_ratio_to_45_64']):.1f} to fall to 2, with every driver's "
        "death recorded and no driver aged 45–64 missing, the records would have to miss about "
        f"{_fmt_pct(f.missing_for_two, 0)} of the drivers aged 75 and over in injury crashes.</p>"
    )
    body += figure(
        "dr2_killed_per_involved",
        f"Dot chart of private-car drivers killed per 1,000 involved in an injury crash in {YEAR}, "
        f"by age, with 95% intervals. The rate is {kill['18-29']:.1f} at 18–29, "
        f"{kill['30-44']:.1f} at 30–44, {kill[REFERENCE]:.1f} at 45–64, "
        f"{kill['65-74']:.1f} at 65–74 and {kill['75+']:.1f} at 75 and over.",
        captions,
    )

    # ------------------------------------------------------------------- men and women
    ratios = f.adult
    inv, dead, young_sex, older_sex = f.involved_sex, f.killed_sex, f.young_sex, f.older_sex
    middle_sex = f.middle_sex
    men_involved = ratios.loc["involved_per_1000_licences"]
    men_fatality = ratios.loc["deaths_per_1000_involved"]
    most, least = f.once_bands.loc[f.once_high], f.once_bands.loc[f.once_low]
    sex_figure = f"Figure {figure_ref('a3_sex_ratios')}"
    body += (
        '<h2 id="men-and-women">Men and women: men die far more often</h2>'
        # Counted, per licence holder: the deaths, then the two parts they are made of.
        f"<p>Per car-licence holder, male car drivers were killed {float(men_killed.ratio):.1f} "
        f"times as often as female drivers in {f.sex_years} (95% interval "
        f"{_pair(men_killed.low, men_killed.high)}), and "
        f"{float(men_killed.ratio_age_adjusted):.1f} times at equal age "
        f"({_pair(men_killed.age_adjusted_low, men_killed.age_adjusted_high)}). Men were involved "
        "in injury crashes more often per licence holder, and they died more often once involved. "
        f"On all three measures their rates were above women's in every age band ({sex_figure}).</p>"
        f"<p>Per car-licence holder, pooling {f.sex_years}, men were involved "
        f"{float(men_involved.ratio):.2f} times as often as women "
        f"({float(men_involved.ratio_lowest_year):.2f} to "
        f"{float(men_involved.ratio_highest_year):.2f} in the "
        f"{WORDS[len(driver_risk.SEX_POOL_YEARS)]} years), and "
        f"{float(men_involved.ratio_age_adjusted):.2f} times at equal age "
        f"({float(men_involved.age_adjusted_lowest_year):.2f} to "
        f"{float(men_involved.age_adjusted_highest_year):.2f}), since men holding a car licence "
        "are older. Both ratios differ between the years by more than chance in the counts, so "
        "the lowest and the highest year stand in place of a 95% interval. That range is narrower "
        "than a 95% interval widened for the scatter between years would be: "
        f"{_pair(*f.widened[0], 2)}, and {_pair(*f.widened[1], 2)} at equal age.</p>"
        f"<p>Once involved, men died {float(men_fatality.ratio):.2f} times as often as women (95% "
        f"interval {_pair(men_fatality.low, men_fatality.high, 2)}), and "
        f"{float(men_fatality.ratio_age_adjusted):.2f} times at equal age "
        f"({_pair(men_fatality.age_adjusted_low, men_fatality.age_adjusted_high, 2)}), since the "
        f"men involved are older. By age band the ratio ran from {float(most.ratio):.2f} at "
        f"{most.band_label} to {float(least.ratio):.2f} at {least.band_label} (95% interval "
        f"{_pair(least.low, least.high, 2)}). The 95% intervals per licence holder and once "
        f"involved, here and in {sex_figure}, allow for chance in the counts only, not for "
        "differences between years.</p>"
        # Per kilometre, on the kilometres estimated above: involvement is not established.
        "<p>For the distance driven, neither sex is shown to be involved in injury crashes more "
        f"often. Per kilometre in {YEAR}, on kilometres estimated as above, men aged 18 and over "
        f"were involved {float(inv.ratio_men_to_women):.2f} times as often as women (95% sampling "
        f"interval {_interval(inv, 2)}; range across the regional profiles "
        f"{_pair(inv.range_low, inv.range_high, 2)}), and "
        f"{float(inv.ratio_age_adjusted):.2f} times as often at equal age "
        f"({_interval(inv, 2, 'age_adjusted')}; range "
        f"{_pair(inv.age_adjusted_range_low, inv.age_adjusted_range_high, 2)}). Both ranges "
        f"span 1. Men were killed {float(dead.ratio_men_to_women):.1f} times as often per "
        f"kilometre ({_interval(dead, 1)}; range {_pair(dead.range_low, dead.range_high)}).</p>"
        "<p>By age, the central estimate puts men aged 18–29 above women, at "
        f"{float(young_sex.ratio_men_to_women):.1f} times their rate per kilometre "
        f"({_interval(young_sex, 1)}), and men aged 30–44 and 45–64 below them, at "
        f"{float(middle_sex[0].ratio_men_to_women):.2f} and "
        f"{float(middle_sex[1].ratio_men_to_women):.2f} times "
        f"({_interval(middle_sex[0], 2)} and {_interval(middle_sex[1], 2)}). At 65 and over it is "
        f"{float(older_sex.ratio_men_to_women):.1f} times, with an interval that includes 1 "
        f"({_interval(older_sex, 1)}). At every age the range across the regional profiles "
        f"includes 1: {_pair(young_sex.range_low, young_sex.range_high)} at 18–29, the lowest "
        f"from {list(exposure.AREAS)[0]} alone, "
        f"{_pair(middle_sex[0].range_low, middle_sex[0].range_high, 2)} at 30–44, "
        f"{_pair(middle_sex[1].range_low, middle_sex[1].range_high, 2)} at 45–64 and "
        f"{_pair(older_sex.range_low, older_sex.range_high)} at 65 and over.</p>"
        "<p>On the central estimate of the kilometres, men's excess per licence holder at 30–64 is "
        "accounted for by their driving further; at 18–29 men were also involved more often per "
        "kilometre.</p>"
    )
    body += figure(
        "a3_sex_ratios",
        f"Ratios of men's to women's rates for private-car drivers, {f.sex_years}, overall, at "
        "equal age and by age band: involvement in injury crashes per car-licence holder, deaths "
        "per car-licence holder, and deaths per driver involved. Men's rates are above women's on "
        "all three measures in every age band; at 18 and over men were involved "
        f"{float(men_involved.ratio):.2f} times as often, killed {float(men_killed.ratio):.2f} "
        f"times as often per car-licence holder and {float(men_fatality.ratio):.2f} times as "
        f"often once involved, and at equal age {float(men_involved.ratio_age_adjusted):.2f}, "
        f"{float(men_killed.ratio_age_adjusted):.2f} and "
        f"{float(men_fatality.ratio_age_adjusted):.2f} times as often.",
        captions,
    )

    _check_time_at_the_wheel()
    body += limitation(
        "Exposure here is distance: per hour at the wheel the ratios would differ, as the minutes "
        "driven per kilometre, estimated from the Barcelona-area survey, differ by age and sex. "
        "The kilometres by age and sex share out DGT's kilometre totals, which DGT describes as "
        "valid only in aggregate. The crash counts include drivers with a foreign licence or none, "
        "who are not among the licence holders. Every rate leaves out the drivers whose age is not "
        f"recorded ({_fmt_pct(f.unknown_share)} of those involved in {YEAR}) and those under 18 "
        f"({f.under_18} in {YEAR}), who cannot hold a car licence."
    )
    body += downloads(
        [
            ("risk_national_ranges", "involvement and deaths per km by age: ratios and ranges"),
            ("risk_national_rates", "involvement and deaths per km by age, every profile"),
            ("risk_national_shares", "share of car kilometres by age, every profile"),
            ("risk_national_numerator", "drivers involved and killed by age"),
            ("risk_older_split", "65–74 and 75 and over under each split"),
            ("risk_severity_and_licences", "deaths once involved, by age"),
            ("risk_coverage", "what DGT's car kilometres are made of"),
            ("risk_barcelona_rates", "Barcelona working days, every version of the kilometres"),
            ("emef_exposure_contemporary", "car-driving kilometres per resident, EMEF"),
            ("emef_sensitivity", "those kilometres with one choice changed at a time"),
            ("emef_employment_benchmark", "the survey's employed share at 65 and over"),
            ("drivers_sex_ratios", "men against women per car-licence holder and once involved"),
            ("drivers_sex_rates", "the rates of men and women behind those ratios"),
            ("risk_sex_per_km_by_age", "men against women per km, by age and regional profile"),
        ],
        method=(EXPOSURE_DOC, "how the kilometres by age were estimated"),
    )
    return render_page(
        "drivers",
        "Driver age and sex",
        "How often car drivers of each age are involved in injury crashes for the distance they "
        "drive, how often a crash kills them, and how men and women compare.",
        body,
    )


# ----------------------------------------------------------------------------- technical notes
def _share_table(f: SimpleNamespace) -> str:
    """Each age group's share of Spain's car kilometres under each survey and the average."""
    shares = f.shares
    by_method = {
        method: shares[shares.method == method].set_index("group").share_of_km
        for method in (national.BARCELONA_METHOD, national.MADRID_METHOD, national.CENTRAL_METHOD)
    }
    rows = [
        {
            "Age": LABELS[group],
            "Barcelona-area survey": _fmt_pct(float(by_method[national.BARCELONA_METHOD][group])),
            "Madrid survey": _fmt_pct(float(by_method[national.MADRID_METHOD][group])),
            "Average (used)": _fmt_pct(float(by_method[national.CENTRAL_METHOD][group])),
        }
        for group in GROUPS
    ]
    return table(
        pd.DataFrame(rows),
        "Share of car kilometres in Spain by the driver's age, from each survey's profile and "
        "their average, weekdays",
    )


def _either(shares: tuple[float, ...]) -> str:
    """The shares an assumption takes at the settings that explain least and most: '60% or
    100%'."""
    return " or ".join(_fmt_pct(share, 0) for share in shares)


# The parts of DGT's kilometres, as the coverage table names them. Two of them rest on an
# assumption, not on data (docs/DRIVER_AGE_EXPOSURE.md), which their rows state.
COVERAGE_LABELS = {
    "working days": "Working days, as the survey measures them",
    "professionals' work driving": "Work trips of people who drive for a living (counted, not "
    f"described; {_either(exposure.PROFESSIONAL_CAR_SHARES)} assumed to be by car)",
    "regional level": "More driving per resident in Spain than in the province",
    "non-working days": "Weekends and public holidays (each day assumed to carry "
    f"{_either(national.NON_WORKING_RATIOS)} of a working day's driving)",
    "months outside the fieldwork": "Months outside the survey's fieldwork",
    "remainder (not explained)": "Not explained by any part above",
}


def _between(low: float, high: float, fmt=lambda v: _fmt_pct(v, 0)) -> str:
    """Two settings' values, the lower first, or one value if they print the same."""
    low, high = sorted((float(low), float(high)))
    one, two = fmt(low), fmt(high)
    return one if one == two else f"{one} to {two}"


def _share_between(part: pd.Series) -> str:
    """A part's two shares of DGT's total, as :func:`_between` prints them, with one decimal
    where whole percentages would print the same while its kilometres print two values, so the
    two columns give one value or two together."""
    km = _between(part.bn_km_least_explained, part.bn_km_most_explained, _fmt_dec)
    shares = _between(part.share_least_explained, part.share_most_explained)
    if " to " in km and " to " not in shares:
        return _between(
            part.share_least_explained, part.share_most_explained, lambda v: _fmt_pct(v, 1)
        )
    return shares


def _coverage_table(f: SimpleNamespace) -> str:
    rows = [
        {
            "Part of DGT's car kilometres": label,
            "Billion km": _between(
                f.parts.loc[name, "bn_km_least_explained"],
                f.parts.loc[name, "bn_km_most_explained"],
                _fmt_dec,
            ),
            "Share of DGT's total": _share_between(f.parts.loc[name]),
        }
        for name, label in COVERAGE_LABELS.items()
    ]
    total = float(f.parts.dgt_total_bn_km.iloc[0])
    return table(
        pd.DataFrame(rows),
        f"What the {YEAR} DGT car kilometres less taxis and ride-hailing cars "
        f"({_fmt_dec(total)} billion) are made of. Each part is given at the settings that "
        "explain least and most; the parts are added in the order shown.",
        data=("risk_coverage", "the coverage of DGT's kilometres"),
    )


def _km(cap: float) -> str:
    """The most road km a version of the Barcelona kilometres puts inside the city of a trip
    across its boundary: whole numbers as they are, others to one decimal."""
    return f"{float(cap):.0f}" if float(cap).is_integer() else _fmt_dec(cap)


def _counting(cap: float) -> str:
    """How a version of the Barcelona kilometres counts a trip across the city boundary, from
    its ``crossing_cap_km`` (empty: the whole trip)."""
    if pd.isna(cap):
        return "counting each crossing trip in full"
    if float(cap) == 0:
        return "counting none of each crossing trip"
    return f"counting at most {_km(cap)} km of each crossing trip"


def _barcelona_table(f: SimpleNamespace) -> str:
    rows = []
    for group in GROUPS:
        part = f.city[f.city.age4 == group].set_index("denominator")
        row = {"Age": LABELS[group], "Drivers involved": int(part.drivers_involved.iloc[0])}
        for denominator, column in zip(
            city_design.VERSIONS,
            (
                "Inside-city trips only",
                "Crossing trips up to a city trip's length",
                "Crossing trips in full",
            ),
            strict=True,
        ):
            value = part.loc[denominator]
            row[column] = (
                "1 (reference)"
                if group == REFERENCE
                else f"{value.ratio_to_45_64:.1f} ({_pair(value.ratio_low, value.ratio_high)})"
            )
        rows.append(row)
    return table(
        pd.DataFrame(rows),
        "Car drivers involved in injury crashes per kilometre driven inside Barcelona on working "
        f"days, {CITY_YEAR}, as ratios to drivers aged 45–64 under three versions of the "
        f"kilometres, with 95% intervals. The kilometres are EMEF {SURVEY_YEARS} car-driver trips "
        "inside the city by residents of the survey area, with trips that cross the city boundary "
        "counted not at all, up to the mean length of a trip inside the city, or in full. Taxis "
        "and ride-hailing cars are left out.",
        {"Drivers involved": "int"},
    )


def technical_notes(captions: dict[str, str]) -> str:
    f = _facts()
    ranges = f.involved
    sampling = f.per_km
    # Men and women: the innermost and outermost parts of the Barcelona-area survey, and the
    # census publication each pooled year's car-licence holders come from.
    near, far = f.rings[0], f.rings[-1]
    near_name, far_name = list(exposure.AREAS)[0], list(exposure.AREAS)[-1]
    table_years = [str(y) for y in driver_risk.SEX_POOL_YEARS if y in CENSUS_B_TABLE_YEARS]
    text_years = [str(y) for y in driver_risk.SEX_POOL_YEARS if y not in CENSUS_B_TABLE_YEARS]

    def class_ratio(holders: str, band: str) -> float:
        return float(f.licence_class.loc[(holders, band, "involved_per_1000_licences"), "ratio"])

    body = (
        f'<h2 id="{NOTES_ANCHOR}">Driver age and sex: kilometres and crashes per kilometre</h2>'
        "<p>These notes give the method behind the rates per kilometre on the "
        f'<a href="drivers.html">drivers page</a>; <a href="{EXPOSURE_DOC}">the exposure study</a> '
        "gives it in full.</p>"
        "<h3>What is measured</h3>"
        f"<p>The numerator is DGT's count of private-car drivers involved in injury crashes in "
        f"{YEAR} and of those killed within 30 days, by age band; taxi and ride-hailing drivers "
        "are left out. No national source counts kilometres by driver age, so they are "
        "estimated.</p>"
        "<h3>From the surveys to Spain</h3>"
        "<p>The EMEF, the working-day mobility survey of the province of Barcelona, records the "
        "car trips its respondents drove on one working day, with each trip's duration and, from "
        f"{emef_variables.DISTANCE_FROM}, its straight-line distance in bands, from which the "
        "kilometres are estimated (road distance is "
        f"{exposure.ROAD_RATIO:.2f} times the straight line). The "
        f"{f.validation.years.iloc[0]} files "
        "also give that distance itself, not by road: car-driver trips' estimates are within "
        f"{_fmt_pct(f.closed_gap, 0)} of it in each band under 100 km, "
        f"{_fmt_pct(float(f.open_band.model_to_measured) - 1, 0)} too high over 100 km "
        f"({int(f.open_band.sample_trips)} trips), "
        f"{_fmt_pct(float(f.all_bands.model_to_measured) - 1)} too high in all and "
        f"{_signed_pct(f.age_gap.min(), 1)} to {_signed_pct(f.age_gap.max(), 1)} by age "
        '(<a href="tables/emef_band_validation.csv">table</a>). '
        f"Its {SURVEY_YEARS} editions give each "
        "age group's car-driver kilometres per resident, by sex. Madrid's "
        f"{edm2018.SURVEY_YEAR} household travel survey (Consorcio Regional de Transportes de "
        "Madrid) gives car-driver kilometres per resident of the Madrid region by exact age, "
        "measured differently: the straight-line distances of trips from Monday to Thursday whose "
        "main mode is car driving, where the EMEF's are road kilometres of every trip with a "
        "stage as car driver. Only Madrid's shares and ratios enter the estimates, so the "
        "difference of scale cancels; the difference in which trips count does not. Applied to "
        "Spain's "
        "population, each survey's kilometres per resident give each age group's share of the "
        "kilometres. Neither region stands for Spain, and the two disagree most, relative to the "
        f"size of the share, at 65 and over ({_fmt_pct(f.survey_shares['65+'][0])} against "
        f"{_fmt_pct(f.survey_shares['65+'][1])}), so the estimate uses the average of the two "
        "shares; the "
        "Barcelona-area survey's 65-and-over kilometres are first put on Spain's mix of ages at "
        "65–74 and 75 and over, using Madrid's split between them. Both surveys come from "
        f"{lowest_licence_provinces(f)} where young adults hold car licences least often "
        f"relative to those aged 45–64 ({_young_licence(f)}). Carried per licence holder instead "
        "of per resident, the two "
        f"surveys put drivers aged 18–29 at {float(f.per_licence.involved_ratio):.1f} times the "
        "45–64 rate (95% sampling interval "
        f"{_pair(f.per_licence.involved_ratio_low, f.per_licence.involved_ratio_high)}) instead "
        f"of {sampling['18-29']['ratio']}, so the transfer more likely overstates that ratio "
        "than understates it.</p>"
    )
    body += _share_table(f)
    body += (
        "<h3>What DGT's kilometres are made of</h3>"
        "<p>These shares divide DGT's "
        f"{YEAR} car kilometres from inspection odometer readings, less taxis and ride-hailing "
        f"cars. Over the {f.working} working days of {YEAR} the Barcelona-area survey's driving "
        f"comes to {_fmt_pct(f.covered, 0)} of those kilometres; the table gives the other parts, "
        f"weekends and public holidays ({f.non_working} days) among them. Both surveys describe "
        "weekdays, so the estimate gives all the rest the working-day age mix.</p>"
        f"<p>DGT estimated its {YEAR} kilometres "
        + (
            "by a new method, which it says changed some values: its "
            f"{YEAR} mean per car is {_fmt_pct(abs(f.method_step))} "
            f"{'below' if f.method_step < 0 else 'above'} its {YEAR - 1} estimate, a step that "
            "mixes any change in driving with the change of method "
            if YEAR == f.first_new_method
            else f"by refitting its {f.first_new_method} car model, with the same variables, "
            f"filter of extreme readings and use of valid observed readings, to the inspections of "
            f"{YEAR} (with {f.later_exercise}): its {YEAR} mean per car is "
            f"{_fmt_pct(abs(f.method_step))} "
            f"{'below' if f.method_step < 0 else 'above'} its {YEAR - 1} estimate, a step that "
            "mixes any change in driving with the refit, while the step from "
            f"{f.first_new_method - 1} to {f.first_new_method} crosses the change of method "
        )
        + '(<a href="sources.html#kilometre-estimates">kilometre estimates</a>). That level sets '
        "every rate per kilometre and the share the survey covers; the central "
        "ratios between ages do not depend on it, and the ranges only through each part's share "
        "of the total.</p>"
    )
    body += _coverage_table(f)
    body += (
        "<h3>The ranges</h3>"
        "<p>The range beside each ratio is the lowest and highest value under these alternatives, "
        "each computed around the published estimate: another regional profile (each survey "
        "alone, the Barcelona area, the Madrid survey or both carrying driving per licence holder "
        "instead of per resident, or one part of the province alone); another age mix for the "
        "weekends and holidays and for the remainder (the EMEF's weekend stays away, MOVILIA's "
        "weekend trips and long car journeys); another split of the 65-and-over kilometres at 75; "
        "another treatment of the Barcelona-area survey's trip distances; and all the drivers of "
        "unrecorded age placed in one age group. The "
        "first three are combined in every way; the last two are each tried alone. The parts of "
        "DGT's kilometres are weighted only as at the setting that explains least, which gives "
        f"the remainder its largest share ({_fmt_pct(f.remainder.share_least_explained, 0)}) and "
        f"the weekends and holidays {_fmt_pct(f.holidays.share_least_explained, 0)}, against "
        f"{_fmt_pct(f.holidays.share_most_explained, 0)} at the setting that explains most. A "
        "range is the spread of the "
        "alternatives tried, not a confidence interval and not a bound: other choices would "
        "widen it. It also leaves out each alternative's own sampling error: where every "
        "alternative lies on one side of 1 but the sampling interval of the profile giving the "
        "end nearest 1 takes it to 1, the direction is only suggested, as at 30–44 "
        f"(lowest {float(f.middle_end['end']):.2f}, from "
        f"{alternatives.PROFILE_TEXT[f.middle_end['profile']]}; own interval "
        f"{_pair(f.middle_own.involved_ratio_low, f.middle_own.involved_ratio_high, 2)}) and at 75 "
        "and over (below). "
        f"At 18–29 the lowest ratio ({float(ranges.loc['18-29', 'range_min']):.1f}) comes "
        f"from: {ranges.loc['18-29', 'range_min_from']}; the highest "
        f"({float(ranges.loc['18-29', 'range_max']):.1f}) from: "
        f"{ranges.loc['18-29', 'range_max_from']}."
        "</p>"
        "<p>The 95% sampling interval reflects only chance in the surveys and the crash counts. "
        "It is probably too narrow: the resampling treats respondents as independent although the "
        "surveys sample them in clusters. An end is read as above or below 1 only when it stands "
        f"at least {WORDS[MC_MARGIN]} Monte Carlo errors (the resampling's own) from 1. As the "
        "interval of an equal-weight average of the two surveys, it is narrower than either "
        "survey's own (at 18–29, "
        f"{_pair(f.surveys['Barcelona'].loc['18-29', 'involved_ratio_low'], f.surveys['Barcelona'].loc['18-29', 'involved_ratio_high'])} "
        "for the Barcelona area and "
        f"{_pair(f.surveys['Madrid'].loc['18-29', 'involved_ratio_low'], f.surveys['Madrid'].loc['18-29', 'involved_ratio_high'])} "
        "for Madrid) and does not measure how far either region stands for Spain. The two "
        "surveys' estimates differ by more than chance "
        f"{_join([f'at {LABELS[g]}' for g in f.apart])}, and there the average's interval "
        "contains neither of them; the range contains both. The EMEF "
        "respondents aged 65 and over were in work more often in "
        f"{SURVEY_YEARS} ({_fmt_pct(float(f.recent.min()))} to {_fmt_pct(float(f.recent.max()))}) "
        f"than the census counts for Catalonia ({_fmt_pct(f.census)}); the census share would "
        f"lower the 65-and-over kilometres per resident by about "
        f"{_fmt_pct(f.employment_effect, 0)}.</p>"
        "<h3>Deaths per kilometre</h3>"
        "<p>Deaths per kilometre are involvement per kilometre times deaths once involved. "
        "Drivers aged 65 and over were killed "
        f"{float(f.central.loc['65+', 'killed_ratio']):.1f} times as often per kilometre as "
        f"drivers aged 45–64 (95% sampling interval "
        f"{_pair(f.central.loc['65+', 'killed_ratio_low'], f.central.loc['65+', 'killed_ratio_high'])}; "
        f"range {_pair(f.killed_ranges.loc['65+', 'range_min'], f.killed_ranges.loc['65+', 'range_max'])}), "
        f"against {sampling['65+']['ratio']} times for involvement. Under every alternative "
        f"the ratio of deaths once involved ({f.once_65:.1f}) is above that of involvement (at "
        f"most {float(ranges.loc['65+', 'range_max']):.1f}), so most of the excess in deaths per "
        "kilometre comes from how often a crash kills an older driver.</p>"
    )

    # The city's working days follow its own calendar of regional and local holidays; Spain's,
    # above, take fourteen holidays a year on weekdays (``national.working_days``).
    city_days = day_calendar.days_in_year(CITY_YEAR)[day_calendar.WORKING_DAY]
    spain_days = national.working_days(CITY_YEAR)[0]
    city_calendar = (
        f" in the city's own calendar of holidays ({spain_days} for Spain, above)"
        if CITY_YEAR == YEAR and city_days != spain_days
        else ""
    )
    body += (
        "<h3>A separate comparison inside Barcelona on working days</h3>"
        "<p>Here involvement per kilometre can be compared without "
        "carrying the survey to Spain or assuming anything about weekends: the Guàrdia Urbana's "
        f"{CITY_YEAR} records give the age of most of the car drivers involved in injury crashes "
        "in the city, uninjured drivers included, and the EMEF gives the survey area's "
        "residents' kilometres inside the city on a working day, counted over the "
        f"{city_days} working days of {CITY_YEAR}{city_calendar}. It is separate evidence "
        "about a different population (the streets of one "
        "city, casualties who refused medical care counted as injured, drivers in the crashes "
        "whose kilometres the survey does not count), so it cannot confirm or bound the national "
        "ratios. The part of a trip into or out of the city that lies inside it cannot be "
        "measured, so the table gives three versions of the kilometres, and only the ratios "
        "between ages are read.</p>"
    )
    body += _barcelona_table(f)
    older_city = f.city_65.ratio_to_45_64
    young_city = f.city_young.ratio_to_45_64
    shorter, longer = (f.more_versions.loc[name] for name in city_design.MORE_VERSIONS)
    on_duty, top = f.on_duty.ratio_to_45_64, f.on_duty_top
    body += (
        "<p>Across the three versions, drivers aged 65 and over were involved at "
        f"{_pair(older_city.min(), older_city.max())} times the rate of drivers aged 45–64, and "
        f"drivers aged 18–29 at {_pair(young_city.min(), young_city.max())} times it. The first "
        "and last versions bound the residents' kilometres inside the city but not the ratios "
        "between ages: drivers aged 45–64 make more of their city driving on trips across the "
        "city boundary, so counting none of each crossing trip gives the older drivers the "
        "lowest ratio, and neither extreme the highest. Two more versions, counting at most "
        f"{_km(shorter.crossing_cap_km)} or {_km(longer.crossing_cap_km)} km of each crossing "
        f"trip, either side of the middle version's {_km(f.middle.crossing_cap_km)} km, give "
        f"{shorter.ratio_to_45_64:.2f} and {longer.ratio_to_45_64:.2f} at 65 and over. The "
        "inside-city version "
        f"rests on few survey respondents at 18–29 ({f.young_respondents}).</p>"
        "<p>The crashes include drivers whose kilometres the survey does not count (people living "
        "outside the survey area, traffic passing through, people who drive for a living), mostly "
        "of working age, so the older drivers' ratio is more likely biased down than up. Leaving "
        "out the drivers recorded as on duty raises it in every version, to "
        f"{_pair(on_duty.min(), on_duty.max())}; the highest, {_counting(top.crossing_cap_km)}, "
        f"is {top.ratio_to_45_64:.1f} (95% interval {joint_interval(top)}, above 1). "
        "That leaves out only the drivers at "
        "work whose motive was recorded, and the police recorded no motive for "
        f"{_fmt_pct(f.motive_unknown, 0)} of the drivers of known age "
        f"({_fmt_pct(f.motive_unknown_65, 0)} at 65 and over). It may also leave out drivers "
        "whose kilometres are counted, since the survey records residents' trips on work "
        "errands. Leaving out instead the crashes whose only casualties refused medical care, "
        "which DGT's definition would not count as injury crashes, lowers the older drivers' "
        "ratio by "
        f"{_pair(f.refused_drop.min(), f.refused_drop.max(), 2)} in every version. All the "
        "other 95% intervals at 65 and over, under each count and version, include 1 or start "
        "at 1.0, and every interval is probably too narrow, so this comparison cannot tell the "
        "older drivers' rate from that of drivers aged 45–64. On the EMEF "
        f"{f.latest_year} alone, the older drivers' ratio is higher in every version than on the "
        f"{SURVEY_YEARS} editions pooled ("
        f"{_pair(f.latest_older.ratio_to_45_64.min(), f.latest_older.ratio_to_45_64.max())} "
        f"against {_pair(f.pooled_older.min(), f.pooled_older.max())}), highest "
        f"{_counting(f.latest_top.crossing_cap_km)} "
        f"(interval {joint_interval(f.latest_top)}; the others include 1 or start at 1.0); at "
        "18–29 the inside-city version "
        f"rests on {int(f.empty.respondents_with_km.iloc[0])} respondents, too few to "
        'publish (<a href="tables/risk_barcelona_latest_survey.csv">table</a>).'
        "</p>"
        "<h3>Men and women</h3>"
        "<p>The survey's kilometres are split by sex and carried to Spain in the same way as by "
        f"age; on that estimate men drove {_fmt_pct(float(f.men_share))} of car "
        f"kilometres in {YEAR}. The range for men against women varies only the regional "
        "profile (each survey alone, each carried per licence holder, and each part of the "
        "Barcelona area alone); in every profile the kilometres outside the surveys' working days "
        "keep the working-day split by sex. Both surveys describe "
        "metropolitan areas, and within the Barcelona-area survey men drive a smaller share of "
        f"the car kilometres the farther from the city: {_fmt_pct(float(near.men_share_of_km), 0)} "
        f"in {near_name}, which gives the lowest ratio of involvement per kilometre "
        f"({float(near.ratio_men_to_women):.2f}), and {_fmt_pct(float(far.men_share_of_km), 0)} "
        f"in the {far_name}, which gives the highest ({float(far.ratio_men_to_women):.2f}). "
        "Carried per licence holder instead of per resident, the Barcelona-area survey gives "
        f"{f.calibrated[0]:.2f} and the Madrid survey {f.calibrated[1]:.2f}, against the central "
        f"{float(f.involved_sex.ratio_men_to_women):.2f}, so the central estimate more likely "
        "understates men's involvement per kilometre than overstates it.</p>"
        "<p>Car drivers are counted against holders of a car (B) licence, from the census "
        f"tables for {_join(table_years)} and the census text "
        f"file{'s' if len(text_years) > 1 else ''} for {_join(text_years)}, and all "
        "motor-vehicle drivers against holders of a licence of any class. All motor-vehicle "
        f"drivers are those of {driver_risk.MOTOR_SCOPE}. Across them the gaps per licence holder "
        f"are wider: men were killed {float(f.motor.ratio):.2f} times as often as women "
        f"({f.sex_years}; 95% interval {_pair(f.motor.low, f.motor.high, 2)}), against "
        f"{float(f.killed_licence.ratio):.2f} among car drivers. "
        "Counting holders of "
        "any class for car drivers too would lower every ratio per licence holder, most at 75 "
        f"and over, where {_fmt_pct(f.holding['men'], 0)} of the men holding a licence hold one "
        f"for a car, against {_fmt_pct(f.holding['women'], 0)} of the women: involvement per "
        f"licence holder would fall from {class_ratio(driver_risk.CAR_LICENCE, '75+'):.2f} to "
        f"{class_ratio(driver_risk.ANY_LICENCE, '75+'):.2f} at 75 and over, and from "
        f"{class_ratio(driver_risk.CAR_LICENCE, '18+'):.2f} to "
        f"{class_ratio(driver_risk.ANY_LICENCE, '18+'):.2f} at 18 and over. The ratios at equal "
        "age compare men and women within each age band and combine the bands with "
        "Mantel–Haenszel weights.</p>"
        "<h3>Drivers whose age is not recorded</h3>"
        f"<p>They are {_fmt_pct(f.unknown_share)} of the drivers involved and "
        f"{_fmt_pct(f.unknown_killed_share)} of those killed, and leaving them out lowers each "
        f"rate of involvement by about {_fmt_pct(f.unknown_share)} and of deaths per kilometre "
        f"by about {_fmt_pct(f.unknown_killed_share)}. The ratios assume their "
        "ages follow the recorded mix. That is doubtful: across all vehicle types, "
        f"{_fmt_pct(float(f.fled.loc['unknown', 'fled_share']), 0)} of the drivers whose age is "
        f"not recorded left the scene, against {_fmt_pct(f.fled_recorded_share)} of the others, "
        "and those of recorded age who fled were younger than the drivers involved: "
        f"{_fmt_pct(f.fled_younger_share, 0)} of them were under {YOUNGER_THAN}, against "
        f"{_fmt_pct(f.involved_younger_share, 0)} (Fisher's exact test of those who fled against "
        f"the others, {_p_value(f.fled_p)}). "
        "If the drivers of unrecorded age are younger, the 18–29 ratio is higher: "
        f"{f.young_unrecorded:.1f} if all of them were aged 18–29. The ranges include the case "
        "where all of them belong to one age group.</p>"
    )
    body += (
        f'<h3 id="{OLDER_NOTES_ANCHOR}">Drivers aged 75 and over</h3>'
        "<p>The EMEF's public files group everyone aged 65 and over (earlier editions sampled "
        "65–74 and 75 and over as separate strata, but no public file separates them), so this "
        "study can measure their driving only as one group. The split between "
        f"65–74 and 75 and over comes from Madrid's {edm2018.SURVEY_YEAR} survey, which has exact "
        "ages: the estimate for 75 and over is a "
        f"{definition_link('Conditional estimate', 'conditional estimate')}, true if people aged "
        f"75 and over in Spain in {YEAR} drive as much less than those aged 65–74 as in Madrid in "
        f"{edm2018.SURVEY_YEAR}. {WORDS[len(national.SPLITS) - 1].capitalize()} other "
        "splits are tried in the range. Madrid's kilometres per licence holder applied to "
        "Spain's licence holders change the estimate little, because licence holding falls from "
        "65–74 to 75 and over about as much in the province of Madrid as in Spain; equal "
        "kilometres per licence holder at both ages give the lowest ratio at 75 and over. Per "
        "licence holder, "
        "Madrid's men aged 75 and over drive about half as far as those aged 65–74 (95% interval "
        f"{_pair(f.men_holder.ratio_low, f.men_holder.ratio_high, 2)}); its women's ratio, from "
        f"{int(f.women_holder.drivers_75_plus)} drivers aged 75 and over, has a 95% interval of "
        f"{_pair(f.women_holder.ratio_low, f.women_holder.ratio_high, 2)}, so the survey cannot "
        "tell whether their driving falls at all. If it fell as men's does, the "
        f"estimate would be {float(f.men_pattern.ratio_to_45_64):.1f}, and this split sets the "
        "top of the range. "
        "Car-licence holding at 75 and over has grown faster than at 65–74 since "
        f"{edm2018.SURVEY_YEAR} (relative to 65–74, by {_fmt_pct(f.licence_growth['male'], 0)} "
        f"for men and {_fmt_pct(f.licence_growth['female'], 0)} for women); if driving per "
        f"licence holder had kept Madrid's {edm2018.SURVEY_YEAR} pattern, the estimate would be "
        f"{float(f.cohort.ratio_to_45_64):.1f}. Madrid's survey also leaves out people living in "
        "care homes; if they drive less than people of their age at home, the estimate is too "
        "low, so the top of the range is not a limit. The "
        f"sampling interval of the estimate ({sampling['75+']['interval']}) holds the split "
        "fixed; the range ("
        f"{sampling['75+']['range']}) lies above 1 under every split and alternative tried, but "
        f"{_lowest(f, ['75+'])}, so the "
        "data only suggest that drivers aged 75 and over are involved more often per kilometre "
        "than those aged 45–64, by an amount that depends on the split. Counted with no "
        "kilometres, a crash is far more often fatal "
        'for them (see <a href="drivers.html#deaths-once-a-crash-has-happened">the drivers '
        "page</a>).</p>"
    )
    return body
