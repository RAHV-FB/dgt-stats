"""Crash circumstances and fatal outcomes: associations in DGT's national crash records.

A description of which recorded circumstances go with a fatal outcome in DGT's injury-crash
records (the crash-severity regressions). The regressions describe associations and are not used
to predict. The page gives the results; how the regressions are specified and
checked, the inverted junction flag, the model variants and the missing-value levels are technical
notes on the methodology page (``technical_notes``).

Every number is read from the ``q3_*`` tables that ``scripts/model.py`` writes; the qualitative
sentences are guarded by checks that stop the build when the tables stop supporting them. The
levels that stand for a missing value are nuisance terms (``is_nuisance`` in the tables): they are
reported and explained, never read as an effect.
"""

from __future__ import annotations

import math
import re
from types import SimpleNamespace

import pandas as pd

from dgt_stats import codes, features
from dgt_stats.site.components import (
    ALL_PAGES,
    DOCS_URL,
    _fmt_int,
    _fmt_pct,
    _join,
    downloads,
    figure,
    read_table,
    render_page,
    summary,
    table,
)
from dgt_stats.site.numbers import _severity_numbers

# The odds ratios set beside the refit without Catalonia's provinces, with reader-facing labels.
REGIME_ROWS = (
    ("surface", "wet", "Wet road surface"),
    ("junction", "at a junction", "At a junction"),
    ("weather", "rain", "Rain"),
    ("crash_type", "head-on collision", "Head-on collision"),
    ("crash_type", "pedestrian struck", "Pedestrian struck"),
    ("zone", "interurban road", "Interurban road (zone)"),
    ("zone", "urban crossing", "Urban crossing (zone)"),
    ("road", "conventional", "Conventional road (road type)"),
)
# A province needs at least this many crashes in rain with a death or a hospital admission within
# 24 hours for its share coded on a wet surface to be ranked against the others'.
MIN_RAIN_CRASHES = 10
# And at least this many such crashes between 01:00 and 04:59, dark all year, for its share coded
# in daylight to be set against that of its other crashes at those hours.
MIN_DARK_CRASHES = 50
# The page names the provinces that code crashes with the outcome at those hours in daylight more
# often than the others by more than this.
DAYLIGHT_GAP = 0.01
# The fields the page and its notes name as filled in according to the outcome in the Catalan
# records, each with its evidence below; the regressions leave them and the weather unread there.
NAMED_OUTCOME_FIELDS = {"lighting", "surface", "alignment"}
# A location contrast whose thinnest term has deaths in fewer provinces than this gets a note under
# Table 1: an interval clustered by province rests on too few of them to be reliable.
MIN_TERM_PROVINCES = 20

CONDITION_LABELS = {
    "wet": "Wet surface",
    "rain": "Rain",
    "at a junction": "At a junction",
}

# The profile labels in ``q3_profiles`` use DGT's Spanish name for a dual carriageway.
PROFILE_TERMS = {"Autovía": "Dual carriageway"}

NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
# Two shares at a junction closer than this are "close": the corrected Catalan share and the rest
# of Spain's.
CLOSE_SHARE = 0.02
TITLES = dict(ALL_PAGES)
# The section of the methodology page that holds this page's technical notes.
NOTES = "severity-method"


def _ci(odds: float, low: float, high: float) -> str:
    return f"{odds:.2f} ({low:.2f}–{high:.2f})"


def _ci_of(row: pd.Series) -> str:
    """An odds ratio with its 95% interval: '0.69 (0.65–0.73)'."""
    return _ci(float(row.odds_ratio), float(row.or_low), float(row.or_high))


def _interval(row: pd.Series) -> str:
    return f"{float(row.or_low):.2f}–{float(row.or_high):.2f}"


def _ci_inline(row: pd.Series) -> str:
    """An odds ratio and its interval for use inside parentheses: '0.63, 0.54–0.74'."""
    return f"{float(row.odds_ratio):.2f}, {_interval(row)}"


def _pct_span(values: pd.Series) -> str:
    """One share, or the lowest and highest as a range when they round apart."""
    low, high = _fmt_pct(float(values.min()), 0), _fmt_pct(float(values.max()), 0)
    return low if low == high else f"{low}–{high}"


def _span(row: pd.Series) -> str:
    return f"{int(row.first_year)}–{int(row.last_year)}"


def _level(level: object) -> str:
    """A level as the text and Figure 1 give it: an hour band '00-06' with an en dash."""
    return re.sub(r"(?<=\d)-(?=\d)", "–", str(level))


def _place(rows: pd.DataFrame, zone: str, road: str) -> pd.DataFrame:
    """The location contrasts of one zone and road type."""
    return rows[(rows.zone == zone) & (rows.road == road)]


def _auc(value: float) -> str:
    """ROC-AUC to two decimals, the scale of the severity model page."""
    return f"{float(value):.2f}"


def _count(value: int) -> str:
    """A count in words below ten, as house style asks in running prose."""
    return NUMBER_WORDS[value] if 0 <= value < len(NUMBER_WORDS) else _fmt_int(value)


def _junction_break_year() -> int:
    """The year the Catalan provinces' records began to code the junction flag the wrong way
    round, read from the table behind data.html's coding breaks: the first year of the
    province-years whose junction flag reads inverted, which must be the four Catalan provinces
    in every year from then to the last."""
    junctions = read_table("dgt_audit_junction_coding")
    inverted = junctions[junctions.junction_flag_inverted.astype(bool)]
    catalan = junctions[junctions.catalan.astype(bool)]
    first = int(inverted.year.min())
    years = set(range(first, int(junctions.year.max()) + 1))
    if not (
        set(inverted.province) == set(catalan.province)
        and set(inverted.year) == years
        and len(inverted) == catalan.province.nunique() * len(years)
    ):
        raise ValueError(
            "severity page: the junction flag is no longer inverted in the Catalan provinces "
            "alone, from one year to the last"
        )
    return first


def _facts() -> SimpleNamespace:
    """Every figure the page and its technical notes quote, read from the ``q3_*`` tables, with
    the checks that the sentences built on them still hold."""
    numbers = _severity_numbers()
    # DGT's records with placeholders for a crash's circumstances, which the regressions leave out.
    recodings = read_table("dgt_audit_recodings")
    placeholders = int(recodings.placeholder_records.sum())
    all_crashes = int(recodings.crashes.sum())
    adverse = numbers["adverse"]
    coefficients = numbers["coefficients"]
    holdout = numbers["holdout"]
    fatal = coefficients[coefficients.outcome == "fatal"].set_index(["predictor", "level"])
    variants = read_table("q3_adverse_conditions")
    regime = read_table("q3_recording_regime").set_index(["predictor", "level"])
    sensitivity = read_table("q3_regime_sensitivity")
    sensitivity = sensitivity[sensitivity.outcome == "fatal"].set_index(["predictor", "level"])
    periods = read_table("q3_period_refits")
    periods = periods[periods.outcome == "fatal"].set_index(
        ["period", "scope", "predictor", "level"]
    )
    locations = read_table("q3_location_contrasts")
    locations = locations[locations.outcome == "fatal"]
    location_fits = read_table("q3_location_sensitivity")
    location_fits = location_fits[location_fits.outcome == "fatal"]
    strata = read_table("q3_zone_strata")
    strata = strata[strata.outcome == "fatal"].set_index(["stratum", "predictor", "level"])
    recording = read_table("q3_outcome_recording")
    road_coding = read_table("q3_road_coding").set_index(["region", "year"])
    # The junction flag as published and as the model reads it.
    junction_coding = read_table("q3_junction_coding")
    junction_sensitivity = read_table("q3_junction_sensitivity")
    junction_sensitivity = junction_sensitivity[junction_sensitivity.outcome == "fatal"]
    calibration = read_table("q3_calibration")
    calibration = calibration[calibration.outcome == "fatal"].sort_values("decile")

    first_year, last_year = int(holdout.first_train_year.min()), int(holdout.last_test_year.max())
    train_span = f"{int(holdout.first_train_year.min())}–{int(holdout.last_train_year.max())}"
    test_span = f"{int(holdout.first_test_year.min())}–{int(holdout.last_test_year.max())}"
    n_variants = variants.variant.nunique()

    # The fields the Catalan records fill in according to the outcome: the evidence, as shares of
    # the crashes with a death or a hospital admission within 24 hours ("severe") and the others.
    catalan_rows = recording.catalan.astype(bool)
    counts = {
        "Catalonia": recording[catalan_rows].sum(numeric_only=True),
        "elsewhere": recording[~catalan_rows].sum(numeric_only=True),
    }

    def share(region: str, group: str, part: str, whole: str) -> float:
        return float(counts[region][f"{group}_{part}"]) / float(counts[region][f"{group}_{whole}"])

    groups = [(region, group) for region in counts for group in ("severe", "other")]
    unknown = {key: share(*key, "off_street_alignment_unknown", "off_street") for key in groups}
    # Of the Catalan crashes off urban streets with an alignment recorded, the share that are
    # severe: the field is filled in almost only for them.
    recorded_alignment = {
        group: float(counts["Catalonia"][f"{group}_off_street"])
        - float(counts["Catalonia"][f"{group}_off_street_alignment_unknown"])
        for group in ("severe", "other")
    }
    recorded_severe = recorded_alignment["severe"] / sum(recorded_alignment.values())
    wet_in_rain = {key: share(*key, "rain_wet", "rain") for key in groups}
    dry_in_rain = {key: share(*key, "rain_dry", "rain") for key in groups}
    # Between 01:00 and 04:59, dark all year, the share of crashes coded in daylight.
    daylight_at_night = {key: share(*key, "dark_hours_daylight", "dark_hours") for key in groups}
    # How much more common rain is among the crashes with the outcome than among the others: the
    # weather, which the regressions leave unread there too, set against the other provinces'.
    rain_share = {key: share(*key, "rain", "crashes") for key in groups}
    catalan_rain_ratio = rain_share[("Catalonia", "severe")] / rain_share[("Catalonia", "other")]
    rest_rain_ratio = rain_share[("elsewhere", "severe")] / rain_share[("elsewhere", "other")]
    provinces = recording.assign(
        unknown_other=recording.other_off_street_alignment_unknown / recording.other_off_street,
        wet_in_rain=recording.severe_rain_wet / recording.severe_rain,
        rain_ratio=(recording.severe_rain / recording.severe_crashes)
        / (recording.other_rain / recording.other_crashes),
        daylight_gap=recording.severe_dark_hours_daylight / recording.severe_dark_hours
        - recording.other_dark_hours_daylight / recording.other_dark_hours,
    )
    rainy = provinces[provinces.severe_rain >= MIN_RAIN_CRASHES].sort_values("wet_in_rain")
    other_rain_ratios = rainy[~rainy.catalan.astype(bool)].rain_ratio
    catalan_rain_ratios = rainy[rainy.catalan.astype(bool)].rain_ratio
    dark = provinces[provinces.severe_dark_hours >= MIN_DARK_CRASHES]
    # The Catalan provinces whose rain ratio lies below every other province's.
    rain_below = [
        codes.labels_for("COD_PROVINCIA")[str(int(code))]
        for code in rainy[
            rainy.catalan.astype(bool) & (rainy.rain_ratio < other_rain_ratios.min())
        ].province
    ]
    catalan_codes = {str(code) for code in features.CATALAN_PROVINCES}

    # The level that replaces those fields in the Catalan records, the same for every crash there.
    not_read_keys = [key for key in regime.index if key[1] == features.NOT_READ]
    not_read = regime.loc[not_read_keys]
    unread = fatal.loc[not_read_keys].dropna(subset=["odds_ratio"])
    unread_fields = [str(key[0]) for key in not_read_keys]
    others = regime.drop(index=not_read_keys)
    kept = sensitivity[~sensitivity.is_nuisance.astype(bool)]
    # How many full-model odds ratios lie inside the interval of the refit without Catalonia
    # (the symmetric comparison), and the largest moves.
    full_inside = int(
        ((kept.odds_ratio >= kept.or_low_without) & (kept.odds_ratio <= kept.or_high_without)).sum()
    )
    largest = kept.loc[(kept.ratio_without_to_full - 1).abs().sort_values(ascending=False).index]
    biggest_moves = largest.head(3)
    n_excluded = int(kept.n.iloc[0] - kept.n_without.iloc[0])

    junction_break = _junction_break_year()
    junction_key = ("junction", "at a junction")
    junction = fatal.loc[junction_key]
    junction_before = periods.loc[("before", "all provinces", *junction_key)]
    junction_from = periods.loc[("from", "all provinces", *junction_key)]
    junction_from_outside = periods.loc[("from", "outside Catalonia", *junction_key)]
    junction_before_outside = periods.loc[("before", "outside Catalonia", *junction_key)]

    # How the model reads the inverted junction flag, and what the rest of each record says.
    catalan_junctions = junction_coding[junction_coding.region == "Catalonia"].set_index("year")
    other_junctions = junction_coding[junction_coding.region != "Catalonia"].set_index("year")
    flipped = catalan_junctions[catalan_junctions.recoded > 0]
    flipped_years = [int(year) for year in flipped.index]
    earlier = catalan_junctions[catalan_junctions.index < junction_break]
    recoded = int(junction_coding.recoded.sum())
    flagged_at = int(flipped.flagged_at.sum())
    flagged_at_fields = int(flipped.flagged_at_with_junction_fields.sum())
    flagged_away = int(flipped.flagged_away.sum())
    away_fields_share = float(flipped.flagged_away_with_junction_fields.sum()) / flagged_away
    earlier_at_fields = earlier.flagged_at_with_junction_fields / earlier.flagged_at
    corrected_shares = flipped.share_at_junction
    elsewhere_shares = other_junctions.loc[flipped_years].share_at_junction
    treatments = junction_sensitivity[junction_sensitivity.fit == "full"].set_index("treatment")
    used_treatment = treatments[treatments.used.astype(bool)].iloc[0]
    from_break = junction_sensitivity[junction_sensitivity.fit == "from break"].set_index(
        "treatment"
    )

    # Zone and road type read together: the joint contrasts against an urban street.
    shown_locations = locations[~locations.is_reference.astype(bool)]
    place = _place
    conventional = place(shown_locations, "interurban road", "conventional").iloc[0]
    interurban_locations = shown_locations[shown_locations.zone == "interurban road"]
    crossings = place(shown_locations, "urban crossing", "conventional")
    crossing = crossings.iloc[0]
    # The rows whose thinnest term has deaths in too few provinces for a clustered interval.
    thin = shown_locations[shown_locations.term_provinces_with_events < MIN_TERM_PROVINCES]
    # The same contrasts under the other ways of keeping the outcome out, and read as recorded.
    alternatives = location_fits[
        ~location_fits.used.astype(bool) & ~location_fits.catalan_fields_read.astype(bool)
    ]
    as_recorded = location_fits[location_fits.catalan_fields_read.astype(bool)]
    other_conventional = place(alternatives, "interurban road", "conventional")
    other_crossings = place(alternatives, "urban crossing", "conventional").set_index(
        "specification"
    )
    recorded_conventional = place(as_recorded, "interurban road", "conventional").iloc[0]
    recorded_crossing = place(as_recorded, "urban crossing", "conventional").iloc[0]
    crossing_without = other_crossings.loc["without_catalonia"]
    crossing_term = sensitivity.loc[("zone", "urban crossing")]
    catalan_crossing_share = 1 - float(crossing_term.crashes_without) / float(crossing_term.crashes)
    specifications = location_fits.specification.drop_duplicates().tolist()

    # The crash types fitted on urban streets alone and on interurban roads alone.
    on_streets, on_interurban = strata.loc["street"], strata.loc["interurban road"]
    interurban_share = float(on_interurban.share_of_events.iloc[0])
    head_on_street = on_streets.loc[("crash_type", "head-on collision")]
    head_on_interurban = on_interurban.loc[("crash_type", "head-on collision")]
    pedestrian_street = on_streets.loc[("crash_type", "pedestrian struck")]
    run_off_street = on_streets.loc[("crash_type", "run-off or overturn")]

    # The road type of the Catalan records' urban streets, coded as another road in one year.
    catalan_roads = road_coding.loc["Catalonia"]
    recoded_roads = catalan_roads[catalan_roads.recoded > 0]
    streets_recoded = int(road_coding.recoded.sum())
    recoded_year = int(recoded_roads.index.max())
    year_before = catalan_roads.loc[recoded_year - 1]
    # The year after the recoded one, when the records hold one: its streets coded as streets.
    year_after = catalan_roads.loc[recoded_year + 1] if recoded_year < last_year else None

    def orr(variant: str, level: str) -> str:
        return _ci_of(adverse.loc[(variant, level)])

    wet_full_row = adverse.loc[("full", "wet")]
    rain_full_row = adverse.loc[("full", "rain")]
    wet_alone = float(adverse.loc[("no_weather", "wet"), "odds_ratio"])
    rain_alone = float(adverse.loc[("no_surface", "rain"), "odds_ratio"])

    def without(key: tuple[str, str]) -> pd.Series:
        return sensitivity.loc[key]

    ranked = coefficients[
        (coefficients.outcome == "fatal")
        & ~coefficients.is_nuisance.astype(bool)
        & ~coefficients.is_reference.astype(bool)
    ].sort_values("odds_ratio", ascending=False)
    # The terms by distance from 1 on the multiplicative scale, year terms aside.
    strength = fatal[(fatal.index.get_level_values("predictor") != "year")].dropna(
        subset=["odds_ratio"]
    )
    strength = strength[~strength.is_reference.astype(bool)]
    fatal_holdout, serious_holdout = holdout.loc["fatal"], holdout.loc["serious"]
    top_decile = calibration.iloc[-1]

    # The strongest single terms outside zone and road type, by distance from 1.
    single = strength[
        ~strength.is_nuisance.astype(bool)
        & ~strength.index.get_level_values("predictor").isin(["zone", "road"])
    ]
    single = single.reindex(
        single.odds_ratio.map(lambda v: abs(math.log(v))).sort_values(ascending=False).index
    )
    head_on = fatal.loc[("crash_type", "head-on collision")]
    pedestrian = fatal.loc[("crash_type", "pedestrian struck")]
    strongest_three = min(
        abs(math.log(float(row.odds_ratio))) for row in (head_on, pedestrian, conventional)
    )
    reference_crash = str(features.PREDICTORS["crash_type"]["levels"][0])  # type: ignore[index]
    # The strongest single term after the two crash types, outside zone and road type.
    next_term = single.iloc[2]

    # Illustrative crash profiles, with DGT's Spanish road-type name in English.
    profiles = read_table("q3_profiles")
    for spanish, english in PROFILE_TERMS.items():
        profiles["profile"] = profiles.profile.str.replace(spanish, english, regex=False)
    lowest = profiles.loc[profiles.fatal.idxmin()]
    highest = profiles.loc[profiles.fatal.idxmax()]

    def overlaps(a: pd.Series, b: pd.Series) -> bool:
        return float(a.or_low) <= float(b.or_high) and float(b.or_low) <= float(a.or_high)

    def nearer(pooled: pd.Series, near: pd.Series, far: pd.Series) -> bool:
        """The pooled odds ratio is nearer ``near`` than ``far`` on the log scale."""
        log = math.log(float(pooled.odds_ratio))
        return abs(log - math.log(float(near.odds_ratio))) < abs(
            log - math.log(float(far.odds_ratio))
        )

    checks = {
        "the Catalan records give alignment unknown to almost every crash off urban streets "
        "without the outcome and to a minority of those with it": unknown[("Catalonia", "other")]
        > 0.95
        and unknown[("Catalonia", "severe")] < 0.5,
        "the Catalan crashes with a recorded alignment are almost all severe": recorded_severe
        > 0.9,
        "elsewhere alignment is seldom unknown, with the outcome or without": max(
            unknown[("elsewhere", group)] for group in ("severe", "other")
        )
        < 0.05,
        "the Catalan provinces alone give alignment unknown to most crashes without the outcome": {
            str(code) for code in provinces[provinces.unknown_other > 0.5].province
        }
        == catalan_codes,
        "in rain the Catalan records code most crashes with the outcome on a dry surface and "
        "almost all others on a wet one": dry_in_rain[("Catalonia", "severe")] > 0.5
        and wet_in_rain[("Catalonia", "other")] > 0.9,
        "elsewhere the surface in rain is coded wet as often with the outcome as without": min(
            wet_in_rain[("elsewhere", group)] for group in ("severe", "other")
        )
        > 0.9
        and abs(wet_in_rain[("elsewhere", "severe")] - wet_in_rain[("elsewhere", "other")]) < 0.02,
        "the four Catalan provinces have the four lowest shares coded wet in rain": {
            str(code) for code in rainy.province.head(len(catalan_codes))
        }
        == catalan_codes,
        "between 01:00 and 04:59 the Catalan records code crashes with the outcome in daylight "
        "several times as often as the others": daylight_at_night[("Catalonia", "severe")]
        > 2 * daylight_at_night[("Catalonia", "other")],
        "elsewhere such crashes are seldom coded in daylight, and less often with the outcome": (
            daylight_at_night[("elsewhere", "severe")]
            < daylight_at_night[("elsewhere", "other")]
            < 0.05
        ),
        "of the provinces with enough crashes with the outcome at those hours, the four Catalan "
        "ones alone code them in daylight more often than the others by more than a percentage "
        "point": catalan_codes <= {str(code) for code in dark.province}
        and {str(code) for code in dark[dark.daylight_gap > DAYLIGHT_GAP].province}
        == catalan_codes,
        "the page names the fields filled in according to the outcome, and the weather besides, as "
        "the fields left unread": set(features.OUTCOME_FILLED_FIELDS) == NAMED_OUTCOME_FIELDS
        and set(features.NOT_READ_FIELDS) == NAMED_OUTCOME_FIELDS | {"weather"},
        "rain goes with the outcome less in the Catalan records than in the rest of Spain's": (
            catalan_rain_ratio < rest_rain_ratio
        ),
        "each Catalan province lies below the other provinces' median rain ratio, and all but "
        "those the page names within their range, the others below it": len(catalan_rain_ratios)
        == len(catalan_codes)
        and bool((catalan_rain_ratios < other_rain_ratios.median()).all())
        and bool((catalan_rain_ratios <= other_rain_ratios.max()).all())
        and len(rain_below) < len(catalan_codes),
        "the not-read levels hold every Catalan crash and no other": sorted(unread_fields)
        == sorted(features.NOT_READ_FIELDS)
        and bool((not_read.crashes == not_read.crashes_catalonia).all())
        and set(not_read.crashes) == {n_excluded},
        "the regression estimates one coefficient for the not-read levels": len(unread) == 1,
        "the regressions read every crash of the records but those with placeholders": int(
            numbers["n"]
        )
        + placeholders
        == all_crashes,
        "the road type is read as an urban street in the Catalan records of one year alone": [
            int(year) for year in recoded_roads.index
        ]
        == [recoded_year]
        and int(road_coding.loc["rest of Spain"].recoded.sum()) == 0
        and streets_recoded == int(recoded_roads.street_crashes.sum())
        and int(recoded_roads.street_coded_urban_street.sum()) == 0,
        "the year before, the same records coded their streets as urban streets": int(
            year_before.street_coded_urban_street
        )
        == int(year_before.street_crashes),
        "the year after, if the records hold one, they coded nearly all of them as urban streets "
        "again": year_after is None
        or int(year_after.street_coded_urban_street) > 0.99 * int(year_after.street_crashes),
        "the two largest odds ratios are a head-on collision and a pedestrian struck": set(
            zip(ranked.predictor.iloc[:2], ranked.level.iloc[:2], strict=True)
        )
        == {("crash_type", "head-on collision"), ("crash_type", "pedestrian struck")},
        "outside zone and road type the two strongest terms are the same two crash types": set(
            single.index[:2]
        )
        == {("crash_type", "head-on collision"), ("crash_type", "pedestrian struck")},
        "the conventional interurban contrast is as large as the crash-type terms": overlaps(
            conventional, head_on
        )
        and overlaps(conventional, pedestrian),
        "no other single term outside zone and road type comes close": bool(
            single.iloc[2:].odds_ratio.map(lambda v: abs(math.log(v))).max() < strongest_three / 2
        ),
        "every interurban road type goes with higher odds than an urban street": bool(
            (interurban_locations.or_low > 1).all()
        )
        and len(interurban_locations) == 4,
        "a conventional road through a town goes with higher odds than an urban street": len(
            crossings
        )
        == 1
        and float(crossing.or_low) > 1,
        "read as recorded, the Catalan fields raise both contrasts above their intervals": float(
            recorded_conventional.odds_ratio
        )
        > float(conventional.or_high)
        and float(recorded_crossing.odds_ratio) > float(crossing.or_high),
        "the other specifications that keep the outcome out agree on the conventional interurban "
        "contrast": len(other_conventional) == len(specifications) - 2
        and bool(
            other_conventional.odds_ratio.between(conventional.or_low, conventional.or_high).all()
        ),
        "without the Catalan crashes the urban-crossing contrast lies above the model's interval": (
            float(crossing_without.odds_ratio) > float(crossing.or_high)
        ),
        "every other specification that keeps the outcome out gives an urban-crossing contrast "
        "inside the model's interval": len(other_crossings) == len(specifications) - 2
        and bool(
            other_crossings.drop(index="without_catalonia")
            .odds_ratio.between(crossing.or_low, crossing.or_high)
            .all()
        ),
        "most urban-crossing crashes are Catalan": catalan_crossing_share > 0.5,
        "one contrast at most rests on a term with deaths in few provinces, a zone term": len(thin)
        <= 1
        and all(str(term).startswith("zone=") for term in thin.term),
        "most crashes with a death are on interurban roads": interurban_share > 0.5,
        "the pooled crash-type odds ratios lie nearer the interurban ones than the urban-street "
        "ones": all(
            nearer(
                fatal.loc[("crash_type", level)],
                on_interurban.loc[("crash_type", level)],
                on_streets.loc[("crash_type", level)],
            )
            for level in ("head-on collision", "pedestrian struck", "run-off or overturn")
        ),
        "on urban streets a head-on collision goes with a death less strongly than on interurban "
        "roads": float(head_on_street.or_high) < float(head_on_interurban.or_low),
        "on urban streets a run-off and a pedestrian struck go with a death about as strongly": (
            overlaps(run_off_street, pedestrian_street)
        ),
        "leaving out surface strengthens rain, and leaving out weather strengthens wet": rain_alone
        < float(rain_full_row.odds_ratio)
        and wet_alone < float(wet_full_row.odds_ratio),
        "rain alone and a wet surface alone give about the same odds ratio": abs(
            math.log(rain_alone / wet_alone)
        )
        < 0.1,
        "a wet surface goes with lower odds of a death in the full model": float(
            wet_full_row.or_high
        )
        < 1,
        "the wet-surface odds ratio is below 1 in every variant that has it": bool(
            (adverse.xs("wet", level="level").or_high < 1).all()
        ),
        "a junction goes with lower odds of a death": float(junction.or_high) < 1,
        "the junction association is present in every variant": bool(
            (adverse.xs("at a junction", level="level").or_high < 1).all()
        ),
        "the period refits split at the junction coding break": int(junction_from.first_year)
        == junction_break
        and int(junction_before.last_year) == junction_break - 1,
        "a junction goes with lower odds of a death before the break": float(
            junction_before.or_high
        )
        < 1,
        "and after it, with the flag corrected": float(junction_from.or_high) < 1,
        "outside Catalonia the junction association is found in both periods": float(
            junction_from_outside.or_high
        )
        < 1
        and float(junction_before_outside.or_high) < 1,
        "the model reads the flag the other way round in the inverted years alone": flipped_years
        == list(range(junction_break, last_year + 1))
        and recoded == int(flipped.crashes.sum())
        and recoded == int(used_treatment.recoded)
        and abs(float(used_treatment.odds_ratio) - float(junction.odds_ratio)) < 1e-9,
        "as published, the Catalan share coded at a junction jumps at the break": float(
            flipped.share_flagged_at.min()
        )
        > float(earlier.share_flagged_at.max()) + 0.15,
        "corrected, the Catalan share at a junction is close to the rest of Spain's": float(
            (corrected_shares - elsewhere_shares).abs().max()
        )
        < CLOSE_SHARE,
        "the crashes flagged at a junction carry almost no junction field, those flagged away "
        "almost all one": flagged_at_fields < 0.001 * flagged_at and away_fields_share > 0.99,
        "as crashes at a junction do in the earlier years": bool((earlier_at_fields > 0.99).all()),
        "while elsewhere the share at a junction barely moves": abs(
            float(junction_from_outside.share_at_level)
            - float(junction_before_outside.share_at_level)
        )
        < 0.03,
        "the flag as published gives the odds ratio closest to 1, in the full fit and from the "
        "break": float(treatments.loc["as published", "odds_ratio"])
        > float(treatments.loc["flip", "odds_ratio"])
        and float(from_break.loc["as published", "odds_ratio"])
        > float(from_break.loc["flip", "odds_ratio"])
        and set(treatments.index) == {"flip", "as published"},
        "the other missing levels are all outside Catalonia": bool(
            (others.crashes_catalonia == 0).all()
        ),
        "folded into their reference, the other missing levels barely move the conventional "
        "interurban contrast": abs(
            float(other_conventional.set_index("specification").loc["missing_folded", "odds_ratio"])
            / float(conventional.odds_ratio)
            - 1
        )
        < 0.05,
        "wet and junction survive the refit without Catalonia": all(
            float(without(key).or_high_without) < 1
            for key in (("surface", "wet"), ("junction", "at a junction"))
        ),
        "the largest move without Catalonia is the urban-crossing zone": largest.index[0]
        == ("zone", "urban crossing"),
        "the regression for a death ranks later years' crashes at an AUC of about 0.8": 0.75
        <= numbers["auc_fatal"]
        <= 0.85
        and numbers["auc_serious"] > 0.5,
        "the fitted probabilities for a death are close to calibrated": abs(
            float(top_decile.predicted) - float(top_decile.observed)
        )
        < 0.01
        and abs(float(fatal_holdout.mean_predicted) - float(fatal_holdout.base_rate_test)) < 0.002,
        "the fitted probabilities improve little on the base rate by the Brier score": float(
            fatal_holdout.brier_skill
        )
        < 0.1
        and float(serious_holdout.brier_skill) < 0.1,
        "the missing-value levels rank a little on their own and add a little": 0.5
        < float(fatal_holdout.auc_missing_only)
        < float(fatal_holdout.auc_recorded_only)
        < float(fatal_holdout.auc),
    }
    failed = [claim for claim, holds in checks.items() if not holds]
    if failed:
        raise ValueError(f"severity page: the tables no longer support: {failed}")
    return SimpleNamespace(**locals())


def page_severity(captions: dict[str, str]) -> str:
    f = _facts()
    head_on, pedestrian, junction = f.head_on, f.pedestrian, f.junction
    shown_locations, next_term = f.shown_locations, f.next_term
    notes = f'<a href="data.html#{NOTES}">technical notes</a>'

    body = summary(
        f"In Spain's {f.first_year}–{f.last_year} injury crashes, other recorded "
        f"circumstances held equal, a head-on collision had {float(head_on.odds_ratio):.2f} "
        f"times the odds of a death within 30 days (against a {f.reference_crash}) and a crash "
        f"on a conventional interurban road {float(f.conventional.odds_ratio):.2f} times the "
        "odds (against an urban street). With an inverted Catalan junction flag read the other "
        f"way round, crashes at junctions ({float(junction.odds_ratio):.2f}, "
        f"{_interval(junction)}) and on wet roads ({float(f.wet_full_row.odds_ratio):.2f}, "
        f"{_interval(f.wet_full_row)}) had lower odds; this says "
        'nothing about how often crashes happen there. <a href="catalonia.html">Catalonia</a> '
        '(deaths within 24 hours) and <a href="barcelona.html">Barcelona</a> cover other '
        "crashes."
    )
    body += (
        '<p><a href="crash-explorer.html">Explore these records</a> by year, region, road type '
        "and crash type.</p>"
    )

    body += "<h2>Crash type and location go most strongly with a death</h2>"
    body += (
        f"<p>Of the {_fmt_int(f.numbers['n'])} injury crashes in DGT's national records for "
        f"{f.first_year}–{f.last_year}"
        + (
            ""
            if not f.placeholders
            else (
                f" (all {_fmt_int(f.all_crashes)} but the {_fmt_int(f.placeholders)} recorded with "
                "placeholders for their circumstances)"
            )
        )
        + f", {_fmt_pct(f.numbers['fatal_share'])} had at least one "
        "death within 30 days. An odds ratio compares the odds of a death in crashes with a "
        "circumstance against those at its reference level, with the other recorded "
        "circumstances held equal; 1 means no difference. Outside zone and road type, a "
        f"pedestrian struck ({float(pedestrian.odds_ratio):.2f}, {_interval(pedestrian)}) and a "
        f"head-on collision ({float(head_on.odds_ratio):.2f}, {_interval(head_on)}) stand far "
        "above every other circumstance; the next strongest is the "
        f"{str(next_term.predictor_label).lower()} “{_level(next_term.name[1])}”, at "
        f"{float(next_term.odds_ratio):.2f} ({_interval(next_term)}).</p>"
        "<p>These odds ratios are averages over every kind of place, weighted towards interurban "
        f"roads, which have {_fmt_pct(f.interurban_share, 0)} of the crashes with a death. "
        f"Fitted on urban streets alone, a head-on collision has {_ci_of(f.head_on_street)} "
        f"times the odds, against {_ci_of(f.head_on_interurban)} on interurban roads alone, and "
        "a run-off goes with a death about as strongly as a pedestrian struck "
        f"({float(f.run_off_street.odds_ratio):.2f} and "
        f"{float(f.pedestrian_street.odds_ratio):.2f}; "
        '<a href="tables/q3_zone_strata.csv">the zones fitted apart</a>).</p>'
    )
    body += figure(
        "s1_forest_fatal",
        "Odds ratios of a death for each recorded circumstance against its reference level, "
        f"with 95% intervals. A pedestrian struck ({float(pedestrian.odds_ratio):.2f}) and a "
        f"head-on collision ({float(head_on.odds_ratio):.2f}) are furthest above 1; a wet "
        "surface and a junction are below 1.",
        captions,
    )
    interurban = f.interurban_locations
    body += (
        "<p>Zone and road type describe one location between them, so the table adds the two "
        "together. Against a crash on an urban street, a crash on any of the four interurban "
        f"road types had {float(interurban.odds_ratio.min()):.2f} to "
        f"{float(interurban.odds_ratio.max()):.2f} times the odds of a death, and a crash on a "
        "conventional road where it runs through a town (the zone DGT calls an urban crossing) "
        f"{float(f.crossing.odds_ratio):.2f} times.</p>"
    )
    location_rows = pd.DataFrame(
        {
            "Zone": shown_locations.zone.str.capitalize(),
            "Road type": shown_locations.road.map(
                lambda v: PROFILE_TERMS.get(v.capitalize(), v.capitalize())
            ),
            "Crashes": shown_locations.crashes,
            "Odds ratio of a death (95% interval)": [
                _ci_of(row) for _, row in shown_locations.iterrows()
            ],
        }
    )
    province_names = codes.labels_for("COD_PROVINCIA")
    thin_notes = "".join(
        f" The {row.zone} row rests on that zone's {_count(int(row.term_events))} crashes with "
        f"a death, in {_count(int(row.term_provinces_with_events))} provinces, and "
        f"{_fmt_pct(float(row.term_largest_province_share), 0)} of its crashes are in "
        f"{province_names[str(int(row.term_largest_province))]}: too few provinces for an "
        "interval clustered by province to be reliable."
        for row in f.thin.itertuples()
    )
    body += table(
        location_rows,
        "Odds ratio of a death by zone and road type together, against a crash on an urban "
        "street. Combinations with at least "
        f"{_fmt_int(features.MIN_LEVEL_CRASHES)} crashes, from the full model with the "
        "covariance of the two terms; 95% intervals clustered by province." + thin_notes,
        {"Crashes": "int"},
    )
    others = len(f.other_conventional)
    body += (
        "<p>In DGT's records for the four Catalan provinces, road alignment is filled in "
        "almost only for crashes in which someone died or was admitted to hospital within 24 "
        "hours, and those crashes are coded on a dry surface in rain, and in daylight at night, "
        f"far more often than the others, so the {_count(len(features.OUTCOME_FILLED_FIELDS))} "
        "fields stand in for the outcome there. The regressions read none of them in those "
        f"records, nor the weather ({notes}); read as recorded, the "
        f"{_count(len(features.NOT_READ_FIELDS))} fields would raise the "
        "conventional interurban contrast to "
        f"{float(f.recorded_conventional.odds_ratio):.2f} and the urban crossing's to "
        f"{float(f.recorded_crossing.odds_ratio):.2f}.</p>"
        f"<p>Fitted in {_count(others)} other ways that keep the outcome out of the "
        "predictors, the conventional interurban contrast lies between "
        f"{float(f.other_conventional.odds_ratio.min()):.2f} and "
        f"{float(f.other_conventional.odds_ratio.max()):.2f}. The urban crossing's depends on "
        f"the Catalan crashes, {_fmt_pct(f.catalan_crossing_share, 0)} of those on urban "
        f"crossings: without them it is {float(f.crossing_without.odds_ratio):.2f}.</p>"
    )

    body += "<h2>Lower odds of a death on wet roads and at junctions</h2>"
    body += (
        f"<p>In the full model a wet surface had {_ci_of(f.wet_full_row)} times the odds of a "
        f"death and rain {_ci_of(f.rain_full_row)}. Weather and road surface record much the "
        "same thing, so a model that contains both divides one association between them: with "
        f"weather left out a wet surface goes with {f.wet_alone:.2f}, and with surface left out "
        f"rain with {f.rain_alone:.2f}. The wet-surface interval lies below 1 in every model "
        f"variant, including interurban roads ({_ci_inline(f.adverse.loc[('interurban', 'wet')])}) "
        f"and urban streets ({_ci_inline(f.adverse.loc[('street', 'wet')])}) fitted "
        "separately. These terms come from the records outside Catalonia, whose road surface and "
        "weather the regressions do not read.</p>"
        f"<p>A crash at a junction had {_ci_of(junction)} times the odds of a death, below 1 in "
        f"every variant. In {_join([str(y) for y in f.flipped_years])} DGT's records for the "
        "four Catalan provinces code the junction flag the wrong way round "
        '(<a href="data.html#coding-breaks">coding breaks</a>), so the analysis reads it the '
        f"other way round for these {_fmt_int(f.recoded)} crashes. Fitted on each period apart, "
        f"the odds ratio is {_ci_of(f.junction_before)} in {_span(f.junction_before)} and "
        f"{_ci_of(f.junction_from)} in {_span(f.junction_from)}; with the flag as published it "
        f"is {_ci_of(f.treatments.loc['as published'])}.</p>"
    )

    body += (
        "<h2>The records show which crashes were deadlier, not how often crashes happen or why</h2>"
    )
    body += (
        "<p>A circumstance can raise the number of crashes and lower the share that are fatal "
        "at the same time, and these records observe only the fatal share: they contain no "
        "measure of how much driving takes place on wet roads or through junctions. Why crashes "
        "in wet conditions or at junctions are less often fatal is also untested, since the "
        "file has no data on speed or on the drivers.</p>"
        "<p>The two regressions, one for a death within 30 days and one for a death or a "
        "hospitalisation, describe associations and are not used to predict. Provinces record "
        "some of the file's fields unevenly, and the records for the Catalan provinces code "
        'some fields their own way (<a href="sources.html">data sources and scope</a>); no '
        "predictive model, even one restricted to the evenly recorded fields, was built from "
        "these records. How the regressions are specified and checked is set out in the "
        f"{notes}.</p>"
    )
    body += downloads(
        [
            ("q3_model_coefficients", "all coefficients"),
            ("q3_location_contrasts", "zone and road type together"),
            ("q3_location_sensitivity", "zone and road type under other specifications"),
            ("q3_adverse_conditions", "wet surface, rain and junction under model variants"),
            ("q3_junction_sensitivity", "the junction odds ratio under each reading of the flag"),
            ("q3_regime_sensitivity", "every odds ratio with and without Catalonia"),
            ("q3_holdout_summary", "scores on later years"),
        ],
        method=(f"data.html#{NOTES}", "how the regressions are fitted and checked"),
    )
    return render_page(
        "severity",
        "Crash circumstances and fatal outcomes",
        "Which circumstances recorded by the police go with a death once an injury crash has "
        f"happened, in DGT's national records for {f.first_year}–{f.last_year}: an analysis of "
        "associations, not a predictive model.",
        body,
    )


def technical_notes(captions: dict[str, str]) -> str:
    """How the regressions are specified, the model variants for wet conditions, the inverted
    junction flag, the checks on later years and the missing-value levels: one section for the
    methodology page."""
    del captions
    f = _facts()
    without, numbers = f.without, f.numbers
    fatal_holdout, serious_holdout = f.fatal_holdout, f.serious_holdout
    page = f'<a href="severity.html">{TITLES["severity"]}</a>'
    document = f'<a href="{DOCS_URL}/methodology.md#the-analyses">methods document</a>'
    coding = '<a href="#coding-breaks">coding breaks</a>'
    flipped = _join([str(y) for y in f.flipped_years])

    body = (
        f'<h2 id="{NOTES}">{TITLES["severity"]}: the regressions and their checks</h2>'
        f"<p>These notes support {page}; the {document} summarises the method, and these notes "
        "give the detail.</p>"
        '<h3 id="severity-regressions">The records and the regressions</h3>'
        "<p>DGT's file has one row per injury crash, with counts of the people killed and "
        "injured but no record of individual drivers, vehicles or people. Two logistic "
        "regressions are fitted, one for at least one death within 30 days and one for a death "
        "or a hospitalisation, on the circumstances the police record: zone, road type, crash "
        "type, junction, lighting, weather, road surface, alignment, time of day, weekend (from "
        "20:00 on Friday to the end of Sunday), number of vehicles and year. A missing value is "
        "kept as a level of its own, so no crash is dropped, and levels with fewer than "
        f"{_fmt_int(features.MIN_LEVEL_CRASHES)} crashes are merged into their reference "
        "category. The intervals are 95% confidence intervals, with standard errors clustered "
        "by province.</p>"
    )

    lowest, highest = f.lowest, f.highest
    profiles = f.profiles.rename(
        columns={
            "profile": "Crash profile",
            "fatal": "Death",
            "serious": "Death or hospitalisation",
        }
    )
    body += (
        '<h3 id="severity-locations">Illustrative crash profiles</h3>'
        f"<p>Turned into probabilities for illustrative crashes in {f.last_year}, with every "
        "circumstance not named at its reference level, the odds ratios give a fitted "
        f"probability of a death from {_fmt_pct(float(lowest.fatal))} "
        f"({str(lowest.profile).lower()}) to {_fmt_pct(float(highest.fatal))} "
        f"({str(highest.profile).lower()}). The profiles show the size of the odds ratios, not "
        f"a forecast for any one crash. In {f.recoded_year} DGT's records for the four Catalan "
        f"provinces code all {_fmt_int(f.streets_recoded)} of their crashes on urban streets as "
        f"road type 14, “other”, where in {f.recoded_year - 1} they coded every one "
        f"({_fmt_int(int(f.year_before.street_crashes))}) as an urban street"
        + (
            ""
            if f.year_after is None
            else (
                f", and in {f.recoded_year + 1} again coded "
                f"{_fmt_int(int(f.year_after.street_coded_urban_street))} of the "
                f"{_fmt_int(int(f.year_after.street_crashes))} the regressions read as one"
            )
        )
        + f" ({coding}); the regressions read the crashes of {f.recoded_year} as urban streets "
        '(<a href="tables/q3_road_coding.csv">road type of street crashes by year</a>).</p>'
    )
    body += table(
        profiles,
        f"Fitted probability of each outcome for illustrative crash profiles in {f.last_year}. "
        "Circumstances not named are at their reference level, including two vehicles; most "
        "crashes in which a pedestrian was struck involve one vehicle.",
        {"Death": "pct", "Death or hospitalisation": "pct"},
        data=("q3_profiles", "the fitted probabilities of the profiles"),
    )

    shown = f.variants[f.variants.outcome.isin(["fatal", "serious"])].copy()
    shown["ci"] = shown.apply(lambda r: _ci(r.odds_ratio, r.or_low, r.or_high), axis=1)
    wide = shown.pivot_table(
        index=["variant_label", "level"], columns="outcome", values="ci", aggfunc="first"
    ).reset_index()
    order = list(dict.fromkeys(f.variants.variant_label))
    wide["_model"] = wide.variant_label.map({label: i for i, label in enumerate(order)})
    wide["_condition"] = wide.level.map({name: i for i, name in enumerate(CONDITION_LABELS)})
    wide = wide.sort_values(["_condition", "_model"])
    wide = pd.DataFrame(
        {
            "Condition": wide.level.map(CONDITION_LABELS),
            "Model variant": wide.variant_label,
            "Death (95% interval)": wide.fatal,
            "Death or hospitalisation (95% interval)": wide.serious,
        }
    )
    body += (
        '<h3 id="severity-wet">Wet conditions under other model variants</h3>'
        "<p>Rain and a wet surface are one association: with road surface left out, the odds "
        f"ratio for rain moves from {f.orr('full', 'rain')} to {f.orr('no_surface', 'rain')}; "
        f"with weather left out, that for a wet surface moves from {f.orr('full', 'wet')} to "
        f"{f.orr('no_weather', 'wet')}. The page quotes the full model's values. Fitting "
        "interurban roads and urban streets apart holds the road context fixed by "
        "construction instead of adjusting for it.</p>"
    )
    body += table(
        wide,
        "Odds ratios for a wet surface, rain and a junction under each model variant, for a "
        "death and for a death or hospitalisation. A blank cell is a condition the variant does "
        "not contain.",
    )

    treatments = f.treatments
    body += (
        '<h3 id="severity-junction">The inverted junction flag</h3>'
        f"<p>In {flipped} DGT's records for the four Catalan provinces code the junction flag "
        f"the wrong way round ({coding}), and the rest of each record shows it: only "
        f"{_count(f.flagged_at_fields)} of the {_fmt_int(f.flagged_at)} crashes they flag at a "
        "junction carry a junction type or a right-of-way flag, while "
        f"{_fmt_pct(f.away_fields_share)} of the {_fmt_int(f.flagged_away)} they flag away "
        "from one carry either, as nearly every crash at a junction does in "
        f"{_span(f.junction_before)}. The analysis reads the flag the other way round for these "
        f"{_fmt_int(f.recoded)} crashes ({_fmt_pct(f.recoded / numbers['n'])} of all). The "
        "Catalan share at a junction is then "
        + _join(
            [f"{_fmt_pct(float(f.corrected_shares.loc[y]), 0)} in {y}" for y in f.flipped_years]
        )
        + f", close to the rest of Spain's ({_pct_span(f.elsewhere_shares)}).</p>"
        "<p>Outside Catalonia the odds ratio from "
        f"{f.junction_from.first_year} is {_ci_of(f.junction_from_outside)}. In the full model "
        f"the flag as published gives {_ci_of(treatments.loc['as published'])} against "
        f"{_ci_of(treatments.loc['flip'])} read the other way round, and from "
        f"{f.junction_from.first_year} alone {_ci_of(f.from_break.loc['as published'])} against "
        f"{_ci_of(f.from_break.loc['flip'])}: the inverted records pull the published flag's "
        "association towards 1.</p>"
    )

    body += (
        '<h3 id="severity-stability">Checks on later years</h3>'
        f"<p>Fitted on {f.train_span} without a year term and applied to the crashes of "
        f"{f.test_span}, the regression for a death ranks crashes well: given one crash with "
        "the outcome and one without, it gives the crash with the outcome the higher "
        f"probability in {_auc(numbers['auc_fatal'])} of pairs (ROC-AUC; 0.5 is chance, 1 a "
        f"perfect ranking), and the regression for a death or a hospitalisation in "
        f"{_auc(numbers['auc_serious'])}. The probabilities are also calibrated: in the tenth "
        f"of crashes with the highest fitted risk, {_fmt_pct(float(f.top_decile.predicted))} "
        f"were predicted to be fatal and {_fmt_pct(float(f.top_decile.observed))} were, and the "
        f"mean fitted probability is {_fmt_pct(float(fatal_holdout.mean_predicted))} against "
        f"{_fmt_pct(float(fatal_holdout.base_rate_test))} observed. Their Brier score (mean "
        "squared error) is nonetheless only "
        f"{_fmt_pct(float(fatal_holdout.brier_skill))} lower than giving every crash the "
        f"training years' share ({_fmt_pct(float(serious_holdout.brier_skill))} for a death or "
        "a hospitalisation), because deaths are rare. The regressions are not used for "
        "prediction, as a matter of purpose: they describe associations.</p>"
        "<p>Refitted with every level that records a missing value or a field not read folded "
        "into its reference, the regression for a death scores "
        f"{_auc(fatal_holdout.auc_recorded_only)}, and those levels on their own "
        f"{_auc(fatal_holdout.auc_missing_only)}.</p>"
    )

    kept = f.kept
    moves = _join(
        [
            f"the {str(row.predictor_label).lower()} “{_level(key[1])}” "
            f"({float(row.odds_ratio):.2f} to {float(row.odds_ratio_without):.2f})"
            for key, row in f.biggest_moves.iterrows()
        ]
    )
    regime_rows = [
        {
            "Circumstance": label,
            "Full model": _ci(
                float(without((predictor, level)).odds_ratio),
                float(without((predictor, level)).or_low),
                float(without((predictor, level)).or_high),
            ),
            "Without Catalonia": _ci(
                float(without((predictor, level)).odds_ratio_without),
                float(without((predictor, level)).or_low_without),
                float(without((predictor, level)).or_high_without),
            ),
        }
        for predictor, level, label in REGIME_ROWS
    ]
    unknown, dry_in_rain, daylight = f.unknown, f.dry_in_rain, f.daylight_at_night
    lowest = _join([str(name) for name in f.rainy.province_name.head(len(f.catalan_codes))])
    unread = f.unread.iloc[0]
    filled, unread_count = (
        _count(len(features.OUTCOME_FILLED_FIELDS)),
        _count(len(features.NOT_READ_FIELDS)),
    )
    body += (
        '<h3 id="severity-missing">Missing values and regional recording</h3>'
        "<p>Some levels stand for a missing value, a field's “unknown” or “not specified” "
        "code. They stay in the regression but are left out of the charts and of the results "
        "in the text, and none may stand in for the outcome. In DGT's records for the four "
        f"Catalan provinces {filled} fields would. Road alignment is “unknown” for "
        f"{_fmt_pct(unknown[('Catalonia', 'other')])} of their crashes off urban streets "
        "without a death or a hospital admission within 24 hours, against "
        f"{_fmt_pct(unknown[('Catalonia', 'severe')])} of those with one, so the crashes with "
        "a recorded alignment are a selection of the severe ones; elsewhere the shares are "
        f"{_fmt_pct(unknown[('elsewhere', 'other')])} and "
        f"{_fmt_pct(unknown[('elsewhere', 'severe')])}. In rain, their road surface is coded dry "
        f"for {_fmt_pct(dry_in_rain[('Catalonia', 'severe')], 0)} of the crashes with such an "
        f"outcome and {_fmt_pct(dry_in_rain[('Catalonia', 'other')], 0)} of the others, against "
        f"{_pct_span(pd.Series([dry_in_rain[('elsewhere', g)] for g in ('severe', 'other')]))} "
        f"of both elsewhere, and {lowest} have the four lowest shares coded wet of the "
        f"provinces with at least {_count(MIN_RAIN_CRASHES)} such crashes in rain. Between "
        "01:00 and 04:59, dark all year in Spain, their lighting is coded daylight for "
        f"{_fmt_pct(daylight[('Catalonia', 'severe')])} of the crashes with such an outcome and "
        f"{_fmt_pct(daylight[('Catalonia', 'other')])} of the others, against "
        f"{_fmt_pct(daylight[('elsewhere', 'severe')])} and "
        f"{_fmt_pct(daylight[('elsewhere', 'other')])} elsewhere; of the {_count(len(f.dark))} "
        f"provinces with at least {_count(MIN_DARK_CRASHES)} crashes with such an outcome at "
        "those hours, the four Catalan ones alone code them in daylight more often than the "
        "others by more than a percentage point "
        f'(<a href="tables/q3_outcome_recording.csv">the {unread_count} fields by '
        "province and outcome</a>).</p>"
        f"<p>The regressions therefore read none of the {filled} in those records, nor the "
        "weather. The weather records the same wet conditions as the surface, and read without "
        "it would carry the surface's share of the association in those records alone; its own "
        "recording is less clearly tied to the outcome. In those records rain is "
        f"{f.catalan_rain_ratio:.2f} times as common among the crashes with such an outcome "
        f"as among the others, against {f.rest_rain_ratio:.2f} in the rest of Spain; "
        + (
            "each of the four provinces lies within the range of the other provinces "
            if not f.rain_below
            else (
                f"{_count(len(f.catalan_rain_ratios) - len(f.rain_below))} of the four "
                "provinces lie within the range of the other provinces "
            )
        )
        + f"({float(f.other_rain_ratios.min()):.2f} to {float(f.other_rain_ratios.max()):.2f})"
        + ("" if not f.rain_below else f" and {_join(f.rain_below)} below it")
        + ", but "
        + ("below" if not f.rain_below else "all four below")
        + f" their median ({float(f.other_rain_ratios.median()):.2f}). Every Catalan "
        f"crash takes the level “not read” in the {unread_count} fields, the same for each, so "
        "the level carries no information about which of them were fatal. The "
        f"{unread_count} levels hold the same {_fmt_int(f.n_excluded)} crashes, and the "
        "regression for a death estimates one coefficient for them, "
        f"{_ci_of(unread)}, reported under {str(unread.name[0])}; it marks the Catalan records, "
        "not an effect.</p>"
    )
    alternatives = f.other_conventional
    specification_rows = []
    for key in f.specifications:
        rows = f.location_fits[f.location_fits.specification == key]
        interurban = rows[(rows.zone == "interurban road") & ~rows.is_reference.astype(bool)]
        crossing = _place(rows, "urban crossing", "conventional")
        specification_rows.append(
            {
                "Specification": str(rows.specification_label.iloc[0]),
                "Interurban road, conventional": _ci_of(
                    _place(rows, "interurban road", "conventional").iloc[0]
                ),
                "The four interurban road types": f"{float(interurban.odds_ratio.min()):.2f}–"
                f"{float(interurban.odds_ratio.max()):.2f}",
                "Urban crossing, conventional": _ci_of(crossing.iloc[0]),
            }
        )
    body += (
        f"<p>Read as recorded instead, the {unread_count} fields raise the location contrasts: the "
        f"conventional interurban one from {float(f.conventional.odds_ratio):.2f} to "
        f"{float(f.recorded_conventional.odds_ratio):.2f} and the urban crossing's from "
        f"{float(f.crossing.odds_ratio):.2f} to {float(f.recorded_crossing.odds_ratio):.2f}. "
        f"The {_count(len(alternatives))} other ways of keeping the outcome out of the predictors "
        "in the table below agree with the model for the conventional interurban road "
        f"({float(alternatives.odds_ratio.min()):.2f} to "
        f"{float(alternatives.odds_ratio.max()):.2f}). For the urban crossing they agree too, "
        f"except the fit without the Catalan crashes, {float(f.crossing_without.odds_ratio):.2f}: "
        f"those are {_fmt_pct(f.catalan_crossing_share, 0)} of the crashes on urban crossings. "
        "The other missing-value levels are all outside Catalonia; folded into their reference "
        "levels, they move the conventional interurban contrast to "
        f"{float(alternatives.set_index('specification').loc['missing_folded', 'odds_ratio']):.2f}"
        ".</p>"
    )
    body += table(
        pd.DataFrame(specification_rows),
        "Odds ratio of a death against a crash on an urban street under each specification of "
        "the regression, with 95% intervals clustered by province; for the four interurban road "
        "types, the lowest and highest of their odds ratios. Only the last specification lets "
        "the outcome in.",
    )
    body += (
        "<p>The regression for a death was also refitted without Catalonia's "
        f"{_fmt_int(f.n_excluded)} crashes. The full model's odds ratio lies inside the "
        f"interval of the refit for {f.full_inside} of the {len(kept)} terms. The largest moves "
        f"are {moves}; the first is the zone whose crashes are mostly Catalan. The wet-surface "
        f"odds ratio moves from {float(without(('surface', 'wet')).odds_ratio):.2f} to "
        f"{float(without(('surface', 'wet')).odds_ratio_without):.2f} and the junction odds "
        f"ratio from {float(without(('junction', 'at a junction')).odds_ratio):.2f} to "
        f"{float(without(('junction', 'at a junction')).odds_ratio_without):.2f}, both still "
        "below 1.</p>"
    )
    body += table(
        pd.DataFrame(regime_rows),
        "Odds ratios for a death in the full model and refitted without Catalonia's "
        "crashes, with 95% intervals clustered by province.",
    )
    return body
