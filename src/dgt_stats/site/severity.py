"""Crash circumstances and fatal outcomes in Spain: associations in DGT's national crash records.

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
from statsmodels.stats.multitest import multipletests

from dgt_stats import codes, dgt_coding, features, models
from dgt_stats.site.components import (
    ALL_PAGES,
    DOCS_URL,
    _fmt_int,
    _fmt_pct,
    _join,
    downloads,
    figure,
    figure_ref,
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
    ("zone", "urban motorway or dual carriageway", "Urban motorway or dual carriageway (zone)"),
    ("road", "conventional", "Conventional road (road type)"),
)
# The recording regimes the regressions are refitted without (``models.REGIMES``), as Table 8's
# columns name them; ``{early}`` is the span of Madrid city's and Andalusia's own coding, from the
# first year to ``features.EARLY_REGIME_LAST_YEAR``.
REGIME_COLUMNS = {
    "catalonia": "Without Catalonia",
    "basque_country": "Without the Basque Country",
    "madrid_city_2016_2018": "Without Madrid city, {early}",
    "andalusia_2016_2018": "Without Andalusia, {early}",
}
# A level or a Table 1 row with more than this share of its crashes in one regime's records, or
# in one province, gets a note giving the refit without that regime; a row so concentrated in a
# province that no regime covers stops the build.
MAX_REGIME_SHARE = 0.5
# A missing-value level not held mostly by one set of records is placed by the regimes that hold at
# least this share of its crashes.
MIN_REGIME_PART = 0.25
# A city or province needs at least this many crashes with a death or a hospital admission within
# 24 hours for its crash-type shares to be set against Barcelona city's.
MIN_PLACE_SEVERE = 300
# The Catalan provinces' records in ``dgt_audit_place_coding``: Barcelona city's and the rest's.
CATALAN_PLACES = ("Barcelona city", "Catalonia outside Barcelona city")
# The tenths of the held-out crashes by fitted risk, as the notes name them.
TENTHS = (
    "lowest",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "highest",
)
# Calibration on the held-out years: the overall mean and the top tenth are "close" to the observed
# shares within this relative difference, and no tenth of either regression may miss its observed
# share by this much or more without the notes' account of the calibration failing.
CLOSE_CALIBRATION = 0.1
MAX_DECILE_MISS = 0.5
# The shares of the tenth with the widest gap are printed to as many decimals, from two, as their
# ratio needs to give that gap to within this (:func:`_shares_with_gap`).
SHARE_GAP_AGREEMENT = 0.01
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
# A Table 1 row read off the sum of its zone and road-type terms gives the product of their odds
# ratios in ``q3_model_coefficients`` to within this relative difference: the tables' six
# significant figures put the product of two rounded odds ratios within 1.5e-5 of the rounded sum.
# A row read from its own level of zone and road type as one factor lies further from it.
SUM_MATCH = 3e-5
# The full model's rows in ``q3_level_ratios`` (``models.ALL_ZONES``); the others are the zones
# fitted apart.
ALL_ZONES = "all zones"

# The lead says that the type of crash and the place go with a death far more strongly than the
# weather or the light: the 95% interval of each odds ratio it quotes for them begins at more than
# this many times the furthest from 1 that the interval of any term of these three fields reaches.
CONDITION_PREDICTORS = ("weather", "surface", "lighting")
FAR_STRONGER = 2
# An interval whose standard error rests on fewer effective degrees of freedom than this is probably
# too narrow by enough to say so: the page and its notes do, beside each such odds ratio that they
# print (``cr2_width_ratio``), in the words for the nearest of these shares.
FEW_EFFECTIVE_DF = 12
TOO_NARROW = {1 / 10: "a tenth", 1 / 5: "a fifth", 1 / 4: "a quarter", 1 / 3: "a third"}
# Read as recorded in the municipality-year-zone cells left unread, no recorded circumstance's odds
# ratio, in either regression, moves by this share or more.
CELL_MOVE = 0.01
# The odds ratios the notes give fitted on each period apart (``q3_period_refits``): the two crash
# types and the location the page leads with.
PERIOD_HEADLINES = (
    ("crash_type", "pedestrian struck"),
    ("crash_type", "head-on collision"),
    (models.LOCATION, "interurban road, conventional"),
)
# A change between the periods is beyond chance when Holm's method, allowing for every recorded
# circumstance and location compared, puts it below this level.
PERIOD_ALPHA = 0.05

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
# The page's section on crash type and location, which holds the table of zone and road type
# together.
LOCATION_SECTION = "type-and-location"


def _bounds(low: float, high: float) -> str:
    """A 95% interval as printed: '0.65–0.73'. The regressions give none to a level with the
    outcome in fewer than ``models.MIN_EVENT_PROVINCES`` provinces or on fewer than
    ``models.MIN_EFFECTIVE_DF`` effective degrees of freedom, and a sentence that quotes one must
    say so: the build stops rather than print an empty interval."""
    if math.isnan(low) or math.isnan(high):
        raise ValueError("severity page: an odds ratio is quoted with an interval it does not have")
    return f"{low:.2f}–{high:.2f}"


def _ci(odds: float, low: float, high: float) -> str:
    return f"{odds:.2f} ({_bounds(low, high)})"


def _ci_of(row: pd.Series) -> str:
    """An odds ratio with its 95% interval: '0.69 (0.65–0.73)'."""
    return _ci(float(row.odds_ratio), float(row.or_low), float(row.or_high))


def _ci_if_any(odds: float, low: float, high: float) -> str:
    """An odds ratio with its 95% interval, or saying that it has none: '2.95 (no interval)'."""
    if math.isnan(low) and math.isnan(high):
        return f"{odds:.2f} (no interval)"
    return _ci(odds, low, high)


def _interval(row: pd.Series) -> str:
    return _bounds(float(row.or_low), float(row.or_high))


def _ratio_ci(row: pd.Series) -> str:
    """One level's odds ratio as a multiple of another's, with its interval (``q3_level_ratios``):
    '0.34 times the pedestrian's, 95% interval 0.27–0.43'."""
    return (
        f"{float(row.ratio):.2f} times the pedestrian's, 95% interval "
        f"{_bounds(float(row.ratio_low), float(row.ratio_high))}"
    )


def _leaves(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows of a refit whose odds ratio lies outside the full model's interval, or that the
    refit does not estimate. A level without an interval has none to leave: its flag is empty."""
    return rows[rows.within_full_interval.eq(False)]


def _on_few(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows whose interval rests on a few provinces: on fewer than ``FEW_EFFECTIVE_DF``
    effective degrees of freedom."""
    return rows[rows.or_low.notna() & (rows.effective_df < FEW_EFFECTIVE_DF)]


def _too_narrow(ratios: pd.Series) -> str:
    """By how much intervals are probably too narrow, in words: 'about a fifth', or 'about a tenth
    to a third' where they differ. ``ratios`` (``cr2_width_ratio``) are how many times as wide each
    would be from a bias-reduced standard error and Student's t on its effective degrees of
    freedom."""
    least, most = (
        TOO_NARROW[min(TOO_NARROW, key=lambda size: abs(size - (1 - 1 / ratio)))]
        for ratio in (float(ratios.min()), float(ratios.max()))
    )
    return f"about {least}" if least == most else f"about {least} to {most}"


def _allowing_for_few(row: pd.Series) -> tuple[float, float]:
    """The ends the row's interval would have from a bias-reduced standard error and Student's t on
    its effective degrees of freedom."""
    low, middle, high = (
        math.log(float(value)) for value in (row.or_low, row.odds_ratio, row.or_high)
    )
    reach = float(row.cr2_width_ratio) * (high - low) / 2
    return math.exp(middle - reach), math.exp(middle + reach)


def _ci_on_few(row: pd.Series) -> str:
    """The odds ratio with its interval, if it has one, and with by how much that is probably too
    narrow where it rests on a few provinces (:func:`_on_few`): '3.84 (2.60–5.69, probably about a
    fifth too narrow)'."""
    text = _ci_if_any(float(row.odds_ratio), float(row.or_low), float(row.or_high))
    if _on_few(row.to_frame().T).empty:
        return text
    narrow = _too_narrow(pd.Series([row.cr2_width_ratio]))
    return f"{text.removesuffix(')')}, probably {narrow} too narrow)"


def _as_sums(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``q3_location_contrasts`` read as the sum of their zone and road-type terms: that
    reading's columns under the names of the location's own."""
    own = ["odds_ratio", "or_low", "or_high", "effective_df", "cr2_width_ratio"]
    return rows.drop(columns=own).rename(columns={f"{name}_terms": name for name in own})


def _circumstance(row: pd.Series) -> str:
    """A term of ``q3_model_coefficients`` indexed by predictor and level, as the text names it:
    'the crash type “head-on collision”'."""
    return f"the {str(row.predictor_label).lower()} “{_level(row.name[1])}”"  # type: ignore[index]


def _range_end(row: pd.Series) -> str:
    """A term and its odds ratio as an end of a range, in a sentence that has just named two crash
    types: '“run-off or overturn” (2.15, 1.81–2.56)'. A term of another field is named with it."""
    predictor, level = row.name  # type: ignore[misc]
    term = f"“{_level(level)}”" if predictor == "crash_type" else _circumstance(row)
    return f"{term} ({float(row.odds_ratio):.2f}, {_interval(row)})"


def _share_below_all(share: float) -> str:
    """A share in whole per cent, with one decimal when it would round to all of them without
    being all: '97%', '99.5%'."""
    return _fmt_pct(share, 1) if round(share * 100) >= 100 and share < 1 else _fmt_pct(share, 0)


def _fields_or(fields: list[str]) -> str:
    """Fields in predictor order, as alternatives: 'the junction, lighting, weather or road
    surface'."""
    names = [
        features.PREDICTOR_LABELS[name].lower()
        for name in features.PREDICTORS
        if name in set(fields)
    ]
    return "the " + (names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}")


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


def _by_outcome(ratios: pd.Series) -> str:
    """A level's odds ratio in each regression, and the regression that gives it none: '0.42 for a
    death and 0.16 for a death or a hospitalisation', '2.41 for a death or a hospitalisation and
    none for a death'."""
    names = {"fatal": "a death", "serious": "a death or a hospitalisation"}
    values = {name: float(ratios[outcome]) for outcome, name in names.items()}
    given = [f"{value:.2f} for {name}" for name, value in values.items() if not math.isnan(value)]
    return _join(given + [f"none for {name}" for name, v in values.items() if math.isnan(v)])


def _gap(miss: float) -> str:
    """An observed share's relative gap from the fitted one, in words: so many per cent "more"
    or "less"."""
    return f"{_fmt_pct(abs(miss), 0)} {'more' if miss > 0 else 'less'}"


def _shares_with_gap(observed: float, predicted: float) -> tuple[str, str]:
    """An observed and a fitted share as printed beside their gap (:func:`_gap`): to the fewest
    decimals, from two, at which the ratio of the printed shares gives the gap to within
    :data:`SHARE_GAP_AGREEMENT`, so that the shares as printed agree with it. Shares of a few
    tenths of a per cent need three."""
    miss = observed / predicted - 1
    for decimals in range(2, 6):
        shown = _fmt_pct(observed, decimals), _fmt_pct(predicted, decimals)
        if abs(float(shown[0][:-1]) / float(shown[1][:-1]) - 1 - miss) < SHARE_GAP_AGREEMENT:
            return shown
    raise ValueError(f"no printing of {observed} against {predicted} agrees with their gap")


def _ci_without(row: pd.Series) -> str:
    """The refit's odds ratio with its interval, if it has one."""
    return _ci_if_any(
        float(row.odds_ratio_without), float(row.or_low_without), float(row.or_high_without)
    )


def _location_name(row: object) -> str:
    """A Table 1 row as the page names it, “zone, road type”, with the road type in English."""
    road = str(row.road)  # type: ignore[attr-defined]
    road = PROFILE_TERMS.get(road.capitalize(), road).lower()
    return f"“{row.zone}, {road}”"  # type: ignore[attr-defined]


def _thin_note(rows: pd.DataFrame) -> str:
    """The sentence under Table 1 on its rows without an interval, whose crashes with a death come
    from too few provinces for one clustered by province to be reliable: 'Three rows have no
    interval: their crashes with a death come from too few provinces (fewer than 20) for ...: 26 in
    10 provinces for “a, b”, 13 in four for “c, d” and ...'."""
    if rows.empty:
        return ""
    held = [
        (_count(int(row.events)), int(row.provinces_with_events), _location_name(row))
        for row in rows.itertuples()
    ]
    provinces = "province" if held[0][1] == 1 else "provinces"
    named = [f"{held[0][0]} in {_count(held[0][1])} {provinces} for {held[0][2]}"]
    named += [f"{events} in {_count(places)} for {name}" for events, places, name in held[1:]]
    one = len(rows) == 1
    return (
        f" {'One row has' if one else f'{_count(len(rows)).capitalize()} rows have'} no "
        f"interval: {'its' if one else 'their'} crashes with a death come from too few provinces "
        f"(fewer than {_count(models.MIN_EVENT_PROVINCES)}) for one clustered by province to be "
        f"reliable, {_join(named)}."
    )


def _few_note(rows: pd.DataFrame) -> str:
    """The sentence under Table 1 on its rows whose interval rests on a few provinces
    (:func:`_on_few`): 'A few provinces carry much of the weight in the estimates for “a, b” and
    “c, d”, whose intervals are probably about a fifth too narrow.'"""
    if rows.empty:
        return ""
    names = _join([_location_name(row) for row in rows.itertuples()])
    one = len(rows) == 1
    return (
        " A few provinces carry much of the weight in the "
        f"{'estimate' if one else 'estimates'} for {names}, "
        f"whose {'interval is' if one else 'intervals are'} probably "
        f"{_too_narrow(rows.cr2_width_ratio)} too narrow."
    )


def _few_streets_note(rows: pd.DataFrame) -> str:
    """The sentence under the table of the model variants on the intervals of the urban streets
    fitted alone, which rest on a few provinces."""
    return (
        " On urban streets alone a few provinces carry much of the weight in each estimate, so "
        f"those intervals are probably {_too_narrow(rows.cr2_width_ratio)} too narrow."
    )


def _few_crossings_note(rows: pd.DataFrame) -> str:
    """The sentence under the table of the specifications on the intervals of the urban crossing
    that rest on a few provinces: those of its first rows, as many as ``rows``."""
    return (
        f" In the first {_count(len(rows))} rows a few provinces carry much of the weight in the "
        "estimate for the urban crossing, so those intervals are probably "
        f"{_too_narrow(rows.cr2_width_ratio)} too narrow."
    )


def _held_note(rows: pd.DataFrame, records: str) -> str:
    """A sentence after Table 1 on its rows with most of their crashes in one set of records,
    with their odds ratios refitted without those records (``q3_regime_locations``)."""
    name = _location_name
    named = _join(
        [f"{name(row)} ({_fmt_pct(float(row.regime_share), 0)})" for _, row in rows.iterrows()]
    )
    rows_named = f"the table's {'row' if len(rows) == 1 else 'rows'} {named}"
    text = f" Most crashes in {rows_named} are in {records}"
    estimated = rows.dropna(subset=["odds_ratio_without"])
    if len(estimated) == len(rows):
        if len(rows) == 1:
            return f"{text}; without them its odds ratio is {_ci_without(rows.iloc[0])}."
        values = _join([f"{name(row)} {_ci_without(row)}" for _, row in rows.iterrows()])
        return f"{text}; without them the odds ratios are {values}."
    if estimated.empty:
        return f"{text}; without them too few of their crashes remain for an estimate."
    kept = _join([f"{name(row)} is {_ci_without(row)}" for _, row in estimated.iterrows()])
    lost = len(rows) - len(estimated)
    rest = "the other" if lost == 1 else f"the other {_count(lost)}"
    return f"{text}; without them {kept}, and too few crashes remain to estimate {rest}."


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
    placeholder_years = [
        str(int(year)) for year in recodings.year[recodings.placeholder_records > 0]
    ]
    all_crashes = int(recodings.crashes.sum())
    adverse = numbers["adverse"]
    coefficients = numbers["coefficients"]
    holdout = numbers["holdout"]
    fatal = coefficients[coefficients.outcome == "fatal"].set_index(["predictor", "level"])
    variants = read_table("q3_adverse_conditions")
    regime = read_table("q3_recording_regime").set_index(["predictor", "level"])
    # The refits without the records of one region or city; those without the crashes of single
    # cities' two codings (``models.CITY_REGIMES``) are read on the methodology page.
    refits = read_table("q3_regime_sensitivity")
    refits = refits[(refits.outcome == "fatal") & refits.regime.isin(list(REGIME_COLUMNS))]
    sensitivity = refits[refits.regime == "catalonia"].set_index(["predictor", "level"])
    regime_locations = read_table("q3_regime_locations")
    regime_locations = regime_locations[regime_locations.outcome == "fatal"]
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
    calibrations = read_table("q3_calibration").sort_values(["outcome", "decile"])
    calibrations = calibrations.assign(miss=calibrations.observed / calibrations.predicted - 1)
    calibration = calibrations[calibrations.outcome == "fatal"]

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

    # The level that replaces those fields in the Catalan records, the same for every crash there,
    # the one that replaces the crash type in Barcelona city's, and the one that replaces the
    # vehicle count in the crashes whose records count the pedestrians struck in it.
    all_not_read = [key for key in regime.index if key[1] == features.NOT_READ]
    city_keys = [key for key in all_not_read if key[0] in features.CITY_NOT_READ_FIELDS]
    vehicle_keys = [key for key in all_not_read if key[0] in features.PEDESTRIAN_NOT_READ_FIELDS]
    not_read_keys = [key for key in all_not_read if key not in [*city_keys, *vehicle_keys]]
    not_read = regime.loc[not_read_keys]
    unread = fatal.loc[not_read_keys].dropna(subset=["odds_ratio"])
    unread_fields = [str(key[0]) for key in not_read_keys]
    city_not_read = regime.loc[city_keys]
    city_unread = fatal.loc[city_keys].dropna(subset=["odds_ratio"])
    vehicles_not_read = regime.loc[vehicle_keys]
    vehicles_unread = fatal.loc[vehicle_keys].dropna(subset=["odds_ratio"])
    # The province-years whose records count the pedestrians struck among the vehicles
    # (``features.pedestrians_among_vehicles``).
    detectors = read_table("dgt_audit_detectors")
    counted = detectors[detectors.pedestrians_among_vehicles.astype(bool)]
    # The level that replaces a field in the municipality-year-zone cells outside Catalonia whose
    # records fill it in according to the outcome (``features.city_year_rows``).
    cell_keys = [key for key in regime.index if key[1] == features.NOT_READ_CITY_YEAR]
    others = regime.drop(index=all_not_read + cell_keys)

    # Those cells, by the Catalan severity model's rule applied to each municipality, year and
    # zone outside Catalonia, and the odds ratios read as recorded there instead.
    city_year_rows = read_table("q3_city_year_recording")
    flagged = city_year_rows[city_year_rows.not_read.astype(bool)]
    cells = features.city_years_not_read(city_year_rows)
    # The test of each cell's gap, recomputed from its counts and corrected by Holm's method for
    # every field of every cell with as many crashes, and the cells that pass the factor with as
    # many crashes unrecorded but not the corrected test, so are read as recorded.
    cell_p = features.cell_p_values(city_year_rows)
    cell_holm = features.cell_p_holm(city_year_rows, cell_p)
    cells_tested = int(features.cell_tested(city_year_rows).sum())
    passes_factor = (
        city_year_rows.outcome_dependent.astype(bool)
        & (city_year_rows.unrecorded >= features.MIN_CELL_UNRECORDED)
        & (city_year_rows.severe_crashes >= features.MIN_CELL_SEVERE)
    )
    passes_test = cell_holm < features.CELL_ALPHA
    untested = city_year_rows[passes_factor & ~passes_test].assign(p_holm=cell_holm)
    cell_fields = [str(key[0]) for key in cell_keys]
    cell_crashes = {
        field: int(cells[cells.fields.map(lambda names, f=field: f in names)].crashes.sum())
        for field in features.CITY_YEAR_FIELDS
    }
    cell_levels = regime.loc[cell_keys] if cell_keys else regime.iloc[:0]
    as_recorded = read_table("q3_city_year_sensitivity")
    recorded_terms = as_recorded[~as_recorded.is_nuisance.astype(bool)]
    cell_move = float((recorded_terms.ratio_as_recorded_to_model - 1).abs().max())
    # The missing-value levels that the cells' crashes held, read as recorded, and that are gone
    # from the regressions without them: too few crashes are left for a level of their own.
    model_levels = set(zip(coefficients.predictor, coefficients.level, strict=True))
    in_model = pd.Series(
        [
            (predictor, level) in model_levels
            for predictor, level in zip(as_recorded.predictor, as_recorded.level, strict=True)
        ],
        index=as_recorded.index,
    )
    recorded_levels = as_recorded[
        as_recorded.is_nuisance.astype(bool)
        & as_recorded.odds_ratio_as_recorded.notna()
        & ~as_recorded.level.isin(features.NOT_READ_LEVELS)
        & ~in_model
    ]
    gone_levels = recorded_levels.pivot_table(
        index=["predictor", "predictor_label", "level"],
        columns="outcome",
        values="odds_ratio_as_recorded",
    )

    # Barcelona city's crash type: the shares its records give "other crash type" and the rear-end
    # or chain collision among the crashes with a death or a hospital admission within 24 hours and
    # the others, against every other city or province with enough such crashes.
    crash_types = read_table("q3_crash_type_recording")
    crash_types = crash_types.assign(
        severe_share=crash_types.severe / crash_types.severe_crashes,
        other_share=crash_types.other / crash_types.other_crashes,
    )
    crash_types["ratio"] = crash_types.severe_share / crash_types.other_share
    in_city = pd.to_numeric(crash_types.municipality, errors="coerce").eq(
        int(features.BARCELONA_CITY)
    )
    city_types = crash_types[in_city].set_index("crash_type")
    city_severe = int(city_types.severe_crashes.iloc[0])
    city_crashes = city_severe + int(city_types.other_crashes.iloc[0])
    compared_places = crash_types[~in_city & (crash_types.severe_crashes >= MIN_PLACE_SEVERE)]
    other_type, rear_end = "other crash type", "rear-end or chain collision"
    city_other, city_rear = city_types.loc[other_type], city_types.loc[rear_end]
    places_other = compared_places[compared_places.crash_type == other_type].ratio
    places_rear = compared_places[compared_places.crash_type == rear_end].ratio

    # The Catalan falls, coded 9 ("overturn on the carriageway"), beside the Servei Català de
    # Trànsit's falls on the road, province by province and year by year.
    fall_coding = read_table("dgt_audit_fall_coding")
    falls_compared = fall_coding.dropna(subset=["cat_file_falls"])
    falls_years = sorted(int(year) for year in falls_compared.year.unique())
    falls_read = fall_coding.code_9.sum() - int(
        read_table("dgt_audit_place_coding").query("place == 'Barcelona city'").code_9.sum()
    )
    # The year in which Barcelona city's records give that code mostly to the falls with a death
    # or a hospital admission within 24 hours and the code for other run-offs to the right to most
    # other falls (``dgt_coding.city_checks``); the regressions read no crash type in the city.
    city_coding = read_table("dgt_audit_city_coding")
    city_falls_years = dgt_coding.crash_type_codings(
        read_table("dgt_audit_place_coding"), fall_coding
    )["barcelona_city"]["falls_by_outcome"]

    # The refits without each recording regime: how far the terms of the regression for a death
    # move, and the levels and Table 1 rows that rest mostly on one regime.
    refit_terms = refits[~refits.is_nuisance.astype(bool)]
    other_regimes = [key for key in REGIME_COLUMNS if key != "catalonia"]

    def by_move(rows: pd.DataFrame) -> pd.DataFrame:
        """Refitted rows by how far their odds ratio moves, the furthest first."""
        moves = rows.ratio_without_to_full.map(math.log, na_action="ignore").abs()
        return rows.loc[moves.sort_values(ascending=False).index]

    other_terms = refit_terms[refit_terms.regime.isin(other_regimes)]
    other_moves = by_move(other_terms)
    without_interval = other_terms[other_terms.or_low.isna()]
    # The missing-value levels of the regression for a death, which it fits but never reads as an
    # effect, without the regimes outside Catalonia: those with an interval, which they can be set
    # against, and the others, a level the full model leaves out aside.
    other_nuisance = refits[
        refits.is_nuisance.astype(bool)
        & refits.regime.isin(other_regimes)
        & refits.odds_ratio.notna()
    ]
    nuisance_assessed = other_nuisance[other_nuisance.or_low.notna()]
    nuisance_unassessed = by_move(other_nuisance[other_nuisance.or_low.isna()])
    # The zone and road type contrasts of either regression without the same regimes: those that
    # leave their interval, and those with no interval to leave.
    all_regime_locations = read_table("q3_regime_locations")
    other_locations = all_regime_locations[all_regime_locations.regime.isin(other_regimes)]
    location_moves = _leaves(other_locations)
    locations_unassessed = by_move(other_locations[other_locations.or_low.isna()])
    regime_share = 1 - refit_terms.crashes_without / refit_terms.crashes
    concentrated_levels = refit_terms[regime_share > MAX_REGIME_SHARE].assign(
        regime_share=regime_share
    )
    regime_names = dict(zip(refits.regime, refits.regime_label, strict=False))
    kept = sensitivity[~sensitivity.is_nuisance.astype(bool)]
    # How many full-model odds ratios lie inside the interval of the refit without Catalonia
    # (the symmetric comparison), of the terms the refit gives one, and the largest moves.
    kept_with_interval = kept[kept.or_low_without.notna()]
    full_inside = int(
        kept_with_interval.odds_ratio.between(
            kept_with_interval.or_low_without, kept_with_interval.or_high_without
        ).sum()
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
    # The two periods fitted apart: how each recorded circumstance of the regression for a death
    # moves from the first to the second, zone and road type read together as one location from
    # the periods refitted with the two as one factor (``models.location_factor``), since their
    # two terms can trade places between fits and a location on a reference level is one term
    # alone. A change is beyond chance when Holm's method, allowing for all of them, puts it below
    # ``PERIOD_ALPHA``; with none, the notes name the one with the smallest p-value.
    moved = periods.reset_index()
    moved = moved[
        (moved.period == models.PERIODS[1])
        & (moved.scope == "all provinces")
        & ~moved.is_nuisance.astype(bool)
        & ~moved.predictor.isin(["zone", "road"])
        & moved.p_value_change.notna()
    ].copy()
    moved["p_holm"] = multipletests(moved.p_value_change.to_numpy(), method="holm")[1]
    moved = moved.set_index(["predictor", "level"])
    period_moves = moved[moved.p_holm < PERIOD_ALPHA]
    period_nearest = moved.sort_values("p_value_change").iloc[:1]
    # A location row that gives the very odds ratio of a zone or road-type term of its own period
    # and scope was read off the main-effects fits, where it is that term alone.
    period_rows = read_table("q3_period_refits")
    period_terms_repeated = [
        f"{row.outcome} {row.period} {row.scope}: {row.level}"
        for row in period_rows[period_rows.predictor == models.LOCATION].itertuples()
        if any(
            math.isclose(float(row.odds_ratio), float(term), rel_tol=1e-9)
            for term in period_rows[
                (period_rows.outcome == row.outcome)
                & (period_rows.period == row.period)
                & (period_rows.scope == row.scope)
                & period_rows.predictor.isin(["zone", "road"])
            ].odds_ratio
        )
    ]
    period_headlines = moved.loc[list(PERIOD_HEADLINES)]
    period_earlier = periods.xs((models.PERIODS[0], "all provinces"), level=["period", "scope"])
    period_spans = {
        name: f"{int(rows.first_year.min())}–{int(rows.last_year.max())}"
        for name, rows in periods.reset_index().groupby("period")
    }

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

    # Zone and road type read together: each location a level of one factor in the regressions
    # refitted with it in place of their two terms (``models.fit_locations``), so that it rests on
    # its own crashes, against an urban street.
    shown_locations = locations[~locations.is_reference.astype(bool)]
    place = _place
    conventional = place(shown_locations, "interurban road", "conventional").iloc[0]
    interurban_locations = shown_locations[shown_locations.zone == "interurban road"]
    crossings = place(shown_locations, "urban crossing", "conventional")
    crossing = crossings.iloc[0]
    # The rows without an interval, whose crashes with a death come from too few provinces for one,
    # and those whose interval rests on a few.
    thin = shown_locations[shown_locations.or_low.isna()]
    few_locations = _on_few(shown_locations)
    # The same locations as the sum of their zone and road-type terms in the model, the terms of
    # the page's chart: the rows where one reading lies outside the interval of the other, and
    # those where neither has an interval to be set against.
    apart = shown_locations[
        shown_locations.odds_ratio.lt(shown_locations.or_low_terms)
        | shown_locations.odds_ratio.gt(shown_locations.or_high_terms)
        | shown_locations.odds_ratio_terms.lt(shown_locations.or_low)
        | shown_locations.odds_ratio_terms.gt(shown_locations.or_high)
    ]
    not_compared = shown_locations[
        shown_locations.or_low.isna() & shown_locations.or_low_terms.isna()
    ]

    def outside(row: pd.Series, other: pd.Series) -> bool:
        """A reading of a location lies outside the other's interval, one that allows for a few
        provinces."""
        low, high = _allowing_for_few(other)
        return float(row.odds_ratio) < low or float(row.odds_ratio) > high

    # Every row of Table 1, either outcome, beside the product of its zone's and its road type's
    # odds ratios in the model: ``odds_ratio_terms`` must be that product, and a row that gives it
    # as its own odds ratio was added up from the two terms rather than read from its own level.
    all_locations = read_table("q3_location_contrasts")
    model_odds = coefficients.set_index(["outcome", "predictor", "level"]).odds_ratio
    location_products = pd.Series(
        [
            float(model_odds.loc[(row.outcome, "zone", row.zone)])
            * float(model_odds.loc[(row.outcome, "road", row.road)])
            for row in all_locations.itertuples()
        ],
        index=all_locations.index,
        dtype=float,
    )
    added_up = all_locations[
        ~all_locations.is_reference.astype(bool)
        & ((all_locations.odds_ratio / location_products - 1).abs() < SUM_MATCH)
    ]
    sums_match = bool(
        ((all_locations.odds_ratio_terms / location_products - 1).abs() < SUM_MATCH).all()
    )
    # The rows with more than half their crashes in one recording regime's records, each with the
    # refit without them; a row with more than half its crashes in one province must be among them.
    in_regimes = regime_locations.assign(
        regime_share=regime_locations.crashes_in_regime / regime_locations.crashes
    )
    held_rows = in_regimes[in_regimes.regime_share > MAX_REGIME_SHARE]
    held_cells = set(zip(held_rows.zone, held_rows.road, strict=True))
    one_province = shown_locations[shown_locations.largest_province_share > MAX_REGIME_SHARE]
    province_cells = set(zip(one_province.zone, one_province.road, strict=True))
    shown_cells = list(zip(shown_locations.zone, shown_locations.road, strict=True))
    held_rows = held_rows.assign(
        _order=[
            shown_cells.index(cell) for cell in zip(held_rows.zone, held_rows.road, strict=True)
        ]
    ).sort_values("_order")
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
    # The Catalan share of the crashes the urban crossing's row rests on, its own crashes now
    # (``q3_regime_locations``), not those of the whole zone.
    crossing_row = in_regimes[
        in_regimes.regime.eq("catalonia")
        & in_regimes.zone.eq("urban crossing")
        & in_regimes.road.eq("conventional")
    ]
    catalan_crossing_share = float(crossing_row.regime_share.iloc[0])
    specifications = location_fits.specification.drop_duplicates().tolist()
    # The specifications whose interval for the urban crossing rests on a few provinces.
    few_crossings = _on_few(place(location_fits, "urban crossing", "conventional"))

    # The crash types fitted on urban streets alone and on interurban roads alone.
    on_streets, on_interurban = strata.loc["street"], strata.loc["interurban road"]
    interurban_share = float(on_interurban.share_of_events.iloc[0])
    head_on_street = on_streets.loc[("crash_type", "head-on collision")]
    head_on_interurban = on_interurban.loc[("crash_type", "head-on collision")]
    pedestrian_street = on_streets.loc[("crash_type", "pedestrian struck")]
    run_off_street = on_streets.loc[("crash_type", "run-off or overturn")]
    # The same two crash types with one vehicle, as most of theirs are, against a side or front-side
    # collision of two (``models.one_vehicle_types``): the terms above hold the number of vehicles
    # equal, which these crash types and their reference hardly ever have in common.
    one_vehicle = read_table("q3_one_vehicle_types")
    one_vehicle = one_vehicle[one_vehicle.outcome == "fatal"].set_index(["stratum", "level"])
    pedestrian_one = one_vehicle.loc[(ALL_ZONES, "pedestrian struck")]
    run_off_one = one_vehicle.loc[(ALL_ZONES, "run-off or overturn")]
    pedestrian_one_street = one_vehicle.loc[("street", "pedestrian struck")]
    run_off_one_street = one_vehicle.loc[("street", "run-off or overturn")]
    # A run-off against a pedestrian struck, as the ratio of their odds ratios of a death, over all
    # zones and on urban streets alone, with its interval from each fit's covariance: the two odds
    # ratios share their reference level, so their intervals overlapping says nothing about the
    # difference between them.
    level_ratios = read_table("q3_level_ratios")
    level_ratios = level_ratios[
        (level_ratios.outcome == "fatal")
        & (level_ratios.predictor == "crash_type")
        & (level_ratios.level == "run-off or overturn")
        & (level_ratios.against == "pedestrian struck")
    ].set_index("stratum")
    run_off_to_pedestrian_street = level_ratios.loc["street"]
    run_off_to_pedestrian = level_ratios.loc[ALL_ZONES]
    # The page's odds ratios fitted on urban streets alone, by whether their interval rests on a
    # few provinces.
    few_on_streets = _on_few(
        on_streets.loc[
            [("crash_type", "head-on collision"), ("weather", "rain"), ("surface", "wet")]
        ]
    )

    few_variants = variants[variants.variant == "street"]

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
    # How far from 1 the interval of any weather, road-surface or lighting term reaches, above it
    # or below it (1 / 0.5 counts as 2), and the lowest end of the three odds ratios of the lead.
    conditions = single[single.index.get_level_values("predictor").isin(CONDITION_PREDICTORS)]
    conditions_reach = float(pd.concat([conditions.or_high, 1 / conditions.or_low]).max())
    headline_low = min(float(row.or_low) for row in (head_on, pedestrian, conventional))
    reference_crash = str(features.PREDICTORS["crash_type"]["levels"][0])  # type: ignore[index]
    # The lowest and the highest odds ratio of the other single terms outside zone and road type.
    # No term is ranked against another: several lie as far from 1 as each other within chance.
    other_single = single.iloc[2:].sort_values("odds_ratio")
    lowest_single, highest_single = other_single.iloc[0], other_single.iloc[-1]

    # Illustrative crash profiles, with DGT's Spanish road-type name in English.
    profiles = read_table("q3_profiles")
    for spanish, english in PROFILE_TERMS.items():
        profiles["profile"] = profiles.profile.str.replace(spanish, english, regex=False)
    death = features.outcome_column("fatal")
    lowest = profiles.loc[profiles[death].idxmin()]
    highest = profiles.loc[profiles[death].idxmax()]
    # The profile whose fitted share with a death lies furthest from the recorded one.
    profile_gaps = (profiles[death] / profiles[f"recorded_{death}"]).map(math.log).abs()
    furthest = profiles.loc[profile_gaps.idxmax()]
    # The year the profiles are predicted in, which the notes name.
    profile_year = int(profiles.year.iloc[0])

    # Calibration on the held-out years, outcome by outcome: the mean and the top tenth, and the
    # widest gap between the observed and the fitted share in the other tenths.
    calibrated = {}
    for outcome, rows in calibrations.groupby("outcome"):
        rows = rows.sort_values("decile")
        rest = rows.iloc[:-1]
        calibrated[outcome] = SimpleNamespace(
            top=rows.iloc[-1],
            worst=rest.loc[rest.miss.abs().idxmax()],
            mean_miss=float(holdout.loc[outcome, "base_rate_test"])
            / float(holdout.loc[outcome, "mean_predicted"])
            - 1,
        )

    # Where the other missing-value levels' crashes are: one place's records when they hold more
    # than half, otherwise the regimes holding at least ``MIN_REGIME_PART`` of them.
    province_labels = codes.labels_for("COD_PROVINCIA")

    def whereabouts(row: pd.Series) -> str:
        parts = {key: float(row[f"share_in_{key}"]) for key in REGIME_COLUMNS}
        main = max(parts, key=parts.__getitem__)
        if float(row.main_province_year_share) > MAX_REGIME_SHARE:
            name = province_labels[str(row.main_province)]
            return (
                f"mostly in {name}'s records of {int(row.main_year)} "
                f"({_share_below_all(float(row.main_province_year_share))})"
            )
        if parts[main] > MAX_REGIME_SHARE:
            return f"mostly in {features.REGIME_RECORDS[main]} ({_share_below_all(parts[main])})"
        large = sorted(
            (key for key in parts if parts[key] >= MIN_REGIME_PART),
            key=parts.__getitem__,
            reverse=True,
        )
        if not large:
            return "spread over many provinces"
        return _join(
            [f"{_fmt_pct(parts[key], 0)} in {features.REGIME_RECORDS[key]}" for key in large]
        )

    missing_places = [
        f"{str(row.predictor_label).lower()} “{key[1]}” {whereabouts(row)}"
        for key, row in others.iterrows()
    ]

    # Outside Catalonia the crashes with a death leave the weather and the road surface
    # unrecorded less often than the others, mostly because of where they happen
    # (:func:`dgt_coding.zone_mix`).
    outcome_recording = read_table("dgt_audit_outcome_recording")
    national = outcome_recording[outcome_recording.region == "rest of Spain"]
    national = national.set_index(["field", "zone"])
    gaps = {
        field: {
            zone: national.loc[(column, zone)]
            for zone in ("all zones", "urban streets", "interurban roads")
        }
        for field, column in dgt_coding.OUTCOME_GAP_FIELDS.items()
    }
    zone_mixed = all(
        dgt_coding.zone_mix(outcome_recording, column)
        for column in dgt_coding.OUTCOME_GAP_FIELDS.values()
    )

    # The Catalan records outside Barcelona city give code 9 to a far larger share of their
    # crashes than the other records do: there it holds the falls.
    place_coding = read_table("dgt_audit_place_coding")
    in_catalonia = place_coding.place.isin(CATALAN_PLACES)
    rest_catalonia = place_coding[place_coding.place == CATALAN_PLACES[1]]
    code_9_catalonia = float(rest_catalonia.code_9.sum() / rest_catalonia.crashes.sum())
    code_9_elsewhere = float(
        place_coding[~in_catalonia].code_9.sum() / place_coding[~in_catalonia].crashes.sum()
    )
    # Madrid city's records give the urban-motorway zone in 2016-2018 and almost never after.
    madrid = place_coding[place_coding.place == "Madrid city"].set_index("year")
    madrid_zone_before = int(
        madrid.loc[madrid.index <= features.EARLY_REGIME_LAST_YEAR].zone_4.sum()
    )
    madrid_zone_after = int(madrid.loc[madrid.index > features.EARLY_REGIME_LAST_YEAR].zone_4.sum())
    # In the rest of the Catalan records "other crash type" leans the other way.
    catalan_places = compared_places[compared_places.catalan.astype(bool)]
    other_places = compared_places[~compared_places.catalan.astype(bool)]
    catalan_other = catalan_places[catalan_places.crash_type == other_type].ratio
    elsewhere_other = other_places[other_places.crash_type == other_type].ratio
    other_level_refit = sensitivity.loc[("crash_type", other_type)]

    # The refits without each regime: their sizes, and the terms of the regression for a death
    # that leave the full model's interval.
    regime_sizes = (
        refits.drop_duplicates("regime").set_index("regime").eval("n - n_without").astype(int)
    )
    catalan_outside = _leaves(refit_terms[refit_terms.regime == "catalonia"])
    # The zone that leaves it, whose own interval rests on few provinces.
    crossing_zone = fatal.loc[("zone", "urban crossing")]
    crossing_wide = _allowing_for_few(crossing_zone)
    madrid_zone = refit_terms.set_index(["regime", "predictor", "level"]).loc[
        ("madrid_city_2016_2018", "zone", "urban motorway or dual carriageway")
    ]
    madrid_zone_held = int(madrid_zone.crashes - madrid_zone.crashes_without)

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
        "neither it nor the levels that mark Barcelona city's crash type and the unread vehicle "
        "count have an interval, their crashes lying in too few provinces": bool(
            unread.or_low.isna().all()
            and city_unread.or_low.isna().all()
            and vehicles_unread.or_low.isna().all()
        ),
        "the regressions leave the vehicle count unread in the crashes with a pedestrian struck of "
        "the Catalan provinces' records of one year, and in no others": [
            key[0] for key in vehicle_keys
        ]
        == list(features.PEDESTRIAN_NOT_READ_FIELDS)
        and {str(code) for code in counted.province} == catalan_codes
        and counted.year.nunique() == 1
        and int(vehicles_not_read.crashes.iloc[0]) == int(counted.pedestrian_crashes.sum())
        and int(vehicles_not_read.crashes_catalonia.iloc[0])
        == int(vehicles_not_read.crashes.iloc[0]),
        "the regressions read every crash of the records but those with placeholders": int(
            numbers["n"]
        )
        + placeholders
        == all_crashes,
        "Barcelona city's records give 'other crash type' to a far smaller share of the crashes "
        "with a death or a hospital admission within 24 hours than of the others, as no other "
        "place's do": float(city_other.ratio) < 0.1
        and len(places_other) > 0
        and float(places_other.min()) > 3 * float(city_other.ratio),
        "and a rear-end or chain collision to a larger share, where every other place gives it to "
        "a smaller one": float(city_rear.ratio) > 1 and float(places_rear.max()) < 1,
        "the regressions leave crash type unread in Barcelona city's crashes and no others": [
            key[0] for key in city_keys
        ]
        == list(features.CITY_NOT_READ_FIELDS)
        and int(city_not_read.crashes.iloc[0]) == city_crashes
        and int(city_not_read.crashes_catalonia.iloc[0]) == city_crashes
        and len(city_unread) == 1,
        "the Catalan records never use the fall code": int(fall_coding.code_10.sum()) == 0,
        "in one year Barcelona city's records give that code mostly to the falls with a death or "
        "a hospital admission within 24 hours, and the code for other run-offs to the right to "
        "most other falls": len(city_falls_years) == 1
        and all(dgt_coding.city_checks(city_coding).values()),
        "their crashes with a death or a hospital admission within 24 hours coded 9 are the "
        "Catalan file's falls in every province and year both cover": len(falls_compared)
        == fall_coding.province.nunique() * len(falls_years)
        and bool(falls_compared.falls_match.astype(bool).all()),
        "the odds ratio of every recorded circumstance in the regression for a death stays inside "
        "its interval without the Basque Country, Madrid city's early records or Andalusia's, and "
        "the urban-motorway zone alone has none": set(other_terms.regime) == set(other_regimes)
        and _leaves(other_terms).empty
        and set(zip(without_interval.predictor, without_interval.level, strict=True))
        == {("zone", "urban motorway or dual carriageway")},
        "the missing-value levels that have an interval in the regression for a death stay inside "
        "it without each of those three, and of the others the weather 'not specified' without "
        "Madrid city's early records moves most": set(nuisance_assessed.regime)
        == set(other_regimes)
        and _leaves(nuisance_assessed).empty
        and (
            nuisance_unassessed.iloc[0].regime,
            nuisance_unassessed.iloc[0].predictor,
            nuisance_unassessed.iloc[0].level,
        )
        == ("madrid_city_2016_2018", "weather", features.NOT_SPECIFIED),
        "a missing-value level that one of those refits gives no odds ratio has crashes there, and "
        "is left out of the fit": bool(
            (
                nuisance_unassessed.crashes_without[nuisance_unassessed.odds_ratio_without.isna()]
                > 0
            ).all()
        ),
        "of those refits the urban-motorway zone without Madrid city moves most": (
            other_moves.iloc[0].regime,
            other_moves.iloc[0].predictor,
            other_moves.iloc[0].level,
        )
        == ("madrid_city_2016_2018", "zone", "urban motorway or dual carriageway"),
        "each Table 1 row with most of its crashes in one province has most of them in one "
        "regime the regressions are refitted without, and the text after the table names each "
        "such row": (
            province_cells <= held_cells
            and held_cells <= set(shown_cells)
            and set(held_rows.regime) <= set(features.REGIME_RECORDS)
        ),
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
        "again and the rest as other, which the regressions leave so": year_after is None
        or (
            int(year_after.street_coded_urban_street) > 0.99 * int(year_after.street_crashes)
            and int(year_after.street_coded_urban_street) + int(year_after.street_coded_other)
            == int(year_after.street_crashes)
            and int(year_after.recoded) == 0
        ),
        "the two largest odds ratios are a head-on collision and a pedestrian struck": set(
            zip(ranked.predictor.iloc[:2], ranked.level.iloc[:2], strict=True)
        )
        == {("crash_type", "head-on collision"), ("crash_type", "pedestrian struck")},
        "outside zone and road type the two strongest terms are the same two crash types": set(
            single.index[:2]
        )
        == {("crash_type", "head-on collision"), ("crash_type", "pedestrian struck")},
        "besides those two crash types, no single term outside zone and road type has an interval "
        "that reaches as far from 1 as the conventional interurban contrast's begins": bool(
            pd.concat([single.iloc[2:].or_high, 1 / single.iloc[2:].or_low])
            .lt(float(conventional.or_low))
            .all()
        ),
        "no other single term outside zone and road type comes close": bool(
            single.iloc[2:].odds_ratio.map(lambda v: abs(math.log(v))).max() < strongest_three / 2
        ),
        "the two crash types and the place in the lead go with a death far more strongly than any "
        "weather, road surface or light: the lowest end of their three intervals is more than "
        "twice the furthest from 1 that any of the others' reaches": set(
            conditions.index.get_level_values("predictor")
        )
        == set(CONDITION_PREDICTORS)
        and bool(conditions.or_low.notna().all())
        and headline_low > FAR_STRONGER * conditions_reach,
        "every interurban road type goes with higher odds than an urban street": bool(
            (interurban_locations.or_low > 1).all()
        )
        and len(interurban_locations) == 4,
        "a conventional road through a town goes with higher odds than an urban street": len(
            crossings
        )
        == 1
        and float(crossing.or_low) > 1,
        "read as recorded, the Catalan fields raise both contrasts by more than a tenth": float(
            recorded_conventional.odds_ratio
        )
        > 1.1 * float(conventional.odds_ratio)
        and float(recorded_crossing.odds_ratio) > 1.1 * float(crossing.odds_ratio),
        "the other specifications that keep the outcome out agree on the conventional interurban "
        "contrast": len(other_conventional) == len(specifications) - 2
        and bool(
            other_conventional.odds_ratio.between(conventional.or_low, conventional.or_high).all()
        ),
        "the last specification the notes' table shows reads the Catalan fields as recorded, and "
        "no other does": specifications[-1:]
        == location_fits[location_fits.catalan_fields_read.astype(bool)]
        .specification.drop_duplicates()
        .tolist()
        == ["as_recorded"],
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
        "most of the crashes the urban crossing's row rests on are Catalan": len(crossing_row) == 1
        and catalan_crossing_share > 0.5,
        "the locations without an interval, in either regression, are those whose crashes with "
        "the outcome come from fewer provinces than one needs, or rest on fewer effective degrees "
        "of freedom": bool(
            all_locations.or_low.isna()
            .eq(
                ~all_locations.is_reference.astype(bool)
                & (
                    (all_locations.provinces_with_events < models.MIN_EVENT_PROVINCES)
                    | (all_locations.effective_df < models.MIN_EFFECTIVE_DF)
                )
            )
            .all()
        ),
        "in the regression for a death the first of the two rules alone takes them": bool(
            (thin.provinces_with_events < models.MIN_EVENT_PROVINCES).all()
        ),
        "of the odds ratios the page gives for urban streets alone, a few provinces carry much of "
        "rain's and a wet surface's, and not a head-on collision's, those of a run-off and a "
        "pedestrian struck with one vehicle or the ratio of the last two": list(
            few_on_streets.index
        )
        == [("weather", "rain"), ("surface", "wet")]
        and float(run_off_to_pedestrian_street.effective_df) >= FEW_EFFECTIVE_DF
        and bool((one_vehicle.effective_df >= FEW_EFFECTIVE_DF).all()),
        "most crashes in which a pedestrian was struck and most run-offs have one vehicle, and "
        "hardly any side or front-side collision does": bool(
            (one_vehicle.share_one_vehicle > 0.5).all()
            and (one_vehicle.share_one_vehicle_against < 0.05).all()
        ),
        "with one vehicle each of the two goes with a death more strongly than a side or "
        "front-side collision of two, over all zones and on urban streets alone": bool(
            (one_vehicle.or_low > 1).all()
        ),
        "with one vehicle the two crash types' odds ratios rest on the terms of the same fits": all(
            abs(float(one.odds_ratio_same_vehicles) / float(term.odds_ratio) - 1) < 1e-5
            for one, term in (
                (pedestrian_one, fatal.loc[("crash_type", "pedestrian struck")]),
                (run_off_one, fatal.loc[("crash_type", "run-off or overturn")]),
                (pedestrian_one_street, pedestrian_street),
                (run_off_one_street, run_off_street),
            )
        ),
        "of the model variants, a few provinces carry every estimate on urban streets alone and "
        "none of the others": bool(
            (variants.effective_df < FEW_EFFECTIVE_DF).eq(variants.variant == "street").all()
        )
        and bool(few_variants.or_low.notna().all()),
        "of the intervals under each specification, a few provinces carry the urban crossing's in "
        "the first rows of the table and in no other, and no conventional interurban road's": 1
        < len(few_crossings)
        < len(specifications)
        and few_crossings.specification.tolist() == specifications[: len(few_crossings)]
        and _on_few(place(location_fits, "interurban road", "conventional")).empty,
        "the locations whose two readings lie apart do so with intervals that allow for a few "
        "provinces too": all(
            outside(own, total) or outside(total, own)
            for (_, own), (_, total) in zip(
                apart.iterrows(), _as_sums(apart).iterrows(), strict=True
            )
        ),
        "allowing for that, each of them but rain's, whose interval includes 1 as it is, and each "
        "Table 1 row that rests on a few provinces, stays on its side of 1": all(
            (_allowing_for_few(row)[0] > 1) == (float(row.odds_ratio) > 1)
            and (_allowing_for_few(row)[1] > 1) == (float(row.odds_ratio) > 1)
            for rows in (few_on_streets.drop(index=[("weather", "rain")]), few_locations)
            for _, row in rows.iterrows()
        ),
        "the rows the page quotes, the four interurban road types and the conventional road "
        "through a town, have crashes with a death in enough provinces for their clustered "
        "intervals": not set(zip(thin.zone, thin.road, strict=True))
        & set(
            zip(
                [*interurban_locations.zone, *crossings.zone],
                [*interurban_locations.road, *crossings.road],
                strict=True,
            )
        ),
        "each Table 1 row is read from its own level of zone and road type as one factor, not "
        "added up from the two terms, and odds_ratio_terms is that sum": added_up.empty
        and sums_match
        and not shown_locations.empty,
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
        "the ratios of a run-off's odds ratio to a pedestrian struck's are those of the full model "
        "and of the street fit": all(
            abs(float(row.odds_ratio_level) - float(level.odds_ratio)) < 1e-6
            and abs(float(row.odds_ratio_against) - float(against.odds_ratio)) < 1e-6
            for row, level, against in (
                (
                    run_off_to_pedestrian,
                    fatal.loc[("crash_type", "run-off or overturn")],
                    fatal.loc[("crash_type", "pedestrian struck")],
                ),
                (run_off_to_pedestrian_street, run_off_street, pedestrian_street),
            )
        ),
        "on urban streets alone a run-off goes with a death more strongly than a pedestrian "
        "struck, by a ratio whose interval lies above 1": float(
            run_off_to_pedestrian_street.ratio_low
        )
        > 1,
        "over all zones a pedestrian struck goes with a death more strongly than a run-off, by a "
        "ratio whose interval lies below 1": float(run_off_to_pedestrian.ratio_high) < 1,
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
        "the interval for rain lies below 1 in every variant that has it but the one fitted on "
        "urban streets alone, where it includes 1": [
            str(variant)
            for variant, row in adverse.xs("rain", level="level").iterrows()
            if not float(row.or_high) < 1
        ]
        == ["street"]
        and float(adverse.loc[("street", "rain"), "or_low"]) < 1,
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
        "and the page sets it over every year beside its own period's: the fit from the break "
        "covers the later of the two periods the page quotes, where the corrected flag gives the "
        "same odds ratio": _span(treatments.loc["as published"]) == f"{first_year}–{last_year}"
        and _span(from_break.loc["as published"]) == _span(junction_from)
        and abs(float(from_break.loc["flip", "odds_ratio"]) / float(junction_from.odds_ratio) - 1)
        < 1e-5,
        "the other missing levels are all outside Catalonia": bool(
            (others.crashes_catalonia == 0).all()
        ),
        "outside Catalonia the cells whose records fill a field in according to the outcome, with "
        "enough crashes, are each one named city's urban streets in one year": not flagged.empty
        and bool((flagged.zone == "street").all())
        and bool(flagged.city.fillna("").ne("").all())
        and int(flagged.province.astype(str).isin(features.CATALAN_PROVINCES).sum()) == 0
        and len(cells) == len(flagged.drop_duplicates(["province", "municipality", "year"]))
        and int(cells.groupby("city").year.nunique().max()) <= 2,
        "each passes the recording rule with the stated minimum sizes, and leaves the field "
        "unrecorded less often among the crashes with a death or a hospital admission within 24 "
        "hours": bool(flagged.outcome_dependent.astype(bool).all())
        and bool((flagged.severe_crashes >= features.MIN_CELL_SEVERE).all())
        and bool((flagged.unrecorded >= features.MIN_CELL_UNRECORDED).all())
        and bool((flagged.ratio_severe_to_other < 1).all()),
        "and each gap is too large to be chance: the Fisher exact test, recomputed from the "
        "cell's counts and corrected by Holm's method for every field of every cell with as many "
        "crashes, gives a p-value below the stated level": bool(
            passes_test.loc[flagged.index].all()
        )
        and bool(((city_year_rows.p_value - cell_p).abs() <= 1e-5 * cell_p + 1e-300).all())
        and bool(
            (
                ((city_year_rows.p_holm - cell_holm).abs() <= 1e-5 * cell_holm + 1e-300)
                | (city_year_rows.p_holm.isna() & cell_holm.isna())
            ).all()
        ),
        "and no other cell outside Catalonia passes the rule and the corrected test with as many "
        "crashes unrecorded": int((passes_factor & passes_test).sum()) == len(flagged)
        and set(flagged.index) <= set(city_year_rows.index[passes_factor]),
        "the regressions leave unread exactly those cells' fields, every crash of each cell": sorted(
            cell_fields
        )
        == sorted(field for field, count in cell_crashes.items() if count)
        and all(
            int(cell_levels.loc[(field, features.NOT_READ_CITY_YEAR)].crashes)
            == cell_crashes[field]
            and int(cell_levels.loc[(field, features.NOT_READ_CITY_YEAR)].crashes_catalonia) == 0
            for field in cell_fields
        ),
        "read as recorded there, no recorded circumstance moves by as much as the stated share, in "
        "either regression": set(recorded_terms.outcome) == set(features.OUTCOMES)
        and bool(recorded_terms.odds_ratio_as_recorded.notna().all())
        and cell_move < CELL_MOVE,
        "read as recorded, the lighting's and the road surface's 'not specified' are levels of the "
        "regressions without an interval, and left unread too few crashes remain for either": {
            (predictor, level) for predictor, _, level in gone_levels.index
        }
        == {("lighting", features.NOT_SPECIFIED), ("surface", features.NOT_SPECIFIED)}
        and set(gone_levels.columns) == set(features.OUTCOMES)
        and bool(recorded_levels.or_low_as_recorded.isna().all()),
        "outside Catalonia the crashes with a death leave the weather and the road surface "
        "unrecorded less often than the others, by the recording rule's factor": all(
            bool(gaps[field]["all zones"].outcome_dependent)
            and float(gaps[field]["all zones"].ratio_fatal_to_not_fatal) < 1
            for field in gaps
        ),
        "within each zone that gap is less than half as wide or both shares are small, and "
        "interurban crashes, where deaths are more common, leave the field unrecorded less often "
        "than street crashes": zone_mixed,
        "the Catalan records outside Barcelona city give code 9 to several times the share of "
        "crashes the other records do": set(CATALAN_PLACES) <= set(place_coding.place)
        and code_9_catalonia > 5 * code_9_elsewhere,
        "Madrid city's records give the urban-motorway zone in their early years and almost never "
        "after, and hold most of its crashes": madrid_zone_after < 0.01 * madrid_zone_before
        and madrid_zone_held == madrid_zone_before
        and madrid_zone_held / float(madrid_zone.crashes) > MAX_REGIME_SHARE,
        "in the rest of the Catalan records 'other crash type' goes with the outcome, beyond any "
        "place outside Catalonia": len(catalan_other) > 0
        and float(catalan_other.min()) > 1
        and float(catalan_other.max()) > float(elsewhere_other.max()),
        "every zone and road type contrast is estimated without each regime outside Catalonia": (
            set(all_regime_locations.outcome) == set(features.OUTCOMES)
            and bool(
                all_regime_locations[all_regime_locations.regime.isin(other_regimes)]
                .odds_ratio_without.notna()
                .all()
            )
        ),
        "without Catalonia no refit leaves its interval but the urban-crossing zone's, which lies "
        "above it and inside the one that allows for the few provinces it rests on": list(
            zip(catalan_outside.predictor, catalan_outside.level, strict=True)
        )
        == [("zone", "urban crossing")]
        and float(crossing_zone.or_high)
        < float(catalan_outside.odds_ratio_without.iloc[0])
        < crossing_wide[1],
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
        "the largest move without Catalonia is the urban-crossing zone, most of whose crashes are "
        "Catalan": largest.index[0] == ("zone", "urban crossing")
        and 1 - float(largest.crashes_without.iloc[0]) / float(largest.crashes.iloc[0])
        > MAX_REGIME_SHARE,
        "the regression for a death ranks later years' crashes at an AUC of about 0.8": 0.75
        <= numbers["auc_fatal"]
        <= 0.85
        and numbers["auc_serious"] > 0.5,
        "overall and in the top tenth the fitted probabilities of both regressions are close to "
        "the observed shares": set(calibrated) == set(features.OUTCOMES)
        and all(
            abs(float(c.top.miss)) < CLOSE_CALIBRATION and abs(c.mean_miss) < CLOSE_CALIBRATION
            for c in calibrated.values()
        ),
        "tenth by tenth both regressions are less close, and every tenth's observed share is "
        "within half of its fitted share": bool((calibrations.miss.abs() < MAX_DECILE_MISS).all())
        and set(calibrations.outcome) == set(features.OUTCOMES)
        and all(
            abs(float(c.worst.miss)) > max(abs(float(c.top.miss)), abs(c.mean_miss))
            for c in calibrated.values()
        ),
        "the fitted probabilities improve little on the base rate by the Brier score": float(
            fatal_holdout.brier_skill
        )
        < 0.1
        and float(serious_holdout.brier_skill) < 0.1,
        "the missing-value levels rank a little on their own and add a little": 0.5
        < float(fatal_holdout.auc_missing_only)
        < float(fatal_holdout.auc_recorded_only)
        < float(fatal_holdout.auc),
        "the holdout is fitted on the years before the junction break and scores every year from "
        "it to the last": int(holdout.first_test_year.min()) == junction_break
        and int(holdout.last_train_year.max()) == junction_break - 1
        and int(holdout.last_test_year.max()) == last_year
        and list(models.HOLDOUT_YEARS) == list(range(junction_break, last_year + 1)),
        "the holdout is also scored with the city-years' fields read as recorded": bool(
            holdout.auc_city_years_read.notna().all()
        ),
        "the fitted share with a death of one crash profile lies far from the recorded one": float(
            profile_gaps.max()
        )
        > math.log(1.5),
        "the crash profiles are predicted in the last year of the records": set(profiles.year)
        == {last_year},
        "fitted on each period apart, the data cannot tell the two periods apart for the two "
        "crash types and the location the notes give": bool(
            (
                (period_headlines.ratio_to_before_low <= 1)
                & (period_headlines.ratio_to_before_high >= 1)
            ).all()
        )
        and set(period_spans) == set(models.PERIODS),
        "each location fitted on each period rests on its own crashes: no location row repeats "
        "a zone or road-type term of its fit": not period_terms_repeated
        and bool((period_rows.predictor == models.LOCATION).any())
        and models.OTHER_LOCATION not in set(period_rows.level),
    }
    failed = [claim for claim, holds in checks.items() if not holds]
    if failed:
        raise ValueError(f"severity page: the tables no longer support: {failed}")
    return SimpleNamespace(**locals())


def page_severity(captions: dict[str, str]) -> str:
    f = _facts()
    head_on, pedestrian, junction = f.head_on, f.pedestrian, f.junction
    shown_locations = f.shown_locations
    notes = f'<a href="data.html#{NOTES}">technical notes</a>'

    body = summary(
        f"In Spain's injury crashes of {f.first_year}–{f.last_year}, crash type and place went "
        "with a death within 30 days far more strongly than weather or light. Other recorded "
        "circumstances held equal, a pedestrian struck by one vehicle had "
        f"{float(f.pedestrian_one.odds_ratio):.2f} times the odds, a head-on collision "
        f"{float(head_on.odds_ratio):.2f} times (both against a {f.reference_crash} of two) and a "
        "conventional interurban road "
        f"{float(f.conventional.odds_ratio):.2f} times (against urban streets). Junctions "
        f"({float(junction.odds_ratio):.2f}, {_interval(junction)}) and wet roads "
        f"({float(f.wet_full_row.odds_ratio):.2f}, {_interval(f.wet_full_row)}) had lower odds, "
        "which says nothing about how often crashes happen. "
        '<a href="catalonia.html">Catalonia</a> (deaths within 24 hours) and '
        '<a href="barcelona.html">Barcelona</a> cover different sets of crashes.'
    )
    body += (
        '<p><a href="crash-explorer.html">Explore these records</a> by year, region, road type '
        "and crash type.</p>"
    )

    body += (
        f'<h2 id="{LOCATION_SECTION}">Crash type and location go most strongly with a death</h2>'
    )
    forest = f"Figure {figure_ref('s1_forest_fatal')}"
    body += (
        f"<p>Of the {_fmt_int(f.numbers['n'])} injury crashes in the national records of DGT, "
        f"Spain's traffic authority, for {f.first_year}–{f.last_year}"
        + (
            ""
            if not f.placeholders
            else (
                f" (all {_fmt_int(f.all_crashes)} but the {_fmt_int(f.placeholders)} recorded with "
                "placeholders for their circumstances)"
            )
        )
        + f", {_fmt_pct(f.numbers['fatal_share'])} had at least one death within 30 days.</p>"
        "<p>The odds of a death are the crashes with a death divided by the crashes without one. "
        "An odds ratio compares these odds between crashes with a circumstance and crashes at its "
        f"reference level (for the type of crash, a {f.reference_crash}), with the other recorded "
        "circumstances held equal; 1 means no difference. The range beside it is its 95% "
        "interval.</p>"
        "<p>Outside zone and road type, a pedestrian struck "
        f"({float(pedestrian.odds_ratio):.2f}, {_interval(pedestrian)}) and a head-on collision "
        f"({float(head_on.odds_ratio):.2f}, {_interval(head_on)}) stand far above every other "
        f"circumstance, from {_range_end(f.lowest_single)} to {_range_end(f.highest_single)} "
        f"({forest}).</p>"
        "<p>The number of vehicles is one of the circumstances held equal, and the type of crash "
        f"almost settles it: {_fmt_pct(f.pedestrian_one.share_one_vehicle, 0)} of the crashes in "
        "which a pedestrian was struck and "
        f"{_fmt_pct(f.run_off_one.share_one_vehicle, 0)} of the run-offs have one vehicle, "
        f"against {_fmt_pct(f.pedestrian_one.share_one_vehicle_against)} of the side or front-side "
        "collisions. Against a side or front-side collision of two vehicles, a pedestrian struck "
        f"by one has {_ci_of(f.pedestrian_one)} times the odds of a death and a run-off of one "
        f'{_ci_of(f.run_off_one)} (<a href="tables/q3_one_vehicle_types.csv">the two crash types '
        "with one vehicle</a>).</p>"
        "<p>These odds ratios are averages over every kind of place, weighted towards interurban "
        f"roads, which have {_fmt_pct(f.interurban_share, 0)} of the crashes with a death. "
        f"Fitted on urban streets alone, a head-on collision has {_ci_of(f.head_on_street)} "
        f"times the odds, against {_ci_of(f.head_on_interurban)} on interurban roads alone "
        '(<a href="tables/q3_zone_strata.csv">the zones fitted apart</a>).</p>'
        "<p>At the same number of vehicles, a pedestrian struck goes with a death more strongly "
        "than a run-off over all zones: the run-off's odds ratio is "
        f"{_ratio_ci(f.run_off_to_pedestrian)}. On urban streets alone the order reverses, and the "
        f"run-off's odds ratio is {_ratio_ci(f.run_off_to_pedestrian_street)} "
        '(<a href="tables/q3_level_ratios.csv">the two crash types against each other</a>). '
        "There, against a side or front-side collision of two vehicles, a run-off of one has "
        f"{_ci_of(f.run_off_one_street)} times the odds of a death and a pedestrian struck by one "
        f"{_ci_of(f.pedestrian_one_street)}.</p>"
    )
    body += figure(
        "s1_forest_fatal",
        "Odds ratios of a death for each recorded circumstance against its reference level, "
        f"with 95% intervals{_no_interval_clause(f)}. A pedestrian struck "
        f"({float(pedestrian.odds_ratio):.2f}) and a "
        f"head-on collision ({float(head_on.odds_ratio):.2f}) are furthest above 1; a wet "
        "surface and a junction are below 1.",
        captions,
    )
    interurban = f.interurban_locations
    body += (
        "<p>Against a crash on an urban street, a crash on any of the four interurban road types "
        f"had {float(interurban.odds_ratio.min()):.2f} to "
        f"{float(interurban.odds_ratio.max()):.2f} times the odds of a death, and one on a "
        "conventional road through a town (DGT's urban crossing) "
        f"{float(f.crossing.odds_ratio):.2f} times. Zone and road type describe one location "
        "between them, and the table below reads them as one: the regressions are refitted with a "
        "level for each combination in place of the two, every other circumstance as before, so "
        "that each row rests on that location's own crashes.</p>"
    )
    location_rows = pd.DataFrame(
        {
            "Zone": shown_locations.zone.str.capitalize(),
            "Road type": shown_locations.road.map(
                lambda v: PROFILE_TERMS.get(v.capitalize(), v.capitalize())
            ),
            "Crashes": shown_locations.crashes,
            "Odds ratio of a death (95% interval)": [
                _ci_if_any(float(row.odds_ratio), float(row.or_low), float(row.or_high))
                for _, row in shown_locations.iterrows()
            ],
        }
    )
    interval_notes = _few_note(f.few_locations) + _thin_note(f.thin)
    # The rows that rest mostly on one set of records, but for the conventional road through a
    # town, whose share and refit the next paragraph gives.
    quoted = f.held_rows.zone.eq("urban crossing") & f.held_rows.road.eq("conventional")
    held_rows = f.held_rows[~quoted]
    held_notes = "".join(
        _held_note(held_rows[held_rows.regime == key], features.REGIME_RECORDS[key])
        for key in REGIME_COLUMNS
        if key in set(held_rows.regime)
    )
    body += table(
        location_rows,
        "Odds ratio of a death by zone and road type together, against a crash on an urban "
        "street. Combinations with at least "
        f"{_fmt_int(features.MIN_LEVEL_CRASHES)} crashes; 95% intervals clustered by province."
        + interval_notes,
        {"Crashes": "int"},
    )
    # What the last road type holds, and the rows that rest mostly on one set of records, each with
    # its refit without them.
    body += (
        "<p>“Other road” holds service and slip roads, local tracks, enclosed areas, cycle paths "
        "and tracks, and roads recorded only as “other”."
        f"{held_notes}</p>"
    )
    # The fields the regressions leave unread, and what that does to the two locations the page
    # quotes; the evidence, the shares and every refit are in the technical notes.
    body += (
        "<p>In some records, how a field is filled in depends on whether someone died or was "
        "admitted to hospital. This holds for road alignment, road surface and lighting in the "
        "records of the four Catalan provinces, for the type of crash in those of Barcelona city, "
        f"and for some fields in the street records of {_count(f.cells.city.nunique())} other "
        f"cities. The regressions do not read those fields there ({notes}).</p>"
        f"<p>Fitted in {_count(len(f.other_conventional))} other ways that keep the outcome out of "
        "the predictors, a conventional interurban road has between "
        f"{float(f.other_conventional.odds_ratio.min()):.2f} and "
        f"{float(f.other_conventional.odds_ratio.max()):.2f} times the odds of an urban street. "
        "The odds ratio of a conventional road through a town depends on the Catalan crashes, "
        f"{_fmt_pct(f.catalan_crossing_share, 0)} of those it rests on: without them it is "
        f"{_ci_of(f.crossing_without)}.</p>"
    )

    as_published = f.treatments.loc["as published"]
    as_published_later = f.from_break.loc["as published"]
    body += (
        '<h2 id="wet-roads-and-junctions">Lower odds of a death on wet roads and at junctions</h2>'
    )
    body += (
        "<p>With the other recorded circumstances held equal, a wet surface had "
        f"{_ci_of(f.wet_full_row)} times the odds of a death and rain {_ci_of(f.rain_full_row)} "
        f"({forest}). The wet-surface interval lies below 1 in every model variant, including "
        f"interurban roads ({_ci_inline(f.adverse.loc[('interurban', 'wet')])}) and urban streets "
        f"({_ci_inline(f.adverse.loc[('street', 'wet')])}) fitted separately. The interval for rain "
        f"does so on interurban roads ({_ci_inline(f.adverse.loc[('interurban', 'rain')])}) and "
        f"includes 1 on urban streets ({_ci_inline(f.adverse.loc[('street', 'rain')])}). A few "
        "provinces carry much of the weight in the two estimates on urban streets, so their "
        f"intervals are probably {_too_narrow(f.few_on_streets.cr2_width_ratio)} too narrow. "
        "These odds ratios "
        "come from the records outside Catalonia, because the regressions do not read the road "
        "surface or the weather in the Catalan ones.</p>"
        "<p>Weather and road surface record much the same thing, so a regression that contains "
        "both divides one association between them. With weather left out a wet surface has "
        f"{f.wet_alone:.2f} times the odds, and with surface left out rain has "
        f"{f.rain_alone:.2f}.</p>"
        f"<p>A crash at a junction had {_ci_of(junction)} times the odds of a death, below 1 in "
        f"every variant. In {_join([str(y) for y in f.flipped_years])} DGT's records for the "
        "four Catalan provinces code the junction flag the wrong way round "
        '(<a href="data.html#coding-breaks">coding breaks</a>), so the analysis reads it the '
        f"other way round for these {_fmt_int(f.recoded)} crashes. Fitted on each period apart, "
        f"the odds ratio is {_ci_of(f.junction_before)} in {_span(f.junction_before)} and "
        f"{_ci_of(f.junction_from)} in {_span(f.junction_from)}. With the flag as published it "
        f"is {_ci_of(as_published)} over {_span(as_published)} and "
        f"{_ci_of(as_published_later)} in {_span(as_published_later)}.</p>"
    )

    body += (
        '<h2 id="what-the-records-show">The records show which crashes were deadlier, not how '
        "often crashes happen or why</h2>"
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
        'some fields their own way (<a href="sources.html">data sources and scope</a>). How the '
        f"regressions are specified and checked is set out in the {notes}.</p>"
    )
    body += downloads(
        [
            ("q3_model_coefficients", "all coefficients"),
            ("q3_location_contrasts", "zone and road type together"),
            ("q3_location_sensitivity", "zone and road type under other specifications"),
            ("q3_adverse_conditions", "wet surface, rain and junction under model variants"),
            ("q3_junction_coding", "the junction flag by year, as published and as read"),
            ("q3_junction_sensitivity", "the junction odds ratio under each reading of the flag"),
            ("q3_recording_regime", "where the unrecorded and unread fields are"),
            ("q3_city_year_recording", "unrecorded fields by city, year and outcome"),
            ("q3_regime_sensitivity", "every odds ratio with and without each recording regime"),
            ("q3_regime_locations", "zone and road type with and without each recording regime"),
            ("q3_holdout_summary", "scores on later years"),
        ],
        method=(f"data.html#{NOTES}", "how the regressions are fitted and checked"),
    )
    return render_page(
        "severity",
        "Crash circumstances and fatal outcomes in Spain",
        "Which circumstances recorded by the police go with a death once an injury crash has "
        f"happened, in DGT's national records for {f.first_year}–{f.last_year}: an analysis of "
        "associations, not a predictive model.",
        body,
    )


def _no_interval_clause(f: SimpleNamespace) -> str:
    """The clause that names the recorded circumstances of the chart whose odds ratio has no
    interval, or nothing: ' (none for the zone “urban motorway or dual carriageway”)'."""
    terms = f.strength[~f.strength.is_nuisance.astype(bool) & f.strength.or_low.isna()]
    if terms.empty:
        return ""
    return f" (none for {_join([_circumstance(row) for _, row in terms.iterrows()])})"


def _city_years_read(f: SimpleNamespace) -> str:
    """The holdout's ranking with the fields left unread in some city-years read as recorded
    there (``auc_city_years_read``): what leaving them unread gives up."""
    pairs = [
        (_auc(row.auc), _auc(row.auc_city_years_read))
        for row in (f.fatal_holdout, f.serious_holdout)
    ]
    text = (
        "Read as recorded in the city-years where the regressions leave them unread (described "
        "below), those fields "
    )
    if all(model == read for model, read in pairs):
        return text + "leave both regressions' scores unchanged at two decimals."
    return (
        text + f"give the regression for a death {pairs[0][1]} and the one for a death or a "
        f"hospitalisation {pairs[1][1]}."
    )


def _location_reading(f: SimpleNamespace) -> str:
    """How the page's table reads zone and road type, one factor in place of their two terms, and
    the rows of the regression for a death whose own odds ratio and the sum of the two terms of
    the model lie outside each other's interval (``apart``)."""
    text = (
        "<p>Zone and road type describe one location between them. The page's "
        f'<a href="severity.html#{LOCATION_SECTION}">table of zone and road type together</a> '
        "reads each location from the regressions refitted with the two as one factor, a level for "
        f"each combination with at least {_fmt_int(features.MIN_LEVEL_CRASHES)} crashes in place "
        "of their two terms (the rarer combinations pooled in one level, fitted but not shown), "
        "every other circumstance as before, so that each location rests on its own crashes. The "
        "sum of a zone term and a road-type term of the model rests partly on the crashes of "
        "every other location with the same zone or the same road type"
    )
    link = '(<a href="tables/q3_location_contrasts.csv">zone and road type together</a>)'
    if f.apart.empty:
        text += "; for a death, each of the two readings of every row"
    else:
        named = _join(
            [
                f"for {_location_name(own)} it gives {_ci_on_few(total)}, where the location's own "
                f"{_fmt_int(int(own.crashes))} crashes, {_count(int(own.events))} of them with a "
                f"death, give {_ci_on_few(own)}"
                for (_, own), (_, total) in zip(
                    f.apart.iterrows(), _as_sums(f.apart).iterrows(), strict=True
                )
            ]
        )
        text += (
            f", and for a death it does not describe every location: {named}. Each of the two "
            "readings of every other row"
        )
    text += " lies inside the other's interval where there is one"
    if not f.not_compared.empty:
        rows = _join([_location_name(row) for _, row in f.not_compared.iterrows()])
        text += f"; neither reading of {rows} has an interval"
    return f"{text} {link}.</p>"


def _period_note(f: SimpleNamespace) -> str:
    """The regression for a death fitted on the years before the junction break and on those from
    it: the page's two crash types and its conventional interurban location in each period (the
    location from the refits with zone and road type as one factor), and the changes beyond chance
    once every recorded circumstance and location compared is allowed for, or, with none, the one
    with the smallest p-value."""
    earlier, later = (f.period_spans[name] for name in models.PERIODS)

    def name(key: tuple[str, str]) -> str:
        predictor, level = key
        if predictor == models.LOCATION:
            return f"“{_level(level)}”"
        return f"the {str(features.PREDICTOR_LABELS[predictor]).lower()} “{_level(level)}”"

    pedestrian, head_on, place = (f.period_headlines.loc[key] for key in PERIOD_HEADLINES)
    before = {key: f.period_earlier.loc[key] for key in PERIOD_HEADLINES}
    values = [
        f"{float(before[key].odds_ratio):.2f} and {float(row.odds_ratio):.2f}"
        for key, row in zip(PERIOD_HEADLINES, (pedestrian, head_on, place), strict=True)
    ]
    ratios = [
        f"{float(row.ratio_to_before):.2f} ({float(row.ratio_to_before_low):.2f}–"
        f"{float(row.ratio_to_before_high):.2f})"
        for row in (pedestrian, head_on, place)
    ]
    # The locations most of whose crashes are in one set of records (``held_rows``).
    held = {
        (str(row.zone), str(row.road)): features.REGIME_RECORDS[str(row.regime)]
        for row in f.held_rows.itertuples()
    }

    def move(key: tuple[str, str], row: pd.Series) -> str:
        text = f"{name(key)}, from {float(f.period_earlier.loc[key].odds_ratio):.2f} to "
        text += f"{float(row.odds_ratio):.2f}"
        cell = tuple(str(key[1]).split(", ", 1)) if key[0] == models.LOCATION else None
        if cell in held:
            text += f", most of whose crashes are in {held[cell]}"
        return text

    moves = [move(key, row) for key, row in f.period_moves.iterrows()]
    count = len(f.moved)
    allowed = (
        f"Allowing for the {_fmt_int(count)} recorded circumstances and locations with an "
        "interval in both periods (Holm's method), "
    )
    if not moves:
        key, row = next(f.period_nearest.iterrows())
        raw = float(row.p_value_change)
        allowed += (
            "none changes between the periods beyond chance: the change with the smallest "
            f"p-value, {move(key, row)}, has p = {raw:.2g}, {float(row.p_holm):.2f} once corrected"
        )
    else:
        verb = "changes" if len(moves) == 1 else "change"
        allowed += f"{_count(len(moves))} {verb} between the periods beyond chance: {_join(moves)}"
    return (
        f"<p>Fitted on {earlier} and on {later} apart, each with every predictor, the regression "
        f"for a death gives a pedestrian struck an odds ratio of {values[0]} and a head-on "
        f"collision {values[1]}. Refitted with zone and road type as one factor, so that each "
        "location rests on its own crashes rather than on a zone term and a road-type term that "
        "can trade places between the fits, it gives a crash on a conventional interurban road, "
        f"against one on an urban street, {values[2]}. The later odds ratio is {ratios[0]} times "
        f"the earlier for the pedestrian struck, {ratios[1]} for the head-on collision and "
        f"{ratios[2]} for the conventional interurban road, with 95% intervals from the two "
        "fits' covariances clustered by province and the covariance between them: the data "
        f"cannot tell the two periods apart for any of the three. {allowed} "
        '(<a href="tables/q3_period_refits.csv">every odds ratio fitted on each period</a>).</p>'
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
    calibration = '<a href="tables/q3_calibration.csv">calibration by tenth</a>'
    death_worst = f.calibrated["fatal"].worst
    serious_worst = f.calibrated["serious"].worst
    death_shares = _shares_with_gap(float(death_worst.observed), float(death_worst.predicted))
    serious_shares = _shares_with_gap(float(serious_worst.observed), float(serious_worst.predicted))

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
        "kept as a level of its own, so no crash is dropped for one"
        + (
            ""
            if not f.placeholders
            else (
                f", except the {_fmt_int(f.placeholders)} records of "
                f"{_join(f.placeholder_years)} whose circumstances are placeholders"
            )
        )
        + ". Levels with fewer than "
        f"{_fmt_int(features.MIN_LEVEL_CRASHES)} crashes are merged into their reference "
        "category. The intervals are 95% confidence intervals, with standard errors clustered "
        "by province. Such an interval is reliable only where many provinces contribute, so a "
        "level whose crashes with the outcome come from fewer than "
        f"{_count(models.MIN_EVENT_PROVINCES)} provinces has an odds ratio and no interval. Nor "
        "has one whose standard error rests on fewer than "
        f"{_count(models.MIN_EFFECTIVE_DF)} effective degrees of freedom, which number one fewer "
        "than the provinces when each weighs the same and fall the more a few of them carry "
        '(<a href="tables/q3_model_coefficients.csv">each level\'s, beside its odds ratio</a>).</p>'
    )
    body += _location_reading(f)

    lowest, highest, furthest, death = f.lowest, f.highest, f.furthest, f.death
    serious = features.outcome_column("serious")
    columns = {
        "profile": "Crash profile",
        death: "Death, fitted",
        f"recorded_{death}": "Death, recorded",
        serious: "Death or hospitalisation, fitted",
        f"recorded_{serious}": "Death or hospitalisation, recorded",
        "crashes": "Crashes recorded",
    }
    profiles = f.profiles[list(columns)].rename(columns=columns)
    body += (
        '<h3 id="severity-locations">Illustrative crash profiles</h3>'
        f"<p>Turned into probabilities for illustrative crashes in {f.profile_year}, with every "
        "circumstance not named at its reference level, the odds ratios give a fitted "
        f"probability of a death from {_fmt_pct(float(lowest[death]))} "
        f"({str(lowest.profile).lower()}) to {_fmt_pct(float(highest[death]))} "
        f"({str(highest.profile).lower()}). The profiles show the size of the odds ratios, not "
        "a forecast for any one crash. A regression gives a circumstance one odds ratio whatever "
        "the others are, so its probability for a combination can lie far from the recorded "
        f"share: of the {_fmt_int(int(furthest.crashes))} crashes recorded with the circumstances "
        f"of one profile ({str(furthest.profile).lower()}), "
        f"{_fmt_pct(float(furthest[f'recorded_{death}']))} had a death, against "
        f"{_fmt_pct(float(furthest[death]))} fitted. "
        f"In {f.recoded_year} DGT's records for the four Catalan "
        f"provinces code all {_fmt_int(f.streets_recoded)} of their crashes on urban streets as "
        f"road type 14, “other”, where in {f.recoded_year - 1} they coded every one "
        f"({_fmt_int(int(f.year_before.street_crashes))}) as an urban street"
        + (
            ""
            if f.year_after is None
            else (
                f", and in {f.recoded_year + 1} again coded "
                f"{_fmt_int(int(f.year_after.street_coded_urban_street))} of "
                f"{_fmt_int(int(f.year_after.street_crashes))} so and the other "
                f"{_fmt_int(int(f.year_after.street_coded_other))} as 14"
            )
        )
        + f" ({coding}); the regressions read the crashes of {f.recoded_year} as urban streets"
        + (
            ""
            if f.year_after is None
            else f" and those {_fmt_int(int(f.year_after.street_coded_other))} as coded, on an "
            "“other road”"
        )
        + " "
        '(<a href="tables/q3_road_coding.csv">road type of street crashes by year</a>).</p>'
    )
    body += table(
        profiles,
        f"Fitted probability of each outcome for illustrative crash profiles in {f.profile_year}, "
        f"beside the share recorded in the crashes of {f.first_year}–{f.last_year} with the "
        "circumstances each names. In the fitted probabilities every other circumstance is at its "
        "reference level; the recorded crashes have any.",
        {name: "pct" for name in columns.values() if name.startswith("Death")}
        | {"Crashes recorded": "int"},
        data=("q3_profiles", "the fitted probabilities and the recorded shares of the profiles"),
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
        "death and for a death or hospitalisation. A variant that leaves a condition out has no "
        "row for it." + _few_streets_note(f.few_variants),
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
        f"<p>The check on later years holds out every year from {f.junction_break}, the first "
        "whose Catalan junction flag the analysis reads the other way round, so that the "
        "regressions it scores never see such a flag. "
        f"Fitted on {f.train_span} without a year term and applied to the crashes of "
        f"{f.test_span}, the regression for a death ranks crashes well: given one crash with "
        "the outcome and one without, it gives the crash with the outcome the higher "
        f"probability in {_auc(numbers['auc_fatal'])} of pairs (ROC-AUC; 0.5 is chance, 1 a "
        f"perfect ranking), and the regression for a death or a hospitalisation in "
        f"{_auc(numbers['auc_serious'])}. Overall and in the tenth of crashes with the highest "
        "fitted risk, the fitted probabilities of both regressions are close to the observed "
        "shares: for a death, a "
        f"mean of {_fmt_pct(float(fatal_holdout.mean_predicted))} against "
        f"{_fmt_pct(float(fatal_holdout.base_rate_test))} observed, and "
        f"{_fmt_pct(float(f.top_decile.predicted))} against "
        f"{_fmt_pct(float(f.top_decile.observed))} in that tenth. Tenth by tenth they are less "
        f"close ({calibration}), though every tenth's observed share is within half of its "
        "fitted share: the widest gap in the other tenths is in the "
        f"{TENTHS[int(death_worst.decile) - 1]} for a death, {death_shares[0]} "
        f"observed against {death_shares[1]} fitted "
        f"({_gap(float(death_worst.miss))}), and in the {TENTHS[int(serious_worst.decile) - 1]} "
        f"for a death or a hospitalisation, {serious_shares[0]} against "
        f"{serious_shares[1]} ({_gap(float(serious_worst.miss))}). Their "
        "Brier score (mean "
        "squared error) is only "
        f"{_fmt_pct(float(fatal_holdout.brier_skill))} lower than giving every crash the "
        f"training years' share ({_fmt_pct(float(serious_holdout.brier_skill))} for a death or "
        "a hospitalisation), because deaths are rare. The regressions are not used for "
        "prediction, as a matter of purpose: they describe associations.</p>"
        "<p>Refitted with every level that records a missing value or a field not read folded "
        "into its reference, the regression for a death scores "
        f"{_auc(fatal_holdout.auc_recorded_only)}, and those levels on their own "
        f"{_auc(fatal_holdout.auc_missing_only)}. {_city_years_read(f)}</p>"
        f"{_period_note(f)}"
    )

    moves = _join(
        [
            f"the {str(row.predictor_label).lower()} “{_level(key[1])}” "
            f"({float(row.odds_ratio):.2f} to {float(row.odds_ratio_without):.2f})"
            for key, row in f.biggest_moves.iterrows()
        ]
    )
    by_regime = f.refits.set_index(["regime", "predictor", "level"])
    early = f"{f.first_year}–{features.EARLY_REGIME_LAST_YEAR}"
    columns = {key: label.format(early=early) for key, label in REGIME_COLUMNS.items()}
    regime_rows = [
        {
            "Circumstance": label,
            "Full model (95% interval)": _ci_if_any(
                *without((predictor, level))[["odds_ratio", "or_low", "or_high"]].astype(float)
            ),
            **{
                column: f"{float(by_regime.loc[(key, predictor, level)].odds_ratio_without):.2f}"
                for key, column in columns.items()
            },
        }
        for predictor, level, label in REGIME_ROWS
    ]
    # The rows of that table whose refit leaves the full model's interval.
    shown_refits = by_regime[
        [
            (predictor, level) in {(p, v) for p, v, _ in REGIME_ROWS}
            for _, predictor, level in by_regime.index
        ]
    ]
    left = _leaves(shown_refits)
    labels = {(predictor, level): label for predictor, level, label in REGIME_ROWS}
    left_text = _join(
        [
            f"{labels[(predictor, level)].lower()} {columns[key][:1].lower()}{columns[key][1:]}"
            for key, predictor, level in left.index
        ]
    )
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
        f"Catalan provinces {filled} fields would, and some fields would in "
        f"{_count(len(f.cells))} city-years elsewhere, described below. In the Catalan records "
        "road alignment is “unknown” for "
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
        "regression for a death estimates one odds ratio for them, "
        f"{float(unread.odds_ratio):.2f}, reported under {str(unread.name[0])} without an "
        "interval; it marks the Catalan records, not an effect.</p>"
    )
    city_other, city_rear = f.city_other, f.city_rear
    body += (
        "<p>Barcelona city's records give the crash type according to the outcome. They give "
        f"“{f.other_type}” to {_fmt_int(int(city_other.severe))} of the city's "
        f"{_fmt_int(f.city_severe)} crashes with a death or a hospital admission within 24 hours "
        f"({_fmt_pct(float(city_other.severe_share))}) and to "
        f"{_fmt_pct(float(city_other.other_share))} of its other crashes: the first share is "
        f"{float(city_other.ratio):.2f} times the second, and in each of the "
        f"{_fmt_int(len(f.places_other))} other cities and provinces with at least "
        f"{_fmt_int(MIN_PLACE_SEVERE)} such crashes it is at least "
        f"{float(f.places_other.min()):.2f} times. A rear-end or chain collision goes to "
        f"{_fmt_pct(float(city_rear.severe_share))} of the first and "
        f"{_fmt_pct(float(city_rear.other_share))} of the second, where every other place gives "
        "it to a smaller share of the first "
        '(<a href="tables/q3_crash_type_recording.csv">crash type by place and outcome</a>). '
        "The regressions therefore read no crash type in the city's "
        f"{_fmt_int(f.city_crashes)} crashes, which take a level “not read” of their own: its "
        f"odds ratio in the regression for a death, {float(f.city_unread.iloc[0].odds_ratio):.2f} "
        "without an interval, marks the city's records, not an effect.</p>"
        "<p>In the rest of the Catalan records "
        f"“{f.other_type}” leans the other way from the city's, "
        f"{float(f.catalan_other.min()):.2f} to {float(f.catalan_other.max()):.2f} times as "
        "common among the crashes with a death or a hospital admission within 24 hours as among "
        f"the others, against {float(f.elsewhere_other.min()):.2f} to "
        f"{float(f.elsewhere_other.max()):.2f} in the cities and provinces outside Catalonia; "
        "the regressions read it there, and without Catalonia its odds ratio moves from "
        f"{float(f.other_level_refit.odds_ratio):.2f} to "
        f"{float(f.other_level_refit.odds_ratio_without):.2f}.</p>"
        "<p>The four Catalan provinces' records never use DGT's code for a fall, and give falls "
        "the code for an overturn on the carriageway, except Barcelona city's records of "
        f"{_join([str(year) for year in f.city_falls_years])}, which give the code for other "
        "run-offs to the right to most falls without a death or a hospital admission within 24 "
        'hours (<a href="#coding-breaks">coding breaks</a>): in every province and year from '
        f"{f.falls_years[0]} to {f.falls_years[-1]}, as many of their crashes with a death or a "
        "hospital admission within 24 hours carry that code as the Servei Català de Trànsit's "
        'file counts falls on the road (<a href="tables/dgt_audit_fall_coding.csv">falls by '
        "province and year</a>). The regressions read the code as a fall there, for "
        f"{_fmt_int(f.falls_read)} crashes outside Barcelona city. The code holds "
        f"{_fmt_pct(f.code_9_catalonia, 0)} of those records' crashes and "
        f"{_fmt_pct(f.code_9_elsewhere, 0)} of the other records', so the few true overturns in "
        "the Catalan records are read as falls too.</p>"
        f"<p>In {int(f.counted.year.iloc[0])} the four provinces' records count the pedestrians "
        f"struck among the vehicles ({coding}). The files do not say how many a crash struck, so "
        "the regressions leave the vehicle count unread in those "
        f"{_fmt_int(int(f.counted.pedestrian_crashes.sum()))} crashes, which take a level “not "
        "read” of their own in it.</p>"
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
        f"<p>Read as recorded instead, the {unread_count} fields left unread in the Catalan "
        "records raise the location contrasts: the "
        f"conventional interurban one from {float(f.conventional.odds_ratio):.2f} to "
        f"{float(f.recorded_conventional.odds_ratio):.2f} and the urban crossing's from "
        f"{float(f.crossing.odds_ratio):.2f} to {float(f.recorded_crossing.odds_ratio):.2f}. "
        f"The {_count(len(alternatives))} other ways of keeping the outcome out of the predictors "
        "in the table below agree with the model for the conventional interurban road "
        f"({float(alternatives.odds_ratio.min()):.2f} to "
        f"{float(alternatives.odds_ratio.max()):.2f}). For the urban crossing they agree too, "
        f"except the fit without the Catalan crashes, {float(f.crossing_without.odds_ratio):.2f}: "
        f"those are {_fmt_pct(f.catalan_crossing_share, 0)} of the crashes its row rests "
        "on.</p>"
    )
    body += table(
        pd.DataFrame(specification_rows),
        "Odds ratio of a death against a crash on an urban street under each specification of "
        "the regression, each refitted with zone and road type as one factor, with 95% intervals "
        "clustered by province; for the four interurban road types, the lowest and highest of "
        "their odds ratios. Only the last specification lets the outcome in."
        + _few_crossings_note(f.few_crossings),
    )
    weather_gap, surface_gap = f.gaps["weather"]["all zones"], f.gaps["surface"]["all zones"]
    weather_street = f.gaps["weather"]["urban streets"]
    surface_street = f.gaps["surface"]["urban streets"]
    body += (
        "<p>The other missing-value levels are all outside Catalonia: "
        f"{_join(f.missing_places)}. There too, the crashes with a death leave the weather "
        "unrecorded less often than the others "
        f"({_fmt_pct(float(weather_gap.unrecorded_share_fatal))} "
        f"against {_fmt_pct(float(weather_gap.unrecorded_share_not_fatal))}), and the road "
        f"surface ({_fmt_pct(float(surface_gap.unrecorded_share_fatal))} against "
        f"{_fmt_pct(float(surface_gap.unrecorded_share_not_fatal))}), mostly because deaths are "
        "more common on interurban roads, whose crashes are recorded more fully: on urban "
        f"streets alone the shares are {_fmt_pct(float(weather_street.unrecorded_share_fatal))} "
        f"and {_fmt_pct(float(weather_street.unrecorded_share_not_fatal))} for the weather and "
        f"{_fmt_pct(float(surface_street.unrecorded_share_fatal))} and "
        f"{_fmt_pct(float(surface_street.unrecorded_share_not_fatal))} for the surface "
        '(<a href="tables/dgt_audit_outcome_recording.csv">unrecorded shares by outcome</a>). '
        "The levels are fitted and reported but never read as an effect; folded into their "
        "reference levels, they move the conventional interurban contrast to "
        f"{float(alternatives.set_index('specification').loc['missing_folded', 'odds_ratio']):.2f}"
        ".</p>"
    )
    flagged, cells = f.flagged, f.cells
    gap = flagged.unrecorded_share_other - flagged.unrecorded_share_severe
    example = flagged.loc[gap.idxmax()]
    read_as_recorded = ", and ".join(
        f"the {str(label).lower()} “{level}” {'one' if i else 'has an odds ratio'} of "
        f"{_by_outcome(ratios)}"
        for i, ((_, label, level), ratios) in enumerate(f.gone_levels.iterrows())
    )
    gone = _join(
        [f"the {str(label).lower()}'s “{level}”" for _, label, level in f.gone_levels.index]
    )

    # The cells that pass the rule with as many crashes unrecorded but whose gap the test cannot
    # tell from chance: read as recorded, and named so that the list above is not read as all of
    # the cells the factor finds.
    def place(row: tuple) -> str:
        city = row.city
        return city if isinstance(city, str) and city else f"municipality {row.municipality}"

    def p_value(row: tuple) -> str:
        """A cell's p-value, and the corrected one where only the correction keeps it from the
        list: 'p = 0.10', 'p = 0.0016, 0.06 once corrected'."""
        raw = float(row.p_value)
        text = f"p = {raw:.2g}" if raw < 0.01 else f"p = {raw:.2f}"
        if raw < features.CELL_ALPHA:
            text += f", {float(row.p_holm):.2f} once corrected"
        return text

    untested = [
        f"{place(row)}'s {row.zone} crashes of {int(row.year)}, "
        f"whose {str(row.field_label).lower()} is unrecorded for "
        f"{_fmt_pct(float(row.unrecorded_share_other))} of those without such an outcome and "
        f"{_fmt_pct(float(row.unrecorded_share_severe))} of those with one ({p_value(row)})"
        for row in f.untested.itertuples()
    ]
    untested_text = (
        f" {_count(len(untested)).capitalize()} more "
        f"{'cell passes' if len(untested) == 1 else 'cells pass'} the rule with as many crashes "
        "unrecorded but not the corrected test, and "
        f"{'is' if len(untested) == 1 else 'are'} read as recorded: {_join(untested)}."
        if untested
        else ""
    )
    # The rule reads every year's records, so the cells of the held-out years are decided on those
    # years' outcomes too.
    first_test = int(f.holdout.first_test_year.min())
    held_out = cells[cells.year >= first_test]
    held_out_cells = _join(
        [
            f"{city}'s {'cell' if len(rows) == 1 else 'cells'} of "
            f"{_join([str(int(year)) for year in rows.year])}"
            for city, rows in held_out.groupby("city", sort=False)
        ]
    )
    held_out_text = (
        " The rule reads every year's records, the held-out years' included, so it decides "
        f"{held_out_cells} on the outcomes of the years the holdout scores ({f.test_span})."
        if not held_out.empty
        else ""
    )
    body += (
        "<p>Within one municipality, year and zone the place is held fixed. Applied there outside "
        "Catalonia, to the cells with at least "
        f"{_count(features.MIN_CELL_SEVERE)} crashes with a death or a hospital admission within "
        "24 hours, the same rule finds a field filled in according to the outcome, with at least "
        f"{_fmt_int(features.MIN_CELL_UNRECORDED)} crashes leaving it unrecorded and a gap too "
        "large to be chance (a Fisher exact test of the two shares, p below "
        f"{_fmt_pct(features.CELL_ALPHA, 0)} once corrected by Holm's method for the "
        f"{_fmt_int(f.cells_tested)} fields of cells with as many crashes, all those the rule "
        "could name, so that the chance that sampling alone names any of them is at most "
        f"{_fmt_pct(features.CELL_ALPHA, 0)}), in "
        f"{_count(len(cells))} city-years, each on the city's urban streets: "
        f"{features.city_years_in_text(f.city_year_rows)}. In each, the crashes with such an "
        "outcome leave the field unrecorded less often than the others, at "
        f"{float(flagged.ratio_severe_to_other.min()):.2f} to "
        f"{float(flagged.ratio_severe_to_other.max()):.2f} times their share; in "
        f"{example.city}'s street crashes of {int(example.year)}, the "
        f"{str(example.field_label).lower()} is unrecorded for "
        f"{_fmt_pct(float(example.unrecorded_share_other))} of those without such an outcome and "
        f"{_fmt_pct(float(example.unrecorded_share_severe))} of those with one "
        '(<a href="tables/q3_city_year_recording.csv">unrecorded shares by municipality, year and '
        f"zone</a>).{untested_text} The regressions leave the fields of the {_count(len(cells))} "
        "city-years unread there: every crash on that city's "
        f"streets that year, {_fmt_int(int(cells.crashes.sum()))} in all, takes a level "
        f"“{features.NOT_READ_CITY_YEAR}” of its own in the field, which marks those records and "
        f"is not an effect.{held_out_text}</p>"
        "<p>Read as recorded instead, those fields move no recorded circumstance's odds ratio, in "
        f"either regression, by as much as {_fmt_pct(CELL_MOVE, 0)} "
        '(<a href="tables/q3_city_year_sensitivity.csv">odds ratios with those fields read as '
        "recorded</a>). Their unrecorded crashes went into the missing-value levels: read as "
        f"recorded, {read_as_recorded}. These odds ratios have no interval. Left "
        f"unread, too few crashes remain at {gone} for levels of their own, and they are merged "
        "into the reference levels.</p>"
    )
    sizes = f.regime_sizes
    sets = _join(
        [
            f"{features.REGIME_RECORDS[key]} ({_fmt_int(int(sizes[key]))} crashes)"
            for key in REGIME_COLUMNS
        ]
    )
    madrid_zone = f.madrid_zone
    # The missing-value levels without each of the three sets outside Catalonia: those that have an
    # interval to be set against (the checks hold them inside it), and how many have none.
    assessed = f.nuisance_assessed.drop_duplicates(["predictor", "level"])
    assessed_names = [
        f"the {str(row.predictor_label).lower()} “{row.level}”" for row in assessed.itertuples()
    ]
    unassessed = f.nuisance_unassessed.groupby(["predictor", "level"], sort=False).ngroups
    furthest = f.nuisance_unassessed.iloc[0]
    nuisance_text = (
        "Of the levels for a missing value or a field not read, which the regression fits but "
        f"never reads as an effect, {_join(assessed_names)} "
        f"{'has' if len(assessed) == 1 else 'have'} an interval and "
        f"{'stays' if len(assessed) == 1 else 'stay'} inside it without each of the three. The "
        f"other {_count(unassessed)} have none to judge their moves by; the largest is that of "
        f"the {str(furthest.predictor_label).lower()} “{furthest.level}”, from "
        f"{float(furthest.odds_ratio):.2f} to {float(furthest.odds_ratio_without):.2f} without "
        f"{features.REGIME_RECORDS[furthest.regime]}. "
    )
    # A level that a refit leaves out has no move at all there.
    without_ratio = f.nuisance_unassessed[f.nuisance_unassessed.odds_ratio_without.isna()]
    for key, rows in without_ratio.groupby("regime", sort=False):
        names = [
            f"the {str(row.predictor_label).lower()} “{row.level}”" for row in rows.itertuples()
        ]
        nuisance_text += (
            f"The refit without {features.REGIME_RECORDS[key]} leaves out {_join(names)}, which "
            f"{'has' if len(rows) == 1 else 'have'} no odds ratio there. "
        )
    location_moves, no_interval = f.location_moves, f.locations_unassessed
    outcome_names = {"fatal": "a death", "serious": "a death or a hospitalisation"}

    def location_move(row: pd.Series) -> str:
        """A contrast refitted without a set of records: '“a, b” for a death, from 1 to 2 without
        X's records'."""
        return (
            f"{_location_name(row)} for {outcome_names[row.outcome]}, from "
            f"{float(row.odds_ratio):.2f} to {float(row.odds_ratio_without):.2f} without "
            f"{features.REGIME_RECORDS[row.regime]}"
        )

    location_text = "Every contrast of zone and road type with an interval, in either regression, "
    if location_moves.empty:
        location_text += "also stays inside it without each of the three"
    else:
        moved = _join([location_move(row) for _, row in location_moves.iterrows()])
        location_text += f"also stays inside it without each of the three except {moved}"
    if not no_interval.empty:
        location_text += (
            "; of those without one, the largest move is that of "
            f"{location_move(no_interval.iloc[0])}"
        )
    body += (
        "<p>The regressions were also refitted without each set of records that codes some "
        f"fields its own way ({coding}): {sets}. Without Catalonia the full model's odds ratio "
        f"lies inside the interval of the refit for {f.full_inside} of the "
        f"{len(f.kept_with_interval)} terms of the regression for a death that have one. The "
        f"largest moves are {moves}. The first is the zone whose crashes are mostly Catalan: "
        f"without them its odds ratio lies just above the full model's interval, "
        f"{_interval(f.crossing_zone)}, and inside the one that allows for the few provinces "
        f"behind it, {f.crossing_wide[0]:.2f}–{f.crossing_wide[1]:.2f}. "
        "Without Catalonia the wet-surface odds ratio is "
        f"{float(without(('surface', 'wet')).odds_ratio_without):.2f} and the junction odds "
        f"ratio {float(without(('junction', 'at a junction')).odds_ratio_without):.2f}, both "
        "still below 1.</p>"
        "<p>Without each of the other three sets the regression for a death keeps each recorded "
        "circumstance's odds ratio inside the full model's interval, where there is one. The "
        "urban-motorway zone has none, and moves most, from "
        f"{float(madrid_zone.odds_ratio):.2f} to {float(madrid_zone.odds_ratio_without):.2f} "
        f"without Madrid city's records, which hold {_fmt_int(f.madrid_zone_held)} of its "
        f"{_fmt_int(int(madrid_zone.crashes))} crashes. {nuisance_text}{location_text} "
        '(<a href="tables/q3_regime_locations.csv">zone and road type with and without each '
        "set</a>).</p>"
    )
    body += table(
        pd.DataFrame(regime_rows),
        "Odds ratios for a death in the full model and refitted without each set of records. "
        "The full model's with 95% intervals clustered by province; the refits' intervals are in "
        "the downloadable table. Where the full model has an interval, every refit lies inside it"
        + (
            f" except {left_text}, which lies just above it and inside the one that allows for the "
            "few provinces behind it."
            if left_text
            else "."
        ),
    )
    return body
