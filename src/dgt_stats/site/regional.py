"""The regional crash-record pages: Catalonia's serious and fatal crashes and Barcelona's crash
and person records. Each page states its results with the qualification they need; the full
tables, the checks on each file and the detail behind the results are technical notes on the
methodology page (``technical_notes``)."""

from __future__ import annotations

import calendar
import math
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from dgt_stats import severity_model
from dgt_stats.metrics import wilson
from dgt_stats.microdata.charts import ROAD_USER_LABELS
from dgt_stats.microdata.descriptive import POSTED_LIMIT, WHOLE_ROAD_SHARE
from dgt_stats.site.components import (
    ALL_PAGES,
    _fmt_dec,
    _fmt_int,
    _fmt_pct,
    _join,
    downloads,
    esc,
    figure,
    figure_ref,
    limitation,
    read_table,
    render_page,
    summary,
    table,
)
from dgt_stats.site.regional_common import (
    MIN_N,
    _check,
    _dimension,
    _year_label,
)

TITLES = dict(ALL_PAGES)
# The sections of the methodology page that hold each page's technical notes.
CAT_NOTES = "catalonia-method"
BCN_NOTES = "barcelona-method"
# The note on the Barcelona records against DGT's records of the city, within its section.
BCN_DGT_NOTES = "barcelona-dgt"

# How the Catalan breakdowns are named in tables, and the few category labels that read better
# in another form. Only labels are changed; every number comes from the result table.
CAT_DIMENSIONS = {
    "zone": "Zone",
    "lighting": "Lighting",
    "intersection": "Junction",
    "road type": "Road type",
    "unit type involved": "Involving",
    "crash subtype": "Crash type",
}

# The Catalan fields whose blanks depend on the outcome, by their human names. Fields that record
# whether a condition influenced the crash are named by the condition.
CAT_FIELDS = {
    "D_CARACT_ENTORN": "the surroundings",
    "D_CARRIL_ESPECIAL": "special lanes",
    "D_SENTITS_VIA": "the number of traffic directions",
    "D_TRACAT_ALTIMETRIC": "gradient",
}
CAT_INFLUENCES = {
    "D_INFLUIT_BOIRA": "fog",
    "D_INFLUIT_CARACT_ENTORN": "the surroundings",
    "D_INFLUIT_INTEN_VENT": "wind",
    "D_INFLUIT_VISIBILITAT": "visibility",
}

NUMBER_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")

# The Catalan file's lighting conditions as a sentence names the crashes under them.
LIGHTING_PHRASES = {
    "daylight, clear": "crashes in clear daylight",
    "daylight, overcast": "crashes in overcast daylight",
    "dawn or dusk": "crashes at dawn or dusk",
    "night, inadequate street lighting": "crashes under inadequate street lighting",
}

# The road types as the Catalan file records them, and the two sources of the table that compares
# the file's road types by year with DGT's coding of the same crashes.
CAT_MOTORWAY, CAT_DUAL, CAT_CONVENTIONAL = "Autopista", "Autovia", "Carretera convencional"
CAT_SOURCE, DGT_SOURCE = "Servei Català de Trànsit", "DGT"
# Above this share of their crashes in the years that code road types, the file codes those road
# types almost only in those years; below this share of a year's interurban crashes it codes them
# hardly at all in the others.
MOSTLY_CODED_YEARS = 0.8
HARDLY_CODED = 0.05
# The fatal shares at several posted limits differ "by no more than chance" when neither a test
# of equal shares nor a test for a trend with the limit finds a difference at this level, and one
# province's rate leads another's by no more than chance when a test of equal rates finds none.
CHANCE_P = 0.05

# Barcelona's three cause lists: causes attached to a driver's action, contributing factors, and
# causes attached to a pedestrian's.
BCN_CAUSE_KINDS = {
    " (driver)": "driver cause",
    " (mediate)": "contributing factor",
    " (pedestrian)": "pedestrian cause",
}
# Barcelona's crash types as a sentence names a group of crashes.
BCN_CRASH_TYPES = {
    "pedestrian struck": "crashes in which a pedestrian was struck",
    "head-on collision": "head-on collisions",
    "fall inside a vehicle": "falls inside a vehicle",
    "front-side collision": "front-side collisions",
    "fall (two-wheeler)": "falls from a two-wheeler",
    "side collision": "side collisions",
    "rear-end collision": "rear-end collisions",
    "collision with a fixed object": "collisions with a fixed object",
    "other": "other crashes",
}
# Two groups' shares are told apart when a two-sided test of their difference passes at this level.
APART = 0.05
# The Guàrdia Urbana's and DGT's monthly counts of crashes with a victim are read as close where
# they differ by at most this share of DGT's count; a month beyond it is named. The year's totals
# are close within the smaller share.
MONTH_GAP = 0.05
YEAR_GAP = 0.01


def _count_word(value: int) -> str:
    return NUMBER_WORDS[value] if 0 <= value < len(NUMBER_WORDS) else _fmt_int(value)


def _dash(text: str) -> str:
    """A range written with a hyphen in the tables ('10-30') shown with an en dash."""
    return str(text).replace("-", "–")


def _limit(row: pd.Series) -> str:
    """A posted speed limit or band of limits as the page names it: '60 km/h', '60–70 km/h'."""
    return _dash(row.level.replace("posted ", ""))


def _interval(low: float, high: float) -> str:
    """A 95% interval of two shares, with an en dash and the per cent sign written once."""
    return f"{_fmt_pct(low).removesuffix('%')}–{_fmt_pct(high)}"


def _ratio_interval(row: pd.Series) -> str:
    """The 95% interval of a ratio of two shares, with an en dash: '1.16–1.72'."""
    return f"{_fmt_dec(row.ratio_low, 2)}–{_fmt_dec(row.ratio_high, 2)}"


def _field_phrase(column: str) -> str:
    """One Catalan field named in words, as the subject of a sentence."""
    if column in CAT_INFLUENCES:
        return f"field recording the influence of {CAT_INFLUENCES[column]}"
    if column in CAT_FIELDS:
        return f"field for {CAT_FIELDS[column]}"
    raise ValueError(f"catalonia page: no human name for the field {column}")


def _blank_label(level: object) -> str:
    if pd.isna(level):
        return "blank"
    if str(level).strip().lower() == "sense especificar":
        return "marked “not specified”"
    raise ValueError(f"catalonia page: no human name for the recorded level {level!r}")


def _period(dataset: str) -> str:
    """The span of years in a Catalan table's dataset label, written with an en dash."""
    return re.search(r"\d{4}-\d{4}", dataset).group(0).replace("-", "–")


def _limit_tests(rows: pd.DataFrame) -> SimpleNamespace:
    """Two tests on the fatal shares at several posted limits (rows with ``n``, ``events`` and
    ``limit``): a chi-square test that the shares are equal, and a Cochran-Armitage test for a
    linear trend in the share with the limit."""
    n, events = rows.n.to_numpy(float), rows.events.to_numpy(float)
    chi2, p_equal, df, _ = stats.chi2_contingency(
        np.column_stack([events, n - events]), correction=False
    )
    limit = rows.limit.to_numpy(float)
    pooled = events.sum() / n.sum()
    score = (limit * (events - n * pooled)).sum()
    variance = pooled * (1 - pooled) * ((n * limit**2).sum() - (n * limit).sum() ** 2 / n.sum())
    p_trend = 2 * stats.norm.sf(abs(score) / np.sqrt(variance))
    return SimpleNamespace(chi2=float(chi2), df=int(df), p_equal=float(p_equal), p_trend=p_trend)


def _rate_test(first: pd.Series, second: pd.Series) -> float:
    """The two-sided p-value of the exact test that two provinces have the same rate per resident:
    given the crashes of both, the first's are binomial with its part of their residents."""
    counts = int(first.crashes_fatal_or_serious), int(second.crashes_fatal_or_serious)
    part = float(first.population / (first.population + second.population))
    return float(stats.binomtest(counts[0], sum(counts), part).pvalue)


def _share_difference(
    first: pd.Series, second: pd.Series, fatal: str
) -> tuple[float, float, float]:
    """The difference between two groups' fatal shares in ``cat_dgt_late_deaths``, whose fatal
    crashes are in the column ``fatal``, each over its crashes with a death or serious injury
    within 24 hours, with Newcombe's 95% interval (from the two Wilson intervals): (difference,
    low, high)."""
    shares, bounds = [], []
    for row in (first, second):
        n, events = int(row.crashes_fatal_or_serious_24h), int(row[fatal])
        shares.append(events / n)
        bounds.append(wilson(events, n))
    (p1, p2), ((low1, high1), (low2, high2)) = shares, bounds
    difference = p1 - p2
    return (
        difference,
        difference - ((p1 - low1) ** 2 + (high2 - p2) ** 2) ** 0.5,
        difference + ((high1 - p1) ** 2 + (p2 - low2) ** 2) ** 0.5,
    )


def _road_type_facts(shares: pd.DataFrame) -> SimpleNamespace:
    """The road-type coding break and the comparisons that stand despite it: the file's road
    types within the years that code them, and DGT's coding of the same crashes."""
    by_year = read_table("cat_road_type_by_year")
    by_road = read_table("cat_road_type_by_road")
    recorded = shares[shares.dimension == "road type"]
    roads = _dimension(shares, "road type")
    coded_period = _period(str(recorded.dataset.iloc[0]))
    file_rows = by_year[by_year.source == CAT_SOURCE]
    dgt_rows = by_year[by_year.source == DGT_SOURCE]
    coded_years = sorted(int(y) for y in file_rows[file_rows.file_codes_motorways].year.unique())
    first_coded, last_coded = coded_years[0], coded_years[-1]
    _check(
        coded_years == list(range(first_coded, last_coded + 1))
        and coded_period == f"{first_coded}–{last_coded}"
        and int(recorded.n.sum()) == int(file_rows[file_rows.file_codes_motorways].crashes.sum()),
        "catalonia",
        "road types are compared over one run of years, those in which the file codes "
        "motorways and dual carriageways",
    )
    by_type = file_rows.groupby(["road_type", "file_codes_motorways"]).crashes.sum().unstack()
    motorways, duals = by_type.loc[CAT_MOTORWAY], by_type.loc[CAT_DUAL]
    high = file_rows[file_rows.road_type.isin([CAT_MOTORWAY, CAT_DUAL])]
    interurban = read_table("cat_frequency")
    interurban = interurban[interurban.zone == "interurban road"].groupby("year").crashes.sum()
    high_share = high.groupby("year").crashes.sum().reindex(interurban.index, fill_value=0)
    high_share = high_share / interurban
    _check(
        all(float(t[True]) > MOSTLY_CODED_YEARS * float(t.sum()) for t in (motorways, duals))
        and float(high_share.drop(index=coded_years).max()) < HARDLY_CODED,
        "catalonia",
        "the file codes motorways and dual carriageways almost only in a few years, and hardly "
        "at all in the others",
    )
    # The motorway the file codes as one in all its crashes of those years, with the most crashes
    # in the other years.
    whole = by_road[
        (by_road.coded_as == "motorway")
        & (by_road.motorway_coded_years == by_road.crashes_coded_years)
    ]
    example = whole.sort_values("crashes_other_years").iloc[-1]
    _check(
        example.conventional_other_years > 0.9 * example.crashes_other_years,
        "catalonia",
        "in the other years the file codes nearly every crash on that motorway as on a "
        "conventional road",
    )
    switched = int(by_road.conventional_other_years.sum())
    other_years = int(by_road.crashes_other_years.sum())
    _check(
        switched > 0.9 * other_years,
        "catalonia",
        "on the roads coded as motorways or dual carriageways along their length, nearly every "
        "crash of the other years is coded as on a conventional road",
    )
    overlap_years = sorted(set(dgt_rows.year))
    file_high = high[high.year.isin(overlap_years)].crashes.sum()
    dgt_high = dgt_rows[dgt_rows.label.isin(["motorway", "dual carriageway"])]
    yearly_dgt = dgt_high.groupby("year").crashes.sum()
    yearly_file = high.groupby("year").crashes.sum().reindex(overlap_years, fill_value=0)
    _check(
        bool((yearly_dgt.reindex(overlap_years) > 5 * yearly_file).all())
        and not set(overlap_years) & set(coded_years),
        "catalonia",
        "in every year both hold, DGT's records code several times as many of the same crashes "
        "as on motorways or dual carriageways as the file does",
    )
    conventional = roads.set_index("level").loc[CAT_CONVENTIONAL]
    top_road = roads.iloc[0]
    coded_fatal = int(recorded.events.sum())
    _check(
        0.4 < conventional.events / coded_fatal < 0.6,
        "catalonia",
        "about half of the fatal crashes of the years that code road types were on conventional "
        "roads",
    )
    # The highest share, on motorways, and the only road type a test tells it apart from.
    ranked = roads.set_index("level")
    street = roads.iloc[-1]
    _check(
        top_road.level == CAT_MOTORWAY
        and street.label == "urban street"
        and list(ranked.index.difference(_tied_with_first(ranked).index))
        == sorted([CAT_MOTORWAY, street.level]),
        "catalonia",
        "in those years motorways have the highest fatal share of any road type and urban "
        "streets the lowest, and a test tells the motorway share apart from the urban streets' "
        "alone",
    )
    dual = ranked.loc[CAT_DUAL]
    _check(
        _fisher(dual, conventional) >= APART,
        "catalonia",
        "in those years a test cannot tell the fatal shares on dual carriageways and on "
        "conventional roads apart",
    )
    # DGT's coding of the same crashes: each road type's fatal share against the conventional
    # roads', by the ratio pooled over the years and its interval widened for the scatter between
    # them. The crashes DGT codes only as on "other" roads, most of them in one year, are left out,
    # and counting them as on conventional roads changes neither reading.
    ratios = read_table("cat_dgt_road_type_ratios").set_index(["road_type", "reference"])
    dgt_motorway = ratios.loc[("motorway", "conventional road")]
    dgt_dual = ratios.loc[("dual carriageway", "conventional road")]
    dual_years = dgt_rows[dgt_rows.label == "dual carriageway"]
    dual_yearly = dual_years.fatal_crashes / dual_years.crashes
    _check(
        bool((ratios.loc["motorway"].ratio_low > 1).all()),
        "catalonia",
        "in DGT's coding of the same crashes, crashes on motorways were more often fatal than "
        "crashes on conventional roads, with or without the 'other' roads among these",
    )
    dual_ratios = ratios.loc["dual carriageway"]
    _check(
        bool(((dual_ratios.ratio_low <= 1) & (dual_ratios.ratio_high >= 1)).all())
        and float(dgt_dual.dispersion) > 1,
        "catalonia",
        "in DGT's coding, the fatal share on dual carriageways scatters between years, and "
        "allowing for that it cannot be told from the share on conventional roads, with or "
        "without the 'other' roads among these",
    )
    dgt_other = dgt_rows[dgt_rows.label == "other"].groupby("year").crashes.sum()
    other_year = int(dgt_other.idxmax())
    _check(
        int(dgt_other.max()) > int(dgt_other.sum()) / 2,
        "catalonia",
        "DGT's records code most of their 'other' roads' crashes in one year",
    )
    dgt_period = f"{overlap_years[0]}–{overlap_years[-1]}"
    return SimpleNamespace(
        roads=roads,
        coded_period=coded_period,
        coded_n=int(recorded.n.sum()),
        coded_fatal=coded_fatal,
        conventional=conventional,
        dual=dual,
        top_road=top_road,
        street=street,
        motorways=motorways,
        duals=duals,
        example=example,
        switched=switched,
        other_years=other_years,
        whole_roads=len(by_road),
        whole_share=WHOLE_ROAD_SHARE,
        file_high=int(file_high),
        dgt_high=int(dgt_high.crashes.sum()),
        dgt_motorway=dgt_motorway,
        dgt_dual=dgt_dual,
        dual_yearly=dual_yearly,
        dgt_other=int(dgt_other.sum()),
        dgt_other_year=other_year,
        dgt_other_most=int(dgt_other.max()),
        dgt_first=overlap_years[0],
        dgt_period=dgt_period,
    )


# ----------------------------------------------------------------------------- Catalonia
def _catalonia_facts() -> SimpleNamespace:
    """Every figure the Catalonia page and its technical notes quote, read from the tables, with
    the checks that the sentences built on them still hold."""
    shares = read_table("cat_fatal_share")
    frequency = read_table("cat_frequency")
    dgt = read_table("cat_vs_dgt_province_year")
    per_resident = read_table("cat_per_resident_province_year")
    artefacts = read_table("ml_recording_artefacts")
    checks = read_table("mq_cat_checks").set_index("check").value

    overall = shares[(shares.dimension == "unit type involved") & (shares.level == "all")].iloc[0]
    years = shares[shares.dimension == "year"].level.astype(int)
    first, last = int(years.min()), int(years.max())
    period = f"{first}–{last}"
    road = _road_type_facts(shares)
    zones = _dimension(shares, "zone").set_index("label")
    interurban, urban = zones.loc["interurban road"], zones.loc["urban street"]
    units = _dimension(shares, "unit type involved")
    units = units[units.level != "all"].set_index("level")
    heavy, motorcycle = units.loc["heavy vehicle"], units.loc["motorcycle"]
    through = zones.loc["through-town road"]
    crash_types = _dimension(shares, "crash subtype")
    top_type = crash_types.iloc[0]
    lighting = _dimension(shares, "lighting").set_index("label")
    unlit = lighting.loc["night, no street lighting"]
    lit = lighting.loc["night, adequate street lighting"]
    junctions = _dimension(shares, "intersection").set_index("label")
    between, inside = junctions.loc["road section"], junctions.loc["inside a junction"]
    _check(
        interurban.ci_low > urban.ci_high,
        "catalonia",
        "crashes on interurban roads are more often fatal than on urban streets",
    )
    _check(
        2.5 <= interurban.share / urban.share < 3
        and urban.share < through.share < interurban.share
        and max(_fisher(through, urban), _fisher(through, interurban)) < APART,
        "catalonia",
        "interurban crashes are almost three times as often fatal as urban ones, through-town "
        "roads in between and told apart from both by a test",
    )
    _check(
        units.index[0] == "heavy vehicle" and _tied_with_first(units).empty,
        "catalonia",
        "crashes involving a heavy vehicle have the highest fatal share of any vehicle, by a "
        "test against each",
    )
    # Crashes involving a pedestrian, within each zone: below average over all zones, because
    # most are on urban streets, but above the other crashes on interurban roads and on urban
    # streets alike. On roads through towns, with far fewer crashes, chance can explain the
    # difference.
    walking = _dimension(shares, "pedestrian involved, by zone").set_index("label")
    pedestrian = units.loc["pedestrian"]
    ped_interurban = walking.loc["interurban road, pedestrian involved"]
    rest_interurban = walking.loc["interurban road, no pedestrian involved"]
    ped_urban = walking.loc["urban street, pedestrian involved"]
    rest_urban = walking.loc["urban street, no pedestrian involved"]
    ped_town = walking.loc["through-town road, pedestrian involved"]
    rest_town = walking.loc["through-town road, no pedestrian involved"]
    _check(
        pedestrian.ci_high < overall.share
        and ped_urban.n > pedestrian.n / 2
        and through.n < min(interurban.n, urban.n)
        and all(
            walked.share > rest.share and _fisher(walked, rest) < APART
            for walked, rest in ((ped_interurban, rest_interurban), (ped_urban, rest_urban))
        ),
        "catalonia",
        "crashes involving a pedestrian are less often fatal than average and most are on urban "
        "streets, but within each of the two largest zones, interurban roads and urban streets, "
        "a test finds them more often fatal than the other crashes",
    )
    _check(
        _fisher(ped_town, rest_town) >= APART,
        "catalonia",
        "on roads through towns a test cannot tell the fatal share of crashes involving a "
        "pedestrian from that of the others",
    )
    _check(
        top_type.label == "head-on collision"
        and _tied_with_first(crash_types.set_index("level")).empty,
        "catalonia",
        "head-on collisions are the most often fatal type of crash, by a test against each other "
        "type",
    )
    # That ranking follows the zones: most head-on collisions are on interurban roads, and on urban
    # streets alone they are less often fatal than the other crashes.
    kinds = _dimension(shares, "head-on collision, by zone").set_index("label")
    head_on_urban = kinds.loc["urban street, head-on collision"]
    other_urban = kinds.loc["urban street, other type of crash"]
    head_on_interurban = kinds.loc["interurban road, head-on collision"]
    _check(
        head_on_interurban.n > 0.75 * top_type.n
        and head_on_urban.share < other_urban.share
        and _fisher(head_on_urban, other_urban) < APART,
        "catalonia",
        "most head-on collisions are on interurban roads, and on urban streets a test finds them "
        "less often fatal than the other crashes",
    )
    _check(
        heavy.ci_low > overall.share and heavy.share > 2 * overall.share,
        "catalonia",
        "crashes involving a heavy vehicle are fatal more than twice as often as average",
    )
    _check(
        motorcycle.ci_high < overall.share,
        "catalonia",
        "crashes involving a motorcycle are less often fatal than average",
    )
    by_count = units.n.sort_values(ascending=False)
    _check(
        list(by_count.index[:2]) == ["light vehicle", "motorcycle"] and heavy.n < motorcycle.n / 2,
        "catalonia",
        "motorcycles are involved in more crashes than any vehicle but light vehicles, heavy "
        "vehicles in far fewer",
    )
    # The highest and the lowest share, and the conditions a test cannot tell apart from the
    # lowest.
    lowest_lighting = lighting.iloc[::-1]
    tied_lighting = _tied_with_first(lowest_lighting)
    _check(
        lighting.index[0] == unlit.name and _tied_with_first(lighting).empty,
        "catalonia",
        "unlit night crashes are the most often fatal of any lighting condition, by a test "
        "against each",
    )
    _check(
        lowest_lighting.index[0] == lit.name
        and len(tied_lighting) < (len(lighting) - 1) / 2
        and set(tied_lighting.index) <= set(LIGHTING_PHRASES),
        "catalonia",
        "adequately lit night crashes are the least often fatal, a test tells them apart from "
        "most other lighting conditions, and the page has a phrase for each of the rest",
    )
    # The lowest share follows the zones as well: most of these crashes are on urban streets, and
    # there they are fatal more often than those in clear daylight.
    lights = _dimension(shares, "lighting, by zone").set_index("label")
    lit_urban = lights.loc["urban street, night, adequate street lighting"]
    day_urban = lights.loc["urban street, daylight, clear"]
    _check(
        lit_urban.n > 0.7 * lit.n
        and lit_urban.share > day_urban.share
        and _fisher(lit_urban, day_urban) < APART,
        "catalonia",
        "most crashes under adequate street lighting are on urban streets, where a test finds "
        "them more often fatal than those in clear daylight",
    )
    # From one year on the file codes Barcelona city's lit streets as inadequately lit
    # (``severity_model.condition_coding``): the two shares without those streets.
    poorly_lit = lighting.loc["night, inadequate street lighting"]
    coding = read_table("sev_condition_coding").set_index(["check", "year"])
    city_lit = coding.loc[severity_model.CITY_CODED_POOR]
    recoded_from = int((city_lit.crashes_coded_so > 0).idxmax())
    recoded = city_lit.loc[recoded_from:]
    counted = city_lit.sum()
    lit_elsewhere = (lit.events - counted.fatal + counted.fatal_coded_so) / (
        lit.n - counted.crashes + counted.crashes_coded_so
    )
    poorly_lit_elsewhere = (poorly_lit.events - counted.fatal_coded_so) / (
        poorly_lit.n - counted.crashes_coded_so
    )
    _check(
        recoded_from > int(city_lit.index.min())
        and float(recoded.crashes_coded_so.sum()) > 0.9 * float(recoded.crashes.sum())
        and lit_elsewhere
        < min(poorly_lit_elsewhere, *lighting.share.drop([lit.name, poorly_lit.name])),
        "catalonia",
        "from one year on the file codes nearly every night crash on Barcelona city's lit streets "
        "as inadequately lit, and none before; without those streets adequately lit night crashes "
        "are still the least often fatal",
    )
    _check(
        between.ci_low > inside.ci_high,
        "catalonia",
        "crashes away from a junction are more often fatal than crashes inside one",
    )

    equal_fatal_24h = int((dgt.ratio_fatal_24h == 1).sum())
    within_one = int(
        ((dgt.cat_crashes_fatal_or_serious - dgt.dgt_crashes_fatal_or_serious_24h).abs() <= 1).sum()
    )
    _check(
        equal_fatal_24h == len(dgt),
        "catalonia",
        "fatal counts equal DGT's 24-hour counts in every province-year",
    )
    _check(
        within_one == len(dgt),
        "catalonia",
        "serious and fatal counts match DGT's 24-hour counts to within one crash in every "
        "province-year",
    )
    # What the 24-hour definition leaves out, in DGT's records for the same provinces and years.
    # The shares are taken from the counts: a share the table has already rounded can print one
    # digit off.
    late = read_table("cat_dgt_late_deaths").set_index(["dimension", "level"])
    late = late.assign(
        fatal_share_24h=late.of_which_fatal_24h / late.crashes_fatal_or_serious_24h,
        fatal_share_30d=late.of_which_fatal_30d / late.crashes_fatal_or_serious_24h,
    )
    late_interurban = late.loc[("zone", "interurban road")]
    late_street = late.loc[("zone", "urban street")]
    late_town = late.loc[("zone", "road through a town")]
    late_pedestrian = late.loc[("crash type", "pedestrian struck")]
    late_other = late.loc[("crash type", "other")]
    overlap = f"{int(dgt.year.min())}–{int(dgt.year.max())}"
    _check(
        set(late.years.map(_dash)) == {overlap},
        "catalonia",
        "the fatal shares under both definitions come from DGT's records of the years in which "
        "the file's counts are compared with DGT's",
    )
    zone_ratio_24h = float(late_interurban.fatal_share_24h / late_street.fatal_share_24h)
    zone_ratio_30d = float(late_interurban.fatal_share_30d / late_street.fatal_share_30d)
    _check(
        float(late_street.share_fatal_within_24h) < float(late_interurban.share_fatal_within_24h)
        and float(late_pedestrian.share_fatal_within_24h) < float(late_other.share_fatal_within_24h)
        and zone_ratio_30d < zone_ratio_24h,
        "catalonia",
        "deaths after the first 24 hours are commoner after urban and pedestrian crashes, so a "
        "30-day count lowers the ratio of the interurban fatal share to the urban-street one",
    )
    # Crashes in which a pedestrian was struck against the others: the difference in fatal share
    # (95% interval) counting deaths within 24 hours and within 30 days.
    pedestrian_gap_24h, pedestrian_gap_30d = (
        _share_difference(late_pedestrian, late_other, column)
        for column in ("of_which_fatal_24h", "of_which_fatal_30d")
    )
    _check(
        pedestrian_gap_24h[2] < 0
        and float(late_pedestrian.fatal_share_30d / late_other.fatal_share_30d)
        > float(late_pedestrian.fatal_share_24h / late_other.fatal_share_24h),
        "catalonia",
        "counting deaths within 24 hours, crashes in which a pedestrian was struck are fatal "
        "less often than the others, and counting deaths within 30 days their share rises "
        "further relative to the others'",
    )
    ratio30 = dgt.ratio_fatal_30d

    limits_ = shares[shares.dimension == "speed limit"].set_index("level")
    generic = limits_.loc["generic limit for the road (value not recorded)"]
    _check(
        generic.n > overall.n / 2,
        "catalonia",
        "most crashes carry the generic limit for the type of road",
    )
    # Each posted limit on its own, among those with enough crashes. The share is level from the
    # lowest limit from which the shares differ by no more than chance: neither a test of equal
    # shares nor a test for a trend with the limit finds a difference.
    exact = shares[(shares.dimension == POSTED_LIMIT) & (shares.n >= MIN_N)]
    exact = exact.assign(limit=exact.level.str.extract(r"(\d+)", expand=False).astype(int))
    exact = exact.sort_values("limit", ignore_index=True)
    tests = {start: _limit_tests(exact.iloc[start:]) for start in range(len(exact) - 1)}
    level_from = next(
        (start for start, t in tests.items() if min(t.p_equal, t.p_trend) >= CHANCE_P),
        len(exact),
    )
    _check(
        3 <= level_from <= len(exact) - 3,
        "catalonia",
        "the fatal share is level, within chance, from one posted limit up, with at least three "
        "limits below it and three from it up",
    )
    rising, level = exact.iloc[:level_from], exact.iloc[level_from:]
    lowest, below, first_level = rising.iloc[0], rising.iloc[-1], level.iloc[0]
    level_tests = tests[level_from]
    level_low, level_high = wilson(int(level.events.sum()), int(level.n.sum()))
    _check(
        rising.share.is_monotonic_increasing
        and _limit_tests(rising).p_trend < CHANCE_P
        and float(below.ci_high) < level_low,
        "catalonia",
        "below that limit the fatal share rises with the limit, and the limit just below it is "
        "clearly lower than the limits from it up taken together",
    )
    # The page's figure groups the limits in bands. The band that holds both the limit just below
    # the level and the level's first limit lies between them, and the banded shares rise most
    # steeply up to it.
    posted = shares[
        (shares.dimension == "speed limit")
        & shares.level.str.startswith("posted ")
        & (shares.n >= MIN_N)
    ]
    ends = posted.level.str.extract(r"(\d+)-(\d+)").astype(int)
    posted = posted.assign(low=ends[0], high=ends[1]).sort_values("low")
    mixed = posted[(posted.low <= below.limit) & (posted.high >= first_level.limit)]
    _check(
        len(mixed) == 1
        and float(below.share) < float(mixed.share.iloc[0]) < float(level.share.min())
        and posted.share.is_monotonic_increasing
        and posted.share.diff().idxmax() == mixed.index[0],
        "catalonia",
        "the band of the figure that holds the limit below the level and the level's first limit "
        "lies between the two, and the banded shares rise most steeply up to that band",
    )
    mixed = mixed.iloc[0]

    by_year = frequency.groupby("year")[["crashes", "fatal_crashes", "deaths"]].sum()
    low_year = int(by_year.crashes.idxmin())
    _check(
        first < low_year < last,
        "catalonia",
        "the yearly count falls to its lowest inside the period",
    )
    # Over the whole file, so that one year's chance variation does not set the order.
    pooled = per_resident.groupby("demarcation")[["crashes_fatal_or_serious", "population"]].sum()
    pooled = (pooled.crashes_fatal_or_serious / pooled.population * 1e5).sort_values(
        ascending=False
    )
    yearly_top = per_resident.loc[
        per_resident.groupby("year").crashes_fatal_or_serious_per_100k_residents.idxmax(),
        "demarcation",
    ]
    _check(
        yearly_top.nunique() == 1 and yearly_top.iloc[0] == pooled.index[0],
        "catalonia",
        "the same province has the highest rate per resident in every year",
    )
    rates = [f"{esc(name)} ({_fmt_dec(rate)})" for name, rate in pooled.iloc[1:].items()]
    # The years in which a test cannot tell the leading province's rate from some other's.
    close_years = []
    for year, provinces in per_resident.set_index("demarcation").groupby("year"):
        others = provinces.drop(index=pooled.index[0])
        leader = provinces.loc[pooled.index[0]]
        if max(_rate_test(leader, other) for _, other in others.iterrows()) >= CHANCE_P:
            close_years.append(int(year))

    outcome_dependent = artefacts[artefacts.verdict == "outcome-dependent recording"]
    # The recording check runs on every year but the last.
    checked = f"{first}–{last - 1}"
    _check(
        bool((outcome_dependent.ratio_fatal_to_serious < 1).all()),
        "catalonia",
        "the outcome-dependent blanks are more common in non-fatal than in fatal crashes",
    )
    worst = outcome_dependent.sort_values("ratio_fatal_to_serious").iloc[0]
    clean = int(checks.get("rows identical in every source column", 1)) == 0 and all(
        int(checks.get(name, 1)) == 0
        for name in (
            "fatal label with no death recorded",
            "serious label with a death recorded",
            "serious label with no serious injury recorded",
        )
    )
    _check(
        clean,
        "catalonia",
        "no exact duplicate rows, and every severity label agrees with the casualty counts",
    )
    same_but_time = int(checks["rows identical in every source column except the time"])
    _check(
        0 < same_but_time < 100
        and int(
            checks[
                "rows identical in every source column except the time that also share another "
                "row's date and minute"
            ]
        )
        == 0,
        "catalonia",
        "a few more rows are identical in every source column except the time, none of them "
        "among the rows that share another's date and minute",
    )
    # Rows that share another's date, minute, municipality and casualty and unit counts while
    # other fields differ, against the pairs that match in the same way one minute apart.
    same_minute = int(
        checks[
            "rows sharing another row's date, minute, municipality, deaths, serious injuries and "
            "units"
        ]
    )
    same_minute_groups = int(checks["groups of rows sharing them"])
    extra_copies = int(checks["rows in those groups beyond the first of each"])
    fatal_copies = int(checks["fatal rows in those groups beyond the first of each"])
    pairs_same_minute = int(checks["pairs of rows sharing them at the same minute"])
    pairs_a_minute_apart = int(checks["pairs of rows sharing them one minute apart"])
    fatal_share_without = (overall.events - fatal_copies) / (overall.n - extra_copies)
    # DGT's records hold as many fatal crashes in every province-year they share with the file, so
    # they count the repeated rows of those years too.
    repeated_in_dgt = int(dgt.cat_crashes_fatal_repeated.sum())
    _check(
        bool((dgt.ratio_fatal_24h == 1).all()) and 0 < repeated_in_dgt <= fatal_copies,
        "catalonia",
        "DGT's fatal crashes equal the file's in every province-year both cover, and some of the "
        "fatal rows recorded more than once fall in those years",
    )
    _check(
        0 < extra_copies < 0.01 * overall.n
        and pairs_same_minute > 2 * pairs_a_minute_apart
        and _fmt_pct(fatal_share_without) == _fmt_pct(overall.share),
        "catalonia",
        "rows sharing another's date, minute, place and counts are few, far more common at the "
        "same minute than a minute apart, and leaving them out does not change the fatal share",
    )
    return SimpleNamespace(**locals())


def page_catalonia(captions: dict[str, str]) -> str:
    f = _catalonia_facts()
    overall = f.overall
    notes = f'<a href="data.html#{CAT_NOTES}">technical notes</a>'

    body = summary(
        f"In {f.period} the Servei Català de Trànsit recorded {_fmt_int(overall.n)} crashes in "
        "Catalonia that killed or seriously injured someone. In "
        f"{_fmt_int(overall.events)} ({_fmt_pct(overall.share)}) someone died within 24 hours. "
        f"The fatal share was {_fmt_pct(f.interurban.share)} on interurban roads, almost three "
        f"times the {_fmt_pct(f.urban.share)} on urban streets, and {_fmt_pct(f.heavy.share)} "
        "when a heavy vehicle was involved. These shares measure how often serious crashes were "
        "fatal, not how often crashes happen. "
        '<a href="severity.html">Spain\'s injury crashes</a> (deaths within 30 days) and '
        '<a href="barcelona.html">Barcelona\'s records</a> cover different sets of crashes, so '
        "their shares differ."
    )

    body += (
        '<h2 id="circumstances">Crashes were most often fatal on interurban roads, with a heavy '
        "vehicle and on unlit roads at night</h2>"
    )
    body += (
        f"<p>On interurban roads {_fmt_pct(f.interurban.share)} of crashes with a death or serious "
        f"injury were fatal, against {_fmt_pct(f.through.share)} on roads through towns and "
        f"{_fmt_pct(f.urban.share)} on urban streets (Figure {figure_ref('cat1_fatal_by_road')}). "
        f"Crashes involving a heavy vehicle were fatal in {_fmt_pct(f.heavy.share)} of cases "
        f"(Figure {figure_ref('cat3_fatal_by_unit')}), and night crashes on roads without street "
        f"lighting in {_fmt_pct(f.unlit.share)}.</p>"
        "<p>Each share looks at one circumstance at a time, and the groups overlap: a crash on "
        "an unlit interurban road involving a heavy vehicle belongs to all three, so no share "
        "isolates the part one circumstance plays. The "
        '<a href="severity-models.html">crash severity model</a>, built on this file, estimates '
        "how the fatal share changes when one circumstance changes and the other recorded "
        "circumstances are held equal.</p>"
    )
    body += figure(
        "cat1_fatal_by_road",
        f"Dot chart of the fatal share of crashes with a death or serious injury by zone in "
        f"{f.period} and by road type in {f.road.coded_period}, with 95% intervals; interurban "
        "roads and motorways have the highest shares and urban streets the lowest",
        captions,
    )
    body += (
        "<p>A share can rank groups differently from their number of crashes. Motorcycles were "
        f"involved in {_fmt_int(f.motorcycle.n)} crashes, more than any vehicle but light "
        f"vehicles, yet only {_fmt_pct(f.motorcycle.share)} were fatal, below the average of "
        f"{_fmt_pct(overall.share)}. Heavy vehicles were involved in far fewer "
        f"({_fmt_int(f.heavy.n)}), but {_fmt_pct(f.heavy.share)} of those crashes were fatal, "
        "more than twice the average.</p>"
    )
    body += figure(
        "cat3_fatal_by_unit",
        "Dot chart of the fatal share by type of vehicle or road user involved, with 95% "
        "intervals; crashes involving a heavy vehicle have the highest share",
        captions,
    )
    body += (
        "<p>Crashes involving a pedestrian were fatal less often than average "
        f"({_fmt_pct(f.pedestrian.share)}), but most of them were on urban streets, where few "
        "crashes are fatal. Within each of the two largest zones the order reverses: on "
        f"interurban roads {_fmt_pct(f.ped_interurban.share)} of crashes involving a pedestrian "
        f"were fatal, against {_fmt_pct(f.rest_interurban.share)} of the others, and on urban "
        f"streets {_fmt_pct(f.ped_urban.share)} against {_fmt_pct(f.rest_urban.share)}. On roads "
        f"through towns the difference ({_fmt_pct(f.ped_town.share)} against "
        f"{_fmt_pct(f.rest_town.share)}) is within chance.</p>"
        "<p>The 24-hour definition also lowers the fatal share of crashes involving a pedestrian. "
        "Among the crashes with a death or serious injury within 24 hours in the records of DGT, "
        f"Spain's traffic authority, for Catalonia in {_dash(f.late_pedestrian.years)}, "
        f"{_fmt_pct(f.late_pedestrian.fatal_share_24h)} of "
        "crashes in which a pedestrian was struck were fatal within 24 hours against "
        f"{_fmt_pct(f.late_other.fatal_share_24h)} of the others, and within 30 days "
        f"{_fmt_pct(f.late_pedestrian.fatal_share_30d)} against "
        f"{_fmt_pct(f.late_other.fatal_share_30d)}, a difference "
        + (
            "within chance"
            if f.pedestrian_gap_30d[1] <= 0 <= f.pedestrian_gap_30d[2]
            else "beyond chance"
        )
        + ".</p>"
    )
    tied_lighting = [
        f"that of {LIGHTING_PHRASES[level]} ({_fmt_pct(row.share)})"
        for level, row in f.tied_lighting.iterrows()
    ]
    body += (
        "<p>At night, crashes on roads without street lighting were fatal in "
        f"{_fmt_pct(f.unlit.share)} of cases, the highest share of any lighting condition, and "
        f"those under adequate street lighting in {_fmt_pct(f.lit.share)}, the lowest"
        + (
            f", though these numbers cannot tell that share apart from {_join(tied_lighting)}. "
            if tied_lighting
            else ". "
        )
        + f"From {f.recoded_from} the file codes nearly all night crashes on Barcelona city's lit "
        "streets as under inadequate lighting, and none before "
        '(<a href="data.html#coding-breaks">coding breaks</a>); without those streets the shares '
        f"are {_fmt_pct(f.lit_elsewhere)} under adequate lighting, still the lowest, and "
        f"{_fmt_pct(f.poorly_lit_elsewhere)} rather than {_fmt_pct(f.poorly_lit.share)} under "
        "inadequate lighting.</p>"
        "<p>Both rankings follow the zones. Most crashes under adequate lighting "
        f"({_fmt_pct(f.lit_urban.n / f.lit.n, 0)}) were on urban streets, where few crashes are "
        f"fatal, and there {_fmt_pct(f.lit_urban.share)} of them were fatal against "
        f"{_fmt_pct(f.day_urban.share)} of those in clear daylight. Head-on collisions were the "
        f"most often fatal type of crash ({_fmt_pct(f.top_type.share)}), but most of them "
        f"({_fmt_pct(f.head_on_interurban.n / f.top_type.n, 0)}) were on interurban roads; on "
        f"urban streets {_fmt_pct(f.head_on_urban.share)} were fatal, against "
        f"{_fmt_pct(f.other_urban.share)} of the other crashes there.</p>"
        f"<p>Away from a junction {_fmt_pct(f.between.share)} of "
        f"crashes were fatal, inside one {_fmt_pct(f.inside.share)}. Every share, with its count "
        f"and interval, is in the {notes}.</p>"
    )
    road = f.road
    example = road.example
    body += (
        '<h3 id="road-types">On motorways serious crashes were more often fatal than on '
        "conventional roads</h3>"
        f"<p>DGT's records hold the same crashes from {road.dgt_first} and code motorways and "
        "dual carriageways in every year. Among the crashes with a death or serious injury within "
        f"24 hours in those records for Catalonia in {road.dgt_period}, crashes on motorways were "
        "more often fatal than crashes on conventional roads: "
        f"{_fmt_pct(road.dgt_motorway.fatal_share)} against "
        f"{_fmt_pct(road.dgt_motorway.fatal_share_reference)}, "
        f"{_fmt_dec(road.dgt_motorway.ratio, 2)} times (95% interval "
        f"{_ratio_interval(road.dgt_motorway)}).</p>"
        f"<p>On dual carriageways the fatal share was {_fmt_pct(road.dgt_dual.fatal_share)}, but "
        f"it ran from {_fmt_pct(road.dual_yearly.min())} to {_fmt_pct(road.dual_yearly.max())} "
        "between years, and allowing for that the data cannot tell it from the conventional "
        f"roads' share ({_fmt_dec(road.dgt_dual.ratio, 2)} times, "
        f"{_ratio_interval(road.dgt_dual)}). "
        f"Counting the {_fmt_int(road.dgt_other)} crashes DGT codes on “other” roads, "
        f"{_fmt_int(road.dgt_other_most)} of them in {road.dgt_other_year} "
        '(<a href="data.html#coding-breaks">coding breaks</a>), as on conventional roads changes '
        "neither this result nor the one for motorways.</p>"
        "<p>The Catalan file itself codes motorways and dual carriageways as such almost only in "
        f"{road.coded_period}; in the other years it codes nearly every crash on the same roads "
        f"as a crash on a conventional road. The {esc(example.road)} motorway, for example, is "
        f"coded as a motorway in all {_fmt_int(example.crashes_coded_years)} of its crashes in "
        f"{road.coded_period} and as a conventional road in "
        f"{_fmt_int(example.conventional_other_years)} of its "
        f"{_fmt_int(example.crashes_other_years)} crashes in the other years. The file's road "
        f"types are therefore compared within {road.coded_period} only "
        f"(Figure {figure_ref('cat1_fatal_by_road')}).</p>"
        f"<p>In those years about half of the fatal crashes were on conventional roads "
        f"({_fmt_int(road.conventional.events)} of {_fmt_int(road.coded_fatal)}), where "
        f"{_fmt_pct(road.conventional.share)} of serious crashes were fatal (95% interval "
        f"{_interval(road.conventional.ci_low, road.conventional.ci_high)}), against "
        f"{_fmt_pct(road.dual.share)} ({_interval(road.dual.ci_low, road.dual.ci_high)}) on dual "
        "carriageways, a difference these numbers cannot tell from chance. The share was highest "
        f"on motorways, {_fmt_pct(road.top_road.share)} of {_fmt_int(road.top_road.n)} crashes "
        f"({_interval(road.top_road.ci_low, road.top_road.ci_high)}), but with so few crashes it "
        "can be told apart only from the share on urban streets "
        f"({_fmt_pct(road.street.share)}).</p>"
    )

    body += (
        '<h2 id="speed-limits">The fatal share rises with the posted speed limit up to '
        f"{_limit(f.first_level)}</h2>"
    )
    body += (
        "<p>The speed-limit field records the limit signposted on the road, not how fast anyone "
        "was driving; no file in the study records vehicle speeds. In "
        f"{_fmt_int(f.generic.n)} crashes ({_fmt_pct(f.generic.n / overall.n)}) no limit was "
        "posted and the generic limit for the type of road applied.</p>"
        "<p>Where a limit was posted, the fatal share rises from "
        f"{_fmt_pct(f.lowest.share)} at {_limit(f.lowest)} to {_fmt_pct(f.below.share)} at "
        f"{_limit(f.below)}, then stays at about "
        f"{_fmt_pct(f.level.share.min(), 0).removesuffix('%')}–"
        f"{_fmt_pct(f.level.share.max(), 0)} from {f.first_level.limit} to "
        f"{_limit(f.level.iloc[-1])}, where the differences between limits are within chance. "
        f"Figure {figure_ref('cat2_fatal_by_speed_limit')} groups the limits in bands, so its "
        f"{_limit(f.mixed)} band "
        f"({_fmt_pct(f.mixed.share)}) lies between the share at {_limit(f.below)} and the level "
        f"from {_limit(f.first_level)}. Higher limits are posted on faster, mostly interurban "
        "roads, so the rise describes the roads as much as the limits.</p>"
    )
    body += figure(
        "cat2_fatal_by_speed_limit",
        "Dot chart of the fatal share by band of posted speed limit, with 95% intervals; the "
        f"share rises across the bands, most steeply up to {_limit(f.mixed)}, and most crashes "
        "have no posted limit recorded",
        captions,
    )

    crashes = f.by_year.crashes
    body += (
        f'<h2 id="frequency">Fewest crashes in {f.low_year}, most per resident in '
        f"{esc(f.pooled.index[0])}</h2>"
    )
    body += (
        "<p>The number of crashes with a death or serious injury fell from "
        f"{_fmt_int(crashes.loc[f.first])} in {f.first} to {_fmt_int(crashes.loc[f.low_year])} "
        f"in {f.low_year}, the lowest of the period, and was {_fmt_int(crashes.loc[f.last])} in "
        f"{f.last}.</p>"
        '<p id="dgt-agreement">These counts agree with DGT\'s national records, compared by '
        f"province and year: in all {len(f.dgt)} province-years of {f.overlap} the file's fatal "
        "crashes equal DGT's crashes with a death within 24 hours. The file does not state its "
        "definition of a fatal crash; this agreement shows it.</p>"
        "<p>Counted within 30 days, the ratio between zones would be smaller: among the crashes "
        "with a death or serious injury within 24 hours in DGT's records of the same provinces "
        f"and years, the interurban fatal share is {_fmt_dec(f.zone_ratio_24h)} times the urban "
        f"one counting deaths within 24 hours and {_fmt_dec(f.zone_ratio_30d)} times counting "
        "deaths within 30 days, as later deaths are commoner after urban crashes.</p>"
        "<p>Relative to population, crashes with a death or serious injury were most frequent in "
        f"the province of {esc(f.pooled.index[0])} in every year"
        + (
            f", though in {_join([str(year) for year in f.close_years])} by no more than chance"
            if f.close_years
            else ""
        )
        + f". Over {f.period} there were {_fmt_dec(f.pooled.iloc[0])} a year per 100,000 "
        f"residents in {esc(f.pooled.index[0])}, followed by {_join(f.rates)}. "
        "Crashes are counted "
        "where they happened and residents where they live, so visitors and through traffic "
        "count in a province's crashes but not in its population. The file has no measure of "
        "how far people travel.</p>"
    )
    body += limitation(
        "The file describes crashes only: it has no records of the people involved and no "
        "alcohol or drug test results."
    )
    body += downloads(
        [
            ("cat_fatal_share", "fatal share by group"),
            ("cat_road_type_by_year", "road type by year, in the file and in DGT's records"),
            (
                "cat_dgt_road_type_ratios",
                "motorways and dual carriageways against conventional roads, in DGT's records",
            ),
            (
                "cat_road_type_by_road",
                f"how the motorways and dual carriageways of {road.coded_period} are coded then "
                "and in the other years",
            ),
            ("sev_condition_coding", "how the road surface and the lighting are coded, by year"),
            ("cat_frequency", "crashes by year, province and zone"),
            ("cat_vs_dgt_province_year", "comparison with DGT's crash records"),
            ("cat_per_resident_province_year", "crashes per resident"),
            ("ml_recording_artefacts", "recording check"),
            ("mq_cat_checks", "consistency checks on the file"),
        ],
        method=(f"data.html#{CAT_NOTES}", "every fatal share and the checks on the file"),
    )
    return render_page(
        "catalonia",
        f"Serious and fatal crashes in Catalonia, {f.period}",
        "Crashes in which someone was killed or seriously injured in Catalonia, from the "
        "Servei Català de Trànsit's file: how often they were fatal, and in which "
        "circumstances.",
        body,
    )


def _catalonia_notes(captions: dict[str, str]) -> str:
    """Every fatal share with its count and interval, the counts by year, the comparison with
    DGT's records and the recording check on the Catalan file."""
    f = _catalonia_facts()
    road = f.road
    page = f'<a href="catalonia.html">{TITLES["catalonia"]}</a>'
    years = f.by_year.reset_index().rename(
        columns={
            "year": "Year",
            "crashes": "Crashes",
            "fatal_crashes": "Fatal crashes",
            "deaths": "Deaths within 24 hours",
        }
    )
    return (
        f'<h2 id="{CAT_NOTES}">{TITLES["catalonia"]}: every fatal share and the checks on the '
        "file</h2>"
        f"<p>These notes support {page}. How a share computed from crash records is read is set "
        'out under <a href="#records">Reading police crash records</a>; the consistency checks '
        "on the file are in the downloads of that page.</p>"
        '<h3 id="catalonia-shares">Fatal share by zone, road, vehicle, speed limit, crash type, '
        "lighting and junction</h3>"
        "<p>Each group is one circumstance at a time, so the groups overlap. A crash involving "
        "several kinds of vehicle or road user counts in each. Zone and road type are separate "
        "fields of the file, so their urban-street groups differ, and road type is compared only "
        f"in {road.coded_period}, the years in which the file codes motorways and dual "
        'carriageways as such (<a href="#coding-breaks">coding breaks</a>).</p>'
        + "<p>Every group's crashes, fatal crashes, fatal share and 95% interval, for groups "
        f'with at least {MIN_N} crashes, are in the <a href="tables/cat_fatal_share.csv">'
        "table of fatal shares</a>. The file's road types by year, beside DGT's coding of the "
        'same crashes, are in the <a href="tables/cat_road_type_by_year.csv">table of road '
        "types by year</a>, and the roads it codes as motorways or dual carriageways in "
        f'{road.coded_period} in the <a href="tables/cat_road_type_by_road.csv">table of '
        "motorways and dual carriageways</a>.</p>"
        '<p>The <a href="catalonia.html#speed-limits">figure of fatal shares by posted speed '
        "limit</a> on that page groups the limits in bands, and the table of fatal shares also "
        "gives each limit on its own. From "
        f"{f.first_level.limit} to {_limit(f.level.iloc[-1])}, the "
        f"shares at the limits with at least {MIN_N} crashes differ by no more than chance: a "
        f"chi-square test of equal shares gives {f.level_tests.chi2:.1f} on "
        f"{f.level_tests.df} degrees of freedom (p = {f.level_tests.p_equal:.2f}), and a test "
        f"for a trend with the limit p = {f.level_tests.p_trend:.2f}. The share at "
        f"{_limit(f.below)}, {_fmt_pct(f.below.share)} (95% interval "
        f"{_interval(f.below.ci_low, f.below.ci_high)}), lies below that of the limits from "
        f"{f.first_level.limit} km/h up taken together, "
        f"{_fmt_pct(f.level.events.sum() / f.level.n.sum())} "
        f"({_interval(f.level_low, f.level_high)}).</p>"
        + figure(
            "cat4_fatal_by_crash_type",
            "Dot chart of the fatal share by type of crash, with 95% intervals; head-on "
            "collisions have the highest share",
            captions,
        )
        + '<h3 id="catalonia-years">Crashes, fatal crashes and deaths by year</h3>'
        + table(
            years,
            f"Recorded crashes with a death or serious injury by year, Catalonia, {f.period}. A "
            "fatal crash is one in which someone died within 24 hours; later deaths are recorded "
            "as serious injuries.",
            {
                "Year": "year",
                "Crashes": "int",
                "Fatal crashes": "int",
                "Deaths within 24 hours": "int",
            },
        )
        + "<h3 id=\"catalonia-dgt\">How the file's counts compare with DGT's national "
        "records</h3>"
        "<p>The Catalan file shares no record identifier with DGT's national crash records, so "
        "the two are compared by year and province (the file's traffic demarcations). Over "
        f"{f.overlap}, the file's fatal crashes equal DGT's crashes with a death within 24 hours "
        f"in all {len(f.dgt)} province-years, and its total count matches DGT's 24-hour count of "
        "crashes with a death or serious injury to within one crash in every province-year. "
        f"Its fatal count is {_fmt_pct(f.ratio30.min(), 0).removesuffix('%')}–"
        f"{_fmt_pct(f.ratio30.max(), 0)} of DGT's count of crashes with a death within 30 days. "
        "The file does not state its definition; the counts show that it is the 24-hour "
        "one.</p>"
        "<p>Deaths after the first 24 hours are commoner after urban crashes and after crashes "
        f"in which a pedestrian was struck. In DGT's records for the four provinces in "
        f"{_dash(f.late_street.years)}, {_fmt_pct(f.late_interurban.share_fatal_within_24h, 0)} "
        "of interurban crashes with a death within 30 days had one within 24 hours, against "
        f"{_fmt_pct(f.late_street.share_fatal_within_24h, 0)} of those on urban streets and "
        f"{_fmt_pct(f.late_town.share_fatal_within_24h, 0)} on roads through towns, and "
        f"{_fmt_pct(f.late_pedestrian.share_fatal_within_24h, 0)} of crashes in which a "
        f"pedestrian was struck against {_fmt_pct(f.late_other.share_fatal_within_24h, 0)} of "
        "the others. Among their crashes with a death or serious injury within 24 hours, the "
        "crashes the file holds, the fatal share was "
        f"{_fmt_pct(f.late_interurban.fatal_share_24h)} on interurban roads and "
        f"{_fmt_pct(f.late_street.fatal_share_24h)} on urban streets counting deaths within 24 "
        f"hours ({_fmt_dec(f.zone_ratio_24h)} times), and "
        f"{_fmt_pct(f.late_interurban.fatal_share_30d)} and "
        f"{_fmt_pct(f.late_street.fatal_share_30d)} counting deaths within 30 days "
        f"({_fmt_dec(f.zone_ratio_30d)} times). The counts are in the "
        '<a href="tables/cat_dgt_late_deaths.csv">table of late deaths</a>.</p>'
        '<h3 id="catalonia-recording">Fields left blank more often in non-fatal crashes</h3>'
        f"<p>The recording check, run on the crashes of {f.checked}, finds "
        f"{_count_word(len(set(f.outcome_dependent.column)))} fields that are left blank or "
        "marked “not specified” much more often in non-fatal crashes than in fatal ones. The "
        f"{_field_phrase(f.worst.column)}, for example, is {_blank_label(f.worst.level)} in "
        f"{_fmt_pct(f.worst.rate_serious)} of non-fatal crashes and "
        f"{_fmt_pct(f.worst.rate_fatal)} of fatal ones. The file gives no reason, but the blank "
        "itself carries information about the outcome, and none of these fields is used on the "
        "Catalonia page.</p>"
        '<h3 id="catalonia-duplicates">Severity labels and repeated rows</h3>'
        "<p>Every severity label agrees with the deaths and injuries recorded on the same row, "
        "and no row is an exact copy of another. Rows that share another row's date, minute, "
        "municipality and counts of deaths, serious injuries and units involved, while other "
        "fields differ, are probably one crash recorded more than once: "
        f"{_fmt_int(f.pairs_same_minute)} pairs of rows match that way at the same minute, "
        f"against {_fmt_int(f.pairs_a_minute_apart)} pairs one minute apart. They make "
        f"{_fmt_int(f.same_minute)} rows in {_fmt_int(f.same_minute_groups)} groups, and "
        f"{_count_word(f.same_but_time)} more rows are identical to another in everything but "
        "the time. All are kept: without the "
        f"{_fmt_int(f.extra_copies)} rows beyond the first of each group, "
        f"{_count_word(f.fatal_copies)} of them fatal, the fatal share would still be "
        f"{_fmt_pct(f.fatal_share_without)}.</p>"
        "<p>DGT's records hold as many fatal crashes in every province and year both sources "
        "cover, so the national counts probably include these repeats too: "
        f"{_count_word(f.repeated_in_dgt)} of the {_count_word(f.fatal_copies)} fatal rows fall in "
        f"{f.overlap}.</p>"
    )


# ----------------------------------------------------------------------------- Barcelona
def _cause(label: str) -> tuple[str, str]:
    """A recorded cause's name without its list marker, and which list it comes from."""
    suffix = next((s for s in BCN_CAUSE_KINDS if label.endswith(s)), None)
    if suffix is None:
        raise ValueError(f"barcelona page: unknown kind of recorded cause {label!r}")
    return label.removesuffix(suffix), BCN_CAUSE_KINDS[suffix]


def _causes_by_list(causes: pd.DataFrame) -> str:
    """Recorded causes as a sentence lists them, each with its share, under the list each comes
    from: the drivers' and the pedestrians' lists share names, and a cause named alone would not
    say whose it was."""
    lists: dict[str, list[str]] = {}
    for row in causes.itertuples():
        name, kind = _cause(row.label)
        lists.setdefault(kind, []).append(
            f"{esc(name)} ({_fmt_pct(row.share)} of {_fmt_int(row.n)})"
        )
    parts = [
        f"the {kind}{'' if len(names) == 1 else 's'} {_join(names)}"
        for kind, names in lists.items()
    ]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1]


def _cause_rows(causes: pd.DataFrame) -> pd.DataFrame:
    named = [_cause(label) for label in causes.label]
    return pd.DataFrame(
        {
            "Recorded cause": [name[:1].upper() + name[1:] for name, _ in named],
            "Recorded as": [kind for _, kind in named],
            "Crashes": causes.n.to_numpy(),
            "Serious or fatal": causes.events.to_numpy(),
            "Share": causes.share.to_numpy(),
            "95% interval": [_interval(r.ci_low, r.ci_high) for r in causes.itertuples()],
        }
    )


def _crash_type(level: str) -> str:
    if level not in BCN_CRASH_TYPES:
        raise ValueError(f"barcelona page: no phrase for the crash type {level!r}")
    return BCN_CRASH_TYPES[level]


def _fisher(a: pd.Series, b: pd.Series) -> float:
    """The two-sided p-value of Fisher's exact test that two groups' shares (events of n) are
    equal."""
    table = [[int(a.events), int(a.n - a.events)], [int(b.events), int(b.n - b.events)]]
    return float(stats.fisher_exact(table)[1])


def _share_ratio(a: pd.Series, b: pd.Series) -> tuple[float, float, float]:
    """The ratio of two groups' shares, with its 95% interval on the log scale, which needs at
    least one event in each group."""
    if min(int(a.events), int(b.events)) == 0:
        raise ValueError("a ratio of two shares needs at least one event in each group")
    ratio = (a.events / a.n) / (b.events / b.n)
    spread = 1.96 * math.sqrt(1 / a.events - 1 / a.n + 1 / b.events - 1 / b.n)
    return float(ratio), float(ratio * math.exp(-spread)), float(ratio * math.exp(spread))


def _tied_with_first(ranked: pd.DataFrame) -> pd.DataFrame:
    """Every group after the first (ranked by share, highest first) that a test cannot tell apart
    from it. Each group is tested, not only the ones ranked next: a small group far down the
    ranking can be as uncertain as the runner-up."""
    first = ranked.iloc[0]
    tied = [level for level, row in ranked.iloc[1:].iterrows() if _fisher(first, row) >= APART]
    return ranked.loc[tied]


def _apart_from(tied: pd.DataFrame, ranked: pd.DataFrame) -> str:
    """How a sentence introduces the groups a test cannot tell apart from the first: 'the next,'
    or 'the next two,' when they are the groups ranked straight after it, 'those of' otherwise."""
    if list(tied.index) == list(ranked.index[1 : len(tied) + 1]):
        return f"the next{'' if len(tied) == 1 else ' ' + _count_word(len(tied))},"
    return "those of"


def _road_users(level: str) -> str:
    """A road-user group as a sentence names it: 'taxi passengers', 'drivers of other vehicles'."""
    if level.startswith("other "):
        return f"{level.removeprefix('other ')}s of other vehicles"
    return f"{ROAD_USER_LABELS.get(level, level)}s"


def _barcelona_facts() -> SimpleNamespace:
    """Every figure the Barcelona page and its technical notes quote, read from the tables, with
    the checks that the sentences built on them still hold."""
    people = read_table("bcn_person_severity_share")
    crashes = read_table("bcn_crash_severity_share")
    structure = read_table("mq_bcn_structure").set_index("table")
    profiles = read_table("bcn_cause_profiles")
    outcomes = read_table("bcn_people_by_severity").groupby("injury_severity").person_records.sum()

    year = _year_label(people)
    n_crashes = int(structure.loc["bcn_accidents", "rows"])
    n_people = int(structure.loc["bcn_people", "rows"])
    road_users = _dimension(people, "road user").set_index("level")
    every_road_user = people[people.dimension == "road user"]
    labelled = int(every_road_user.n.sum())
    severe_people = int(every_road_user.events.sum())
    natural = int(outcomes.get("excluded_natural_death", 0))
    not_recorded = int(outcomes.get("not_recorded", 0))
    _check(
        labelled == n_people - not_recorded - natural
        and int(every_road_user.n_incl_unrecorded.sum()) == labelled + not_recorded,
        "barcelona",
        "the person shares leave out only people with no recorded outcome and natural deaths",
    )
    pedestrian, car_driver = road_users.loc["pedestrian"], road_users.loc["car driver"]
    motorcycle = road_users.loc["motorcycle driver"]
    # The people without a recorded outcome: the crash table's deaths within 24 hours, and its
    # serious injuries (which include later deaths), match the people recorded with those outcomes
    # in every crash, so they are none of them. Its slight injuries outnumber the person table's
    # in a few crashes and never fall short.
    semantics = read_table("mq_bcn_count_semantics").set_index("check").value
    serious_match = int(
        semantics[
            "crashes where serious-injury persons + persons died after 24 h = "
            "Numero_lesionats_greus"
        ]
    )
    deaths_match = int(semantics["crashes where persons died within 24 h = Numero_morts"])
    minor_short = int(
        semantics["crashes with more minor injuries in the crash table than minor-injury persons"]
    )
    minor_in_crash_table = int(
        semantics["minor injuries in the crash table (Numero_lesionats_lleus)"]
    )
    minor_missing = minor_in_crash_table - int(semantics["persons with a minor injury"])
    minor_most = int(
        semantics[
            "largest excess of minor injuries in the crash table over minor-injury persons in one "
            "crash"
        ]
    )
    _check(
        serious_match == deaths_match == n_crashes,
        "barcelona",
        "the crash table's deaths and serious injuries match the person table's in every crash",
    )
    _check(
        int(
            semantics[
                "crashes with fewer minor injuries in the crash table than minor-injury persons"
            ]
        )
        == 0
        and minor_short > 0
        and 0 < minor_most <= minor_missing < 0.01 * minor_in_crash_table,
        "barcelona",
        "in a few crashes the person table holds fewer slightly injured people than the crash "
        "table counts, never more, and under one in a hundred of them are missing",
    )
    severe_share_all = severe_people / int(every_road_user.n_incl_unrecorded.sum())
    _check(
        pedestrian.ci_low > car_driver.ci_high,
        "barcelona",
        "pedestrians are more often seriously hurt than car drivers",
    )
    _check(
        motorcycle.ci_low > car_driver.ci_high,
        "barcelona",
        "motorcyclists are more often seriously hurt than car drivers",
    )
    _check(
        pedestrian.share > 10 * car_driver.share and motorcycle.share > 10 * car_driver.share,
        "barcelona",
        "pedestrians and motorcyclists are far more often seriously hurt than car drivers",
    )
    # The road users a test cannot tell apart from pedestrians, among every group in Figure 1.
    tied_road_users = _tied_with_first(road_users)
    _check(
        road_users.index[0] == "pedestrian" and len(tied_road_users) < (len(road_users) - 1) / 2,
        "barcelona",
        "pedestrians have the highest share of any road user, and a test tells it apart from most "
        "other road users' shares",
    )
    _check(
        car_driver.n == road_users.n.max(),
        "barcelona",
        "car drivers are the largest group of road users in the person records",
    )
    riders = road_users.loc[["bicycle driver", "moped driver", "personal mobility vehicle driver"]]
    _check(
        all(
            row.share > car_driver.share and _fisher(row, car_driver) < APART
            for _, row in riders.iterrows()
        ),
        "barcelona",
        "cyclists, moped riders and personal mobility vehicle riders are more often seriously "
        "hurt than car drivers, by a test of each against them",
    )
    # Which of the three a test tells apart from motorcyclists.
    apart = [_fisher(row, motorcycle) < APART for _, row in riders.iterrows()]
    riders_below = riders[apart]
    _check(
        bool((riders_below.share < motorcycle.share).all()),
        "barcelona",
        "no test puts the share of cyclists, moped riders or personal mobility vehicle riders "
        "above that of motorcyclists",
    )
    rider_shares = [
        f"{ROAD_USER_LABELS[level]}s ({_fmt_pct(row.share)})" for level, row in riders.iterrows()
    ]
    ages = _dimension(people, "age band")
    ages = ages[ages.level != "not recorded"].set_index("level")
    of_no_age = people[(people.dimension == "age band") & (people.level == "not recorded")]
    no_age, no_age_severe = int(of_no_age.n.sum()), int(of_no_age.events.sum())
    oldest = ages.loc["75+"]
    younger = ages.drop(index="75+")
    _check(
        ages.index[0] == "75+" and _tied_with_first(ages).empty,
        "barcelona",
        "people aged 75 and over are more often seriously hurt than any younger age band, by a "
        "test against each",
    )
    sexes = _dimension(people, "sex").set_index("level")
    female, male = sexes.loc["female"], sexes.loc["male"]
    sex_ratio = _share_ratio(female, male)
    _check(
        sex_ratio[1] <= 1 <= sex_ratio[2],
        "barcelona",
        "the shares of women and men seriously hurt cannot be told apart",
    )

    crash_all = crashes[(crashes.dimension == "cause recorded") & (crashes.level == "all")].iloc[0]
    _check(
        crash_all.share > severe_people / labelled,
        "barcelona",
        "the share of crashes with a serious injury exceeds the share of people seriously hurt",
    )
    crash_types = _dimension(crashes, "crash type").set_index("level")
    struck = crash_types.loc["pedestrian struck"]
    rear_end = crash_types.loc["rear-end collision"]
    # The codes as recorded: "Encalç", the Catalan file's term for a rear-end collision, against
    # the Guàrdia Urbana's own two rear-end codes, one of them for a multiple collision ("Abast",
    # "Abast multiple"); the three together make the rear-end group.
    codes = crashes[crashes.dimension == "crash-type code as recorded"].set_index("level")
    catching_up = codes.loc["Encalç"]
    single, multiple = codes.loc["Abast"], codes.loc["Abast multiple"]
    own_n, own_events = int(single.n + multiple.n), int(single.events + multiple.events)
    by_vehicles = crashes[crashes.dimension == "rear-end code by vehicles involved"]
    catching_up_several = by_vehicles.set_index("level").loc["Encalç, 3 or more vehicles"]
    _check(
        catching_up.n + own_n == rear_end.n
        and catching_up.events + own_events == rear_end.events
        and catching_up.share > 10 * crash_all.share
        and own_events / own_n < crash_all.share,
        "barcelona",
        "the Catalan term for a rear-end collision marks mostly serious crashes, the force's own "
        "two rear-end codes almost none, and the three together make the rear-end group",
    )
    _check(
        catching_up_several.n > 0 and catching_up_several.events > 0,
        "barcelona",
        "the Catalan term was used for serious collisions of three or more vehicles too",
    )
    _check(
        rear_end.ci_high < crash_all.share,
        "barcelona",
        "rear-end collisions are less often serious than the average crash",
    )
    # The crash types a test cannot tell apart from a pedestrian struck.
    tied_types = _tied_with_first(crash_types)
    _check(
        crash_types.index[0] == "pedestrian struck"
        and struck.ci_low > crash_all.share
        and len(tied_types) < (len(crash_types) - 1) / 2,
        "barcelona",
        "among crash types with enough crashes, a pedestrian struck has the highest share, above "
        "the average, and a test tells it apart from most other types",
    )
    no_victim = int(semantics["blank cells in Numero_victimes"])
    injury_share = crash_all.events / (crash_all.n - no_victim)
    _check(
        0 < no_victim < crash_all.n and crash_all.n == n_crashes,
        "barcelona",
        "some of the crashes the police attended had no victim",
    )
    alcohol = profiles[(profiles.cause == "alcohol")].set_index(["group", "measure"])
    alc_night = alcohol.loc[("alcohol recorded", "night_shift")]
    other_night = alcohol.loc[("alcohol not recorded", "night_shift")]
    _check(
        alc_night.ci_low > other_night.ci_high,
        "barcelona",
        "alcohol-recorded crashes are more often at night",
    )
    alc_serious = alcohol.loc[("alcohol recorded", "serious_or_fatal_crash")]
    other_serious = alcohol.loc[("alcohol not recorded", "serious_or_fatal_crash")]
    alc_ratio = _share_ratio(alc_serious, other_serious)
    _check(
        alc_ratio[1] <= 1 <= alc_ratio[2],
        "barcelona",
        "the share of alcohol-recorded crashes that were serious cannot be told apart from the "
        "other crashes' share",
    )
    # The causes come from three lists: drivers', contributing factors and, with one entry for
    # each crash, pedestrians'. "None recorded" and "not determined" name no cause.
    of_pedestrians = crashes[crashes.dimension == "pedestrian cause"]
    of_pedestrians = of_pedestrians.assign(label=of_pedestrians.label + " (pedestrian)")
    named = of_pedestrians[of_pedestrians.level != "none recorded"]
    with_pedestrian_cause = int(named.n.sum())
    others = crashes[(crashes.dimension == "cause recorded") & (crashes.level != "all")]
    named = pd.concat([others[~others.level.str.startswith("not determined")], named])
    causes = named[named.n >= MIN_N].sort_values("n", ascending=False, kind="stable")
    driver_status = crashes[crashes.dimension == "driver causes recorded"].set_index("level").n
    mediate_status = crashes[crashes.dimension == "mediate causes recorded"].set_index("level").n
    _check(
        int(driver_status.sum())
        == int(mediate_status.sum())
        == int(of_pedestrians.n.sum())
        == n_crashes,
        "barcelona",
        "every crash has one driver-cause, one contributing-factor and one pedestrian-cause status",
    )
    most_recorded = causes.iloc[0]
    by_share = causes.sort_values("share", ascending=False, kind="stable")
    most_serious = by_share.iloc[0]
    # The highest of several shares is quoted with its 95% interval, and with the wider interval
    # that allows for its being the highest (Bonferroni over the causes compared).
    selected = wilson(
        most_serious.events, most_serious.n, z=float(stats.norm.ppf(1 - 0.025 / len(causes)))
    )
    selected_low, selected_high = float(selected[0]), float(selected[1])
    # The causes a test cannot tell apart from the one with the highest share.
    tied_causes = _tied_with_first(by_share)
    _check(
        selected_low > crash_all.share,
        "barcelona",
        "the cause with the highest share is above the all-crash share, even allowing for its "
        "being the highest",
    )
    _check(
        int(driver_status.get("blank", 0)) + int(driver_status.get("not_determined", 0))
        < n_crashes / 2,
        "barcelona",
        "most crashes have a driver cause recorded",
    )
    return SimpleNamespace(**locals())


def _barcelona_dgt_facts() -> SimpleNamespace:
    """The Guàrdia Urbana's counts beside DGT's records of the city, by month, each under its own
    definitions, with the checks that the sentences built on them still hold. No crash is
    matched: the comparison is of totals (``crosssource.barcelona_vs_dgt``)."""
    months = read_table("bcn_vs_dgt_month")
    years = sorted(int(value) for value in months.year.unique())
    _check(
        len(years) == 1 and sorted(months.month) == list(range(1, 13)),
        "barcelona",
        "the comparison with DGT's records covers the twelve months of one year",
    )
    year = years[0]
    total = months.drop(columns=["year", "month"]).sum().astype(int)
    crash_gap = months.gu_crashes_with_victim - months.dgt_crashes_with_victim_24h
    victim_gap = months.gu_victims - months.dgt_victims_24h
    gap_share = crash_gap.abs() / months.dgt_crashes_with_victim_24h
    close = gap_share <= MONTH_GAP
    apart = months[~close]
    _check(
        len(apart) == 1 and int(crash_gap[~close].iloc[0]) > 0,
        "barcelona",
        "in one month only the force's crashes with a victim exceed DGT's by more than "
        "the close months' margin, and in none do they fall short by as much",
    )
    exception = apart.iloc[0]
    exception_month = calendar.month_name[int(exception.month)]
    exception_excess = int(exception.gu_crashes_with_victim) / int(
        exception.dgt_crashes_with_victim_24h
    )
    # The widest gap among the close months, in crashes and as a share of DGT's count that month:
    # the same month by both measures.
    widest = crash_gap[close].abs().idxmax()
    widest_gap, widest_share = int(abs(crash_gap[widest])), float(gap_share[widest])
    _check(
        gap_share[close].idxmax() == widest,
        "barcelona",
        "the close month with the widest gap in crashes also has the widest gap as a share",
    )
    widest_victim_gap = int(victim_gap[close].abs().max())
    _check(
        widest_victim_gap > widest_gap,
        "barcelona",
        "the victims differ more from month to month than the crashes with a victim",
    )
    _check(
        abs(int(crash_gap.sum())) < int(crash_gap.abs().sum()) / 4
        and abs(int(victim_gap.sum())) < int(victim_gap.abs().sum()) / 4,
        "barcelona",
        "the monthly differences offset over the year",
    )
    _check(
        abs(int(total.gu_crashes_with_victim) - int(total.dgt_crashes_with_victim_24h))
        < YEAR_GAP * int(total.dgt_crashes_with_victim_24h)
        and abs(int(total.gu_victims) - int(total.dgt_victims_24h))
        < YEAR_GAP * int(total.dgt_victims_24h),
        "barcelona",
        "the year's crashes with a victim and victims are close in the two sources",
    )
    # Were DGT's records to leave out every slightly injured person who refused medical care, and
    # hold no other casualty the force's file lacks, they would count that many fewer.
    _check(
        int(total.gu_refused_care) > 0
        and int(total.gu_crashes_refused_care_only) > 0
        and abs(int(total.dgt_not_hospitalised_24h) - int(total.gu_slight_injuries))
        < int(total.gu_refused_care) / 10,
        "barcelona",
        "DGT's records hold about as many injured people not in hospital as the force counts "
        "slightly injured with the people who refused medical care, not that many fewer",
    )
    _check(
        int(total.dgt_deaths_30d) > int(total.dgt_deaths_24h)
        and int(total.gu_deaths_after_24h) > 0
        and int(total.gu_crashes) > int(total.gu_crashes_with_victim)
        and int(total.dgt_crashes) >= int(total.dgt_crashes_with_victim_24h),
        "barcelona",
        "both sources record deaths after the first 24 hours, and the force's crash table "
        "holds crashes without a victim",
    )
    return SimpleNamespace(**locals())


def _barcelona_dgt_notes() -> str:
    """The technical note on the Guàrdia Urbana's counts against DGT's records of the city."""
    d = _barcelona_dgt_facts()
    t, months = d.total, d.months
    later = int(t.gu_deaths_after_24h)
    rows = pd.DataFrame(
        {
            "Month": [calendar.month_name[int(month)] for month in months.month]
            + [f"All of {d.year}"],
            "Crashes with a victim: Guàrdia Urbana": [
                *months.gu_crashes_with_victim,
                t.gu_crashes_with_victim,
            ],
            "Crashes with a victim: DGT": [
                *months.dgt_crashes_with_victim_24h,
                t.dgt_crashes_with_victim_24h,
            ],
            "Victims: Guàrdia Urbana": [*months.gu_victims, t.gu_victims],
            "Victims: DGT": [*months.dgt_victims_24h, t.dgt_victims_24h],
        }
    )
    return (
        f'<h3 id="{BCN_DGT_NOTES}">The counts against DGT\'s records of the city</h3>'
        "<p>DGT's national records hold Barcelona's crashes too, under the city's municipality "
        "code, but they share no identifier with the Guàrdia Urbana's tables, so the two are "
        "compared only in totals by month, each under its own definitions. In "
        f"{d.year} the force recorded {_fmt_int(t.gu_crashes_with_victim)} crashes with a "
        f"victim, and DGT's records hold {_fmt_int(t.dgt_crashes_with_victim_24h)} with a "
        f"victim within 24 hours; the victims number {_fmt_int(t.gu_victims)} against "
        f"{_fmt_int(t.dgt_victims_24h)}, the seriously injured "
        f"{_fmt_int(t.gu_serious_injuries)} against {_fmt_int(t.dgt_hospitalised_24h)} people "
        "in hospital for more than 24 hours, and the deaths within 24 hours "
        f"{_fmt_int(t.gu_deaths_24h)} against {_fmt_int(t.dgt_deaths_24h)}.</p>"
        "<p>The definitions differ in what they count as an injury and when they stop counting "
        "deaths. DGT's definition counts an injured person who was not in hospital for more "
        "than 24 hours only if the health services attended them "
        '(<a href="#definitions">definitions</a>), while the force counts as slightly injured '
        f"{_fmt_int(t.gu_refused_care)} people who refused medical care, the only casualties "
        f"its person table records in {_fmt_int(t.gu_crashes_refused_care_only)} crashes. Yet "
        f"DGT's records hold {_fmt_int(t.dgt_not_hospitalised_24h)} injured people who were "
        "not in hospital for more than 24 hours against the force's "
        f"{_fmt_int(t.gu_slight_injuries)} slightly injured, so either they count those people "
        "too, or they hold about as many other casualties that the force's file lacks, or some "
        "of each; the totals cannot tell which. DGT also counts deaths within 30 days, "
        f"{_fmt_int(t.dgt_deaths_30d)} in the city. The force's person table records "
        f"{_count_word(later)} death{'s' if later != 1 else ''} after the first 24 hours, "
        "without saying how long after, and its crash table counts "
        f"{'them' if later != 1 else 'it'} among the seriously injured.</p>"
        "<p>Month by month the counts of crashes with a victim differ by at most "
        f"{_fmt_int(d.widest_gap)} ({_fmt_pct(d.widest_share)} of DGT's count), except in "
        f"{d.exception_month}, when the force recorded "
        f"{_fmt_int(d.exception.gu_crashes_with_victim)} and DGT's records hold "
        f"{_fmt_int(d.exception.dgt_crashes_with_victim_24h)}, "
        f"{_fmt_pct(d.exception_excess - 1)} more; neither file says why. The counts of "
        "victims differ more from month to month, by up to "
        f"{_fmt_int(d.widest_victim_gap)} outside {d.exception_month}, and the differences "
        "offset over the year. Close totals do not show that the two files hold the same "
        "crashes: with no shared identifier, crashes that one holds and the other lacks could "
        "offset one another, and the slight injuries above leave that open.</p>"
        + table(
            rows,
            f"Crashes with a victim and victims by month, Barcelona city, {d.year}: the Guàrdia "
            "Urbana's records and DGT's. Both sources count victims at 24 hours, and DGT's "
            "crashes are those with a victim within 24 hours; the force's victims include people "
            "who refused medical care.",
            {
                "Crashes with a victim: Guàrdia Urbana": "int",
                "Crashes with a victim: DGT": "int",
                "Victims: Guàrdia Urbana": "int",
                "Victims: DGT": "int",
            },
            data=("bcn_vs_dgt_month", "the two sources by month"),
        )
    )


def page_barcelona(captions: dict[str, str]) -> str:
    f = _barcelona_facts()
    crash_all, rear_end, catching_up = f.crash_all, f.rear_end, f.catching_up
    notes = f'<a href="data.html#{BCN_NOTES}">technical notes</a>'
    body = summary(
        f"The Guàrdia Urbana, Barcelona's city police, recorded {_fmt_int(f.n_crashes)} crashes "
        f"in {f.year}: every crash it attended, with the people it recorded in each. Of the "
        f"{_fmt_int(f.labelled)} people whose outcome was recorded, "
        f"{_fmt_pct(f.severe_people / f.labelled)} were seriously injured (more than 24 hours in "
        f"hospital) or killed. Pedestrians ({_fmt_pct(f.pedestrian.share)}) and motorcyclists "
        f"({_fmt_pct(f.motorcycle.share)}) were far more often seriously hurt than car drivers "
        f"({_fmt_int(f.car_driver.events)} of {_fmt_int(f.car_driver.n)}, "
        f"{_fmt_pct(f.car_driver.share, 2)}). These are shares of people in recorded crashes, "
        'not rates per journey. <a href="severity.html">Spain\'s '
        'figures</a> (deaths within 30 days) and <a href="catalonia.html">Catalonia\'s</a> '
        "(deaths within 24 hours) cover different sets of crashes."
    )

    # A plain superlative only where a test tells the first group apart from every other one (for
    # the age bands, the facts check that it does).
    tied_users, pedestrian = f.tied_road_users, f.pedestrian
    body += (
        '<h2 id="road-users">Pedestrians were '
        f"{'among the road users' if len(tied_users) else 'the road users'} "
        "most often seriously hurt</h2>"
    )
    users_ranking = (
        "Among road users, the share seriously injured or killed is highest for pedestrians: "
        f"{_fmt_pct(pedestrian.share)} (95% interval "
        f"{_interval(pedestrian.ci_low, pedestrian.ci_high)}; Figure "
        f"{figure_ref('bcn1_severity_by_road_user')})."
    )
    if len(tied_users):
        next_users = [
            f"{_road_users(level)} ({_fmt_int(row.events)} of {_fmt_int(row.n)})"
            for level, row in tied_users.iterrows()
        ]
        users_ranking += (
            " With these numbers that share cannot be told apart from "
            f"{_apart_from(tied_users, f.road_users)} {_join(next_users)}."
        )
    below = [_road_users(level) for level in f.riders_below.index]
    if len(below) == len(f.riders):
        riders_text = " and lower than that of motorcyclists, each beyond chance"
    elif below:
        riders_text = (
            f"; of the {_count_word(len(f.riders))}, only "
            f"{'that' if len(below) == 1 else 'those'} of {_join(below)} "
            f"{'is' if len(below) == 1 else 'are'} lower than that of motorcyclists beyond "
            "chance"
        )
    else:
        riders_text = ", but none of them can be told apart from that of motorcyclists"
    body += (
        f"<p>{users_ranking} The shares for {_join(f.rider_shares)} are higher than that of car "
        f"drivers{riders_text}.</p>"
    )
    body += figure(
        "bcn1_severity_by_road_user",
        "Dot chart of the share of people seriously or fatally injured, by road user, with 95% "
        "intervals; pedestrians "
        f"{'are among the highest' if len(tied_users) else 'have the highest share'}",
        captions,
    )
    sex_ratio, sex_low, sex_high = (_fmt_dec(value, 2) for value in f.sex_ratio)
    body += (
        '<h2 id="age">People aged 75 and over were the age group most often seriously hurt</h2>'
        f"<p>Of the people aged 75 and over in these crashes, {_fmt_pct(f.oldest.share)} were "
        "seriously injured or killed (95% interval "
        f"{_interval(f.oldest.ci_low, f.oldest.ci_high)}); in every younger age band the share "
        "lies between "
        f"{_fmt_pct(f.younger.share.min())} and {_fmt_pct(f.younger.share.max())} (Figure "
        f"{figure_ref('bcn2_severity_by_age')}). The shares "
        f"for women ({_fmt_pct(f.female.share)}) and men ({_fmt_pct(f.male.share)}) cannot be "
        f"told apart: their ratio is {sex_ratio} (95% interval {sex_low}–{sex_high}).</p>"
    )
    body += figure(
        "bcn2_severity_by_age",
        "Dot chart of the share of people seriously or fatally injured, by age band, with 95% "
        "intervals; the share is highest at 75 and over",
        captions,
    )

    # A plain superlative only where a test tells the first crash type apart from every other.
    tied = f.tied_types
    body += (
        '<h2 id="serious-injury-by-type-of-crash">Crashes in which a pedestrian was struck were '
        f"{'among the most' if len(tied) else 'most'} often serious</h2>"
    )
    struck = f.struck
    ranking = (
        f"Among crash types with at least {MIN_N} crashes, the share is highest when a "
        f"pedestrian was struck: {_fmt_pct(struck.share)} (95% interval "
        f"{_interval(struck.ci_low, struck.ci_high)}; Figure "
        f"{figure_ref('bcn4_crash_severity_by_type')})."
    )
    if len(tied):
        next_types = [
            f"{_crash_type(level)} ({_fmt_pct(row.share)} of {_fmt_int(row.n)})"
            for level, row in tied.iterrows()
        ]
        ranking += (
            " With these numbers that share cannot be told apart from "
            f"{_apart_from(tied, f.crash_types)} {_join(next_types)}."
        )
    body += (
        f"<p>Of the {_fmt_int(f.n_crashes)} crashes, including those in which nobody was hurt, "
        f"{_fmt_pct(crash_all.share)} had at least one serious or fatal injury. That is more than "
        "the share of people, because one seriously injured person places a crash in the group. "
        f"{ranking}</p>"
    )
    body += figure(
        "bcn4_crash_severity_by_type",
        "Dot chart of the share of crashes with a serious or fatal injury, by crash type, with "
        "95% intervals; crashes in which a pedestrian was struck "
        f"{'are among the highest' if len(tied) else 'have the highest share'}",
        captions,
    )
    body += (
        "<p>One crash-type code may record the outcome rather than a kind of crash. The Guàrdia "
        "Urbana codes rear-end collisions with its own two terms, one of them for a multiple "
        f"collision, but in {_fmt_int(catching_up.n)} crashes it used the Catalan file's term "
        f"for one, and {_fmt_int(catching_up.events)} of those had a serious or fatal injury, "
        f"against {_fmt_int(f.own_events)} of the {_fmt_int(f.own_n)} with its own terms. The "
        "page counts all three as rear-end collisions, which had a serious or fatal injury in "
        f"{_fmt_pct(rear_end.share)} of {_fmt_int(rear_end.n)} crashes.</p>"
    )

    most_recorded = _cause(f.most_recorded.label)[0]
    most_serious, tied_causes = f.most_serious, f.tied_causes
    next_text = (
        " With so few crashes that share cannot be told apart from "
        f"{_apart_from(tied_causes, f.by_share)} {_causes_by_list(tied_causes)}."
        if len(tied_causes)
        else ""
    )
    alc_ratio, alc_low, alc_high = (_fmt_dec(value, 2) for value in f.alc_ratio)
    body += (
        f'<h2 id="causes">The police recorded {esc(most_recorded)} more often than any other '
        "cause</h2>"
    )
    body += (
        "<p>For most crashes the Guàrdia Urbana records one or more driver or pedestrian causes, "
        "such as lack of attention, or contributing factors, such as alcohol or the state of the "
        "road. They are the police's classification after attending the crash, not causal "
        "estimates. They are also recorded for the crash as a whole, so a cause cannot be tied "
        "to the driver or vehicle concerned, or to the person who was hurt. "
        f"{esc(most_recorded[:1].upper() + most_recorded[1:])} was recorded in "
        f"{_fmt_int(f.most_recorded.n)} crashes.</p>"
        f"<p>Among causes recorded in at least {MIN_N} crashes, the share with a serious or "
        f"fatal injury was highest for {esc(_cause(most_serious.label)[0])}: "
        f"{_fmt_pct(most_serious.share)} of {_fmt_int(most_serious.n)} crashes (95% interval "
        f"{_interval(most_serious.ci_low, most_serious.ci_high)}, or "
        f"{_interval(f.selected_low, f.selected_high)} allowing for its being the highest of "
        f"{_fmt_int(len(f.causes))} causes), against {_fmt_pct(crash_all.share)} of all "
        f"crashes.{next_text}</p>"
        f"<p>Alcohol was recorded in {_fmt_int(f.alc_night.n)} crashes, "
        f"{_fmt_pct(f.alc_night.share)} of them at night, against "
        f"{_fmt_pct(f.other_night.share)} of the other crashes. Crashes with alcohol recorded "
        f"were serious or fatal in {_fmt_pct(f.alc_serious.share)} of cases "
        f"({_fmt_int(f.alc_serious.events)} of {_fmt_int(f.alc_serious.n)}), against "
        f"{_fmt_pct(f.other_serious.share)} of the other crashes, a difference the data cannot "
        f"tell from chance (ratio {alc_ratio}, 95% interval {alc_low}–{alc_high}). The {notes} "
        f"list every cause recorded in at least {MIN_N} crashes; the others are in the "
        '<a href="tables/bcn_crash_severity_share.csv">table of crashes with a serious or '
        "fatal injury</a>.</p>"
    )
    d = _barcelona_dgt_facts()
    body += limitation(
        "The records cover one year in one city, so they show no change over time, and they "
        "share no identifier with the Catalan file or the records of DGT, Spain's traffic "
        "authority. Over the year DGT's "
        f"records of the city hold {_fmt_int(d.total.dgt_crashes_with_victim_24h)} crashes "
        f"with a victim within 24 hours against the force's "
        f"{_fmt_int(d.total.gu_crashes_with_victim)}, but "
        f"{_fmt_int(d.exception.dgt_crashes_with_victim_24h)} against "
        f"{_fmt_int(d.exception.gu_crashes_with_victim)} in {d.exception_month}, and close "
        "totals do not show that the two hold the same crashes "
        f'(<a href="data.html#{BCN_DGT_NOTES}">technical notes</a>).'
    )
    body += downloads(
        [
            ("bcn_person_severity_share", "injury by person group"),
            ("bcn_people_by_severity", "people by recorded outcome"),
            ("bcn_crash_severity_share", "crashes with a serious or fatal injury"),
            ("bcn_cause_profiles", "alcohol- and speed-recorded crashes"),
            ("mq_bcn_structure", "record counts by table"),
            ("mq_bcn_count_semantics", "how the crash table's counts are read"),
            ("bcn_vs_dgt_month", "counts beside DGT's records of the city, by month"),
        ],
        method=(
            f"data.html#{BCN_NOTES}",
            "people left out, rear-end codes, DGT's records and recorded causes",
        ),
    )
    return render_page(
        "barcelona",
        f"Crashes and casualties in Barcelona, {f.year}",
        f"Every crash Barcelona's city police attended in {f.year}, with the people recorded in "
        "each: who was seriously hurt, in which kinds of crash, and the causes the police "
        "recorded.",
        body,
    )


def _barcelona_notes() -> str:
    """The people the shares leave out, the counts by road user, age and sex, the crashes
    without a victim, the three rear-end codes, the counts against DGT's records of the city and
    every cause recorded in at least ``MIN_N`` crashes."""
    f = _barcelona_facts()
    page = f'<a href="barcelona.html">{TITLES["barcelona"]}</a>'
    left_out = f"the {_fmt_int(f.not_recorded)} people whose outcome was not recorded" + (
        f" and {_count_word(f.natural)} death{'s' if f.natural > 1 else ''} the police recorded "
        "as natural"
        if f.natural
        else ""
    )
    driver_status, mediate_status = f.driver_status, f.mediate_status
    # The summary's shares, against the same shares with the people whose outcome was not
    # recorded counted in as not seriously hurt.
    car_driver = f.car_driver
    published = _join(
        [
            _fmt_pct(f.severe_people / f.labelled),
            _fmt_pct(f.pedestrian.share),
            _fmt_pct(f.motorcycle.share),
            _fmt_pct(car_driver.share, 2),
        ]
    )
    return (
        f'<h2 id="{BCN_NOTES}">{TITLES["barcelona"]}: the people left out, the rear-end codes, '
        "DGT's records of the city and the recorded causes</h2>"
        f"<p>These notes support {page}. How the records' blank counts and recorded causes are "
        'read is set out under <a href="#records">Reading police crash records</a>. The Guàrdia '
        "Urbana's crash, person, vehicle and cause tables are linked by a crash number; the "
        "record counts by table are in the downloads of that page.</p>"
        '<h3 id="barcelona-people">Serious or fatal injury by road user, age and sex</h3>'
        "<p>A person counts as seriously injured after more than 24 hours in hospital, and the "
        f"shares put serious and fatal injuries together. They leave out {left_out}. The crash "
        "table's deaths and serious injuries match the people recorded with those outcomes in "
        "every crash, so by its count none of the people without a recorded outcome died or was "
        "seriously injured. Counted in as not seriously hurt, they would give shares of "
        f"{_fmt_pct(f.severe_share_all)} overall, "
        f"{_fmt_pct(f.pedestrian.share_incl_unrecorded)} for pedestrians, "
        f"{_fmt_pct(f.motorcycle.share_incl_unrecorded)} for motorcyclists and "
        f"{_fmt_pct(car_driver.share_incl_unrecorded, 2)} for car drivers "
        f"({_fmt_int(car_driver.events)} of {_fmt_int(car_driver.n_incl_unrecorded)}), against "
        f"{published}.</p>"
        "<p>The crash and person tables disagree on slight injuries: in "
        f"{_fmt_int(f.minor_short)} crashes the crash table counts "
        f"{_fmt_int(f.minor_missing)} more slightly injured people than the person table "
        f"holds, {_fmt_int(f.minor_most)} of them in a single crash.</p>"
        + "<p>The shares for every road user, age band and sex, for groups of at least "
        f'{MIN_N} people, are in the <a href="tables/bcn_person_severity_share.csv">table of '
        "injury by person group</a>, with the shares that count in the people without a "
        f"recorded outcome. The figure by age leaves out the {_fmt_int(f.no_age)} people whose "
        "outcome was recorded but not their age, "
        f"{_count_word(f.no_age_severe) if f.no_age_severe else 'none'} of them seriously or "
        "fatally injured.</p>"
        + '<h3 id="barcelona-crashes">Crashes without a victim, and the three rear-end codes</h3>'
        f"<p>The police recorded no victim in {_fmt_int(f.no_victim)} of the "
        f"{_fmt_int(f.n_crashes)} crashes they attended. Among the crashes with a victim, "
        f"{_fmt_pct(f.injury_share)} had a serious or fatal injury, against "
        f"{_fmt_pct(f.crash_all.share)} of all crashes.</p>"
        "<p>The rear-end group joins three codes: the Guàrdia Urbana's own code for a rear-end "
        f"collision ({_fmt_int(f.single.events)} of {_fmt_int(f.single.n)} crashes with a "
        "serious or fatal injury), its code for a multiple one "
        f"({_fmt_int(f.multiple.events)} of {_fmt_int(f.multiple.n)}) and the Catalan file's "
        f"term for one ({_fmt_int(f.catching_up.events)} of {_fmt_int(f.catching_up.n)}). The "
        f"term is far more often serious ({_fmt_pct(f.catching_up.share)}, against "
        f"{_fmt_pct(f.own_events / f.own_n)} under the force's own two codes), so it may "
        "record the outcome rather than a kind of crash. It was used for collisions of three "
        f"or more vehicles too ({_fmt_int(f.catching_up_several.n)} crashes, "
        f"{_fmt_int(f.catching_up_several.events)} of them serious or fatal), so the force's "
        "code for a multiple collision belongs in the group as well.</p>"
        + _barcelona_dgt_notes()
        + f'<h3 id="barcelona-causes">Every cause recorded in at least {MIN_N} crashes</h3>'
        f"<p>No driver cause is recorded for {_fmt_int(driver_status.get('blank', 0))} crashes "
        f"and only “not determined” for {_fmt_int(driver_status.get('not_determined', 0))}; "
        f"contributing factors are recorded for {_fmt_int(mediate_status.get('recorded', 0))} "
        f"and a pedestrian cause for {_fmt_int(f.with_pedestrian_cause)}. A crash can have "
        "several causes, recorded for the crash as a whole. The causes recorded in fewer than "
        f'{MIN_N} crashes are in the <a href="tables/bcn_crash_severity_share.csv">table of '
        "crashes with a serious or fatal injury</a>.</p>"
        + table(
            _cause_rows(f.causes),
            f"Crashes by recorded cause and the share with a serious or fatal injury, with 95% "
            f"intervals, Barcelona, {f.year} (causes recorded in at least {MIN_N} crashes; a "
            "crash can have several).",
            {"Crashes": "int", "Serious or fatal": "int", "Share": "pct"},
        )
    )


def technical_notes(captions: dict[str, str]) -> str:
    """The two regional pages' technical notes, one section each, for the methodology page."""
    return _catalonia_notes(captions) + _barcelona_notes()
