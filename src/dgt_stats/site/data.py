"""Methodology: definitions, rates and denominators, the police crash records, the checks on the
data, reproduction, reuse and each page's technical notes.

What each source is, what it covers and what it cannot show is on the sources page; this page
says how the results are produced from them.
"""

from __future__ import annotations

import inspect
import math
import re

import pandas as pd

from dgt_stats import (
    codes,
    crash_cells,
    dgt_coding,
    dgt_places,
    dictionary,
    features,
    io_exposure,
    io_traffic,
    labels,
    regions,
    risk_trends,
    road_class,
    severity_model,
    validate,
)
from dgt_stats import figures as figure_data
from dgt_stats.derive import ROAD_GROUP_BY_TYPE
from dgt_stats.edm2018 import SURVEY_YEAR as MADRID_SURVEY_YEAR
from dgt_stats.emef import distance
from dgt_stats.microdata.ml import features as catalan_features
from dgt_stats.microdata.ml import recording
from dgt_stats.paths import KM_RELEASE_YEARS, MICRODATA_YEARS, RAW_DATA_DIR
from dgt_stats.site.components import (
    ALL_PAGES,
    DEFINITION_IDS,
    DOCS_URL,
    REPO_URL,
    _fmt_dec,
    _fmt_int,
    _fmt_pct,
    _join,
    _pct_at_most,
    downloads,
    esc,
    facts,
    figure,
    figure_ref,
    read_table,
    render_page,
    summary,
)
from dgt_stats.site.regional import _road_type_facts
from dgt_stats.site.regional_common import _year_label, ca

TITLES = dict(ALL_PAGES)
# A circumstance field unrecorded in more than this share of crashes counts as often unrecorded.
MOSTLY_BLANK = 0.3
# A field above that share by less than this is named as only just above it.
JUST_ABOVE = 0.01
# Two shares at a junction closer than this are "close" (the corrected Catalan share and the rest
# of Spain's, as on the severity page).
CLOSE_SHARE = 0.02
# A field recorded in more than this share of crashes in every year counts as always recorded.
ALWAYS_RECORDED = 0.99
# A year in which more than this share of the crashes on numbered Basque roads are coded municipal
# is one of the years of that code.
BASQUE_MUNICIPAL_YEAR = 0.05
# Fields of DGT's records that describe every crash, named in the missing-values figure's text.
CORE_FIELDS = {
    "DIA_SEMANA": "day",
    "ZONA": "zone",
    "TIPO_VIA": "road type",
    "TIPO_ACCIDENTE": "crash type",
}
NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
}


def _fail(claim: str) -> None:
    raise ValueError(f"methodology page: the tables no longer support: {claim}")


def _require(checks: dict[str, bool]) -> None:
    failed = [claim for claim, holds in checks.items() if not holds]
    if failed:
        _fail(", ".join(failed))


def _span(years: pd.Series) -> str:
    return f"{int(years.min())}–{int(years.max())}"


def _runs(years) -> str:
    """Years as runs: '2016–2020 and 2022'."""
    runs: list[list[int]] = []
    for year in sorted({int(y) for y in years}):
        if runs and year == runs[-1][-1] + 1:
            runs[-1].append(year)
        else:
            runs.append([year])
    return _join([f"{r[0]}–{r[-1]}" if len(r) > 1 else str(r[0]) for r in runs])


def _words(number: int) -> str:
    """A count under ten in words, as in running prose."""
    return NUMBER_WORDS.get(number, _fmt_int(number))


def _manifest() -> pd.DataFrame:
    return pd.read_csv(RAW_DATA_DIR / "manifest.csv")


# ----------------------------------------------------------------------------- definitions
def _definitions() -> str:
    semantics = read_table("mq_bcn_count_semantics").set_index("check").value
    no_victim = int(semantics["blank cells in Numero_victimes"])
    _require({"some Barcelona crashes record no victim": no_victim > 0})
    victims = read_table("validation")
    victims = victims[victims.check == "victim_total"].pivot_table(
        index="year", columns="unit", values="actual"
    )
    later = 1 - victims.deaths_24h.sum() / victims.deaths_30d.sum()
    _require({"some deaths within 30 days occur after the first day": later > 0})
    # The records' urban zone codes: crossings (2), streets (3), urban motorways and dual
    # carriageways (4).
    urban_parts = sorted(int(code) for code in read_table("speed_urban_parts").code)
    _require(
        {"the urban zone holds streets, crossings and urban motorways": urban_parts == [2, 3, 4]}
    )
    # DGT's names for the road types behind the three kinds of road the pages compare.
    names = codes.labels_for("TIPO_VIA")
    kinds = {
        kind: [names[str(code)] for code, group in ROAD_GROUP_BY_TYPE.items() if group == kind]
        for kind in ("motorway", "dual_carriageway", "conventional")
    }
    _require(
        {
            "motorways are DGT's autopistas, with a toll or free, dual carriageways its autovías, "
            "and conventional roads its conventional roads, with one carriageway or two, and its "
            "roads for motor vehicles": kinds
            == {
                "motorway": ["Autopista de peaje", "Autopista libre"],
                "dual_carriageway": ["Autovía"],
                "conventional": [
                    "Vía para automóviles",
                    "Carretera Convencional de doble calzada",
                    "Carretera Convencional de calzada única",
                ],
            }
        }
    )
    items = [
        (
            "95% interval",
            "The range printed beside an estimate to allow for chance. It is built so that, over "
            "many repetitions, 95 in 100 such ranges would hold the true value; statisticians "
            "call it a confidence interval. Where it includes 1 for a ratio, or 0 for a change, "
            "the data cannot tell the difference from none.",
        ),
        (
            "Injury crash",
            "A crash on a public road in which at least one person is killed or injured. The "
            "national records and series of DGT, Spain's traffic authority, count only injury "
            "crashes, and DGT's definition counts an injured person who was not in hospital for "
            "more than 24 hours only if the health services attended them. Barcelona's crash "
            "table also holds crashes the "
            f"Guàrdia Urbana attended in which nobody was hurt ({_fmt_int(no_victim)} in its "
            "year), and it counts people who refused medical care as slightly injured.",
        ),
        (
            "Death",
            "A death within 30 days of the crash, DGT's consolidated definition, used for the "
            "national series and rates. The Catalan file counts deaths within 24 hours; "
            "Barcelona's records keep deaths within 24 hours apart from later deaths, and the "
            "analysis of people counts both. In DGT's national records for "
            f"{_span(victims.index.to_series())}, {_fmt_pct(later)} of the deaths within 30 days "
            "occurred after the first 24 hours, so the two definitions are never combined.",
        ),
        (
            "Serious injury",
            "Admission to hospital for more than 24 hours; any other injury is slight. The "
            "Catalan file and Barcelona's crash table classify at 24 hours, so a person who "
            "died later counts there as seriously injured. The Catalan file holds crashes with "
            "a death or serious injury (serious and fatal crashes); those in which nobody died "
            "within 24 hours are non-fatal.",
        ),
        (
            "Fatal share",
            "The share of a set of crashes in which someone died. In Catalonia it is taken among "
            "the crashes with a death or serious injury and, unless the text says otherwise, "
            "counts deaths within 24 hours; in DGT's national records it is taken among all "
            "injury crashes and counts deaths within 30 days. For Barcelona the site gives a "
            "serious-or-fatal share instead: of the people whose outcome was recorded, or of the "
            "crashes the police attended, the share with a serious or fatal injury.",
        ),
        (
            "Zone",
            "DGT's grouping of roads into interurban roads and urban roads. Its urban roads are "
            "streets, urban crossings (stretches of interurban roads through towns) and urban "
            "motorways and dual carriageways. The Catalan file also distinguishes roads through "
            "towns, which count as urban in comparisons with DGT's records.",
        ),
        (
            "Motorway",
            'An <span lang="es">autopista</span>, with or without a toll: a road for motor '
            "vehicles alone, with separate carriageways for the two directions. No other road "
            "crosses it on the level, and the land beside it has no access to it.",
        ),
        (
            "Dual carriageway",
            'An <span lang="es">autovía</span>: like a motorway, a road with separate '
            "carriageways for the two directions that no other road crosses on the level, but "
            "the land beside it has limited access to it. A conventional road with two "
            "carriageways is not counted as one.",
        ),
        (
            "Conventional road",
            "Any other road that is not a street, a service road, a slip road or a track, with "
            "one carriageway or two. The study counts roads for motor vehicles "
            '(<span lang="es">vías para automóviles</span>) with them.',
        ),
        ("Driver involved", "The driver of a vehicle in an injury crash, injured or not."),
        (
            "Licence holder",
            "A holder of a driving permit in DGT's census, counted on 31 December of the year. "
            "Rates for car drivers count holders of a car (B) licence; those for all "
            "motor-vehicle drivers, holders of a licence of any class.",
        ),
        (
            "Crash frequency",
            "How often a group appears in injury crashes relative to a measure of its exposure, "
            "such as kilometres driven, fuel sold or licence holders.",
        ),
        (
            "Severity",
            "How serious the outcome is once a crash, or a person in one, is already in the "
            "records: deaths per injury crash, deaths per driver involved, the fatal share of "
            "serious crashes. A death rate per unit of exposure is crash frequency multiplied "
            "by severity.",
        ),
        (
            "Recorded factor",
            "A circumstance the police record about a crash, such as alcohol, inappropriate speed "
            "or distraction (Barcelona's records call them causes). It is a police judgement or, "
            "for DGT's alcohol counts, a test result, not a finding by this study that the "
            "circumstance caused the crash.",
        ),
        (
            "Association",
            "A statistical relationship in observed records. Every comparison on the site "
            "between an outcome and a circumstance is an association; none is an estimate of a "
            "causal effect, which would need a design that these records do not provide.",
        ),
        (
            "Odds ratio",
            "A comparison of two groups of crashes by the odds of an outcome, such as a death: the "
            "crashes with it divided by the crashes without it. An odds ratio of 1 means no "
            "difference, and 2 means twice the odds. It lies further from 1 than the ratio of the "
            "two groups' shares of crashes with the outcome, by little where the outcome is rare "
            "in both. On "
            f'<a href="severity.html">{TITLES["severity"]}</a> each one compares the crashes with '
            "a circumstance against those at a reference level, with the other recorded "
            "circumstances held equal.",
        ),
        (
            "Predictive model",
            "A model judged only on records not used to fit it, and kept only if it ranks those "
            "records better than a simple table of the same data.",
        ),
        (
            "Sampling interval",
            "A 95% interval that allows only for chance: which people a survey happened to "
            "sample, and chance in the counts of crashes. It takes every other choice of the "
            "analysis as given, so the real uncertainty can be much wider.",
        ),
        (
            "Range under other assumptions",
            "The span of an estimate across the alternative assumptions tested. It carries no "
            "probability, and it is not a limit: assumptions not tested, or tested ones combined "
            "differently, could fall outside it.",
        ),
        (
            "Conditional estimate",
            "An estimate that holds only if a stated assumption holds, and is always printed with "
            "it; its sampling interval holds the assumption fixed.",
        ),
    ]
    return '<h2 id="definitions">Definitions</h2>' + facts(items, "Definitions", DEFINITION_IDS)


# ----------------------------------------------------------------------------- rates
def _rates() -> str:
    scatter = read_table("risk_dispersion").set_index("outcome")
    deaths = scatter.loc["deaths_30d"]
    _require(
        {
            "admissions and injury crashes scatter more than Poisson chance allows": all(
                float(scatter.loc[key, "dispersion_low"]) > 1
                for key in ("hospitalised_30d", "crashes")
            ),
            "deaths scatter by an estimate above Poisson chance whose interval includes chance "
            "alone": float(deaths.dispersion_low) <= 1 and float(_fmt_dec(deaths.dispersion)) > 1,
        }
    )
    # The rates per vehicle on the road are the vehicles page's: vehicles involved in crashes,
    # whoever was killed or hurt, and their own occupants killed, over the circulating fleet.
    per_vehicle = read_table("q6_rates_2022")
    road_types = read_table("road_class_risk")
    road_types = road_types[road_types.deaths_per_bn_km.notna()]
    _require(
        {
            "the rates per vehicle count vehicles involved in crashes, or their occupants killed, "
            "over the circulating fleet": set(per_vehicle.measure)
            == {"injury_involvement", "fatal_involvement", "occupant_deaths"}
            and per_vehicle.per_100k_vehicles.notna().all()
            and bool(per_vehicle.denominator.str.startswith("circulating fleet").all()),
            "of the rates by vehicle type, those of occupants killed, and no other, have intervals "
            "that allow for several deaths in one crash": bool(
                (per_vehicle.dispersion.notna() == (per_vehicle.measure == "occupant_deaths")).all()
                and per_vehicle.dispersion.max() > 1
            ),
            "the comparison by road type allows for several deaths in one crash": bool(
                (road_types.deaths_squared_sum > road_types.deaths).all()
            ),
        }
    )
    denominators = [
        (
            "Per resident",
            "The burden of road deaths on a population, most of whom were not travelling at "
            "the time. A rate per resident falls when people travel less.",
        ),
        (
            "Per licence holder",
            "Counts only drivers: on the drivers page, car drivers involved in injury crashes, "
            "injured or not.",
        ),
        (
            "Per vehicle on the road",
            "Counts the vehicles of each type involved in crashes, whoever was killed or hurt, "
            "or, where stated, their own occupants killed, against DGT's circulating fleet of "
            "that type.",
        ),
        (
            "Per tonne of road fuel",
            "Tonnes of petrol and diesel sold: the only yearly series of traffic that covers "
            "every road.",
        ),
        (
            "Per vehicle-kilometre",
            "The Ministerio de Transportes' measurements on State, regional and provincial "
            "interurban roads, and DGT's estimates by vehicle type from inspection odometer "
            "readings. Kilometres by driver age share out DGT's car kilometres with the average "
            "of two working-day travel surveys' age profiles, the Barcelona area's (EMEF) and "
            f"Madrid's ({MADRID_SURVEY_YEAR}), each applied to Spain's population.",
        ),
        (
            "Per driver involved",
            "Deaths among the drivers involved in injury crashes: how often involvement ends in "
            "death. It needs no measure of travel.",
        ),
    ]
    since_2019 = f'<a href="long-run.html#since-{risk_trends.BASE_YEAR}">{TITLES["long-run"]}</a>'
    return (
        '<h2 id="rates">Rates, denominators and intervals</h2>'
        "<p>Each rate pairs a count with a denominator meant to contain it:</p>"
        + facts(denominators, "Denominators")
        + "<p>Pedestrians and cyclists hold no licence for the trip in which they are hurt and "
        "travel in no registered vehicle, so the rates per licence holder and per vehicle do not "
        "count them; the rates per resident, per tonne of road fuel and per kilometre measured "
        "on interurban roads count their deaths with everyone else's. Road fuel stands in for "
        "the kilometres driven on all roads, and the kilometres "
        "by driver age carry two regional surveys to Spain; neither can be tested for Spain as "
        "a whole. Some rates do not fully meet the rule, and the page of each analysis says "
        "so: rates per resident count visitors' deaths, rates per licence holder count drivers "
        "with a foreign licence or none, rates by vehicle type count foreign vehicles, "
        "the kilometres by vehicle type include "
        "Spanish vehicles' driving abroad, and interurban deaths are compared with "
        "national road fuel only as a check.</p>"
        "<h3>How often crashes happen and how deadly they are</h3>"
        "<p>A death rate measured against traffic combines two quantities that can move "
        "separately: deaths per kilometre (or per tonne of fuel) equal injury crashes per "
        "kilometre multiplied by deaths per injury crash. If fewer slight-injury crashes are "
        "recorded, crashes per kilometre fall and deaths per crash rise by the same factor. The "
        "count of deaths does not depend on that recording, so the death rate is the firmer "
        "measure and its split the more fragile reading, though until "
        f"{risk_trends.DEATHS_30D_COUNTED_FROM - 1} DGT estimated the deaths after the first 24 "
        'hours. The split is applied on <a href="long-run.html">'
        f'{TITLES["long-run"]}</a>, <a href="drivers.html">{TITLES["drivers"]}</a> and '
        f'<a href="vehicles.html">{TITLES["vehicles"]}</a>.</p>'
        "<h3>Intervals and ordinary year-to-year variation</h3>"
        "<p>Rates carry 95% intervals that treat counts as Poisson with a known denominator, "
        "except those of a year's occupant deaths by vehicle type and of the comparison by road "
        "type, which also allow for several deaths in one crash "
        '(<a href="#vehicle-kilometres">vehicle types</a>, '
        '<a href="long-run.html#road-types">road types</a>); '
        "ratios of two rates carry log-normal intervals.</p>"
        "<p>Spain's yearly counts of people admitted to hospital and of injury crashes vary around "
        "their trend more than Poisson chance allows. The variance of deaths is an estimated "
        f"{_fmt_dec(deaths.dispersion)} times what chance alone gives, but the 95% interval of "
        f"that estimate ({_fmt_dec(deaths.dispersion_low)}–{_fmt_dec(deaths.dispersion_high)}) "
        f"includes chance alone. Changes against {risk_trends.BASE_YEAR} are read against "
        f"intervals widened for each count's own scatter ({since_2019}).</p>"
    )


# ----------------------------------------------------------------------------- records
def _code_list(numbers: list[int]) -> str:
    """Codes as runs: '7, 8 and 10–14'."""
    runs: list[list[int]] = []
    for number in sorted(numbers):
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    return _join([f"{r[0]}–{r[-1]}" if len(r) > 2 else ", ".join(map(str, r)) for r in runs])


def _pct_range(values: pd.Series) -> str:
    """'94%', or '92%–95%' when the values round apart."""
    low, high = _fmt_pct(values.min(), 0), _fmt_pct(values.max(), 0)
    return low if low == high else f"{low}–{high}"


def _none(count: object) -> str:
    """A count in running prose, with no crash as "none"."""
    return "none" if int(count) == 0 else _fmt_int(count)


def _series(items: list[str]) -> str:
    """Items in running text, set apart by a comma or semicolons where one holds an "and"."""
    if len(items) < 2 or not any(" and " in item for item in items):
        return _join(items)
    mark = "," if len(items) == 2 else ";"
    return f"{mark} ".join(items[:-1]) + f"{mark} and {items[-1]}"


def _chain(rows: pd.DataFrame) -> str:
    """One road group's moves in one region and zone (rows of ``dgt_audit_road_breaks``), each run
    of consecutive years as one: 'from none in 2019 to 232 in 2020 and none in 2021'."""
    runs: list[list] = []
    for row in rows.sort_values("year").itertuples():
        if runs and int(row.year) == int(runs[-1][-1].year) + 1:
            runs[-1].append(row)
        else:
            runs.append([row])
    return _series(
        [
            f"from {_none(run[0].before)} in {int(run[0].year) - 1} to "
            + _join([f"{_none(row.after)} in {int(row.year)}" for row in run])
            for run in runs
        ]
    )


def _moved_group(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows that stand for one region's moves in one zone (``dgt_audit_road_breaks``): those of
    the road group flagged in the most years. The build stops unless every other flagged group
    moves against it in the same year, so that a text that gives its moves leaves none out."""
    group = rows.groupby("road_group").year.nunique().idxmax()
    own = rows[rows.road_group.eq(group)]
    others = rows[~rows.road_group.eq(group)]
    _require(
        {
            f"the moves between road groups on {rows.zone.iloc[0]} roads in "
            f"{regions.possessive(rows.community.iloc[0])} records are all into or out of one "
            "group": set(others.year) <= set(own.year) and bool(others.partner.eq(group).all())
        }
    )
    return own


def _group_crashes(group: str, zone: str, named: str) -> str:
    """The crashes of a road group in a zone, as the coding breaks name them; ``named`` is the
    group the sentence has just named."""
    if group == "other":
        owner = "its" if named == group else "the “other” group's"
        return (
            f"{owner} interurban crashes" if zone == "interurban" else f"{owner} crashes in towns"
        )
    roads = crash_cells.ROAD_TYPES[group].lower()
    return (
        f"interurban crashes on {roads}" if zone == "interurban" else f"crashes on {roads} in towns"
    )


def _there_and_back(rows: pd.DataFrame) -> list[str]:
    """The numbered roads that a region's records take out of a road group in one year and put back
    in the next, from the group's rows of ``dgt_audit_road_breaks``: one clause for each such
    year."""
    names = {key: label.lower() for key, label in crash_cells.ROAD_TYPES.items()}
    by_year = rows.set_index("year").sort_index()
    clauses = []
    for year in by_year.index:
        if year + 1 not in by_year.index:
            continue
        gone, back = by_year.loc[year], by_year.loc[year + 1]
        roads = [road for road, _, _ in dgt_coding.recoded_roads(gone)]
        returned = {road for road, _, _ in dgt_coding.recoded_roads(back)}
        if (
            roads
            and set(roads) == returned
            and gone.partner == back.partner
            and gone.after < gone.before
            and back.after > back.before
        ):
            clauses.append(
                f"{regions.possessive(gone.community)} records code "
                f"{_join([f'the {road}' for road in roads])} as {names[gone.partner]} in {year} and "
                f"as {names[gone.road_group]} in {year - 1} and {year + 1}"
            )
    return clauses


def _emptied_for_good(rows: pd.DataFrame, explored: pd.DataFrame) -> list[str]:
    """The road types on which a region's records hold no crash from one year on, with the numbered
    roads they code as another type instead, from a group's rows of ``dgt_audit_road_breaks`` and
    the crash explorer's table: one clause for each."""
    names = {key: label.lower() for key, label in crash_cells.ROAD_TYPES.items()}
    clauses = []
    for _, row in rows[rows.after.eq(0)].iterrows():
        roads = [road for road, _, _ in dgt_coding.recoded_roads(row)]
        later = explored[
            explored.community.eq(row.community)
            & explored.road_type.eq(crash_cells.ROAD_TYPES[row.road_group])
            & explored.year.ge(row.year)
        ]
        if roads and later.empty:
            clauses.append(
                f"{regions.possessive(row.community)} records code "
                f"{_join([f'the {road}' for road in roads])} as {names[row.partner]} from "
                f"{row.year} and no crash on {names[row.road_group]} from then on"
            )
    return clauses


def _pct_range_dec(values: pd.Series) -> str:
    """'0.7%', or '0.6%–0.8%' when the values round apart: shares under a few per cent."""
    low, high = _fmt_pct(values.min(), 1), _fmt_pct(values.max(), 1)
    return low if low == high else f"{low}–{high}"


def _regime_move(rows: pd.DataFrame, level: str) -> str:
    """A level's odds ratio in the full model and refitted without a set of records, from
    ``q3_regime_sensitivity``'s rows indexed by level: '0.76 to 0.78'."""
    row = rows.loc[level]
    return f"{float(row.odds_ratio):.2f} to {float(row.odds_ratio_without):.2f}"


def _move_words(move: str) -> str:
    """A move of :func:`_regime_move` in words: 'goes from 0.76 to 0.78', or 'stays at 2.15' where
    the two round alike."""
    before, after = move.split(" to ")
    return f"stays at {before}" if before == after else f"goes from {move}"


def _refit_moves(rows: pd.DataFrame) -> str:
    """One term's odds ratios in the two full models and refitted without a set of records, from
    its rows of ``q3_regime_sensitivity`` indexed by outcome: 'goes from 0.70 to 0.69 for a death
    and from 0.88 to 0.87 for a death or a hospitalisation', or 'stays at 1.45 for a death' where
    the two round alike."""
    parts = []
    for outcome, words in (("fatal", "a death"), ("serious", "a death or a hospitalisation")):
        parts.append((_move_words(_regime_move(rows, outcome)), words))
    (first, death), (second, serious) = parts
    verb = first.split()[0]
    if second.startswith(verb):
        second = second.removeprefix(f"{verb} ")
    return f"{first} for {death} and {second} for {serious}"


def _by_city(rows: pd.DataFrame, words) -> str:
    """Rows of ``q3_city_junction_hour`` as a list of cities, those in Catalonia last: 'Bilbao in
    2021–2024, Ceuta in 2020 and, in Catalonia, Terrassa in 2018'. ``words`` gives a city's years
    from its rows."""
    named = {city: f"{city} in {words(part)}" for city, part in rows.groupby("city", sort=True)}
    catalan = set(rows.city[rows.province.isin(dgt_coding.CATALAN_PROVINCES)])
    others = [text for city, text in named.items() if city not in catalan]
    inside = [text for city, text in named.items() if city in catalan]
    if not (others and inside):
        return _join(others + inside)
    return f"{', '.join(others)} and, in Catalonia, {_join(inside)}"


def _covered_towns() -> str:
    """The towns whose crashes the records hold in some years and hardly in others, and what that
    does to the crashes in towns of their regions and of Spain (``dgt_places.town_coverage``): one
    item of the coding breaks."""
    coverage = read_table("dgt_audit_town_coverage")
    low = coverage[coverage.low_year.astype(bool)]
    changed = coverage[coverage.name.isin(low.name)]
    towns = low.name.nunique()
    covered = int((coverage.groupby("name").crashes.max() >= dgt_places.COVERED_CRASHES).sum())
    others = changed[~changed.low_year.astype(bool)]
    severe = float(low.severe_crashes.sum() / low.crashes.sum())
    severe_others = float(others.severe_crashes.sum() / others.crashes.sum())
    moves = dgt_places.region_moves(coverage)
    # Spain's crashes in towns from the first year to the last, with those towns and without them.
    spain = read_table("dgt_audit_recodings").set_index("year").sort_index().urban_crashes
    without = spain - changed.groupby("year").crashes.sum()
    first, last = int(spain.index.min()), int(spain.index.max())
    rise = float(spain.loc[last] / spain.loc[first]) - 1
    fall = 1 - float(without.loc[last] / without.loc[first])
    _require(
        {
            "some towns' records hold far fewer crashes in some years than in others, and through "
            "those towns the crashes in towns of whole regions move": towns > 0
            and not moves.empty
            and bool((moves.share.abs() >= dgt_places.REGION_MOVE).all()),
            "in those towns' low years a larger share of the crashes recorded had a death or a "
            "hospital admission within 24 hours than in their other years": severe
            > 2 * severe_others,
            "Spain's crashes in towns rise from the first year to the last, and fall without those "
            "towns": rise > 0 and fall > 0,
        }
    )
    examples = [
        f"{row.name} ({_fmt_int(row.low)}{' crashes' if i == 0 else ''} in {int(row.low_year)} and "
        f"{_fmt_int(row.high)} in {int(row.high_year)})"
        for i, row in enumerate(dgt_places.widest_ranges(coverage, 3).itertuples(index=False))
    ]
    where = [
        f"{_region_name(name)} ({_join([str(int(year)) for year in rows.year])})"
        for name, rows in moves.groupby("community", sort=True)
    ]
    return (
        "<li>The towns whose crashes the records cover change from year to year: of the "
        f"{_fmt_int(covered)} municipalities with {_fmt_int(dgt_places.COVERED_CRASHES)} or more "
        f"crashes in towns in some year, {_fmt_int(towns)} have a year with less than a "
        f"{_fraction(dgt_places.LOW_YEAR_SHARE)} as many as their largest, such as "
        f"{_join(examples)}. "
        "Through those municipalities the crashes in towns change by "
        f"{_fmt_pct(dgt_places.REGION_MOVE, 0)} or more from the year before in {_series(where)}, "
        f"and Spain's rise {_fmt_pct(rise)} from {first} to {last} where without them they fall "
        f"{_fmt_pct(fall)}. Neither the crashes in towns nor shares of them can be compared across "
        f"those years: in the low years {_fmt_pct(severe, 0)} of the crashes in towns recorded for "
        "those municipalities had a death or a hospital admission within 24 hours, against "
        f"{_fmt_pct(severe_others, 0)} in their other years "
        '(<a href="tables/dgt_audit_town_coverage.csv">crashes in towns by municipality, year and '
        "month</a>).</li>"
    )


def _admission_steps() -> str:
    """The cities whose records count far fewer people admitted to hospital per crash from one year
    to the next while their crashes hold (``dgt_places.admission_steps``): one item of the coding
    breaks."""
    admissions = read_table("dgt_audit_town_admissions")
    steps = dgt_places.admission_steps(admissions)
    chance = admissions[admissions.step.astype(bool)].p_value
    pairs = int(admissions.compared.astype(bool).sum())
    # The four months on each side of the turn of the year show whether the fall comes with it.
    _require(
        {
            "some cities' people admitted per crash fall by more than a third from one year to the "
            "next while their crashes hold, each from the first months of the year": not steps.empty
            and bool((steps.first_months < 2 / 3 * steps.last_months).all())
            and bool((steps.crashes >= dgt_places.CRASHES_HELD * steps.crashes_before).all()),
            "chance does not explain any of those falls among all the pairs of years compared": len(
                chance
            )
            == len(steps)
            and bool((chance * pairs < dgt_places.STEP_LEVEL).all()),
        }
    )
    cities = []
    for name, rows in steps.groupby("name", sort=True):
        years = [
            f"{int(row.year)} ({_fmt_int(row.admitted_before)}"
            f"{'' if cities or i else ' people'} to {_fmt_int(row.admitted)}, with "
            f"{_fmt_int(row.crashes_before)} and {_fmt_int(row.crashes)}"
            f"{'' if cities or i else ' crashes'})"
            for i, row in enumerate(rows.sort_values("year").itertuples(index=False))
        ]
        cities.append(f"{name} city's {'' if cities else 'records '}of {_join(years)}")
    # The step inside the trend that the admissions of the base year close on the long-run page.
    trend = read_table("risk_dispersion").set_index("outcome").loc["hospitalised_30d"]
    step = dgt_places.trend_step(admissions, int(trend.first_year), int(trend.last_year))
    since = f'<a href="long-run.html#since-{risk_trends.BASE_YEAR}">{TITLES["long-run"]}</a>'
    return (
        "<li>The people admitted to hospital per crash fall by more than a "
        f"{_fraction(dgt_places.STEP_FALL)} from one year to the next, while the crashes hold and "
        "by more than chance explains, in "
        f"{_series(cities)}. Each fall comes with the turn of the year, and a fall like that, with "
        "as many crashes, is read here as a change in how the records count the people admitted "
        '(<a href="tables/dgt_audit_town_admissions.csv">people admitted by city, year and month'
        f"</a>). They are not compared across those years in those cities, and {since} says what the "
        f"change in {step['name']} city's records in {int(step.year)} does to the yearly fall in "
        "Spain's admissions.</li>"
    )


def _road_type_breaks() -> str:
    """The records' changes of road type, three items of the coding breaks: the Catalan
    conventional roads, the Catalan records' moves into and out of the "other" road group, and the
    moves of the other regions' records, the last two as ``dgt_coding.road_group_breaks`` finds
    them."""
    coding = read_table("gen_coding_by_region").set_index(["region", "year"]).sort_index()
    cat, rest = coding.loc["Catalonia"], coding.loc["Spain outside Catalonia"]
    switch = int(cat[cat.road_type_5_dual_carriageway.eq(0)].index.min())
    until = cat.loc[: switch - 1]
    rest_dual = rest.road_type_5_dual_carriageway
    # The "other" road group of derive.py, and its last code, labelled "other" itself.
    other_codes = sorted(code for code, group in ROAD_GROUP_BY_TYPE.items() if group == "other")
    road_types = codes.labels_for("TIPO_VIA")
    moves = read_table("dgt_audit_road_breaks")
    catalan = moves[moves.community.eq("Catalonia")]
    into_other = {zone: _moved_group(rows) for zone, rows in catalan.groupby("zone")}
    # The year whose Catalan records code no crash as on an urban street, the year after it, and
    # how the association analysis reads that year's streets (``features.road_codes``).
    streets = catalan[catalan.road_group.eq("urban_street")].set_index("year").sort_index()
    _require(
        {
            "in one year the Catalan records code no crash as on an urban street": int(
                streets.after.eq(0).sum()
            )
            == 1
        }
    )
    street_year = int(streets.index[streets.after.eq(0)][0])
    every_cell = read_table(crash_cells.NAME)
    explored = every_cell[
        every_cell.community.eq("Catalonia")
        & every_cell.road_type.eq(crash_cells.ROAD_TYPES["urban_street"])
        & every_cell.year.eq(street_year)
    ]
    catalan_other = int(cat.road_type_14_other.loc[street_year])
    all_other = catalan_other + int(rest.road_type_14_other.loc[street_year])
    road_read = read_table("q3_road_coding").set_index(["region", "year"])
    streets_read = int(road_read.recoded.sum())
    detectors = read_table("dgt_audit_detectors")
    street_share = detectors.street_coded_other / detectors.street_crashes
    street_rows = detectors.streets_coded_other.astype(bool)
    # The moves of the other regions' records, and the roads they take out of a group for a year.
    elsewhere = moves[~moves.community.eq("Catalonia")]
    regional, returned = [], []
    for community, rows in elsewhere.groupby("community", sort=True):
        phrases: list[str] = []
        named = ""
        for zone, in_zone in rows.groupby("zone", sort=True):
            own = _moved_group(in_zone)
            group = str(own.road_group.iloc[0])
            verb = "" if phrases else "go "
            phrases.append(f"{_group_crashes(group, zone, named)} {verb}{_chain(own)}")
            returned += _there_and_back(own) + _emptied_for_good(own, every_cell)
            named = group
        regional.append(f"in {regions.possessive(community)}, {_series(phrases)}")
    # The Basque records' interurban moves are of the road type: in each of their years the crashes
    # on the measured networks that DGT codes only as "other" (code 14) change by at least half the
    # move, the same way. The name rule that reads a Basque road's owner (``dgt_coding.NAME_RULES``)
    # reads no road type, so it neither explains nor undoes them.
    basque_name = "Basque Country"
    basque = elsewhere[elsewhere.community.eq(basque_name) & elsewhere.zone.eq("interurban")]
    basque_moves = basque[basque.road_group.eq("other")].set_index("year")
    other_kinds = read_table("road_class_other_roads")
    coded_other = (
        other_kinds[
            other_kinds.community.eq(basque_name)
            & other_kinds.road_type.eq(road_class.OTHER_ROAD_TYPE)
        ]
        .groupby("year")
        .injury_crashes.sum()
    )
    _require(
        {
            "until the switch the Catalan records use the dual-carriageway code for conventional "
            "roads": bool(
                (
                    until.road_type_6_single_carriageway < 0.01 * until.road_type_5_dual_carriageway
                ).all()
            )
            and bool((cat.loc[switch:].road_type_5_dual_carriageway == 0).all()),
            "elsewhere the dual-carriageway code holds steady": float(
                rest_dual.max() / rest_dual.min()
            )
            < 1.5,
            "the group's codes are DGT's service and slip roads, local tracks, enclosed areas, "
            "cycle paths and tracks, and 'other', in that order": [
                road_types.get(str(code)) for code in other_codes
            ]
            == [
                "Vía de servicio",
                "Ramal de enlace",
                "Camino vecinal",
                "Recinto delimitado",
                "Vía ciclista",
                "Senda ciclable",
                "Otro",
            ],
            "the Catalan records' moves are into and out of the 'other' group, on interurban roads "
            "and in towns": set(into_other) == {"interurban", "urban"}
            and all(set(rows.road_group) == {"other"} for rows in into_other.values()),
            "the 'other' group takes the Catalan urban streets of the one year, and the records "
            "code as many crashes on urban streets the year after as the year before": explored.empty
            and set(streets.partner) == {"other"}
            and list(streets.index) == [street_year, street_year + 1]
            and int(streets.after.loc[street_year + 1])
            > 0.9 * int(streets.before.loc[street_year]),
            "that year's code-14 crashes are mostly Catalan": catalan_other > 0.75 * all_other,
            "the association analysis reads as urban streets only the Catalan street crashes "
            "coded 'other' in that year": streets_read > 0
            and int(road_read.loc[("Catalonia", street_year), "recoded"]) == streets_read
            and {int(year) for year in detectors.year[street_rows]} == {street_year},
            "every region named has a move": len(regional) == elsewhere.community.nunique() > 0,
            "the Basque records' interurban moves between road groups are moves into or out of "
            "DGT's road type 'other' on the measured networks, by at least half of each move": not (
                basque_moves.empty
            )
            and set(basque.year) == set(basque_moves.index)
            and all(
                {year - 1, year} <= set(coded_other.index)
                and (float(coded_other.loc[year]) - float(coded_other.loc[year - 1]))
                * (float(row.after) - float(row.before))
                > 0
                and abs(float(coded_other.loc[year]) - float(coded_other.loc[year - 1]))
                >= abs(float(row.after) - float(row.before)) / 2
                for year, row in basque_moves.iterrows()
            ),
        }
    )
    severity = f'<a href="severity.html">{TITLES["severity"]}</a>'
    other_code = other_codes[-1]
    basque_clause = (
        "Basque interurban moves are of roads coded only as “other” "
        f"(code {road_class.OTHER_ROAD_TYPE}), which stay out of both classes of the road-type "
        "comparison"
    )
    roads_moved = f"{_series([*returned, f'the {basque_clause}'])}."
    return (
        f"<li>Until {switch - 1} DGT's records for the Catalan provinces code almost every crash on "
        "a conventional road as a conventional road with a dual carriageway "
        f"({_fmt_int(until.road_type_5_dual_carriageway.loc[switch - 1])} such crashes in "
        f"{switch - 1}, {_fmt_int(until.road_type_6_single_carriageway.loc[switch - 1])} on single "
        f"carriageways); from {switch} they use the single-carriageway code instead. Elsewhere the "
        f"dual-carriageway code holds between {_fmt_int(rest_dual.min())} and "
        f"{_fmt_int(rest_dual.max())} crashes a year.</li>"
        "<li>Those records also move crashes into and out of the “other” road group (codes "
        f"{_code_list(other_codes)}: service roads, slip roads, local tracks, enclosed areas, cycle "
        "paths and roads DGT records only as “other”): its interurban crashes go "
        f"{_chain(into_other['interurban'])}, and its crashes in towns "
        f"{_chain(into_other['urban'])}. In {street_year} they code no crash as on an urban street, "
        f"against {_fmt_int(streets.before.loc[street_year])} in {street_year - 1} and "
        f"{_fmt_int(streets.after.loc[street_year + 1])} in {street_year + 1}, and "
        f"{_fmt_int(catalan_other)} of the {_fmt_int(all_other)} crashes in Spain with code "
        f"{other_code}, “other” itself, are theirs. The association analysis reads the "
        f"{_fmt_int(streets_read)} on their urban streets as on streets ({severity}), by a rule "
        f"read on every province and year: code {other_code} on more than "
        f"{_fmt_pct(features.STREETS_CODED_OTHER_SHARE, 0)} of the street crashes, as in the four "
        f"Catalan provinces that year ({_pct_range(street_share[street_rows])}) and nowhere else "
        f"(at most {_fmt_pct(street_share[~street_rows].max(), 0)}).</li>"
        f"<li>The records of {_words(len(regional))} other regions move crashes from one road "
        f"group to another: {_series(regional)}. {roads_moved[:1].upper()}{roads_moved[1:]} Road "
        "groups are not compared across those years in those regions "
        '(<a href="tables/dgt_audit_road_breaks.csv">moves between road groups by region, zone and '
        "year</a>).</li>"
    )


def _coding_breaks() -> str:
    """The coding breaks of the police records: a reference list that puts first what moves a count
    or a share a reader could compare, then the latest year's changes, the codes some places use
    their own way, and the fields no analysis reads. The source register holds the longer account
    of each."""
    # The junction flag, by province and year, from the DGT microdata audit.
    junctions = read_table("dgt_audit_junction_coding")
    inverted = junctions[junctions.junction_flag_inverted.astype(bool)]
    flip = int(inverted.year.min())
    catalan_rows = junctions.catalan.astype(bool)
    totals = [
        "crashes",
        "at_junction",
        "at_junction_type_not_specified",
        "away_from_junction",
        "away_with_junction_type",
    ]
    cat_j = junctions[catalan_rows].groupby("year")[totals].sum()
    rest_j = junctions[~catalan_rows].groupby("year")[totals].sum()
    cat_share = cat_j.at_junction / cat_j.crashes
    rest_share = rest_j.at_junction / rest_j.crashes
    blank_at = cat_j.at_junction_type_not_specified / cat_j.at_junction
    typed_away = cat_j.away_with_junction_type / cat_j.away_from_junction
    after_years = [int(year) for year in cat_share.loc[flip:].index]
    matched = dgt_coding.catalan_junction_years(junctions)
    flipped = matched[matched.junction_flag_inverted.astype(bool)]
    compared = flipped.iloc[0]
    # The years whose Catalan records count only crashes within a junction at one (2021), and the
    # earlier years, which count those within 50 m of one too, as the Catalan file's codes show.
    narrow = matched[matched.dgt_at_junction_matches.eq("within a junction")]
    narrow_years = [int(year) for year in narrow.year]
    wider = matched[~matched.junction_flag_inverted.astype(bool) & ~matched.year.isin(narrow_years)]
    before = [year for year in cat_share.loc[: flip - 1].index if int(year) not in narrow_years]
    # How the association analysis reads those province-years (``features.junction_codes``). It
    # leaves out DGT's placeholder records (``dgt_coding.placeholder_records``), all Catalan.
    recodings = read_table("dgt_audit_recodings").set_index("year")
    placeholders = int(recodings.placeholder_records.sum())
    placeholder_years = [int(y) for y in recodings.index[recodings.placeholder_records > 0]]
    read = read_table("q3_junction_coding").set_index(["region", "year"])
    read_cat = read.loc["Catalonia"]
    read_rest = read.loc["rest of Spain"]
    near = read_cat.near_junction_fields
    near_others = near.loc[: flip - 1].drop(index=narrow_years)
    narrow_with_near = (read_cat.flagged_at + near) / read_cat.crashes
    # Outside the inverted province-years, the one whose junction flag disagrees most often with
    # its junction type, both ways: crashes at a junction without one, and away with one.
    consistent = junctions[~junctions.junction_flag_inverted.astype(bool)].assign(
        mixed=lambda t: t.at_junction_type_not_specified + t.away_with_junction_type
    )
    mixed = consistent.loc[consistent.mixed.idxmax()]
    mixed_other_years = consistent[
        (consistent.province == mixed.province) & (consistent.year != mixed.year)
    ]
    # The detectors of DGT's coding changes, read on every province and year: the junction flag
    # (the audit's junction table), the streets coded "other", the State's roads coded off the
    # measured networks, the owner recodes and the placeholder records (the detectors table). A
    # year of records whose detectors find other province-years than expected stops the build.
    detectors = read_table("dgt_audit_detectors")
    _require(dgt_coding.detector_checks(detectors, junctions, read_table("dgt_audit_recodings")))
    junction_share = junctions.away_with_junction_type / junctions.away_from_junction
    inverted_rows = junctions.junction_flag_inverted.astype(bool)
    _require(
        {
            "the province-year whose junction flag disagrees most with its junction type does so "
            "both ways, below the share that marks an inverted flag": int(
                mixed.at_junction_type_not_specified
            )
            > 0
            and int(mixed.away_with_junction_type) > 0
            and float(mixed.away_with_junction_type)
            < features.INVERTED_TYPE_SHARE * float(mixed.away_from_junction),
            "in that province's other years the flag and the junction type always agree": bool(
                (mixed_other_years.mixed == 0).all()
            ),
            "the junction flag is inverted in the four Catalan provinces only, every year from "
            "the break": set(inverted.province) == set(junctions[catalan_rows].province)
            and set(inverted.year) == set(after_years)
            and len(inverted) == junctions[catalan_rows].province.nunique() * len(after_years),
            "the Catalan share coded at a junction jumps at the break, and elsewhere it stays "
            "put": float(cat_share.loc[flip:].min()) > float(cat_share.loc[: flip - 1].max()) + 0.1
            and float(rest_share.max() - rest_share.min()) < 0.03,
            "from the break the Catalan crashes coded at a junction carry no junction type, and "
            "most coded away from one carry one": float(blank_at.loc[flip:].min()) > 0.9
            and float(typed_away.loc[flip:].min()) > 0.5,
            "elsewhere a junction type away from a junction is rare": float(
                (rest_j.away_with_junction_type / rest_j.away_from_junction).max()
            )
            < 0.05,
            "the association analysis reads the flag the other way round in exactly the inverted "
            "province-years, in every crash but the placeholder records it leaves out": int(
                read.recoded.sum()
            )
            == int(inverted.crashes.sum()) - placeholders
            and int(read.crashes_in_inverted_province_years.sum())
            == int(inverted.crashes.sum()) - placeholders
            and set(placeholder_years) <= set(after_years)
            and [int(y) for y in read_cat.index[read_cat.recoded > 0]] == after_years,
            "read that way, the Catalan share at a junction is close to the rest of Spain's in "
            "the same years": float(
                (
                    read_cat.loc[after_years].share_at_junction
                    - read_rest.loc[after_years].share_at_junction
                )
                .abs()
                .max()
            )
            < CLOSE_SHARE,
            "in one earlier year DGT's Catalan junction count matches the Catalan file's crashes "
            "within a junction, in the others those within or near one": len(narrow_years) == 1
            and not wider.empty
            and bool((wider.dgt_at_junction_matches == "within or near a junction").all()),
            "that year more Catalan crashes coded away from a junction carry junction fields than "
            "in all the other years before the break together": float(near.loc[narrow_years].min())
            > float(near_others.sum()),
            "the share range named for the earlier years leaves that year out, and the year lies "
            "below it": float(cat_share.loc[narrow_years].max())
            < float(cat_share.loc[before].min()),
            "in the inverted years DGT's junction crashes are the Catalan file's crashes between "
            "junctions, and before them never": not flipped.empty
            and bool((flipped.dgt_at_junction_matches == "between junctions").all())
            and bool(
                (
                    matched[~matched.junction_flag_inverted.astype(bool)].dgt_at_junction_matches
                    != "between junctions"
                ).all()
            ),
        }
    )
    # The Catalan records of the year that counts the pedestrians struck among the vehicles
    # (``features.pedestrians_among_vehicles``): the share of the crashes with a pedestrian struck
    # that have one vehicle, by year, there and in the rest of Spain, and the crashes whose vehicle
    # count the association analysis leaves unread.
    counted = detectors[detectors.pedestrians_among_vehicles.astype(bool)]
    counted_year = int(counted.year.iloc[0])
    struck = (
        detectors.assign(catalan=detectors.province.isin(dgt_coding.CATALAN_PROVINCES))
        .groupby(["catalan", "year"])[["pedestrian_crashes", "pedestrian_one_vehicle"]]
        .sum()
    )
    one_vehicle = struck.pedestrian_one_vehicle / struck.pedestrian_crashes
    one_other_years = one_vehicle.loc[True].drop(counted_year)
    # The province with the next lowest share, whose counts the analysis reads as recorded.
    as_recorded = detectors[~detectors.pedestrians_among_vehicles.astype(bool)]
    as_recorded = as_recorded.assign(
        share=as_recorded.pedestrian_one_vehicle / as_recorded.pedestrian_crashes
    ).set_index("province_name")
    next_lowest = str(as_recorded.share.idxmin())
    beside = as_recorded.drop(index=next_lowest)
    unread_levels = read_table("q3_recording_regime").set_index(["predictor", "level"])
    vehicles_unread = unread_levels.loc[("vehicles", features.NOT_READ)]
    _require(
        {
            "in every other year, and elsewhere in every year, nearly all the crashes with a "
            "pedestrian struck have one vehicle": float(one_other_years.min()) > 0.9
            and float(one_vehicle.loc[False].min()) > 0.9,
            "the association analysis leaves the vehicle count unread in exactly the crashes with "
            "a pedestrian struck of the records that count the pedestrians in it": int(
                vehicles_unread.crashes
            )
            == int(counted.pedestrian_crashes.sum()),
            "the province with the next lowest share has fewer such crashes with one vehicle in "
            "every year than the other provinces together": float(
                as_recorded.share.loc[next_lowest].max()
            )
            < float(beside.pedestrian_one_vehicle.sum() / beside.pedestrian_crashes.sum()) - 0.1,
        }
    )
    recodes_item = _owner_recodes(detectors)
    severity = f'<a href="severity.html">{TITLES["severity"]}</a>'
    catalonia = f'<a href="catalonia.html">{TITLES["catalonia"]}</a>'
    register = (
        f'<a href="{DOCS_URL}/data_sources.md#coding-breaks-between-years">source register</a>'
    )
    # The Servei Català de Trànsit file's own break, from the tables behind the Catalonia page.
    road = _road_type_facts(read_table("cat_fatal_share"))
    # The conventional roads' group: the roads for motor vehicles and both kinds of conventional road
    # (``derive.ROAD_GROUP_BY_TYPE``).
    conventional = [c for c, group in ROAD_GROUP_BY_TYPE.items() if group == "conventional"]
    kinds = [codes.labels_for("TIPO_VIA").get(str(code), "").lower() for code in conventional]
    _require(
        {
            "the conventional roads' group holds the roads for motor vehicles and conventional "
            "roads with one carriageway or two": sorted(kinds)
            == [
                "carretera convencional de calzada única",
                "carretera convencional de doble calzada",
                "vía para automóviles",
            ],
        }
    )
    recoded_year, recodings = _recodings()
    return (
        '<h3 id="coding-breaks">Coding breaks in the police records</h3>'
        "<p>DGT's records do not code every field the same way in every region and year, and the "
        "towns whose crashes they cover change too. The changes that move a count or a share a "
        f"reader could compare come first, then those of {recoded_year}, the codes that some places "
        "use their own way, and last the fields that no analysis here reads. The "
        f'{register} gives the longer account of each, and the <a href="#checks-coding">checks on '
        "the data</a> name the rules that find them, read on every region, town and year, and the "
        "breaks that no rule finds.</p><ul>"
        + _covered_towns()
        + _admission_steps()
        + _road_type_breaks()
        + f"<li>From {flip} the Catalan records code the junction flag the wrong way round: the "
        "share of their crashes coded at a junction goes from between "
        f"{_fmt_pct(cat_share.loc[before].min(), 0)} and "
        f"{_fmt_pct(cat_share.loc[before].max(), 0)} a year in {cat_share.index.min()}–"
        f"{flip - 1} ("
        + _join([f"{_fmt_pct(cat_share.loc[y], 0)} in {y}" for y in narrow_years])
        + ", under the narrower definition below) to "
        + _join([f"{_fmt_pct(cat_share.loc[y], 0)} in {y}" for y in after_years])
        + ", while elsewhere it stays between "
        f"{_fmt_pct(rest_share.min(), 0)} and {_fmt_pct(rest_share.max(), 0)}, a total that hides "
        f"jumps in single cities' records (below). From {flip} their "
        "crashes coded at a junction carry no junction type (“not specified”) in "
        + (
            "every case"
            if float(blank_at.loc[flip:].min()) == 1
            else f"{_pct_range(blank_at.loc[flip:])} of cases"
        )
        + f" and {_pct_range(typed_away.loc[flip:])} of those coded away from one carry one, and "
        f"in {int(compared.year)} DGT codes {_fmt_pct(compared.dgt_share_at_junction)} of the "
        "Catalan crashes with a death or serious injury at a junction where the Servei Català de "
        f"Trànsit's file places {_fmt_pct(compared.cat_share_between_junctions)} of them between "
        "junctions. A rule read on every province and year finds the flag the wrong way round "
        f"where more than {_fmt_pct(features.INVERTED_TYPE_SHARE, 0)} of the crashes coded away "
        "from a junction carry a junction type: in the four Catalan provinces in "
        f"{_runs(after_years)} ({_pct_range(junction_share[inverted_rows])}) and in no other "
        f"province-year (at most {_fmt_pct(junction_share[~inverted_rows].max(), 0)}; "
        '<a href="tables/dgt_audit_junction_coding.csv">junction flag by province and year</a>).'
        "</li>"
        "<li>In "
        + _join([str(y) for y in narrow_years])
        + " the records use a narrower definition of a junction: DGT's count of these Catalan "
        "crashes at a junction matches the Catalan file's crashes within a junction, where in "
        + _runs(wider.year)
        + " it matches those within or within "
        + f"{dgt_coding.NEAR_JUNCTION_METRES} metres of one. That year "
        + _join([_fmt_int(near.loc[y]) for y in narrow_years])
        + " Catalan crashes coded away from a junction carry a junction type or a right-of-way "
        f"flag, against {_fmt_int(near_others.sum())} in all the other years before {flip}; "
        "counted at a junction, they bring that year's share to "
        + _join([_fmt_pct(narrow_with_near.loc[y], 0) for y in narrow_years])
        + ".</li>"
        f"<li>In {counted_year} the Catalan records count the pedestrians struck among the "
        f"vehicles: {_fmt_int(counted.pedestrian_one_vehicle.sum())} of their "
        f"{_fmt_int(counted.pedestrian_crashes.sum())} crashes with a pedestrian struck have one "
        f"vehicle, against {_pct_range(one_other_years)} in their other years and "
        f"{_pct_range(one_vehicle.loc[False])} a year elsewhere. A rule read on every province and "
        "year, fewer than "
        f"{_fmt_pct(features.PEDESTRIAN_ONE_VEHICLE_SHARE, 0)} of those crashes with one vehicle, "
        "finds the four Catalan provinces that year and no other province-year "
        '(<a href="tables/dgt_audit_detectors.csv">detectors by province and year</a>). DGT\'s '
        "yearly table of the vehicles involved holds the same units, so the check against it "
        "passes, and the association analysis leaves the vehicle count of those crashes "
        f"unread. The next lowest share is {next_lowest} province's, "
        f"{_pct_range(as_recorded.share.loc[next_lowest])} a year against "
        f"{_fmt_pct(beside.pedestrian_one_vehicle.sum() / beside.pedestrian_crashes.sum(), 0)} in "
        "the other provinces together. The files do not say what the further units are, and the "
        "analysis reads those counts as recorded.</li>"
        + _owner_break()
        + _basque_owner_break()
        + recodes_item
        + "<li>The Servei Català de Trànsit's file codes motorways and dual carriageways "
        f"as such almost only in {road.coded_period}: {_fmt_int(road.motorways[True])} of the "
        f"{_fmt_int(road.motorways.sum())} crashes it codes as on a motorway are from those "
        f"years, and {_fmt_int(road.duals[True])} of the {_fmt_int(road.duals.sum())} on a dual "
        "carriageway. In the other years it codes nearly every crash on the same roads as a "
        f"crash on a conventional road: on the {_words(road.whole_roads)} roads it codes as "
        f"motorways or dual carriageways in at least {_fmt_pct(road.whole_share, 0)} of their "
        "crashes of "
        f"{road.coded_period}, {_fmt_int(road.switched)} of the {_fmt_int(road.other_years)} "
        "crashes of the other years are coded as on conventional roads. DGT's records hold the "
        f"same crashes for {road.dgt_period} and code {_fmt_int(road.dgt_high)} of them as on "
        f"motorways or dual carriageways, against the file's {_fmt_int(road.file_high)}.</li>"
        + _condition_break()
        + "</ul>"
        + "<p>Road-type series are therefore read year by year and alongside zone, and no road-type "
        "trend is fitted. Every conventional road, with one carriageway or two, forms one group with "
        'the roads for motor vehicles (<span lang="es">vías para automóviles</span>), in comparisons '
        "of Catalonia with the rest of Spain too. The Catalan file's road types are compared only "
        f"within {road.coded_period} ({catalonia}), and the Catalan severity model's motorway and "
        "dual-carriageway terms rest almost only on those years "
        '(<a href="#how-the-model-was-built">how the model was built</a>).</p>'
        f"<p>Junction shares as published are not compared across {flip}. The association of "
        "junctions with fatal outcomes reads the flag the other way round in those "
        "province-years, which puts the Catalan share at a junction at "
        + _join(
            [f"{_fmt_pct(read_cat.loc[y, 'share_at_junction'], 0)} in {y}" for y in after_years]
        )
        + ", against "
        + _pct_range(read_rest.loc[after_years].share_at_junction)
        + f" elsewhere in Spain in the same years ({severity}). Outside those province-years "
        "the flag and the junction type disagree most often in the records for "
        f"{mixed.province_name} in {int(mixed.year)}: "
        f"{_fmt_int(mixed.at_junction_type_not_specified)} of the "
        f"{_fmt_int(mixed.at_junction)} crashes coded at a junction carry no junction type, and "
        f"{_fmt_int(mixed.away_with_junction_type)} of the {_fmt_int(mixed.away_from_junction)} "
        "coded away from one carry a junction type, while in the province's other years the two "
        "always agree. That is below the share that marks a flag as inverted, and the "
        "association analysis reads the flag there as published.</p>"
        + recodings
        + _regional_breaks()
        + _unread_fields()
    )


def _condition_break() -> str:
    """The road surface and the lighting in the Servei Català de Trànsit's file, from the table by
    year that the Catalan severity model's notes rest on (``severity_model.condition_coding``)."""
    coding = read_table("sev_condition_coding").set_index(["check", "year"])
    rain, night, city = (
        coding.loc[check]
        for check in (
            severity_model.RAIN_CODED_DRY,
            severity_model.NIGHT_CODED_DAY,
            severity_model.CITY_CODED_POOR,
        )
    )
    dry = rain.crashes_coded_so / rain.crashes
    # The first such year, or the first of all if there is none, which the checks refuse.
    dry_from = int((dry > 0.5).idxmax())
    poor_from = int((city.crashes_coded_so > 0).idxmax())
    wet, since = rain.loc[: dry_from - 1], rain.loc[dry_from:]
    turned, settled = city.loc[poor_from], city.loc[poor_from + 1 :]
    _require(
        {
            "from one year on the Catalan file codes most interurban crashes in rain as on a dry "
            "surface, and hardly any before it": bool((dry.loc[dry_from:] > 0.5).all())
            and not wet.empty
            and bool((dry.loc[: dry_from - 1] < 0.05).all()),
            "from one year on it codes nearly every night crash on Barcelona city's lit streets "
            "as poorly lit, most of them in that year and none before it": poor_from
            > int(city.index.min())
            and 0.5 * turned.crashes < turned.crashes_coded_so < turned.crashes
            and not settled.empty
            and bool((settled.crashes_coded_so >= settled.crashes - 1).all()),
            "in every year it codes some crashes between 01:00 and 04:59 as in daylight": bool(
                (night.crashes_coded_so > 0).all()
            ),
        }
    )
    model = TITLES["severity-models"]
    return (
        "<li>The Servei Català de Trànsit's file also codes the road surface and the lighting in "
        "ways that change from one year to another or that the rest of the record contradicts "
        '(<a href="tables/sev_condition_coding.csv">coding by year</a>). Of its crashes in rain on '
        f"interurban roads, {_fmt_int(wet.crashes_coded_so.sum())} of {_fmt_int(wet.crashes.sum())} "
        f"in {_span(wet.index.to_series())} and {_fmt_int(since.crashes_coded_so.sum())} of "
        f"{_fmt_int(since.crashes.sum())} in {_span(since.index.to_series())} are coded as on a dry "
        "surface; of its crashes at night on Barcelona city's lit streets, none before "
        f"{poor_from}, {_fmt_int(turned.crashes_coded_so)} of {_fmt_int(turned.crashes)} in that "
        f"year and {_fmt_int(settled.crashes_coded_so.sum())} of {_fmt_int(settled.crashes.sum())} "
        "since are coded as poorly lit; and of all its crashes between 01:00 and 04:59, when it is "
        f"dark all year, {_fmt_int(night.crashes_coded_so.sum())} of "
        f"{_fmt_int(night.crashes.sum())} are coded as in daylight. The "
        f'<a href="severity-models.html">{model}</a> reads both fields, and is refitted without '
        'them as a check (<a href="#how-the-model-was-built">how the model was built</a>).</li>'
    )


MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


# The rules read on every province and year whose expected province-years stop the build
# (``dgt_coding.detector_checks``), as the checks on the data name them, each with the words that
# every claim of the rule, and no other claim, holds.
BUILD_STOPPING_RULES = {
    "the junction flag the wrong way round": "junction flag",
    "urban streets coded “other”": "urban streets",
    "pedestrians struck counted among the vehicles": "pedestrians struck",
    "roads named A-, AP- or N- coded off the measured networks": "roads named A-, AP- or N-",
    "a region's one-year recoding of its numbered roads' owner": "numbered roads' owner",
    "the records with placeholders for a crash's circumstances": "placeholders",
    "the visibility code for “other restrictions” given in place of “unknown”": "visibility code",
    "the island code 0 outside the island provinces": "island field",
    "Barcelona's rondes coded as urban roads": "rondes",
    "the Catalan crashes on numbered roads coded as on urban crossings": "urban crossings",
}


def _recodings() -> tuple[int, str]:
    """What DGT's latest records code differently, from the counts of ``dgt_audit_recodings``
    (``dgt_coding.recodings_by_year``), and how the study reads each: the latest year, and the list
    of its changes. The source register gives the longer account of each."""
    counts = read_table("dgt_audit_recodings").set_index("year")
    year = int(counts.index.max())
    now, before = counts.loc[year], counts.loc[: year - 1]
    prior = counts.loc[year - 1]
    island_share = float(now.island_zero_mainland) / float(now.mainland_crashes)
    zero_before = [int(y) for y in before.index[before.island_zero_mainland == 0]]
    # Road owners in the Catalan records: the State's code on the roads named A-, AP- and N-, by
    # outcome, and the Generalitat's on the C- roads' deaths.
    state_share = float(now.catalan_state_road_coded_state) / float(now.catalan_state_road_crashes)
    state_before = before.catalan_state_road_coded_state / before.catalan_state_road_crashes
    severe_share = float(now.catalan_state_road_severe_coded_state) / float(
        now.catalan_state_road_severe
    )
    others_coded = int(now.catalan_state_road_coded_state) - int(
        now.catalan_state_road_severe_coded_state
    )
    others = int(now.catalan_state_road_crashes) - int(now.catalan_state_road_severe)
    others_share = others_coded / others
    others_before = (
        before.catalan_state_road_coded_state - before.catalan_state_road_severe_coded_state
    ) / (before.catalan_state_road_crashes - before.catalan_state_road_severe)
    regional_share = float(now.catalan_c_road_deaths_regional) / float(now.catalan_c_road_deaths)
    regional_before = before.catalan_c_road_deaths_regional / before.catalan_c_road_deaths
    first_year = int(before.index.min())
    # The urban crossings on the Catalan numbered roads, against the years since the records last
    # coded none, and elsewhere in Spain: the rule read on every year
    # (``dgt_coding.urban_crossing_falls``).
    falls = dgt_coding.urban_crossing_falls(counts.reset_index()).set_index("year")
    crossing, rest_crossing = falls.share, falls.rest_share
    window = pd.Index(falls.loc[year, "reference"])
    crossing_window, rest_window = crossing.loc[window], rest_crossing.loc[window]
    crossing_years = [int(y) for y in falls.index[falls.flagged.astype(bool)]]
    none_years = [int(y) for y in before.index[before.catalan_named_urban_crossing == 0]]
    # The Catalan crashes outside Barcelona city, the rondes aside, on roads the records do not
    # name, against the rest of Spain's; and the Catalan deaths the share of interurban deaths
    # outside the measured networks counts outside them.
    unnamed_share = counts.catalan_interurban_unnamed / counts.catalan_interurban_crashes
    rest_unnamed = counts.rest_interurban_unnamed / counts.rest_interurban_crashes
    unnamed_rise = unnamed_share.diff()
    near_rises = unnamed_rise.loc[: year - 1][
        unnamed_rise.loc[: year - 1] > 0.75 * float(unnamed_rise.loc[year])
    ]
    coverage = read_table("longrun_km_coverage").set_index("year")
    covered = coverage.loc[year]
    outside_share = float(covered.deaths_outside) / float(
        covered.deaths_outside + covered.deaths_counted_network
    )
    outside_if_numbered = float(
        covered.deaths_outside - now.catalan_deaths_outside_unnamed
    ) / float(covered.deaths_outside + covered.deaths_counted_network)
    # The detectors read on every province and year: the State's roads coded off the measured
    # networks, and the placeholder records by province.
    detectors = read_table("dgt_audit_detectors")
    catalan_rows = detectors[detectors.province.isin(dgt_coding.CATALAN_PROVINCES)]
    catalan_flagged = catalan_rows.state_roads_coded_other.astype(bool)
    holders = detectors[detectors.placeholder_records > 0]
    held = holders[holders.year == year].sort_values("placeholder_records", ascending=False)
    severity = f'<a href="severity.html">{TITLES["severity"]}</a>'
    long_run = f'<a href="long-run.html">{TITLES["long-run"]}</a>'
    _require(
        {
            "in the latest year a large share of crashes outside the island provinces carry the "
            "island code 0, and before it almost none": island_share > 0.1
            and bool((before.island_zero_mainland < 0.01 * before.mainland_crashes).all())
            and zero_before == list(range(int(counts.index.min()), year - 1)),
            "in the island provinces the latest year's records leave the island unrecorded, by a 0 "
            "or an empty cell, in some crashes": int(now.island_zero_islands) > 0
            and int(now.island_empty_islands) > 0,
            "the rule for the State's roads finds the four Catalan provinces in the latest year "
            "alone": bool(catalan_flagged[catalan_rows.year == year].all())
            and not bool(catalan_flagged[catalan_rows.year < year].any()),
            "the latest year's placeholder records add up over their provinces, and the rule "
            "that counts them in every province finds them in the Catalan provinces alone": int(
                held.placeholder_records.sum()
            )
            == int(now.placeholder_records)
            and set(holders.province) <= set(dgt_coding.CATALAN_PROVINCES)
            and set(holders.year) == {year},
            "the share of interurban deaths outside the measured networks leaves out the "
            "placeholder records' deaths read as interurban": int(now.placeholder_deaths_interurban)
            == int(covered.deaths_placeholder),
            "the city's crashes in DGT's interurban zone fall in the latest year, and the rule reads "
            "the named rondes among the city's interurban crashes": int(
                now.barcelona_interurban_zone
            )
            < int(prior.barcelona_interurban_zone)
            and int(now.barcelona_read_interurban)
            == int(now.barcelona_interurban_zone) + int(now.barcelona_rondes_urban_crossing)
            and int(now.barcelona_rondes_crashes) < int(prior.barcelona_rondes_crashes),
            "in the latest year the Catalan records code few crashes on roads named A-, AP- or N- "
            "as the State's, and in every year before most": state_share < 0.5
            and bool((state_before > 0.5).all()),
            "in the latest year they keep the State's code for most of those crashes with a death "
            "or an admission and almost none of the others, which before were coded like them": (
                severe_share > 0.5 > 0.05 > others_share
            )
            and bool((others_before > 0.5).all()),
            "in the latest year they code a smaller share of the C- roads' deaths as the "
            "Generalitat's than in any year before": regional_share < float(regional_before.min()),
            "in the latest year nearly every named crash on Barcelona's rondes in the city is coded "
            "as on an urban crossing, in no year before, and the rondes go unnamed in the year's "
            "last months": (
                float(now.barcelona_rondes_urban_crossing)
                > 0.9 * float(now.barcelona_rondes_crashes)
            )
            and int(before.barcelona_rondes_urban_crossing.sum()) == 0
            and int(now.barcelona_rondes_last_month) < 12
            and bool((before.barcelona_rondes_last_month == 12).all()),
            "outside the city a large part of the rondes' named crashes are coded as urban in the "
            "latest year, and nearly none before; the analysis reads all of them as interurban": (
                float(now.rondes_outside_urban) > 0.25 * float(now.rondes_outside_crashes)
            )
            and int(before.rondes_outside_urban.sum())
            < 0.01 * int(before.rondes_outside_crashes.sum())
            and int(now.rondes_read_interurban)
            == int(now.barcelona_rondes_urban_crossing) + int(now.rondes_outside_urban)
            and int(before.rondes_read_interurban.sum()) == 0,
            "the rule read on every year finds the Catalan records' fall in crashes on numbered "
            "roads coded as on urban crossings in the latest year, against the years since they "
            "last coded none so, while the rest of Spain's share stays inside its range, and finds "
            "no year that does not run to the latest": bool(falls.loc[year, "flagged"])
            and list(window)
            == [
                y
                for y in range(max(none_years, default=first_year - 1) + 1, year)
                if y not in crossing_years
            ]
            and float(crossing.loc[year]) < float(falls.loc[year, "threshold"])
            and float(rest_window.min())
            <= float(rest_crossing.loc[year])
            <= float(rest_window.max())
            and crossing_years == list(range(crossing_years[0], year + 1))
            and int(now.catalan_named_crossing_deaths) < int(prior.catalan_named_crossing_deaths),
            "in the years the Catalan records code no crash on a numbered road as on an urban "
            "crossing they name no road on an urban crossing": bool(
                (counts.loc[none_years].catalan_crossing_unnamed > 0).all()
            )
            and bool(
                (
                    counts.loc[none_years].catalan_crossing_unnamed
                    == counts.loc[none_years].catalan_crossing_crashes
                ).all()
            ),
            "in the latest year the Catalan records name no road for a larger share of their "
            "interurban crashes than in any year before, while the rest of Spain's share falls; "
            "the share has risen nearly as much from one year to the next before": float(
                unnamed_share.loc[year]
            )
            > float(unnamed_share.loc[: year - 1].max())
            and float(rest_unnamed.loc[year]) < float(rest_unnamed.loc[year - 1])
            and len(near_rises) > 0,
            "every Catalan death the share outside the measured networks counts outside them in "
            "the latest year is on a road the records do not name, and the share's table counts "
            "them": (int(now.catalan_deaths_outside_unnamed) == int(now.catalan_deaths_outside) > 0)
            and int(now.catalan_deaths_outside)
            <= int(covered.deaths_outside - covered.deaths_outside_rest),
            "the placeholder records are of the latest year only, one death each": int(
                now.placeholder_records
            )
            > 0
            and int(before.placeholder_records.sum()) == 0
            and int(now.placeholder_deaths) == int(now.placeholder_records),
        }
    )
    month = MONTH_NAMES[int(now.barcelona_rondes_last_month) - 1]
    none_text = (
        f" (in {_span(pd.Series(none_years))} they name no road on an urban crossing)"
        if none_years and none_years == list(range(none_years[0], none_years[-1] + 1))
        else ""
    )
    # The rule's reference years, which leave out the years it finds after the first.
    window_text = (
        f"each year from {int(window.min())} to {year - 1}"
        if list(window) == list(range(int(window.min()), year))
        else f"each year of {_runs(window)}"
    )
    rises = _join(
        [
            f"{_fmt_dec(100 * float(rise), 1)} in {int(rise_year)}"
            for rise_year, rise in near_rises.items()
        ]
    )
    holding = _join(
        [f"{_fmt_int(row.placeholder_records)} in {row.province_name}" for row in held.itertuples()]
    )
    # Each of the latest year's changes, and whether a rule read on every year finds it.
    items: list[tuple[bool, str]] = [
        (
            True,
            "<li>The island field carries the code 0, which DGT's dictionary does not list, in "
            f"{_fmt_int(now.island_zero_mainland)} of the {_fmt_int(now.mainland_crashes)} "
            f"crashes outside the Balearic and Canary provinces ({_fmt_pct(island_share, 0)}), "
            f"against {_fmt_int(prior.island_zero_mainland)} in {year - 1} and none in "
            f"{_runs(zero_before)}. No island applies there, so the study reads the code as “not "
            "applicable”, as it reads an empty island field. In the island provinces it reads a 0 "
            f"and an empty field alike as the island not recorded "
            f"({_fmt_int(now.island_zero_islands)} and {_fmt_int(now.island_empty_islands)} of "
            f"their {_fmt_int(now.island_crashes)} crashes).</li>",
        ),
        (
            True,
            f"<li>The Catalan records code {_fmt_int(now.catalan_state_road_coded_state)} of their "
            f"{_fmt_int(now.catalan_state_road_crashes)} interurban crashes on roads named A-, "
            f"AP- or N- as on the State's roads, {_fmt_pct(state_share, 0)}, against "
            f"{_pct_range(state_before)} in every year before, and keep that code for "
            f"{_fmt_pct(severe_share, 0)} of those with a death or a hospital admission within "
            f"30 days but {_fmt_pct(others_share, 1)} of the others. They code "
            f"{_fmt_int(now.catalan_c_road_deaths_regional)} of the "
            f"{_fmt_int(now.catalan_c_road_deaths)} deaths on the Generalitat's C- roads as on the "
            f"autonomous community's roads, {_fmt_pct(regional_share, 0)}, against "
            f"{_pct_range(regional_before)} a year before. In every year the study reads a Catalan "
            "crash on a "
            "numbered road of the State, the Generalitat or a Diputació as on the networks whose "
            f"kilometres are measured, whatever its owner code ({long_run}), so the change moves "
            "no crash on a numbered road the records name off those networks.</li>",
        ),
        (
            True,
            f"<li>They code {_fmt_int(now.barcelona_rondes_urban_crossing)} of the "
            f"{_fmt_int(now.barcelona_rondes_crashes)} crashes on Barcelona's rondes, the B-10 "
            "and B-20, inside the city as on urban crossings, and "
            f"{_fmt_int(now.rondes_outside_urban)} of the {_fmt_int(now.rondes_outside_crashes)} on "
            "their sections outside it as on urban crossings or urban motorways, where every year "
            "before codes nearly all of them as on interurban roads. Inside the city they name the "
            f"road until {month} and on no crash after it, so no rule recovers the later ones: they "
            f"name {_fmt_int(now.barcelona_rondes_crashes)} crashes there, against "
            f"{_fmt_int(prior.barcelona_rondes_crashes)} in {year - 1}, and hold "
            f"{_fmt_int(now.barcelona_interurban_zone)} of the city's crashes in the interurban "
            f"zone, against {_fmt_int(prior.barcelona_interurban_zone)}. The association analysis "
            f"({severity}), the comparison of road types and the share of interurban deaths outside "
            "the measured networks read the named ones as on interurban roads.</li>",
        ),
        (
            True,
            "<li>Outside Barcelona city, and the rondes aside, they code "
            f"{_fmt_int(now.catalan_named_urban_crossing)} of their "
            f"{_fmt_int(now.catalan_named_crashes)} crashes on numbered roads as on urban "
            f"crossings, roads through a town, {_fmt_pct(float(crossing.loc[year]))}, against "
            f"{_fmt_pct(float(crossing_window.min()))}–{_fmt_pct(float(crossing_window.max()))} "
            f"in {window_text}{none_text}; in the rest of Spain the share is "
            f"{_fmt_pct(float(rest_crossing.loc[year]))}, within its "
            f"{_fmt_pct(float(rest_window.min()))}–{_fmt_pct(float(rest_window.max()))} of those "
            "years. Deaths on those Catalan urban crossings fall from "
            f"{_fmt_int(prior.catalan_named_crossing_deaths)} in {year - 1} to "
            f"{_fmt_int(now.catalan_named_crossing_deaths)}. The records code nearly all the other "
            "crashes on those roads as on interurban roads, and no rule can tell which of them "
            f"were on an urban crossing, so DGT's interurban counts for {year}, and the study's, "
            "may include some.</li>",
        ),
        (
            False,
            "<li>Outside Barcelona city, and the rondes aside, they name no road "
            f"(“No inventariada”) for {_fmt_int(now.catalan_interurban_unnamed)} of their "
            f"{_fmt_int(now.catalan_interurban_crashes)} crashes on interurban roads, "
            f"{_fmt_pct(float(unnamed_share.loc[year]))}, against "
            f"{_fmt_pct(float(unnamed_share.loc[: year - 1].min()))}–"
            f"{_fmt_pct(float(unnamed_share.loc[: year - 1].max()))} in each year from "
            f"{first_year} to {year - 1}. No rule finds this change, because the share rose by "
            f"{_fmt_dec(100 * float(unnamed_rise.loc[year]), 1)} points in {year} but also by "
            f"{rises}. A road without a name keeps its owner code, and all "
            f"{_fmt_int(now.catalan_deaths_outside_unnamed)} Catalan deaths counted outside the "
            f"measured networks in {year} are on such roads, against "
            f"{_fmt_int(before.catalan_deaths_outside_unnamed.min())}–"
            f"{_fmt_int(before.catalan_deaths_outside_unnamed.max())} a year before: were they all "
            f"on numbered roads, {_fmt_pct(outside_if_numbered)} of the year's interurban deaths "
            f"would be outside the networks rather than {_fmt_pct(outside_share)} "
            f"({long_run}).</li>",
        ),
        (
            True,
            f"<li>Of the Catalan records, {_fmt_int(now.placeholder_records)} ({holding}) each hold "
            "one victim, who died after the first day and not within it, and one vehicle, and "
            "carry placeholders for the crash's circumstances. The study counts their deaths and "
            "does not count them as crashes, and the association analysis leaves them out, while "
            "DGT's totals, which the records are checked against, count them as crashes. The rule "
            f"that finds them by those placeholders finds none before {year} and none outside the "
            'Catalan provinces (<a href="tables/dgt_audit_detectors.csv">detectors by province and '
            "year</a>).</li>",
        ),
    ]
    basque = _basque_town_fall(counts, year)
    if basque:
        items.append((True, basque))
    unruled = [item for ruled, item in items if not ruled]
    _require(
        {
            "one change of the latest year, the rise in unnamed Catalan roads, is found by no "
            "rule, and its item says so": len(unruled) == 1
            and "No rule finds this change" in unruled[0]
            and "No inventariada" in unruled[0],
        }
    )
    return (
        year,
        f'<p id="coding-{year}">DGT\'s records of {year} change {_words(len(items))} things '
        "more. Rules read on every year of the records find "
        f"{_words(len(items) - len(unruled))} of them, and no rule finds the rise in the Catalan "
        "crashes on roads the records do not name. The yearbook flags none of them.</p><ul>"
        + "".join(item for _, item in items)
        + "</ul>",
    )


def _basque_town_fall(counts: pd.DataFrame, year: int) -> str:
    """The fall in the Basque crashes in towns that ``dgt_coding.basque_town_falls`` flags in
    ``year``, with what the records show of its recording (``dgt_places.recording_evidence``): one
    item of that year's changes, or none where the rule flags no fall. The flag adds the caveat,
    here and in the crash explorer, and stops nothing."""
    flagged = {
        int(fall["year"]): fall for fall in dgt_coding.basque_town_falls(counts.reset_index())
    }
    fall = flagged.get(year)
    if fall is None:
        return ""
    capitals = _join(
        [
            f"{name} {_fmt_int(pair[0])} to {_fmt_int(pair[1])}"
            for name, pair in fall["capitals"].items()
        ]
    )
    capital_fall = fall["capitals_total"][0] - fall["capitals_total"][1]
    town_fall = fall["urban"][0] - fall["urban"][1]
    _require(
        {
            "the Basque fall in crashes in towns is in the three capitals, while the other "
            "Basque towns' crashes rise": capital_fall >= town_fall > 0
            and fall["rest"][1] > fall["rest"][0],
        }
    )
    evidence = dgt_places.recording_evidence(
        read_table("dgt_audit_town_coverage"),
        [name for _, name in dgt_coding.BASQUE_CAPITALS.values()],
        year,
    )
    recording = (
        f"Part of the fall is in the recording: {', and '.join(evidence)}. It "
        if evidence
        else "Nothing in the records says whether the fall is in crashes or in their recording, "
        "and it "
    )
    return (
        f"<li>The Basque provinces' records hold {_fmt_int(fall['urban'][1])} crashes in towns, "
        f"{fall['fall']}% fewer than in {year - 1}, the whole fall in the three capitals "
        f"({capitals}), while their interurban crashes number "
        f"{_fmt_int(fall['interurban'][1])}, against {_fmt_int(fall['interurban'][0])}. "
        f"{recording}is not read as a change in safety.</li>"
    )


def _regional_breaks() -> str:
    """The crash type, the urban-motorway zone, the junction, the hour and the missing values where
    some records code them their own way, from the DGT microdata audit's place and fall tables
    (``dgt_coding.regional_break_checks``) and the tables by city and year."""
    places = read_table("dgt_audit_place_coding")
    falls = read_table("dgt_audit_fall_coding")
    _require(dgt_coding.regional_break_checks(places, falls))
    # What Barcelona city's records do with the crash type according to the outcome.
    city = read_table("dgt_audit_city_coding")
    _require(dgt_coding.city_checks(city))
    t = places.set_index(["place", "year"]).sort_index()
    first, last = int(places.year.min()), int(places.year.max())
    early_last = dgt_coding.EARLY_LAST_YEAR
    settled = dgt_coding.BARCELONA_SETTLED
    other_year = dgt_coding.BASQUE_OTHER_YEAR

    def count(place: str, code: str) -> pd.Series:
        return t.loc[place, code]

    def share(place: str, code: str) -> pd.Series:
        return t.loc[place, code] / t.loc[place, "crashes"]

    def span(values: pd.Series) -> str:
        low, high = _words(int(values.min())), _words(int(values.max()))
        return low if low == high else f"{low} to {high}"

    catalan = places[places.place.isin(["Barcelona city", "Catalonia outside Barcelona city"])]
    animal_from = int(catalan[catalan[f"code_{dgt_coding.ANIMAL_CODE}"] > 0].year.min())
    compared = falls.dropna(subset=["cat_file_falls"])
    bcn, madrid = "Barcelona city", "Madrid city"
    basque, andalusia = "Basque Country", "Andalusia"
    rear, other = f"code_{dgt_coding.REAR_END_CODE}", f"code_{dgt_coding.OTHER_TYPE_CODE}"
    overturn = f"code_{dgt_coding.OVERTURN_CODE}"
    struck = f"code_{dgt_coding.PEDESTRIAN_CODE}"
    head_on, side = f"code_{dgt_coding.HEAD_ON_CODE}", f"code_{dgt_coding.SIDE_CODE}"
    fall = f"code_{dgt_coding.FALL_CODE}"
    early = slice(first, early_last)
    late = slice(early_last + 1, last)
    zone_total = int(places.zone_4.sum())
    madrid_zone = count(madrid, "zone_4")
    unknown = ("weather_unknown", "surface_unknown", "alignment_unknown")
    severity = f'<a href="severity.html">{TITLES["severity"]}</a>'
    obstacle = f"code_{dgt_coding.OBSTACLE_CODE}"
    madrid_run_off = dgt_coding.run_off_share(places, madrid)
    basque_run_off = dgt_coding.run_off_share(places, basque)
    middle = slice(first + 1, other_year - 1)
    after = slice(other_year, last)
    rest = "rest of Spain"
    overturn_until = dgt_coding.BASQUE_OVERTURN_UNTIL
    # The one year of the Basque records' lighting, weather and surface "not specified".
    blank_year = dgt_coding.basque_not_specified_year(places)
    # What the Basque records' crash types do to the regressions: each crash type's odds ratio
    # refitted without them (``models.REGIMES``), the largest move rounded up to a whole per cent.
    refits = read_table("q3_regime_sensitivity")
    basque_refit = refits[
        refits.regime.eq("basque_country")
        & refits.predictor.eq("crash_type")
        & ~refits.is_nuisance.astype(bool)
    ]
    basque_types = basque_refit[basque_refit.outcome.eq("fatal")].set_index("level")
    basque_type_move = (
        math.ceil(float((basque_refit.ratio_without_to_full - 1).abs().max()) * 100) / 100
    )
    # The cities whose share of crashes at a junction jumps from one year to the next, the
    # city-years that give hour 0 to crashes coded in daylight (``features.city_coding_table``), and
    # the odds ratio each could bear on, refitted without the crashes concerned
    # (``models.CITY_REGIMES``).
    cities = read_table("q3_city_junction_hour")
    junction_jumps = cities[cities.junction_jump.astype(bool)]
    filled = cities[cities.hour_filled.astype(bool)]
    city_refits = (
        refits[~refits.is_nuisance.astype(bool)]
        .set_index(["regime", "predictor", "level", "outcome"])
        .sort_index()
    )
    junction_refit = city_refits.loc[("low_junction_years", "junction", features.AT_JUNCTION)]
    night_refit = city_refits.loc[("hour_zero_filled", "hour_band", "00-06")]
    _require(
        {
            "single cities' junction shares jump from one year to the next, in Catalonia and "
            "outside it, and some city-years give hour 0 to crashes coded in daylight, each city "
            "one the page names": not junction_jumps.empty
            and not filled.empty
            and junction_jumps.province.isin(dgt_coding.CATALAN_PROVINCES).nunique() == 2
            and bool(junction_jumps.city.fillna("").ne("").all())
            and bool(filled.city.fillna("").ne("").all()),
            "the regressions are refitted without each set of records named": set(
                features.REGIME_RECORDS
            )
            <= set(refits.regime),
            "most of those city-years' crashes at hour 0 are coded in daylight": float(
                filled.hour_zero_daylight.sum()
            )
            > 0.75 * float(filled.hour_zero.sum()),
            "refitted without the crashes of the cities' low years, the junction's odds ratio "
            "stays inside the full model's interval and below 1, and without those city-years' "
            "crashes at hour 0 that of the crashes between midnight and 06:59 stays inside its own "
            "and above 1, in both regressions": all(
                set(rows.index) == set(features.OUTCOMES)
                and bool(rows.within_full_interval.eq(True).all())
                for rows in (junction_refit, night_refit)
            )
            and bool((junction_refit.odds_ratio_without < 1).all())
            and bool((night_refit.odds_ratio_without > 1).all()),
        }
    )
    # The city-years outside Catalonia whose records fill a field in according to the outcome
    # (``features.city_year_rows``), and the Basque Country's later peak in the weather and surface
    # "unknown", which one of them makes.
    city_years = read_table("q3_city_year_recording")
    cells = features.city_years_not_read(city_years)
    flagged = city_years[city_years.not_read.astype(bool)]
    peak_columns = ("weather_unknown", "surface_unknown")
    peak_years = {int(share(basque, c).loc[first + 1 :].idxmax()) for c in peak_columns}
    peak_year = min(peak_years)
    in_basque = flagged.province.astype(str).isin(features.BASQUE_PROVINCES)
    peak_cells = flagged[in_basque & flagged.year.eq(peak_year)]
    peak_fields = {"weather_unknown": "weather", "surface_unknown": "surface"}
    # The shares that year among the Basque crashes outside those cells: their unrecorded crashes
    # leave the count and all their crashes leave the total.
    peak_crashes = (
        peak_cells.drop_duplicates(["province", "municipality", "year", "zone"])[
            ["severe_crashes", "other_crashes"]
        ]
        .sum()
        .sum()
    )
    without_peak = {
        column: (
            float(count(basque, column).loc[peak_year])
            - float(peak_cells[peak_cells.field.eq(peak_fields[column])].unrecorded.sum())
        )
        / (float(count(basque, "crashes").loc[peak_year]) - float(peak_crashes))
        for column in peak_columns
    }
    peak_city = peak_cells.city.fillna("").drop_duplicates()
    _require(
        {
            "the city-years left unread are named cities' urban streets, where the crashes without "
            "a death or a hospital admission within 24 hours leave the field unrecorded at least "
            "the rule's factor as often as those with one": not flagged.empty
            and bool(flagged.city.fillna("").ne("").all())
            and bool((flagged.zone == "street").all())
            and bool(flagged.outcome_dependent.astype(bool).all())
            and bool((flagged.ratio_severe_to_other <= 1 / features.CELL_RATIO_LIMIT + 1e-12).all())
            and bool((flagged.severe_crashes >= features.MIN_CELL_SEVERE).all())
            and bool((flagged.unrecorded >= features.MIN_CELL_UNRECORDED).all()),
            "and in each the Fisher exact test of the two shares, recomputed from the counts and "
            "corrected by Holm's method for every field of every cell with as many crashes, "
            "gives a p-value below the stated level": bool(
                (features.cell_p_holm(city_years).loc[flagged.index] < features.CELL_ALPHA).all()
            ),
            "the association analysis reads DGT's overturn code as a run-off or overturn outside "
            "the Catalan provinces, and refitted without the Basque Country's records every "
            "crash type's odds ratio stays inside the full model's interval, in both "
            "regressions": features.PREDICTORS["crash_type"]["map"][dgt_coding.OVERTURN_CODE]
            == "run-off or overturn"
            and features.CATALAN_FALL_CODE == dgt_coding.OVERTURN_CODE
            and set(basque_refit.outcome) == set(features.OUTCOMES)
            and {"run-off or overturn", "fall"} <= set(basque_types.index)
            and bool(basque_refit.within_full_interval.eq(True).all()),
            "the Basque Country's highest later shares of the weather and surface 'unknown' are "
            "in one year, which one city's block of records left unread makes: without it, that "
            "year's shares are below another later year's": len(peak_years) == 1
            and len(peak_city) == 1
            and set(peak_cells.field) >= set(peak_fields.values())
            and all(
                without_peak[c] < float(share(basque, c).loc[first + 1 :].drop(peak_year).max())
                for c in peak_columns
            ),
        }
    )
    # The crash explorer's table reads the Catalan overturn code as a fall too: no Catalan crash
    # under the overturn, and as many Catalan falls as the records code overturns and falls.
    explored = read_table(crash_cells.NAME)
    explored_types = (
        explored[explored.community.eq("Catalonia")].groupby("crash_type").injury_crashes.sum()
    )
    _require(
        {
            "the crash explorer reads the Catalan overturn code as a fall": int(
                explored_types.get(crash_cells.CRASH_TYPE_BY_CODE[dgt_coding.OVERTURN_CODE], 0)
            )
            == 0
            and int(explored_types.get(crash_cells.CRASH_TYPE_BY_CODE[dgt_coding.FALL_CODE], 0))
            == int(catalan[overturn].sum() + catalan[fall].sum())
        }
    )
    # Madrid city's weather, visibility and traffic level, "not specified" in the same years.
    madrid_blank = pd.concat(
        [
            share(madrid, f"{field}_not_specified")
            for field in ("weather", "visibility", "traffic_level")
        ],
        axis=1,
    )
    _require(
        {
            "Madrid city's weather, visibility and traffic level are not specified in most crashes "
            "of each year to the last of the early ones, and in almost none after": bool(
                (madrid_blank.loc[early] > 0.9).all(axis=None)
            )
            and bool((madrid_blank.loc[late] < 0.01).all(axis=None)),
        }
    )
    explorer = f'<a href="crash-explorer.html">{TITLES["crash-explorer"]}</a>'
    return (
        "<p>The crash type, the urban-motorway zone, the junction, the hour and some missing "
        "values are coded their own way in the records of some places and years. The association "
        f"analysis ({severity}) reads the overturn code of the Catalan "
        "records as a fall and no crash type in Barcelona city's records. It keeps those missing "
        "values as levels of their own, and leaves unread the fields that some cities' records "
        "fill in according to the outcome. It is refitted without "
        f"{_join(list(features.REGIME_RECORDS.values()))} in turn.</p>"
        "<p>The crash explorer reads that code as a fall too, and names the "
        "records below that code the crash type their own way wherever a selection by crash "
        f"type includes them ({explorer}). The rest of Spain's records below are those outside "
        f"{dgt_coding.REST_LEAVES_OUT}.</p><ul>"
        "<li>The four Catalan provinces' records never use DGT's codes for a fall or a chain "
        f"collision, and use the code for an animal struck only from {animal_from}. They give "
        "falls the code for an overturn on the carriageway, except Barcelona city's records of "
        f"{first} (below): in every province and year from "
        f"{int(compared.year.min())} to {int(compared.year.max())}, as many of their crashes "
        "with a death or a hospital admission within 24 hours carry it as the Servei Català de "
        "Trànsit's file counts falls on the road "
        '(<a href="tables/dgt_audit_fall_coding.csv">falls by province and year</a>).</li>'
        "<li>Barcelona city's records move most rear-end collisions to “other crash type”: the "
        f"first go from {_fmt_int(int(count(bcn, rear).loc[first]))} crashes in {first} to "
        f"{_fmt_int(int(count(bcn, rear).loc[first + 1]))} in {first + 1} and at most "
        f"{_fmt_int(int(count(bcn, rear).loc[settled:].max()))} a year after, while the second "
        f"goes from {_fmt_pct(float(share(bcn, other).loc[first]), 0)} of the city's crashes to "
        f"{_fmt_pct(float(share(bcn, other).loc[first + 1]), 0)} and then at least "
        f"{_fmt_pct(float(share(bcn, other).loc[settled:].min()), 0)}. "
        + _city_outcome(city)
        + "</li><li>Madrid city's records code almost no head-on or side collision in "
        f"{first}–{early_last}: {span(count(madrid, head_on).loc[early])} head-on and "
        f"{span(count(madrid, side).loc[early])} side collisions a year, against "
        f"{span(count(madrid, head_on).loc[late])} and {span(count(madrid, side).loc[late])} "
        f"from {early_last + 1}, and give the run-off codes (11 to 19) to "
        f"{_pct_range(madrid_run_off.loc[early])} of their crashes a year, against "
        f"{_pct_range(madrid_run_off.loc[late])} after. In the same years they give the "
        "urban-motorway zone to "
        + _join([_fmt_int(int(v)) for v in madrid_zone.loc[early]])
        + " crashes, "
        f"{_fmt_pct(float(madrid_zone.loc[early].sum()) / zone_total, 0)} of all the crashes "
        f"with that zone in {first}–{last}, and to {_words(int(madrid_zone.loc[late].sum()))} "
        "after.</li>"
        f"<li>The Basque Country's records give no crash the fall code in {first}, against "
        f"{span(count(basque, fall).loc[first + 1 :])} a year after, and in "
        f"{first + 1}–{other_year - 1} they give the code for a collision with an obstacle to "
        f"{_pct_range(share(basque, obstacle).loc[middle])} of their crashes a year and the "
        f"run-off codes to {_pct_range(basque_run_off.loc[middle])}, against "
        f"{_fmt_pct(float(share(basque, obstacle).loc[first]), 0)} and "
        f"{_fmt_pct(float(basque_run_off.loc[first]), 0)} in {first} and "
        f"{_pct_range(share(basque, obstacle).loc[after])} and "
        f"{_pct_range(basque_run_off.loc[after])} from {other_year}. In {other_year} they give the "
        "code for a pedestrian struck to "
        f"{_fmt_pct(float(share(basque, struck).loc[other_year]), 0)} of their crashes, against "
        f"{_pct_range(share(basque, struck).drop(other_year))} in their other years. They give "
        "“other crash type” "
        f"to {_pct_range(share(basque, other).loc[: other_year - 1])} of their crashes a year in "
        f"{first}–{other_year - 1}, {_fmt_pct(float(share(basque, other).loc[other_year]), 0)} in "
        f"{other_year} and {_pct_range(share(basque, other).loc[other_year + 1 :])} from "
        f"{other_year + 1}, and the code for an overturn on the carriageway to "
        f"{_pct_range(share(basque, overturn).loc[:overturn_until])} a year in "
        f"{first}–{overturn_until}, against "
        f"{_pct_range_dec(share(rest, overturn).loc[:overturn_until])} in the rest of Spain's "
        "records. The association analysis reads that code as published, as a run-off or overturn; "
        "refitted without the Basque Country's records, no crash type's odds ratio moves by more "
        f"than {_fmt_pct(basque_type_move, 0)} (for a death, that of a run-off or overturn "
        f"{_move_words(_regime_move(basque_types, 'run-off or overturn'))} and that of a fall "
        f"{_move_words(_regime_move(basque_types, 'fall'))}).</li>"
        "<li>Some records leave the weather and other conditions unrecorded far more often in some "
        "years. Madrid city's give the weather, the visibility and the traffic level “not "
        f"specified” to {_pct_range(madrid_blank.loc[early].stack())} of their crashes a year in "
        f"{first}–{early_last} and to at most {_fmt_pct(madrid_blank.loc[late].to_numpy().max())} "
        "after; the Basque Country's give the weather, the road surface and the alignment "
        "“unknown” to "
        + _join([_fmt_pct(float(share(basque, c).loc[first]), 0) for c in unknown])
        + f" of theirs in {first}, against at most "
        + _join([_fmt_pct(float(share(basque, c).loc[first + 1 :].max()), 0) for c in unknown])
        + " later, and lighting, weather and surface “not specified” to "
        f"{_fmt_int(int(count(basque, 'lighting_not_specified').loc[blank_year]))} crashes each in "
        f"{blank_year}; and Andalusia's give the weather “unknown” to "
        f"{_pct_range(share(andalusia, 'weather_unknown').loc[early])} and the surface to "
        f"{_pct_range(share(andalusia, 'surface_unknown').loc[early])} a year in "
        f"{first}–{early_last}, against at most "
        f"{_fmt_pct(float(share(andalusia, 'weather_unknown').loc[late].max()), 0)} and "
        f"{_fmt_pct(float(share(andalusia, 'surface_unknown').loc[late].max()), 0)} from "
        f"{early_last + 1} "
        '(<a href="tables/dgt_audit_place_coding.csv">codes by place and year</a>). The later '
        f"Basque peak of the weather and the surface, in {peak_year}, comes from "
        f"{peak_city.iloc[0]}'s street crashes, in the next item.</li>"
        f"<li>On their urban streets, {features.city_years_in_text(city_years)} fill these "
        "fields in according to the outcome: the crashes without a death or a hospital "
        "admission within 24 hours leave them unrecorded at least "
        f"{features.CELL_RATIO_LIMIT:.1f} times as often as those with one, with at least "
        f"{_words(features.MIN_CELL_SEVERE)} crashes with such an outcome and "
        f"{_fmt_int(features.MIN_CELL_UNRECORDED)} with the field unrecorded, and by a gap that a "
        "Fisher exact test of the two shares puts beyond chance (p below "
        f"{_fmt_pct(features.CELL_ALPHA, 0)} once corrected by Holm's method for every field of "
        "every cell with as many crashes) "
        '(<a href="tables/q3_city_year_recording.csv">unrecorded shares by municipality, year and '
        "zone</a>). These "
        f"{_words(len(cells))} city-years hold {_fmt_int(int(cells.crashes.sum()))} crashes."
        "</li>"
        f"<li>The share of a city's crashes coded at a junction changes by "
        f"{_fmt_int(features.JUNCTION_JUMP * 100)} points or more from one year to the next in the "
        "records of "
        + _by_city(
            junction_jumps,
            lambda rows: _join(
                [
                    f"{int(row.year)} "
                    f"({_fmt_pct(row.share_at_junction - row.junction_change, 0)} to "
                    f"{_fmt_pct(row.share_at_junction, 0)})"
                    for row in rows.itertuples()
                ]
            ),
        )
        + f", counting cities with at least {_fmt_int(features.JUNCTION_JUMP_CRASHES)} crashes in "
        f"both years and {_fmt_int(features.JUNCTION_JUMP_MOVED)} crashes moved "
        '(<a href="tables/q3_city_junction_hour.csv">junction flag and hour 0 by city and '
        "year</a>). The association analysis reads the flag there as recorded: without the crashes "
        "of the years in which such a city's share lies that far below its highest, the junction's "
        f"odds ratio {_refit_moves(junction_refit)}.</li>"
        "<li>The records of "
        + _by_city(filled, lambda rows: _runs(rows.year))
        + " seem to give hour 0 to crashes whose hour was not recorded: "
        f"{_fmt_int(filled.hour_zero_daylight.sum())} of their {_fmt_int(filled.hour_zero.sum())} "
        "crashes at that hour are coded in daylight. The association analysis reads them as "
        "crashes between midnight and 06:59; without them, the odds ratio of those hours "
        f"{_refit_moves(night_refit)}.</li>"
        "</ul>"
    )


def _owner_break() -> str:
    """The road's owner in the Catalan records, coded by whether a crash was fatal, under two codes
    that take turns and, for one year's urban streets, as not specified, from the owner-coding
    table of the road-type comparison and the detectors table: one item of the coding breaks."""
    owners = read_table("road_class_owner_coding")
    owners = owners.assign(municipal_or_other=owners.owner_municipal + owners.owner_other)
    pooled = owners.groupby(["region", "fatal"])[["crashes", "municipal_or_other"]].sum()
    share = pooled.municipal_or_other / pooled.crashes
    cat, rest = road_class.REGIONS[True], road_class.REGIONS[False]
    yearly = owners.groupby(["region", "year"])[["owner_municipal", "owner_other"]].sum()
    cat_years, rest_years = yearly.loc[cat], yearly.loc[rest]
    municipal_years = cat_years.index[cat_years.owner_municipal > cat_years.owner_other]
    other_years = cat_years.index[cat_years.owner_other > cat_years.owner_municipal]
    swap = int(other_years.min())
    before, after = cat_years.loc[swap - 1], cat_years.loc[swap]
    first, last = int(owners.year.min()), int(owners.year.max())
    rest_shares = [_fmt_pct(share.loc[(rest, fatal)], 0) for fatal in (False, True)]
    # The owner of the urban streets, "not specified" on nearly all the Catalan ones of one year.
    detectors = read_table("dgt_audit_detectors")
    catalan = detectors.province.isin(dgt_coding.CATALAN_PROVINCES)
    columns = ["street_crashes", "street_owner_not_specified"]
    streets = detectors[catalan].groupby("year")[columns].sum()
    streets_rest = detectors[~catalan].groupby("year").street_owner_not_specified.sum()
    blank_year = int(streets.street_owner_not_specified.idxmax())
    blank = streets.loc[blank_year]
    _require(
        {
            "the Catalan records code far more non-fatal than fatal interurban crashes as on "
            "roads of a municipality or another body": float(share.loc[(cat, False)])
            - float(share.loc[(cat, True)])
            > 0.3,
            "elsewhere the two shares are close": abs(
                float(share.loc[(rest, False)]) - float(share.loc[(rest, True)])
            )
            < 0.01,
            "in the Catalan records the two codes take turns, each the larger in some years, "
            "and the year before the first turn uses the municipal code": len(municipal_years) > 0
            and set(municipal_years) | set(other_years) == set(cat_years.index)
            and swap - 1 in set(municipal_years)
            and float(after.owner_other) > 10 * float(after.owner_municipal)
            and float(before.owner_municipal) > 10 * float(before.owner_other),
            "elsewhere the municipal code holds steady": float(
                rest_years.owner_municipal.max() / rest_years.owner_municipal.min()
            )
            < 1.5,
            "in one year the Catalan records leave the owner of most crashes on urban streets not "
            "specified, and in no other year any": float(blank.street_owner_not_specified)
            > 0.9 * float(blank.street_crashes)
            and int(streets.street_owner_not_specified.sum())
            == int(blank.street_owner_not_specified),
            "elsewhere few street crashes a year have an owner not specified": float(
                streets_rest.max()
            )
            < 0.01 * float(blank.street_owner_not_specified),
        }
    )
    elsewhere = (
        f"{rest_shares[0]} of both"
        if rest_shares[0] == rest_shares[1]
        else f"{rest_shares[0]} and {rest_shares[1]}"
    )
    return (
        "<li>The road's owner in the Catalan records depends on whether a crash was fatal: over "
        f"{first}–{last}, {_fmt_pct(share.loc[(cat, False)], 0)} of their non-fatal crashes on "
        "interurban roads are coded as on a road of a municipality or of another body, against "
        f"{_fmt_pct(share.loc[(cat, True)], 0)} of fatal ones; elsewhere {elsewhere}. The two "
        f"codes also take turns, the municipal one in {_runs(municipal_years)} and that for another "
        f"body in {_runs(other_years)}, and in {blank_year} the owner is “not specified” on "
        f"{_fmt_int(blank.street_owner_not_specified)} of their {_fmt_int(blank.street_crashes)} "
        f"crashes on urban streets, against at most {_fmt_int(streets_rest.max())} such crashes a "
        "year in the rest of Spain. The comparisons per measured kilometre on "
        f'<a href="long-run.html#interurban">{TITLES["long-run"]}</a> therefore read the owner '
        "of a numbered Catalan road from its name.</li>"
    )


# Unit fractions in words, for a rule's threshold that is one.
FRACTION_WORDS = {2: "half", 3: "third", 4: "quarter", 5: "fifth", 6: "sixth"}


def _fraction(value: float) -> str:
    """A unit fraction in words ("sixth" for 1/6), or else the share in per cent."""
    denominator = round(1 / value)
    if math.isclose(1 / denominator, value) and denominator in FRACTION_WORDS:
        return FRACTION_WORDS[denominator]
    return _fmt_pct(value, 0)


def _region_name(name: str) -> str:
    """A community's name in running text, with the article where it takes one."""
    return f"the {name}" if name in regions.WITH_ARTICLE else name


def _owner_recodes(detectors: pd.DataFrame) -> str:
    """The regions whose records, where no name rule reads them, recode the owner of their
    numbered roads for one year (``dgt_coding.owner_recodes``), and what that does to the share of
    interurban deaths outside the measured networks that year: one item of the coding breaks, or
    none where the rule finds no such region."""
    recodes = dgt_coding.owner_recodes(detectors)
    if recodes.empty:
        return ""
    coverage = read_table("longrun_km_coverage").set_index("year")
    years = sorted({int(year) for year in recodes.year})
    year = years[0]
    rows = recodes.sort_values("community").reset_index(drop=True)
    deaths = int(rows.deaths_outside.sum())
    counted, outside = (
        coverage.loc[year, "deaths_counted_network"],
        coverage.loc[year, "deaths_outside"],
    )
    share = float(outside) / float(counted + outside)
    read_in = float(outside - deaths) / float(counted + outside)
    _require(
        {
            "the one-year owner recodes of the regions no name rule reads fall in one year, a year "
            "of the coverage share, and leave deaths off the measured networks": len(years) == 1
            and year in coverage.index
            and deaths > 0
            and deaths <= int(outside),
        }
    )

    def listed(column: str) -> str:
        return _join([_fmt_int(value) if value else "none" for value in rows[column].astype(int)])

    return (
        f"<li>In {year} the records for {_join([_region_name(name) for name in rows.community])} "
        f"code {listed('coded_off')} of their interurban crashes on numbered roads as off the "
        "measured networks, on a municipality's, another body's or no stated owner's road, against "
        f"at most {listed('before_max')} a year in the {_words(dgt_coding.OWNER_RECODE_YEARS)} "
        f"years before and {listed('after')} the year after "
        '(<a href="tables/dgt_audit_detectors.csv">detectors by province and year</a>). No name '
        "rule reads those records, so the owner code decides, and it puts "
        f"{_words(deaths) if deaths < 10 else _fmt_int(deaths)} deaths of {year} off the networks "
        f"({listed('deaths_outside')}). Read as on them, {_fmt_pct(read_in)} of {year}'s "
        f"interurban deaths would be outside the networks rather than {_fmt_pct(share)}, and its "
        f"deaths on them {_fmt_pct(deaths / float(counted))} more, the base of the comparisons per "
        f'measured kilometre on <a href="long-run.html#interurban">{TITLES["long-run"]}</a>.</li>'
    )


def _basque_owner_break() -> str:
    """The road's owner in the Basque records, coded differently on the same roads from year to
    year, from the Basque owner-coding table of the road-type comparison: one item of the coding
    breaks."""
    table = read_table("road_class_basque_owner_coding")
    n_roads = table[table.road_group == "N"].set_index("year").sort_index()
    numbered = (
        table[table.road_group != "unnumbered"]
        .groupby("year")[["crashes", "owner_municipal", "in_km_coverage"]]
        .sum()
    )
    municipal_share = numbered.owner_municipal / numbered.crashes
    provincial_years = n_roads.index[n_roads.owner_provincial > n_roads.owner_other]
    other_years = n_roads.index[n_roads.owner_other > n_roads.owner_provincial]
    swap = int(other_years.min())
    municipal_years = municipal_share.index[municipal_share > BASQUE_MUNICIPAL_YEAR]
    rest_years = municipal_share.index.difference(municipal_years)
    provincial = n_roads.loc[provincial_years].owner_provincial
    other = n_roads.loc[other_years].owner_other
    _require(
        {
            "from the change every Basque N- road crash is coded to another body, or nearly": bool(
                (
                    n_roads.loc[other_years].owner_other >= 0.99 * n_roads.loc[other_years].crashes
                ).all()
            ),
            "the Basque records code the N- roads to a provincial council up to one year and to "
            "another body from the next": len(provincial_years) > 0
            and int(provincial_years.max()) == swap - 1
            and set(provincial_years) | set(other_years) == set(n_roads.index),
            "before the change no N- road crash is coded to another body, and from it almost "
            "none to a provincial council": int(n_roads.loc[provincial_years].owner_other.sum())
            == 0
            and float(
                (n_roads.loc[other_years].owner_provincial / n_roads.loc[other_years].crashes).max()
            )
            < 0.01,
            "the municipal code is used on numbered Basque roads in a run of years and almost "
            "never in the others": len(municipal_years) > 0
            and int(municipal_years.max()) - int(municipal_years.min()) + 1 == len(municipal_years)
            and float(municipal_share.loc[rest_years].max()) < 0.01,
            "read from the name, every crash on a numbered Basque road is on the measured "
            "networks": bool((numbered.in_km_coverage == numbered.crashes).all()),
        }
    )
    # Every count is of interurban crashes, the only ones the table holds: counting urban crossings
    # as well, more crashes on numbered roads are coded municipal from 2021.
    return (
        "<li>In the records for the three Basque provinces the owner code of the same road "
        "changes from year to year: the interurban crashes on N- roads are coded to a provincial "
        f"council in {_runs(provincial_years)} ({_fmt_int(provincial.min())} to "
        f"{_fmt_int(provincial.max())} a year) and to another body in {_runs(other_years)} "
        f"({_fmt_int(other.min())} to {_fmt_int(other.max())} a year), and in "
        f"{_runs(municipal_years)}, {_pct_range(municipal_share.loc[municipal_years])} of the "
        "interurban crashes on numbered roads are coded municipal, against at most "
        f"{_fmt_pct(municipal_share.loc[rest_years].max())} in the other years. The Ministerio de "
        "Transportes counts the Basque provincial councils' roads with the regional networks, so "
        'the comparisons per measured kilometre on <a href="long-run.html#interurban">'
        f"{TITLES['long-run']}</a> read a numbered Basque road as on the measured networks "
        "whatever its owner code.</li>"
    )


def _city_outcome(city: pd.DataFrame) -> str:
    """What Barcelona city's records do with the crash type according to the outcome, from the DGT
    microdata audit's city table (``dgt_coding.city_checks``): from the year they move the rear-end
    collisions to "other crash type" they give it almost only to the crashes without a death or a
    hospital admission within 24 hours, and in the first year they give the overturn code mostly to
    the falls with such an outcome, as many as the Catalan file counts, and code 19 to most other
    falls."""
    t = city.set_index("year").sort_index()
    first = int(t.index.min())
    moved = dgt_coding.city_other_years(city)
    held = (t.code_9 + t.code_19).loc[first : dgt_coding.BARCELONA_SETTLED]
    severe_other, others_other = dgt_coding.city_shares(city, dgt_coding.OTHER_TYPE_CODE)
    first_year, next_year = t.loc[first], t.loc[first + 1]
    _require(
        {
            "Barcelona city's crashes coded 9 with a death or a hospital admission within 24 "
            "hours in the first year are as many as the Catalan file's falls in the city, and "
            "most but not all of the crashes the city's records code 9 that year": float(
                first_year.severe_code_9
            )
            == float(first_year.cat_file_falls)
            and float(first_year.code_9) / 2
            < float(first_year.severe_code_9)
            < float(first_year.code_9),
            "the other falls of the first year are under code 19: the two codes together hold as "
            "many crashes as in the next years, and few of those under code 19 had such an "
            "outcome": float(held.max()) < 1.25 * float(held.min())
            and float(first_year.severe_code_19) < 0.05 * float(first_year.code_19),
            "the city's records give 'other crash type' its larger share from the year after the "
            "first to the last": moved == [int(year) for year in t.index if year > first],
        }
    )
    return (
        f"From {moved[0]} they give “other crash type” to at most "
        f"{_fmt_pct(float(severe_other.loc[moved].max()), 1)} a year of their crashes with a death "
        "or a hospital admission within 24 hours and to "
        f"{_pct_range(others_other.loc[moved])} of the others "
        '(<a href="tables/dgt_audit_city_coding.csv">crash types by outcome in Barcelona city'
        f"</a>). In {first} they give most falls without such an outcome the code for other "
        f"run-offs to the right ({_fmt_int(int(first_year.code_19))} crashes, against "
        f"{_fmt_int(int(next_year.code_19))} in {first + 1}) and the overturn code to only "
        f"{_fmt_int(int(first_year.code_9))} crashes, against {_fmt_int(int(next_year.code_9))}, "
        f"{_fmt_int(int(first_year.severe_code_9))} of them with such an outcome, as many as the "
        "Servei Català de Trànsit's file counts falls in the city."
    )


def _unread_fields() -> str:
    """The list that closes the coding breaks: the fields coded another way in some records that no
    analysis reads, or none reads in those records (fog and strong wind, the visibility and
    Barcelona city's lighting), and the scan of every code (``dgt_places.code_jumps``)."""
    return (
        "<p>No analysis here reads the fields below, or none reads them in the records named.</p>"
        f"<ul>{_presence_break()}{_visibility_break()}{_lighting_break()}{_code_scan()}</ul>"
    )


def _share_of_all(share: float) -> str:
    """A share in whole per cent that reads "100%" only when it is all of them: 'over 99%' where a
    smaller one rounds up to it."""
    text = _fmt_pct(share, 0)
    return f"over {_fmt_pct(0.99, 0)}" if share < 1 and text == _fmt_pct(1, 0) else text


def _presence_break() -> str:
    """The fog and strong-wind fields where a province's records code them another way, from the
    DGT microdata audit's presence table: one item, or none where the rule finds no such
    province."""
    presence = read_table("dgt_audit_presence_coding")
    breaks = dgt_coding.presence_breaks(presence)
    if breaks.empty:
        return ""
    fog = breaks[breaks.field.eq("CONDICION_NIEBLA")]
    wind = breaks[breaks.field.eq("CONDICION_VIENTO")]
    flags = [f"{field}_coding_break" for field in dgt_coding.PRESENCE_NAMES]
    others = presence[~presence[flags].astype(bool).any(axis=1)]
    _require({"one province's records code fog their own way": len(fog) == 1})
    fog_province = fog.iloc[0]
    fog_years = list(fog_province.years)
    own = presence[presence.province.eq(fog_province.province)].set_index("year")
    own_before = own.loc[own.index < min(fog_years)]
    unread = {
        str(spec["source"])
        for spec in features.PREDICTORS.values()
        if str(spec["source"]) in dgt_coding.PRESENCE_NAMES
    }
    model_source = inspect.getsource(severity_model)
    _require(
        {
            "the presence fields are fog and strong wind": set(dgt_coding.PRESENCE_NAMES)
            == {c for c in dgt_coding.CANDIDATES if dgt_coding.presence_field(c)},
            "one province codes fog its own way, every year from its break to the last": len(fog)
            == 1
            and fog_years == list(range(min(fog_years), int(presence.year.max()) + 1))
            and not own_before.empty,
            "before the break that province records fog in under 1% of crashes": float(
                own_before.CONDICION_NIEBLA_share.max()
            )
            < 0.01,
            "neither field enters the national association analysis or the severity model": not unread
            and not any(
                field in model_source for field in ("D_BOIRA", "D_VENT", "NIEBLA", "VIENTO")
            ),
        }
    )
    groups: dict[tuple, list[str]] = {}
    for row in wind.itertuples():
        key = (tuple(row.years), _share_of_all(row.share_low), _share_of_all(row.share_high))
        groups.setdefault(key, []).append(str(row.province_name))
    wind_text = _join(
        [
            (
                f"in every crash of {_join(names)} in {_runs(years)}"
                if low == high == _fmt_pct(1, 0)
                else f"in {low}"
                + ("" if low == high else f" to {high}")
                + f" of {_join(names)}'s crashes in {_runs(years)}"
            )
            for (years, low, high), names in groups.items()
        ]
    )
    return (
        "<li>The fog and strong-wind fields are filled in only when there was fog or strong wind, "
        "so a blank in them is read as none, except where a province's records give the condition "
        f"to more than {_fmt_pct(dgt_coding.MAX_PRESENCE_SHARE, 0)} of their crashes in a year "
        "(elsewhere at most "
        f"{_fmt_pct(max(float(others[f'{c}_share'].max()) for c in dgt_coding.PRESENCE_NAMES))} "
        f"do). The records for the province of {fog_province.province_name} code fog in "
        f"{_fmt_pct(fog_province.share_low, 0)} to {_fmt_pct(fog_province.share_high, 0)} of "
        f"crashes a year from {min(fog_years)}, against "
        f"{_fmt_pct(own_before.CONDICION_NIEBLA_share.max())} in {_runs(own_before.index)}"
        + (f", and strong wind is recorded {wind_text}" if not wind.empty else "")
        + ". There neither a value nor a blank says whether there was fog or strong wind.</li>"
    )


def _visibility_break() -> str:
    """The restricted-visibility field in the Catalan records of the years that use no "unknown"
    code (``dgt_coding.detector_table``), and the traffic level, which swaps its codes in the same
    records and years, as the scan of every code shows: one item."""
    detectors = read_table("dgt_audit_detectors")
    columns = ["visibility_other", "visibility_unknown", "visibility_not_specified"]
    catalan = detectors[detectors.province.isin(dgt_coding.CATALAN_PROVINCES)]
    counts = catalan.groupby("year")[["crashes", *columns]].sum()
    share = counts[columns].div(counts.crashes, axis=0)
    flagged = detectors[detectors.visibility_other_unknown.astype(bool)]
    years = sorted({int(year) for year in flagged.year})
    others = [int(year) for year in share.index if int(year) not in years]
    # The years the Catalan records turn to the other codes or back, and those in which every
    # Catalan province's share of traffic levels "not specified" jumps.
    turns = {year for year in map(int, share.index[1:]) if (year in years) != ((year - 1) in years)}
    jumps = read_table("dgt_audit_code_jumps")
    level = jumps[
        jumps.level.eq("province")
        & jumps.field.eq("CONDICION_NIVEL_CIRCULA")
        & jumps.code.eq(str(codes.NOT_SPECIFIED_CODE))
        & jumps.name.isin(catalan.province_name)
    ]
    swapped = level.groupby("year").name.nunique().eq(catalan.province_name.nunique())
    read = {str(spec["source"]) for spec in features.PREDICTORS.values()}
    _require(
        {
            "the records that give the visibility code for other restrictions in place of unknown "
            "are the four Catalan provinces', in each of the years found": bool(years)
            and set(flagged.province) == set(dgt_coding.CATALAN_PROVINCES)
            and len(flagged) == len(years) * len(dgt_coding.CATALAN_PROVINCES),
            "in those years they give no crash the unknown code, and in the others nearly every "
            "one": bool(others)
            and int(counts.loc[years].visibility_unknown.sum()) == 0
            and float(share.loc[others].visibility_unknown.min()) > 0.9,
            "each time they turn to those codes or back, all four provinces' traffic level turns "
            "to not specified or back": bool(turns)
            and turns == {int(year) for year in swapped.index[swapped]},
            "neither field is read by the association analysis": not read
            & {dgt_coding.VISIBILITY, "CONDICION_NIVEL_CIRCULA"},
        }
    )
    return (
        f"<li>In {_runs(years)} the Catalan records never give the visibility as “unknown”, as they "
        f"do for {_pct_range(share.loc[others].visibility_unknown)} of their crashes a year in the "
        "other years: they give it as “not specified” for "
        f"{_pct_range(share.loc[years].visibility_not_specified)} and as limited by “other "
        f"restrictions” (code {codes.UNKNOWN_BY_OTHER_CODE[dgt_coding.VISIBILITY]}) for "
        f"{_pct_range(share.loc[years].visibility_other)}. The count of missing values takes that "
        "code as unknown where a province's records give it to more than "
        f"{_fmt_pct(codes.OTHER_CODE_SHARE, 0)} of their crashes in a year, which only the four "
        "Catalan provinces' do. The traffic level goes from “unknown” to “not specified” in the "
        "same records and years.</li>"
    )


def _lighting_break() -> str:
    """Barcelona city's lighting codes, which its records swap for the crashes in the dark under
    street lights (``dgt_coding.city_lighting_change``): one item."""
    city = read_table("dgt_audit_city_coding")
    year, month = dgt_coding.city_lighting_change(city)
    t = city.set_index("year").sort_index()
    outside = t.spain_dark_not_lit - t.dark_not_lit
    _require(
        {
            "Spain's crashes with the code for lights not on more than double through the city's, "
            "while those outside it do not rise": float(t.spain_dark_not_lit.loc[year + 1])
            > 2 * float(t.spain_dark_not_lit.loc[year - 1])
            and float(outside.loc[year + 1]) <= float(outside.loc[year - 1]),
            "the association analysis leaves the lighting of the Catalan records unread": (
                "lighting" in features.NOT_READ_FIELDS
            ),
        }
    )
    return (
        f"<li>From {MONTH_NAMES[month - 1]} {year} Barcelona city's records give crashes in the "
        "dark the code for street lights not on where they gave the code for lights on: the first "
        f"goes from {_fmt_int(t.dark_not_lit.loc[year - 1])} crashes in {year - 1} to "
        f"{_fmt_int(t.dark_not_lit.loc[year + 1])} in {year + 1}, the second from "
        f"{_fmt_int(t.dark_lit.loc[year - 1])} to {_fmt_int(t.dark_lit.loc[year + 1])}. That takes "
        f"Spain's crashes with lights not on from {_fmt_int(t.spain_dark_not_lit.loc[year - 1])} to "
        f"{_fmt_int(t.spain_dark_not_lit.loc[year + 1])}, so in those records the code does not "
        "mean an unlit street. No analysis here reads the lighting of the Catalan records in DGT's "
        "file.</li>"
    )


def _code_scan() -> str:
    """The scan of every code by province and town (``dgt_places.code_jumps``): one item."""
    jumps = read_table("dgt_audit_code_jumps")
    read = {str(spec["source"]) for spec in features.PREDICTORS.values()}
    unread = jumps[~jumps.field.isin(read)]
    _require(
        {
            "most of the jumps the scan lists are in fields the association analysis does not "
            "read": 2 * len(unread) > len(jumps) > 0,
        }
    )
    return (
        "<li>Other codes jump in single provinces and municipalities: a scan of every coded field "
        f"lists {_fmt_int(len(jumps))} jumps of at least "
        f"{_fmt_int(100 * dgt_places.JUMP_SHARE)} points and {_fmt_int(dgt_places.JUMP_CRASHES)} "
        "crashes, from one year to the next, in the share of a place's crashes given one code "
        '(<a href="tables/dgt_audit_code_jumps.csv">jumps by place, year, field and code</a>). '
        f"Of them, {_fmt_int(len(unread))} are in fields the association analysis does not read. "
        "A code's share of a place's crashes is not compared across a year listed for it.</li>"
    )


def _missingness_alt(missing: pd.DataFrame) -> str:
    """The missing-values figure's alt text: what it shows, from the shares it draws."""
    years = missing.year
    shown = figure_data.recorded_where_applicable(missing)
    names = figure_data.MISSINGNESS_FIELDS
    core = shown.loc[[names[field] for field in CORE_FIELDS]]
    _require(
        {
            "the fields that describe every crash are recorded in nearly every crash": bool(
                (core > ALWAYS_RECORDED).all().all()
            ),
            "the pavement and island fields are recorded in most crashes they apply to": bool(
                (shown.loc[[names["ACERA"], names["ISLA"]]] > 0.5).all().all()
            ),
        }
    )
    return (
        "Share of DGT crash records with a value recorded, among the crashes each field applies "
        f"to, by field and year, {_span(years)}, from the most completely recorded field down. "
        f"The {_join(list(CORE_FIELDS.values()))} are recorded in nearly every crash. "
        "Fields that apply only to some crashes, such as the pavement and island fields, are "
        "recorded in most of the crashes they apply to. The junction type, the right-of-way "
        "flags and the crossing road are not drawn."
    )


def _records(captions: dict[str, str]) -> str:
    regional = read_table("dgt_audit_regional")
    artefacts = read_table("ml_recording_artefacts")
    semantics = read_table("mq_bcn_count_semantics").set_index("check").value
    missing = read_table("missingness_by_year")
    # The share of crashes not flagged away from a junction: those at one and the few with no flag,
    # which keep their junction fields as recorded (``dgt_coding.statuses``). Fields that applied
    # only at a junction would apply to exactly this share.
    junctions = read_table("dgt_audit_junction_coding")
    not_away = 1 - float(junctions.away_from_junction.sum() / junctions.crashes.sum())
    limit = recording.RATIO_LIMIT
    catalan = artefacts[artefacts.verdict == "outcome-dependent recording"]
    in_main = [
        feature.column
        for feature in catalan_features.CATALONIA_TABLE.catalogue
        if "context" in feature.sets
    ]
    model_source = inspect.getsource(severity_model)
    explicit_zeros = int(semantics.filter(like="explicit zero").iloc[0])
    adds_up = int(semantics["crashes where victims = deaths + serious + minor (blank read as 0)"])
    _require(
        {
            "Barcelona's blank counts mean zero": explicit_zeros == 0
            and adds_up == int(semantics["crashes"]),
            "the outcome-dependent Catalan placeholders are rarer among fatal crashes": bool(
                (catalan.ratio_fatal_to_serious <= 1 / limit).all()
            )
            and not catalan.empty,
            "the outcome-dependent Catalan fields stay out of the feature set the severity model reads": not set(
                catalan.column
            )
            & set(in_main),
            "the severity model reads none of the outcome-dependent Catalan fields": not any(
                re.search(rf"\b{re.escape(column)}\b", model_source)
                for column in set(catalan.column)
            ),
        }
    )
    levels, fields = len(catalan), catalan.column.nunique()
    # The scan of every level the model reads: it flags only the road owner "other", whose
    # conventional roads the model leaves out.
    scanned = read_table("ml_recording_levels")
    flagged = scanned[scanned.verdict == "outcome-dependent recording"]
    _require(
        {
            "the level scan flags a level at three times the expected fatal crashes or a third "
            "of them": recording.LEVEL_RATIO_LIMIT == 3,
            "the level scan flags only the road owner “other”": list(
                zip(flagged.column, flagged.level, strict=True)
            )
            == [("D_TITULARITAT_VIA", "Altres")],
            "the model leaves out conventional roads with that owner": "conventional_owner_other"
            in severity_model.EXCLUDED_ROADS,
        }
    )
    owner_other = flagged.iloc[0]
    # The right-of-way flags answer one question (who had priority) in 13 columns that are
    # unrecorded together, so they count as one question here.
    priority = regional.field.str.startswith("PRIORI_")
    questions = pd.concat(
        [
            regional[~priority].set_index("field").unrecorded_share,
            pd.Series({"right of way": regional[priority].unrecorded_share.max()}),
        ]
    )
    mostly_blank = int((questions > MOSTLY_BLANK).sum())
    closest = float(questions[questions > MOSTLY_BLANK].min())

    def overall(column: str, share: str) -> float:
        rows = missing[missing.column == column]
        return float((rows[share] * rows.rows).sum() / rows.rows.sum())

    pavement_na = overall("ACERA", "share_not_applicable")
    island_empty = overall("ISLA", "share_empty")
    island_na = island_empty + overall("ISLA", "share_not_applicable")
    shown = figure_data.recorded_where_applicable(missing)
    names = figure_data.MISSINGNESS_FIELDS
    _require(
        {
            "the figure draws fog and wind recorded in every crash, an empty cell being the "
            "recorded “no”": bool(
                (shown.loc[[names["CONDICION_NIEBLA"], names["CONDICION_VIENTO"]]] == 1).all().all()
            ),
            "the right-of-way flags are unrecorded together": float(
                regional[priority].unrecorded_share.max()
                - regional[priority].unrecorded_share.min()
            )
            < 0.01,
            "unrecorded shares split into fields nearly always recorded and fields often not": 0
            < mostly_blank
            < len(questions) / 2,
            "the figure leaves “not applicable” and the island's empty cells out of its shares, "
            "and its caption says so": all(
                phrase in captions.get("d1_missingness", "")
                for phrase in (
                    "998 (not applicable)",
                    "among the records the field applies to",
                    "fog or strong wind field counts as recorded",
                    "not drawn",
                )
            ),
            "the pavement field is mostly not applicable": pavement_na > 0.5,
            "DGT's dictionary defines an empty island field as not applicable": codes.load_dictionary()
            .get("ISLA", {})
            .get("", "")
            .lower()
            == "no aplica"
            and island_empty > 0.5,
            "the junction type and the right-of-way flags apply at a junction and, away from one, "
            "only where a value is recorded": set(dgt_coding.JUNCTION_FIELDS)
            == {"NUDO_INFO", *codes.PRIORI_COLUMNS}
            and bool(
                regional.set_index("field")
                .loc[list(dgt_coding.JUNCTION_FIELDS)]
                .applies_share.between(not_away, 1, inclusive="neither")
                .all()
            ),
            "the figure leaves out the junction type, the right-of-way flags and the crossing "
            "road, and its caption says where they apply": figure_data.JUNCTION_DETAIL
            == {*dgt_coding.JUNCTION_FIELDS, "CARRETERA_CRUCE"}
            and "the first two away from one only where a value is recorded"
            in captions.get("d1_missingness", ""),
        }
    )
    sources = f'<a href="sources.html">{TITLES["sources"]}</a>'
    return (
        '<h2 id="records">Reading police crash records</h2>'
        "<p>Crash records contain only the crashes the police recorded, and the Catalan file "
        "only those with a death or serious injury. A share computed from such records, such as "
        "the fatal share on interurban roads, measures how severe crashes were once they had "
        "happened and been recorded. It does not measure how often crashes happen or how "
        "dangerous a road is per kilometre travelled, because the records contain no measure of "
        "travel. The severity models share this limit: they predict a severe outcome only among "
        "crashes that were recorded.</p>"
        "<p>The recorded factors on the site are DGT's, such as speed, alcohol or "
        "distraction, the Catalan file's “influence” fields, and Barcelona's contributing "
        "factors, driver causes and pedestrian causes. A crash can carry several, and how "
        "completely they are recorded varies by year and with the severity of the crash.</p>"
        "<p>Missing values keep their own categories. “Not specified”, “not applicable”, a "
        "field's own “unknown” code and an empty cell are four different states, and none is "
        "read as zero or as “no”, except in the fog and strong-wind fields. DGT fills those in "
        "only when there was fog or strong wind, apart from a few province-years that code them "
        'another way (<a href="#coding-breaks">coding breaks</a>). In Barcelona\'s crash table '
        "a blank count also means zero: no cell holds an explicit zero, and with blanks read as "
        "zero the victims add up in every crash.</p>"
        "<p>The severity models merge the missing values too rare to estimate a term of their own. "
        "The regressions on DGT's records read one that fewer than "
        f"{_fmt_int(features.MIN_LEVEL_CRASHES)} crashes have as its field's reference category "
        '(<a href="#severity-regressions">notes</a>), and the Catalan severity model reads the few '
        "values its crashes have as not specified as the reference category or as “other” "
        '(<a href="#how-the-model-was-built">notes</a>).</p>'
        "<p>The audit of DGT's records counts a field as unrecorded when it is “not specified”, "
        "“unknown” or empty in a crash it applies to: the junction type and the right-of-way "
        "flags, for instance, do not apply to a crash away from a junction unless a value is "
        "recorded there. Of the "
        f"{_fmt_int(len(questions))} fields it examines (the "
        f"{_fmt_int(int(priority.sum()))} right-of-way flags counted as one), "
        f"{_words(mostly_blank)} are unrecorded in more than {_fmt_pct(MOSTLY_BLANK, 0)} of "
        "the crashes they apply to"
        + (
            f", one of them only just ({_fmt_pct(closest)})"
            if closest - MOSTLY_BLANK < JUST_ABOVE
            else ""
        )
        + f". How unevenly the provinces record them is set out under {sources}.</p>"
        f"<p>Figure {figure_ref('d1_missingness')} leaves “not applicable” out of each field's "
        "share, so a field that applies only to some crashes is judged on the crashes it applies "
        "to. The pavement field "
        f"is “not applicable” in {_fmt_pct(pavement_na, 0)} of crashes, and the island field in "
        f"{_fmt_pct(island_na, 0)}: outside the Balearic and Canary provinces it is empty, which "
        "DGT's dictionary defines as not applicable, or carries a code 0 the study reads the same "
        'way (<a href="#coding-breaks">coding breaks</a>), and in those provinces, where every '
        "crash is on an island, an empty field or a 0 counts as the island not recorded. In the "
        "figure an empty fog or strong-wind field counts as recorded.</p>"
        "<p>The junction type, the right-of-way flags and the crossing road apply "
        "at a junction, and the first two away from one only where a value is recorded. The "
        "table of missing values by field and year cannot identify those crashes, so the three "
        "fields are not drawn.</p>"
        + figure("d1_missingness", _missingness_alt(missing), captions)
        + "<p>Recording can also depend on the outcome. Fatal crashes may be investigated more "
        "fully, so fields left unspecified in non-fatal crashes are more often filled in for "
        f"fatal ones. In the Catalan file, {_words(levels)} placeholder levels in "
        f"{_words(fields)} fields (“not specified” or an unexplained blank) are recorded at "
        f"least {_fmt_dec(limit)} times as often in non-fatal crashes as in fatal ones; these "
        "fields are left out of the severity model. The road owner on conventional roads is "
        "the reverse case, blank far more often on fatal records, and the model leaves out the "
        "crashes it "
        f'affects (<a href="{DOCS_URL}/SEVERITY_MODEL.md">model note</a>).</p>'
        "<p>An ordinary level can record the outcome too, as one of Barcelona's crash-type codes "
        f"may. A scan of every level with at least {_fmt_int(recording.LEVEL_MIN_ROWS)} crashes "
        "in the fields the model reads compares the level's fatal crashes with the number "
        "expected from the other crashes in its zone. It flags a level with three times that "
        "number or more, or a third or less, unless chance over the "
        f"{_fmt_int(len(scanned))} levels scanned could account for the difference "
        '(<a href="tables/ml_recording_levels.csv">scan of every level</a>). It flags one: the '
        f"road owner “other”, at {_fmt_dec(owner_other.ratio_to_expected, 2)} times the "
        "expected number, and the model leaves out conventional roads with that owner as "
        "well.</p>" + _coding_breaks()
    )


# ----------------------------------------------------------------------------- checks
def _checks() -> str:
    validation = read_table("validation")
    failing = validation[~validation.passed.astype(bool)]
    consistency = validation.check.isin(validate.CONSISTENCY_CHECKS)
    # The checks against published totals whose two figures differ, each within its tolerance.
    apart = validate.unequal_checks(validation)
    furthest = apart.groupby("check").relative_gap.max()
    vehicles_apart = sorted({int(y) for y in apart.year[apart.check == "table_2_3_vehicles"]})
    # The checks of DGT's files against one another: the series' road-user columns, whose bicycle
    # column leaves out some cyclists in the years the note names, and the kilometre releases.
    users = validation[validation.check == "series_road_users"]
    notes = users.note.fillna("").astype(str)
    noted = sorted({int(y) for y in users.year[notes.str.contains(validate.LEFT_OUT_NOTE)]})
    unequal = sorted({int(y) for y in users.year[users.expected != users.actual]})
    latest = users[
        (users.year == (noted[-1] if noted else -1))
        & users.unit.str.startswith("drivers_and_passengers:")
        & users.unit.str.endswith(":all")
    ].set_index("unit")
    shortfall = {
        unit.split(":")[1]: int(row.expected - row.actual) for unit, row in latest.iterrows()
    }
    releases = validation[validation.check == "km_table_6_release"]
    pairs = sorted(
        {pair for unit in releases.unit for pair in re.findall(r"(\d{4}) against (\d{4})", unit)}
    )
    release_years = sorted({int(y) for y in releases.year})
    # The latest release's table 5 against each release's own vehicle-kilometres for its year: by
    # category where the release has table 5's categories, and in total.
    table_5 = validation[validation.check == "km_table_5_release"]
    table_5_total = table_5.unit.str.startswith("total:")
    table_5_years = sorted({int(y) for y in table_5.year})
    table_5_groups = table_5[~table_5_total].groupby("year").size()
    table_5_full = [y for y in table_5_years if table_5_groups.get(y, 0) == table_5_groups.max()]
    table_5_partial = [y for y in table_5_years if y not in table_5_full]
    # The years of table 5 whose own release the study does not hold.
    unreleased = sorted({int(y) for y in read_table("risk_km_crosscheck").year} - {*table_5_years})
    # The years each check of the crash records covers (``validate.run_checks``), and what it
    # counts: the part of each unit before the province, month, zone or metric it is split by.
    checks = dict(tuple(validation.groupby("check")))
    years = {check: _runs(rows.year.dropna()) for check, rows in checks.items()}
    units = {
        check: {str(unit).split(":")[0] for unit in rows.unit} for check, rows in checks.items()
    }
    victims = {"deaths_24h", "deaths_30d", "hospitalised_30d", "victims_30d"}
    # The coding breaks listed above, by the rules that find them: those read on every province and
    # year whose expected province-years stop the build (``dgt_coding.detector_checks``), named in
    # the words of BUILD_STOPPING_RULES, the others, and the breaks no rule finds, each with what
    # shows that the rules leave it unflagged. Of the owner codes set by the outcome (Catalan) or by
    # the year (Basque), the rule for the State's roads finds only the four Catalan provinces in the
    # latest year and the Basque provinces where their N- roads, coded to another body from one year,
    # put most crashes on roads named A-, AP- or N- off the networks; the rule for a region's
    # one-year owner recode leaves out every province a name rule reads.
    moves = read_table("dgt_audit_road_breaks")
    junctions = read_table("dgt_audit_junction_coding")
    matched = dgt_coding.catalan_junction_years(junctions)
    narrow_years = {
        int(y) for y in matched[matched.dgt_at_junction_matches.eq("within a junction")].year
    }
    inverted_years = {int(y) for y in junctions[junctions.junction_flag_inverted.astype(bool)].year}
    recodings = read_table("dgt_audit_recodings")
    recoded_year = int(recodings.year.max())
    detectors = read_table("dgt_audit_detectors")
    claims = dgt_coding.detector_checks(detectors, junctions, recodings)
    state = dgt_coding.state_roads_coded_other(detectors)
    catalan_state = state[state.province.isin(dgt_coding.CATALAN_PROVINCES)]
    basque_state = state[state.province.isin(dgt_coding.BASQUE_PROVINCES)]
    basque_from = basque_state.groupby("province_name", sort=False).year.min().sort_values()
    n_roads = read_table("road_class_basque_owner_coding")
    n_roads = n_roads[n_roads.road_group == "N"].set_index("year")
    n_swap = int(n_roads.index[n_roads.owner_other > n_roads.owner_provincial].min())
    name_read = detectors.province.isin(
        [*dgt_coding.CATALAN_PROVINCES, *dgt_coding.BASQUE_PROVINCES]
    )
    # The other rules, each of which finds a break the section lists: the towns covered, the people
    # admitted, the moves between road groups, the fog and strong-wind fields, the jumps in single
    # cities' junction shares, the city-years with hour 0 in daylight, the city-years filled in by
    # the outcome and the Basque fall in crashes in towns, which the latest year's list holds; and
    # the scan of every code, which lists none of the breaks named as found by no rule.
    coverage = read_table("dgt_audit_town_coverage")
    admission_steps = dgt_places.admission_steps(read_table("dgt_audit_town_admissions"))
    presence = dgt_coding.presence_breaks(read_table("dgt_audit_presence_coding"))
    cities = read_table("q3_city_junction_hour")
    city_years = features.city_years_not_read(read_table("q3_city_year_recording"))
    town_falls = {int(fall["year"]) for fall in dgt_coding.basque_town_falls(recodings)}
    jumps = read_table("dgt_audit_code_jumps")
    by_town = jumps[jumps.level.eq("municipality")]
    barcelona = by_town[by_town.name.eq(dgt_places.TOWN_NAMES[features.BARCELONA_CITY])]
    madrid = by_town[by_town.name.eq(dgt_places.TOWN_NAMES[dgt_coding.MADRID_CITY])]
    crash_types = jumps[jumps.field.eq("TIPO_ACCIDENTE")]
    unlisted = [
        str(code)
        for code in (
            dgt_coding.FALL_CODE,
            dgt_coding.OBSTACLE_CODE,
            dgt_coding.OVERTURN_CODE,
            *dgt_coding.RUN_OFF_CODES,
        )
    ]
    junction_jumps = jumps[
        jumps.field.eq("NUDO")
        & jumps.community.eq("Catalonia")
        & jumps.year.isin({year + step for year in narrow_years for step in (0, 1)})
    ]
    # The rises in a region's numbered roads coded off the networks that the rule for a one-year
    # owner recode leaves unflagged, below its factor: the largest, relative to the most of the
    # years before, of the latest year and of the years before it (the source register gives both).
    rises = dgt_coding.owner_code_rises(detectors)
    recodes = dgt_coding.owner_recodes(detectors)
    unflagged = rises[rises.ratio <= dgt_coding.OWNER_RECODE_FACTOR]
    latest_rises = unflagged[unflagged.year == recoded_year].sort_values("ratio")
    earlier_rises = unflagged[unflagged.year < recoded_year].sort_values("ratio")
    _require(
        {
            "the rule for a region's one-year owner recode flags exactly the rises above its "
            "factor, and leaves smaller rises unflagged in the latest year and before it": set(
                zip(
                    rises[rises.ratio > dgt_coding.OWNER_RECODE_FACTOR].community,
                    rises[rises.ratio > dgt_coding.OWNER_RECODE_FACTOR].year,
                    strict=True,
                )
            )
            == set(zip(recodes.community, recodes.year, strict=True))
            and not latest_rises.empty
            and not earlier_rises.empty
            and bool((unflagged.coded_off > unflagged.before_max).all()),
        }
    )
    latest_rise, earlier_rise = latest_rises.iloc[-1], earlier_rises.iloc[-1]
    _require(
        {
            "every check passes": failing.empty,
            "the two figures differ in some rows of every check that allows a tolerance, and in "
            "no row of the others against DGT's published totals and codes": set(apart.check)
            == set(validate.TOLERANCE_CHECKS),
            "the driver census and the yearbook's driver tables have checks of their own": set(
                validate.DRIVER_TABLE_CHECKS
            )
            <= set(checks),
            "the only code admitted outside DGT's dictionary is the island code 0": {
                (column, code)
                for column, labels in codes.UNDOCUMENTED_CODES.items()
                for code in labels
            }
            == {("ISLA", "0")},
            "every code of the crash records is checked against the dictionary": (
                "code_domain" in checks
            ),
            "the island field is checked against the crash's province in every year of the crash "
            "records": years.get("island_code") == years["row_count"]
            and units.get("island_code") == {"mainland", "island provinces"},
            "crashes and victims by severity are checked per year over the same years": (
                years["row_count"] == years["victim_total"] and units["victim_total"] >= victims
            ),
            "crashes and deaths are checked by province and by month in the same years": (
                years["table_1_1_province"] == years["table_3_1_month"]
                and units["table_1_1_province"]
                == units["table_3_1_month"]
                == {"crashes", "deaths_30d"}
            ),
            "deaths by road-user type and the vehicles involved are checked in the same years": (
                years["table_2_2_deaths"] == years["table_2_3_vehicles"]
                and units["table_2_3_vehicles"] == {"vehicles"}
            ),
            "the speed report's crashes and deaths are checked in all its zones": (
                units["speed_report_scope"] == {"all", "urban", "interurban"}
            ),
            "the series' road-user columns fall short of their total in exactly the years whose "
            "rows carry the bicycle note": bool(noted)
            and noted == unequal
            and set(shortfall) == {"deaths_30d", "hospitalised_30d", "non_hospitalised_30d"}
            and all(value > 0 for value in shortfall.values()),
            "one earlier kilometre release is compared with the latest, over consecutive years": (
                len(pairs) == 1
                and release_years == list(range(release_years[0], release_years[-1] + 1))
            ),
            "the latest release's table 5 is checked against every release the study holds, in "
            "total and by category, in full for the releases with its categories and in part for "
            "the first": table_5_years == sorted(KM_RELEASE_YEARS)
            and int(table_5_total.sum()) == len(table_5_years)
            and table_5_partial == table_5_years[:1]
            and table_5_full == table_5_years[1:],
            "table 5 gives one year whose own release the study does not hold": (
                len(unreleased) == 1
            ),
            "the rules named as stopping the build are those of the detectors' expected "
            "province-years: each of their claims names one of them, and each is named by one of "
            "their claims": all(
                sum(words in claim for words in BUILD_STOPPING_RULES.values()) == 1
                for claim in claims
            )
            and all(
                any(words in claim for claim in claims) for words in BUILD_STOPPING_RULES.values()
            ),
            "neither the junction rule nor the scan of every code finds the year of the narrower "
            "junction definition": bool(narrow_years)
            and not narrow_years & inverted_years
            and junction_jumps.empty,
            "the scan of every code lists no jump in the crash type of Barcelona city or Madrid "
            "city, in Barcelona city's lighting or in Madrid city's zone, and reads no road name": (
                not barcelona.field.isin(["TIPO_ACCIDENTE", "CONDICION_ILUMINACION"]).any()
                and not madrid.field.isin(["TIPO_ACCIDENTE", "ZONA"]).any()
                and not {"CARRETERA", "CARRETERA_CRUCE"} & set(dgt_places.SCANNED)
            ),
            "the scan of every code lists no jump in the Catalan records' crash types, nor in the "
            "codes for falls, obstacles, run-offs and overturns in the Basque records": not (
                crash_types.community.eq("Catalonia")
                | (
                    crash_types.community.eq("Basque Country")
                    & crash_types.code.astype(str).isin(unlisted)
                )
            ).any(),
            "of the owner codes set by the outcome or by the year, the rule for the State's roads "
            "finds only the four Catalan provinces in the latest year and some Basque provinces, "
            "each from the year their N- roads are coded to another body or later; the rule for a "
            "region's one-year owner recode reads no Catalan or Basque province": set(
                catalan_state.province
            )
            == set(dgt_coding.CATALAN_PROVINCES)
            and set(catalan_state.year) == {recoded_year}
            and not basque_from.empty
            and int(basque_from.min()) >= n_swap
            and set(basque_state.province) < set(dgt_coding.BASQUE_PROVINCES)
            and bool(detectors.name_rule.astype(bool).eq(name_read).all()),
            "each of the other rules named finds a coding break the section lists": bool(
                coverage.low_year.astype(bool).any()
            )
            and not admission_steps.empty
            and not moves.empty
            and not presence.empty
            and bool(cities.junction_jump.astype(bool).any())
            and bool(cities.hour_filled.astype(bool).any())
            and not city_years.empty
            and recoded_year in town_falls
            and not jumps.empty,
        }
    )
    (earlier_release, latest_release) = pairs[0]
    return (
        '<h2 id="checks">Checks on the data</h2>'
        f"<p>Before any analysis, {_fmt_int((~consistency).sum())} checks compare DGT's crash "
        "records, yearbook tables and driver census with totals and codes that DGT publishes, "
        f"and another {_fmt_int(consistency.sum())} ask whether the yearbook series adds up and "
        "the kilometre releases repeat one another. Every check passes. All but "
        f"{_fmt_int(len(apart))} of the first group are exact; those {_fmt_int(len(apart))} "
        f"are within a set tolerance: the driver census by age in {years['census_age']} (at "
        f"most {_pct_at_most(furthest['census_age'])} apart in a band, totals equal), "
        f"the drivers in table 6.1 ({_pct_at_most(furthest['table_6_1_drivers'])}) and the "
        f"vehicles involved in {_join([str(y) for y in vehicles_apart])} "
        f"({_pct_at_most(furthest['table_2_3_vehicles'], 2)}). The "
        '<a href="tables/validation.csv">full list of checks</a> is published as a table.</p>'
        "<p>On the crash records the checks confirm that every code is in DGT's dictionary, "
        "except the island code 0, which the study admits as undocumented "
        '(<a href="#coding-breaks">coding breaks</a>). They also confirm, in every year '
        f"({years['island_code']}), that the island field names an island only in the Balearic "
        "and Canary provinces and there only one of the crash's own province.</p>"
        "<p>The records' crashes, victims and deaths per year are compared with the yearbook "
        f"({years['row_count']}). Against DGT's statistical tables the checks compare crashes and "
        f"deaths by province and by month for {years['table_1_1_province']}, and deaths by "
        "road-user type and the total of vehicles involved for "
        f"{years['table_2_2_deaths']}. Against the speed report they compare the crashes and "
        f"deaths of its provinces for {years['speed_report_scope']}.</p>"
        f"<p>The other {_fmt_int(validation.check.isin(validate.DRIVER_TABLE_CHECKS).sum())} of "
        "the first group compare DGT's tables of drivers with one another: the yearly tables' "
        "driver deaths with the yearbook series, the totals of table 6.1 with each other and with "
        "table 4.2, and the driver census's files with its published tables. The kilometre table "
        "by owner's age reconciles with the same release's published fleet to within "
        f"{_fmt_pct(io_exposure.KM_OWNER_TOLERANCE)}, the margin left by owners DGT could not "
        "classify.</p>"
        "<p>In the yearbook series the columns for each kind of road user add up to the total in "
        f"every year but {_join([str(y) for y in noted])}, when the bicycle column leaves out "
        "cyclists that the total and TABLA 2.2 count: among the "
        f"drivers and passengers of {noted[-1]}, {_fmt_int(shortfall['deaths_30d'])} deaths, "
        f"{_fmt_int(shortfall['hospitalised_30d'])} people admitted to hospital and "
        f"{_fmt_int(shortfall['non_hospitalised_30d'])} not admitted. Those years pass only "
        "where the shortfall equals TABLA 2.2's cyclists less the column, and the study counts "
        "cyclists from the crash records or TABLA 2.2.</p>"
        f"<p>Table 6 of DGT's {latest_release} kilometre release repeats the {earlier_release} "
        f"release's mean kilometres for {release_years[0]}–{release_years[-1]}. Its table 5 repeats "
        "each release's own vehicle-kilometres for its year, to table 5's rounding: for "
        f"{_join([str(y) for y in table_5_full])} in every category, and for "
        f"{_join([str(y) for y in table_5_partial])} in total and in the "
        f"{_words(int(table_5_groups[table_5_partial].max()))} vehicle types the "
        f"{_join([str(y) for y in table_5_partial])} release shares with it. The study holds no "
        f"release of DGT's {unreleased[0]} estimates, so that year's vehicle-kilometres rest on "
        f"the {latest_release} release alone.</p>"
        '<h3 id="checks-coding">Rules find some coding breaks and miss others</h3>'
        "<p>These checks do not find a code that some records use in a way of their own. Rules "
        'written for that find some of the <a href="#coding-breaks">coding breaks</a> above, find '
        "others only in part, and miss the rest:</p><ul>"
        "<li>Rules read on every province and year of the crash records find "
        + _join(list(BUILD_STOPPING_RULES))
        + ' (<a href="tables/dgt_audit_detectors.csv">detectors by province and year</a>). The '
        "build of this site stops where a year of records breaks the pattern such a rule is "
        "expected to find.</li>"
        "<li>Other rules, read on every region, town and year, find the towns whose crashes the "
        "records cover in some years only, the steps in the people admitted to hospital, the moves "
        "between road groups, the fog and strong-wind fields coded another way, the jumps in single "
        "cities' junction shares, the city-years with crashes at hour 0 in daylight or with fields "
        "filled in according to the outcome, and the Basque fall in crashes in towns. A scan of "
        "every code lists each jump of at least "
        f"{_fmt_int(100 * dgt_places.JUMP_SHARE)} points and {_fmt_int(dgt_places.JUMP_CRASHES)} "
        "crashes in its share of a province's or a municipality's crashes.</li>"
        "<li>No rule finds the Catalan records' narrower junction definition of "
        f"{_runs(sorted(narrow_years))}, the rise in {recoded_year} in their crashes on roads they "
        "do not name, or the overturn code they give falls; the crash types that Barcelona city's "
        "and Madrid city's records code their own way, or the Basque records' changes in the codes "
        "for falls, obstacles, run-offs and overturns; Barcelona city's lighting codes; the "
        "urban-motorway zone in Madrid city's records; or the road types, road surface and "
        "lighting in the Servei Català de Trànsit's own file.</li>"
        "<li>The rule for the State's roads finds only some of the owner codes that the Catalan "
        "records set by the outcome and the Basque records change from year to year: those that "
        "leave most crashes on roads named A-, AP- or N- off the measured networks, in the four "
        f"Catalan provinces in {recoded_year}, and in "
        + _join([f"{name} from {int(year)}" for name, year in basque_from.items()])
        + ", whose N- roads are coded to another body.</li>"
        "<li>The rule for a region's one-year owner recode leaves smaller rises unflagged. "
        f"Relative to the {_words(dgt_coding.OWNER_RECODE_YEARS)} years before, the largest of "
        f"{recoded_year} is in {regions.possessive(latest_rise.community)} records, which code "
        f"{_fmt_int(latest_rise.coded_off)} of their {_fmt_int(latest_rise.numbered_crashes)} "
        "interurban crashes on numbered roads off the measured networks against at most "
        f"{_fmt_int(latest_rise.before_max)} a year before. The largest earlier one is in "
        f"{regions.possessive(earlier_rise.community)} of {int(earlier_rise.year)}, "
        f"{_fmt_int(earlier_rise.coded_off)} against at most {_fmt_int(earlier_rise.before_max)} "
        f'(<a href="{DOCS_URL}/data_sources.md">source register</a>).</li></ul>'
    )


# ----------------------------------------------------------------------------- reproduction
def _reproduce() -> str:
    steps = (
        (
            "ingest.py all",
            "reads DGT's raw files into data/staging and runs the checks on the data",
        ),
        ("build_tables.py", "builds the processed table of DGT crash records"),
        ("model.py", "fits the associations in DGT's crash records"),
        ("analyse.py tables", "writes the national result tables, including the explorer's"),
        ("microdata.py build", "builds the Catalan and Barcelona tables"),
        ("microdata.py quality", "checks the Catalan and Barcelona files"),
        ("microdata.py features", "builds the model's features"),
        (
            "microdata.py analyse",
            "writes the Catalan and Barcelona result tables, DGT's coding tables and the "
            "comparisons of the Catalan file and the Barcelona tables with DGT's records",
        ),
        ("microdata.py sources", "compares how each source is recorded"),
        ("severity_model.py", "fits and evaluates the Catalan severity model"),
        ("emef.py all", "estimates car-driving distance by age from the EMEF survey"),
        ("exposure_risk.py all", "computes involvement per kilometre by driver age and its ranges"),
        ("analyse.py figures", "draws the figures and captions"),
        ("build_site.py", "writes this site and docs/FINDINGS.md"),
    )
    rows = "".join(
        f"<li><code>python scripts/{command}</code> {what}.</li>" for command, what in steps
    )
    straight = distance.REPORT_STRAIGHT_LINE_KM["driving"]
    ratio = distance.ROAD_RATIO["driving"]
    return (
        '<h2 id="reproduce">Reproducing the results</h2>'
        "<p>Every result is computed by the code in the repository from the raw published "
        "files, which are kept with their checksums and, where recorded, their download "
        "addresses. The code also holds a few values typed from documents. Some are definitions, "
        "such as the public-holiday calendars that separate working days and the first year whose "
        "deaths within 30 days DGT counted. Others are figures from documents archived in the "
        "repository, which the tests check against those documents. One set is an exception to "
        f'rule 1 of the <a href="{DOCS_URL}/DATA_CONTRACT.md">data contract</a>, that every '
        "result comes from archived files: the figures of the EMEF 2021 distance report.</p>"
        "<p>The report is not archived because its reuse rights are unresolved, so a reader has to "
        "check the figures against the publisher's copy: "
        f'<a href="{distance.REPORT_2021_URL}">{ca(distance.REPORT_2021_TITLE)}</a>, '
        f"{ca(distance.REPORT_2021_PRODUCER)}, {distance.REPORT_2021_DATE} (PDF on omc.cat, "
        f'SHA-256 <code class="file-name">{distance.REPORT_2021_SHA256}</code>). Its mean '
        f"distances of a driving trip, {_fmt_dec(straight * ratio, 1)} km by road and "
        f"{_fmt_dec(straight, 1)} km in a straight line ({ca('Taula 1')}, p. 10), give the ratio "
        f"of {_fmt_dec(ratio, 2)} that turns the EMEF's straight-line distances into road "
        "kilometres. It is a ratio of 2021 means applied to every edition. It sets the level of "
        "nearly every kilometre taken from the EMEF, and hardly changes the ratios between ages. The "
        f"report's other figures ({ca('Taula 1')}; {ca('Gràfic 2')}, p. 18; p. 19; "
        f"{ca('Taula 5')}, p. 26) only check the distance model.</p>"
        "<p>The scripts run in this order, from the repository root:</p>"
        f"<ol>{rows}</ol>"
        "<p>Each page reads its numbers from the result tables and checks many of its "
        "statements against them: the build stops if a table no longer supports a checked "
        "statement. Not every sentence has such a check. Automated tests rerun the checks on "
        f'every change. The <a href="{REPO_URL}#reproduce">README</a> gives the set-up and the '
        f'running times; the <a href="{DOCS_URL}/methodology.md">implementation notes</a> name '
        f'the module behind each method and the <a href="{DOCS_URL}/data_sources.md">source '
        "register</a> gives each source's known coding breaks and terms of use.</p>"
        "<p>The research questions, the choice of sources, the statistical design, the "
        "interpretation and the decision to publish each result are the author's, and so is "
        "responsibility for them. AI coding assistants were used during implementation, "
        "debugging, data-processing work and review.</p>"
    )


def _manifest_note(path_prefix: str, pattern: str) -> str:
    """A date or phrase the source register records in the manifest description of a file."""
    return _manifest_notes(path_prefix, pattern)[-1]


def _manifest_notes(path_prefix: str, pattern: str) -> list:
    """Every distinct match of ``pattern`` (a tuple if it has several groups) in the manifest
    descriptions under ``path_prefix``, sorted."""
    manifest = _manifest()
    rows = manifest[manifest.path.str.startswith(path_prefix)]
    found = sorted({m for text in rows.description for m in re.findall(pattern, str(text))})
    _require({f"the manifest records {pattern!r} for {path_prefix}": len(found) >= 1})
    return found


def _date(text: str, dayfirst: bool = False) -> str:
    """A date as the page writes it: 5 November 2025."""
    stamp = pd.to_datetime(text, dayfirst=dayfirst)
    return f"{stamp.day} {stamp:%B %Y}"


def _downloaded(paths: tuple[str, ...], unless: str | None = None) -> str:
    """When the files under ``paths`` (path prefixes) were downloaded, from the manifest's
    ``added`` column: one date, or the first and the last. A file recorded only as added before a
    date counts as added on it, and the text then says the first date may be earlier. With
    ``unless``, the files whose description matches it are left out."""
    manifest = _manifest()
    rows = manifest[manifest.path.str.startswith(paths)]
    if unless is not None:
        rows = rows[~rows.description.astype(str).str.contains(unless)]
    added = rows.added.astype(str)
    _require({f"the manifest dates the files {paths}": len(added) >= 1})
    dates = pd.to_datetime(added.str.removeprefix("before "))
    first, last = dates.min(), dates.max()
    earlier = bool((dates[added.str.startswith("before ")] == first).any())
    if first == last and not earlier:
        return f"on {_date(str(first))}"
    or_earlier = " or earlier" if earlier else ""
    return f"from {_date(str(first))}{or_earlier} to {_date(str(last))}"


def _reuse() -> str:
    from dgt_stats.emef import publication

    catalan_update = _date(
        _manifest_note("catalonia/", r"rows last updated on the portal (\d{4}-\d{2}-\d{2})")
    )
    barcelona_update = _date(_manifest_note("barcelona/", r"last modified (\d{4}-\d{2}-\d{2})"))
    barcelona_year = _year_label(read_table("bcn_person_severity_share"))
    manifest = _manifest()
    emef_years = sorted(
        {int(y) for y in manifest.path.str.extract(r"^emef/(\d{4})/", expand=False).dropna()}
    )
    _require(
        {
            "the EMEF files cover consecutive years": emef_years
            == list(range(emef_years[0], emef_years[-1] + 1))
        }
    )
    emef_span = f"{emef_years[0]}–{emef_years[-1]}"
    emef_dates = _manifest_notes("emef/", r"file date on omc\.cat (\d{4}-\d{2}-\d{2})")
    microdata_updates = _manifest_notes(
        "dgt/microdata/", r"víctimas (\d{4}), last updated (\d{4}-\d{2}-\d{2})"
    )
    updated_years = [int(year) for year, _ in microdata_updates]
    _require(
        {
            "the microdata with a date of last update are the latest years": updated_years
            == list(range(updated_years[0], MICRODATA_YEARS[-1] + 1))
            and updated_years[0] > MICRODATA_YEARS[0]
        }
    )
    microdata_dates = [
        f"{'those' if i else 'The crash microdata'} of {year} "
        f"{'' if i else 'were last updated '}on {_date(update)}"
        for i, (year, update) in enumerate(microdata_updates)
    ]
    microdata_dated = (
        microdata_dates[0]
        if len(microdata_dates) == 1
        else ", ".join(microdata_dates[:-1]) + " and " + microdata_dates[-1]
    )
    # DGT's stated dates for its latest series, statistical tables and kilometre release.
    ((series_year, series_update),) = _manifest_notes(
        "dgt/tables/series_historicas_",
        r"Anuario de Accidentes (\d{4}) \(.*?last updated (\d{4}-\d{2}-\d{2})",
    )
    ((tables_year, tables_update),) = _manifest_notes(
        "dgt/tables/tablas_estadisticas_",
        r"tablas estadísticas (\d{4}) \(.*?last updated (\d{4}-\d{2}-\d{2})",
    )
    ((km_year, km_update, km_tables),) = _manifest_notes(
        "dgt/km_itv_",
        r"parque móvil (\d{4}), material adicional \(release last updated "
        r"(\d{4}-\d{2}-\d{2}) by DGT's page, tables dated (\d{4}-\d{2}-\d{2})\)",
    )
    _require(
        {
            "the series, the tables and the kilometre release with a stated date are the latest "
            "year's": int(series_year) == int(tables_year) == int(km_year) == MICRODATA_YEARS[-1]
        }
    )
    if series_update == tables_update:
        tables_dated = (
            f"the series and the statistical tables of {series_year} on {_date(series_update)}"
        )
    else:
        tables_dated = (
            f"the series of {series_year} on {_date(series_update)}, the statistical tables on "
            f"{_date(tables_update)}"
        )
    # The DGT files whose stated date the manifest does not record, dated by their download.
    dgt_downloaded = _downloaded(("dgt/",), unless=r"last updated \d{4}-\d{2}-\d{2}")
    ine_downloaded = _downloaded(
        ("ine/ine_poblacion_provincias_edad_sexo.csv", "ine/ine_poblacion_edad_simple_sexo.csv")
    )
    yearbook_modified = _date(
        _manifest_note("transportes/carreteras_", r"por última vez el (\d{2}-\d{2}-\d{4})"),
        dayfirst=True,
    )
    transport_downloaded = _downloaded(("transportes/peaje_", "transportes/movilia_2006"))
    idescat_release = _date(_manifest_note("idescat/", r"\((\d{1,2} [A-Z][a-z]+ \d{4})\)"))
    crtm_update = _date(_manifest_note("crtm/", r"last updated (\d{4}-\d{2}-\d{2})"))
    return (
        '<h2 id="reuse">Reuse</h2>'
        f'<p>The code is under the <a href="{REPO_URL}/blob/main/LICENSE">MIT licence</a>, which '
        "covers the code only. The result tables, the figures and the tools' data are the "
        "study's calculations from the sources below, and each may be reused on the terms of "
        'the sources it is computed from: the <a href="downloads.html#reuse">downloads '
        "page</a> gives those terms and names each file's sources. The data keep the terms of "
        "the bodies that publish them, and most of those terms require "
        "the date of the data's last update to be given. Where a provider publishes that date, "
        "it is given below. Where it does not, the date given is the one the file itself "
        "records or, failing that, the day it was downloaded, as the source register records "
        "it, and the text says which.</p>"
        "<p>DGT's crash microdata are catalogued on datos.gob.es, whose "
        '<a href="https://datos.gob.es/avisolegal">legal notice</a> allows reuse if the source '
        "is named, the meaning is not distorted, the date of last update is kept, no "
        "endorsement is implied and the metadata are kept. DGT's other statistics name no "
        "licence. They are reused as public-sector information under Ley 37/2007 on the reuse "
        "of public-sector information, on the same conditions. Source: Dirección General de "
        f"Tráfico. {microdata_dated}; {tables_dated}; and the kilometre release of {km_year} on "
        f"{_date(km_update)}, its tables being dated {_date(km_tables)}. DGT's pages state a "
        "date of last update for its earlier files too. The source register gives those of the "
        "earlier microdata, statistical tables and kilometre releases, some of which are "
        "placeholders, and the manifest dates the earlier files by their download, "
        f"{dgt_downloaded}.</p>"
        "<p>INE's population tables are under the "
        '<a href="https://creativecommons.org/licenses/by/4.0/">Creative Commons Attribution '
        '4.0</a> licence (<a href="https://www.ine.es/aviso_legal/">INE legal notice</a>): '
        '<span lang="es">Elaboración propia con datos extraídos del sitio web del INE: '
        "www.ine.es</span>. The tables as downloaded carry no date of last update; they were "
        f"downloaded {ine_downloaded}.</p>"
        "<p>The files of the Ministerio de Transportes y Movilidad Sostenible are reused under "
        'its <a href="https://www.transportes.gob.es/ministerio/aviso-legal">legal notice</a>, '
        "which allows commercial and non-commercial reuse if the origin is cited, the date of "
        "last update is kept, the content is not distorted, no endorsement is implied and the "
        'metadata are kept: <span lang="es">Origen de los datos: Ministerio de Transportes y '
        "Movilidad Sostenible</span>. Its road-traffic series, the tables of its yearbook "
        f"{labels.ROAD_TRAFFIC_TITLE}, carries no published date of last update; by its own "
        "metadata the file was last modified on "
        f"{yearbook_modified}. The toll-motorway series and "
        "the MOVILIA tables carry no date of last update; they were downloaded "
        f"{transport_downloaded}.</p>"
        "<p>The fuel statistics are from CORES, the Corporación de Reservas Estratégicas de "
        f'Productos Petrolíferos. Its <a href="{dictionary.SOURCES["cores"].link}">legal '
        "notice</a> allows its information to be used if the meaning is not distorted, no "
        "endorsement is implied, the date of last update is given and a source line in fixed "
        "words ends whatever uses the information. That line, with the date the file states, ends "
        "each page and figure caption that uses the data, and the description of each table "
        "computed from them. The legal notice prohibits reproducing the information without "
        "CORES's prior written authorisation, which this study has not obtained for the copy of "
        f"the file in its repository. {esc(io_traffic.cores_notice())}.</p>"
        "<p>The Catalan crash file is reused under the "
        f"<a href=\"{dictionary.SOURCES['sct'].link}\">Llicència oberta d'ús d'informació - "
        f"Catalunya</a>. Source: {labels.SCT_CITATION}; data last updated on {catalan_update}. "
        "The licence requires data supplied anonymised to carry a prohibition: no one may try to "
        "reverse the anonymisation by adding data from other sources. The Barcelona crash records "
        "are "
        "published by the Ajuntament de Barcelona on Open Data BCN under the "
        '<a href="https://creativecommons.org/licenses/by/4.0/">Creative Commons Attribution '
        f"4.0</a> licence ({barcelona_year} files last modified on {barcelona_update}); the "
        "site reads them into its own tables and does not alter the files.</p>"
        "<p>The EMEF figures are this study's own calculations from the public-use microdata "
        f"(ATM, Idescat and Institut Metròpoli, Enquesta de mobilitat en dia feiner {emef_span}, "
        "Autoritat del Transport Metropolità); they are not official results. This study relies "
        'on the open-data clause of the <a href="https://www.omc.cat/ca/avis-legal">legal '
        "notice</a> of the Observatori de la Mobilitat de Catalunya, which requires the rights "
        "holder, the Consorci de l'Autoritat del Transport Metropolità de l'àrea de Barcelona, "
        "and the source to be cited, the meaning to be kept and the date of last update to be "
        "given. Another section of the notice prohibits using or reproducing the website's "
        "contents without permission, and the notice does not say how the two fit together. "
        'Whether the clause covers the <a href="downloads.html#reuse">documents on the '
        "survey</a> kept in the repository is an open question. The files were last updated on "
        f"omc.cat between {_date(emef_dates[0])} and {_date(emef_dates[-1])}, and the register "
        "gives each file's date. The survey's dictionaries allow an estimate to be published "
        f"only if it rests on at least {publication.MIN_SAMPLE_OBSERVATIONS} sample "
        "observations, and a table only if at least "
        f"{publication.MIN_VALID_CELL_SHARE:.0%} of its cells do, and require a cell that may "
        "not be published to be marked “..”. The published tables meet the first two conditions "
        "and depart from the third: the files leave a cell the rule withholds empty, so that its "
        "column stays numeric, with beside it the count of sample observations it would rest "
        "on.</p>"
        "<p>The census count of employed people aged 65 and over in Catalonia comes from Idescat's "
        f"release of {idescat_release}, reused under Idescat's "
        '<a href="https://www.idescat.cat/institut/web/?lang=en">legal notice</a>, which allows '
        "reuse if the source is cited, the content is not altered and the date of the latest "
        "update is given. Source: created upon the basis of Idescat's own data.</p>"
        "<p>The Madrid survey figures are this study's calculations from the Consorcio Regional "
        "de Transportes de Madrid's EDM2018 data, processed data in the words of its licence "
        '(<span lang="es">datos explotados</span>; '
        '<a href="https://www.crtm.es">Powered by CRTM</a>). The CRTM\'s '
        '<a href="https://www.crtm.es/licencia-de-uso">open-data licence</a> allows reuse, '
        "commercial or not, if the CRTM is cited as the source, “Powered by CRTM” is shown with "
        "a link to its website, and the date of update and the conditions of reuse are kept: "
        f"the two EDM2018 workbooks were last updated on {crtm_update}. The extracts kept in "
        "the repository are the CRTM's own data and are shared under the same licence; the "
        "tables computed from them add value, and the licence allows them other terms.</p>"
        "<p>Every published figure is an aggregate, and nothing identifies a person. The "
        f'file-by-file terms and dates are in the <a href="{DOCS_URL}/data_sources.md">source '
        "register</a>.</p>"
    )


# The analysis pages whose technical detail lives on this page: each module may define
# ``technical_notes(captions)``, which returns one or more sections (each opening with an h2), in
# the order of the navigation.
NOTE_MODULES = (
    "long_run",
    "seasons",
    "policy",
    "drivers",
    "vehicles",
    "factors",
    "severity",
    "regional",
    "models",
)


def _technical_notes(captions: dict[str, str]) -> str:
    import importlib

    parts = []
    for name in NOTE_MODULES:
        module = importlib.import_module(f"dgt_stats.site.{name}")
        notes = getattr(module, "technical_notes", None)
        if notes is not None:
            parts.append(notes(captions))
    return "".join(parts)


def page_data(captions: dict[str, str]) -> str:
    body = summary(
        "This page defines the terms the site uses, explains how each rate is built and how a "
        "change is judged against the variation of an ordinary year, and describes the police "
        "records' coding breaks and missing values. The checks on the data, how to reproduce "
        "the results and the terms of reuse follow; the technical notes of the analysis pages "
        "come last, page by page."
    )
    body += _definitions()
    body += _rates()
    body += _records(captions)
    body += _checks()
    body += _reproduce()
    body += _reuse()
    body += _technical_notes(captions)
    body += downloads(
        [
            ("validation", "checks on the data"),
            ("missingness_by_year", "missing values by field and year"),
            ("dgt_audit_recodings", "yearly counts behind the coding changes"),
            ("dgt_audit_town_coverage", "crashes in towns by municipality, year and month"),
            ("dgt_audit_town_admissions", "people admitted by city, year and month"),
            ("dgt_audit_code_jumps", "jumps in one code's share by place and year"),
            ("gen_coding_by_region", "road-type and junction codes by region and year"),
            ("q2_other_road_by_period", "crashes on “other” roads by run of years"),
            ("dgt_audit_presence_coding", "fog and wind coding by province and year"),
            ("road_class_owner_coding", "road owner coding by region, year and outcome"),
            (
                "road_class_basque_owner_coding",
                "road owner coding in the Basque records by year and road",
            ),
            ("longrun_km_check", "interurban deaths against the trend per measured kilometre"),
            ("longrun_km_coverage", "interurban deaths on roads the kilometres leave out"),
            ("risk_licence_18_29", "car-licence holding at 18–29 against 45–64, by province"),
            ("risk_fled_drivers", "drivers who left the scene, by age"),
            ("risk_older_per_licence_holder", "Madrid's km per licence holder at 75 and over"),
            ("drivers_sex_licence_class", "men against women per car or any licence holder"),
        ]
    )
    return render_page(
        "data",
        "Methodology",
        "How the study's results are produced: definitions, rates, police records, checks on "
        "the data, reproduction, reuse and each page's technical notes.",
        body,
    )
