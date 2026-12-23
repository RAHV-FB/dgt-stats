"""Figure recipes: which summary feeds which chart, with the caption each figure carries.

One figure per idea, drawn where it shows something a sentence cannot: a ranking that reverses,
a distribution a single estimate has to be read against, a discontinuity in the data themselves.
Tables that a figure already says are not drawn twice; they are written to ``reports/tables``
and linked from the page as CSV. A caption says what is shown, for which population and period,
with at most one short clause the reader needs to read the chart; model specifications belong
on the pages and in the methodology.
"""

from __future__ import annotations

import calendar
import json
import logging
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from dgt_stats import (
    codes,
    edm2018,
    factors,
    features,
    labels,
    plots,
    policy,
    risk_trends,
    seasonality,
    summaries,
)
from dgt_stats.emef import exposure as emef_exposure
from dgt_stats.io_traffic import cores_notice
from dgt_stats.microdata import charts as microdata_charts
from dgt_stats.paths import FIGURES_DIR, KM_RELEASE_YEARS, NARROW_FIGURES_DIR, TABLES_DIR

CAPTIONS_PATH = FIGURES_DIR / "captions.json"
# The title the page prints above each figure; the SVGs carry none (``plots.TITLES``).
TITLES_PATH = FIGURES_DIR / "titles.json"
log = logging.getLogger(__name__)

SERIES_SOURCE = f"DGT, {labels.SERIES_TITLE}"
MICRODATA_SOURCE = f"DGT, {labels.MICRODATA_TITLE}"
TABLES_SOURCE = f"DGT, {labels.TABLES_TITLE}"
KM_SOURCE = f"DGT, {labels.KM_FIRST_RELEASE_TITLE}"
POPULATION_SOURCE = "INE, Estadística Continua de Población"
CENSUS_SOURCE = f"DGT, {labels.CENSUS_TITLE}"
FUEL_SOURCE = "CORES, consumo de productos petrolíferos"
ROAD_TRAFFIC_SOURCE = (
    f"Ministerio de Transportes y Movilidad Sostenible, {labels.ROAD_TRAFFIC_TITLE}, "
    f"{labels.ROAD_TRAFFIC_TABLE}"
)
TRAFFIC_SOURCE = (
    f"{FUEL_SOURCE}; Ministerio de Transportes y Movilidad Sostenible, "
    "tráfico en autopistas estatales de peaje"
)


def _caption(shown: str, source: str, n: str | int | None = None) -> str:
    """A figure caption: what is shown (population and period included, and at most one short
    clause a reader needs to read the chart), then the source and the count. A caption that names
    CORES's fuel series among its sources closes with the notice and the date of last update
    CORES's terms require."""
    text = f"{shown}. Source: {source}."
    if n is not None:
        text += f" n = {n:,}." if isinstance(n, int) else f" n = {n}."
    if FUEL_SOURCE in source:
        text += f" {cores_notice()}."
    return text


def _ranges(text: str) -> str:
    """A range written with a hyphen between numbers (hours 10-13) with an en dash."""
    return re.sub(r"(?<=\d)-(?=\d)", "–", text)


def _year_runs(years: list[int]) -> list[str]:
    """Years as runs of consecutive years: [2005, 2007, 2008, 2009] gives 2005 and 2007–2009."""
    runs: list[list[int]] = []
    for year in sorted(years):
        if runs and year == runs[-1][-1] + 1:
            runs[-1].append(year)
        else:
            runs.append([year])
    return [str(run[0]) if len(run) == 1 else f"{run[0]}–{run[-1]}" for run in runs]


def _number_word(value: int) -> str:
    """A small count in words, as running prose writes it."""
    words = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    return words[value] if 0 <= value < len(words) else f"{value:,}"


def _join_words(items: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def build_all(
    figures_dir: Path = FIGURES_DIR, frames: dict[str, pd.DataFrame] | None = None
) -> dict[str, str]:
    """Write every figure as SVG and return ``{figure name: caption}``; also saves captions.json
    and titles.json, the title the page prints above each figure.

    Every figure is drawn twice from the same data: for a desktop column, and into ``narrow/``
    for a phone's (``plots.narrow``). The build fails if the two passes disagree on the figures,
    their captions or their titles, or if a narrow figure comes out too wide for a phone.

    ``frames`` are the summaries by registry name; when omitted they are computed here.
    """
    frames = frames if frames is not None else {}

    def summary(name: str) -> pd.DataFrame:
        if name not in frames:
            frames[name] = summaries.SUMMARIES[name]()
        return frames[name].copy()

    figures_dir.mkdir(parents=True, exist_ok=True)
    captions: dict[str, str] = {}
    plots.TITLES.clear()
    _draw_all(figures_dir, captions, summary)
    titles = dict(plots.TITLES)
    narrow_dir = figures_dir / NARROW_FIGURES_DIR.name
    narrow_captions: dict[str, str] = {}
    with plots.narrow():
        _draw_all(narrow_dir, narrow_captions, summary)
    if narrow_captions != captions or plots.TITLES != titles:
        raise ValueError("the narrow figures differ from the wide ones")
    widths = {name: svg_width(narrow_dir / f"{name}.svg") for name in captions}
    too_wide = {name: width for name, width in widths.items() if width > plots.NARROW_MAX_POINTS}
    if too_wide:
        raise ValueError(f"narrow figures wider than a phone's column (points): {too_wide}")

    target = figures_dir / CAPTIONS_PATH.name
    target.write_text(json.dumps(captions, indent=2, ensure_ascii=False), encoding="utf-8")
    missing = sorted(set(captions) - set(titles))
    if missing:
        raise ValueError(f"figures drawn without a title: {missing}")
    (figures_dir / TITLES_PATH.name).write_text(
        json.dumps({name: titles[name] for name in captions}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for directory in (figures_dir, narrow_dir):
        for path in sorted(directory.glob("*.svg")):
            if path.stem not in captions:
                path.unlink()
                log.info("removed stale figure %s", path.relative_to(figures_dir))
    return captions


_SVG_WIDTH = re.compile(r'<svg[^>]*?\swidth="([\d.]+)pt"')


def svg_width(path: Path) -> float:
    """A chart's width in points, from its SVG."""
    match = _SVG_WIDTH.search(path.read_text(encoding="utf-8")[:2000])
    if not match:
        raise ValueError(f"no width in {path}")
    return float(match.group(1))


def _draw_all(figures_dir: Path, captions: dict[str, str], summary) -> None:
    """Every figure, into ``figures_dir``, with its caption added to ``captions``."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _long_run_figures(figures_dir, captions, summary)
    _season_figures(figures_dir, captions, summary)
    _sex_figures(figures_dir, captions, summary)
    _factor_figures(figures_dir, captions, summary)
    if summaries.model_tables_present():
        _severity_figures(figures_dir, captions)
    else:
        log.warning("model tables missing: run scripts/model.py to get the severity figures")
    _driver_exposure_figures(figures_dir, captions)
    _vehicle_figures(figures_dir, captions, summary)
    _policy_figures(figures_dir, captions, summary)
    _data_figures(figures_dir, captions)
    # The regional crash-record figures (Catalonia, Barcelona, the severity model's tests); skipped
    # when the microdata tables are not built.
    microdata_charts.build(figures_dir, captions)
    _severity_model_figures(figures_dir, captions)


# --------------------------------------------------------------------------- counts and risk


# Panel titles of the trend chart. Both panels plot a count of deaths a year; what differs is the
# measure the trend was fitted to, so each title names what is counted and that measure.
LONG_RUN_PANELS = {
    "Deaths": "All deaths a year; trend fitted to the count",
    "Deaths per tonne of road fuel": "All deaths a year; trend fitted per tonne of road fuel",
}
# The zoom of the ratio charts: the decade before the pandemic and every year after it.
RATIO_ZOOM_YEARS = 10
# Panel titles of the kilometre check, by measure; the caption says why the fuel panel is only a
# check.
LONG_RUN_KM_PANELS = {
    "per_km": "Per measured interurban vehicle-km",
    "per_fuel": "Over national road fuel (check)",
}


def _long_run_figures(figures_dir: Path, captions: dict[str, str], summary) -> None:
    raw = summary("longrun_series")
    # Each panel title says what the panel counts, so every measure needs one, and each panel
    # must plot a count of deaths (the rates' trends converted back into deaths).
    untitled = set(raw.measure_label) - set(LONG_RUN_PANELS)
    if untitled or not set(raw.numerator) <= {"deaths_30d"}:
        raise ValueError(f"l1 panel titles: untitled {untitled} or a panel that is not a count")
    fit_end = int(raw[raw.period == "fitted"].year.max())
    first_projected = fit_end + 1
    # How far ahead ranges built this way held before the pandemic (``held_horizon``, one value
    # for both measures, which the kilometre check's ranges are built as): further ahead a year
    # outside the band is not read as unusual, and the captions say so.
    held = sorted(set(raw.held_horizon.astype(int)))
    if len(held) != 1 or held[0] < 1:
        raise ValueError(f"l1 and l4 captions: ranges held {held} years ahead, not one horizon")
    held_years = f"{_number_word(held[0])} year{'s' if held[0] > 1 else ''}"
    held_note = (
        f"before {first_projected}, ranges built this way held only {held_years} ahead, so "
        "further ahead a year outside the band is not read as unusual"
    )
    series = raw.assign(measure_label=raw.measure_label.replace(LONG_RUN_PANELS))
    order = list(dict.fromkeys(series.measure_label))
    plots.trend_projection(
        series,
        "measure_label",
        "year",
        "observed",
        "expected",
        "low",
        "high",
        figures_dir / "l1_trend_projection.svg",
        "Road deaths against the pre-pandemic trend, as a count and per tonne of road fuel",
        last_fitted=fit_end,
        order=order,
        ylabel="Deaths within 30 days, a year",
    )
    zoom_first = fit_end - RATIO_ZOOM_YEARS + 1
    sources = f"{SERIES_SOURCE}; {FUEL_SOURCE}"
    fuel = raw[raw.measure == "road_fuel"]
    fuel_note = f" (road fuel from {int(fuel.year.min())})" if not fuel.empty else ""
    captions["l1_trend_projection"] = _caption(
        f"Deaths within 30 days, Spain, {int(raw.year.min())}–{int(raw.year.max())}"
        f"{fuel_note}, against segmented trends fitted up to {fit_end} and projected from "
        f"{first_projected} with 95% prediction intervals, which assume the trend went on "
        f"({held_note}); the trend per tonne of fuel is converted back into deaths",
        sources,
    )

    check = summary("longrun_km_check")
    fit_first = int(check.year.min())
    coverage = summary("longrun_km_coverage")
    outside = (
        f"{coverage.outside_share.min() * 100:.1f}% to {coverage.outside_share.max() * 100:.1f}%"
    )
    covered = f"{int(coverage.year.min())}–{int(coverage.year.max())}"
    check = check[check.year >= zoom_first]
    untitled = set(check.measure) - set(LONG_RUN_KM_PANELS)
    if untitled:
        raise ValueError(f"l4 panel titles: no title for {sorted(untitled)}")
    check = check.assign(measure_label=check.measure.map(LONG_RUN_KM_PANELS))
    plots.ratio_panels(
        check,
        "measure_label",
        "year",
        "ratio",
        "range_low",
        "range_high",
        figures_dir / "l4_km_against_fuel.svg",
        "Interurban deaths against the pre-pandemic trend: per measured kilometre, and over "
        "national road fuel as a check",
        last_fitted=fit_end,
        order=list(dict.fromkeys(check.measure_label)),
        ylabel="Observed ÷ trend",
    )
    captions["l4_km_against_fuel"] = _caption(
        f"Interurban deaths within 30 days as a ratio to a trend fitted to {fit_first}–{fit_end} "
        f"and projected from {first_projected}, per measured vehicle-kilometre and, as a check "
        "on fuel as a measure of traffic, over the road fuel sold for every road in Spain, towns "
        "included, with the trend's 95% prediction range shaded, which assumes the trend went "
        f"on ({held_note}), Spain, "
        f"{int(check.year.min())}–{int(check.year.max())}; the kilometres, partly estimated for "
        f"{int(check.year.max())}, leave out roads run by municipalities and other bodies, which "
        f"account for {outside} of interurban deaths ({covered})",
        f"{SERIES_SOURCE}; {FUEL_SOURCE}; {ROAD_TRAFFIC_SOURCE}",
    )


# --------------------------------------------------------------------------- seasons


# The three measures of road use drawn beside deaths on the seasons page, the same in both of its
# line charts. Greys alone left them hard to tell apart, so each has its own colour (near-black,
# orange, purple: every pair, and each with the accent of deaths, stays apart under red-green and
# blue-yellow colour-vision deficiency on the charts' white ground), its own marker shape and its
# own dash.
SEASON_STYLES = {
    "Road fuel sold (petrol + diesel)": {
        "color": "#2b2b2b",
        "linestyle": (0, (5, 2)),
        "marker": "s",
        "markersize": 3.2,
    },
    "Petrol sold only": {
        "color": plots.CATEGORICAL[1],
        "linestyle": (0, (5, 2, 1, 2)),
        "marker": "^",
        "markersize": 3.8,
    },
    "Toll-motorway traffic per km": {
        "color": plots.CATEGORICAL[2],
        "linestyle": (0, (1, 1.6)),
        "marker": "D",
        "markersize": 3.2,
    },
}


def _season_styles(frame: pd.DataFrame) -> dict[str, dict[str, object]]:
    """The fixed look of each road-use series; the build fails on a series without one."""
    names = list(dict.fromkeys(frame.series_label))[1:]
    unstyled = set(names) - set(SEASON_STYLES)
    if unstyled:
        raise ValueError(f"season charts: no style for {sorted(unstyled)}")
    return {name: SEASON_STYLES[name] for name in names}


def _season_figures(figures_dir: Path, captions: dict[str, str], summary) -> None:
    wide = summary("season_profile")
    labels = {"deaths_all": "Deaths, all roads", **seasonality.TRAFFIC_SERIES}
    profile = wide.melt(
        id_vars=["month", "month_label"],
        value_vars=list(labels),
        var_name="series",
        value_name="index",
    )
    profile["series_label"] = profile.series.map(labels)
    plots.month_lines(
        profile,
        "series_label",
        "index",
        figures_dir / "m1_season_profile.svg",
        "Deaths and three measures of road use by month (average month = 100)",
        order=list(dict.fromkeys(profile.series_label)),
        reference=100,
        focal=profile.series_label.iloc[0],
        styles=_season_styles(profile),
    )
    effects = summary("season_month_effects")
    pooled = [int(year) for year in str(effects.years.iloc[0]).split()]
    left_out = sorted(set(range(min(pooled), max(pooled) + 1)) - set(pooled))
    years = f"{min(pooled)}–{max(pooled)} ({', '.join(str(y) for y in left_out)} left out)"
    captions["m1_season_profile"] = _caption(
        "Deaths within 30 days, road fuel sold (petrol plus diesel), petrol sold and "
        "toll-motorway traffic per kilometre by month, each divided by its year's mean month "
        f"and averaged over {years}, Spain; petrol and toll motorways cover only part of all "
        "traffic, and toll traffic is a daily average where the other series are monthly totals",
        f"{SERIES_SOURCE}; {TRAFFIC_SOURCE}",
    )

    short = {"none": "Deaths per day", "road_fuel_tonnes": "Per tonne of road fuel sold"}
    effects = effects.assign(panel=effects.exposure.map(short))
    plots.dot_interval_panels(
        effects,
        "panel",
        "month_label",
        "rate_ratio",
        "low",
        "high",
        figures_dir / "m2_month_effects.svg",
        "Deaths by month against the average month, per day and per tonne of road fuel",
        order=list(dict.fromkeys(effects.month_label)),
        panel_order=list(short.values()),
        xlabel="Deaths against the average month (dotted line: the same)",
        reference=1.0,
        from_zero=False,
        shared=True,
    )
    captions["m2_month_effects"] = _caption(
        "Deaths within 30 days in each month against the average month of the same year, per "
        f"day of the month and per tonne of road fuel sold, Spain, {years}, with 95% intervals, "
        "each for its month taken alone",
        f"{SERIES_SOURCE}; {FUEL_SOURCE}",
    )

    changes = summary("season_lockdown")
    year = seasonality.LOCKDOWN_YEAR
    before = seasonality.LOCKDOWN_BASELINE
    baseline = f"{min(before)}–{max(before)}"
    # The leap day: each month is compared per day, and the caption says which one had 29 days.
    leap = changes[changes.days == 29]
    if len(leap) != 1:
        raise ValueError(f"season charts: expected one month of 29 days, got {len(leap)}")
    leap_month = calendar.month_name[int(leap.month.iloc[0])]
    lockdown = changes.melt(
        id_vars=["month", "month_label"],
        value_vars=["deaths_change", "road_fuel_tonnes_change"],
        var_name="series",
        value_name="change",
    )
    lockdown["series_label"] = lockdown.series.map(
        {
            "deaths_change": "Deaths, all roads",
            "road_fuel_tonnes_change": seasonality.TRAFFIC_SERIES["road_fuel_tonnes"],
        }
    )
    plots.month_lines(
        lockdown,
        "series_label",
        "change",
        figures_dir / "m3_lockdown.svg",
        f"{year} against the same month of {baseline}, per day: deaths and road fuel sold",
        order=list(dict.fromkeys(lockdown.series_label)),
        reference=0,
        percent=True,
        focal=lockdown.series_label.iloc[0],
        styles=_season_styles(lockdown),
    )
    captions["m3_lockdown"] = _caption(
        "Change per day in deaths within 30 days and in road fuel sold (petrol plus diesel) in "
        f"each month of {year} against the mean of the same month in {baseline}, Spain "
        f"({leap_month} {year} had {int(leap.days.iloc[0])} days); the state of alarm began on "
        f"14 March {year}",
        f"{SERIES_SOURCE}; {FUEL_SOURCE}",
    )


def _sex_figures(figures_dir: Path, captions: dict[str, str], summary) -> None:
    ratios = summary("drivers_sex_ratios")
    short = {
        "involved_per_1000_licences": "Involved, per car-licence holder",
        "deaths_per_million_licences": "Killed, per car-licence holder",
        "deaths_per_1000_involved": "Killed, once involved",
    }
    cars = ratios[ratios.scope == "car"].assign(panel=lambda f: f.measure.map(short))
    rates_table = summary("drivers_sex_rates")
    (pooled,) = rates_table.years.unique()
    pooled = str(pooled).replace("-", "–")
    # Beside the crude ratio at 18 and over, the ratio at equal age (Mantel-Haenszel over bands).
    adjusted = cars[cars.band == "18+"].assign(
        band_label="18 and over, at equal age",
        ratio=lambda f: f.ratio_age_adjusted,
        low=lambda f: f.age_adjusted_low,
        high=lambda f: f.age_adjusted_high,
    )
    cars = pd.concat([cars, adjusted], ignore_index=True)
    plots.dot_interval_panels(
        cars,
        "panel",
        "band_label",
        "ratio",
        "low",
        "high",
        figures_dir / "a3_sex_ratios.svg",
        f"Men against women, private-car drivers: crashing, and dying ({pooled})",
        order=list(dict.fromkeys(cars.band_label)),
        panel_order=list(short.values()),
        # Ratios on a log scale, where a ratio of 2 and one of 1/2 are the same distance from 1.
        xlabel="Ratio, men to women, log scale (dotted line: the same rate)",
        reference=1.0,
        from_zero=False,
        shared=True,
        log=True,
    )
    adults = rates_table[(rates_table.scope == "car") & (rates_table.band == "18+")]
    captions["a3_sex_ratios"] = _caption(
        "Men's rates divided by women's among private-car drivers (taxis and ride-hailing cars "
        "excluded), by age band and at 18 and over, crude and at equal age (men and women "
        "compared within each band): involvement in injury crashes and death within 30 days per "
        f"holder of a car (B) licence, and death per driver involved, Spain, {pooled} pooled, "
        "with 95% intervals, which allow for chance in the counts only, not for differences "
        "between years. The estimates per kilometre are given in the text",
        f"{TABLES_SOURCE}; {CENSUS_SOURCE}",
        f"{int(adults.drivers_involved.sum()):,} drivers involved",
    )


def _factor_figures(figures_dir: Path, captions: dict[str, str], summary) -> None:
    pooled = summary("speed_severity_pooled")
    adjusted = pooled.road_type == "adjusted"
    shown = pooled.assign(
        label=pooled.road_type_label.where(~adjusted, "Adjusted for road type and year"),
        block=np.where(adjusted, "All roads", "By road type"),
        kind=np.where(adjusted, "summary", "focal"),
    )
    shown = pd.concat([shown[~adjusted], shown[adjusted]])
    plots.dot_interval(
        shown,
        "label",
        "rate_ratio",
        "ratio_low",
        "ratio_high",
        figures_dir / "f1_speed_severity.svg",
        "Deaths per crash when speed is recorded, against other crashes",
        xlabel="Ratio of deaths per 100 crashes, log scale (dotted line: the same)",
        reference=1.0,
        style="kind",
        group="block",
        log=True,
    )
    # The comparison reads the crash records of the years it pools, so its source line cites those
    # years alone.
    (span,) = pooled.year.unique()
    years = str(span).replace("-", "–")
    shares = summary("factor_shares")
    shares = shares[shares.zone != "all"]
    report_years = f"{int(shares.year.min())}–{int(shares.year.max())}"
    report_source = f"DGT, {labels.SPEED_REPORT_NAME} {report_years}"
    captions["f1_speed_severity"] = _caption(
        "Deaths within 30 days per 100 injury crashes in which the police recorded "
        "inappropriate speed, as a ratio to the same rate in the other injury crashes on the "
        f"same type of road, Spain outside Catalonia and the Basque Country, {years} pooled, "
        "with 95% intervals that allow for year-to-year variation; the adjusted ratio's interval "
        "holds for its weighting of the four road types and is not a range for any one of them",
        f"{report_source}; DGT, {labels.MICRODATA_NAME} {years}",
        f"{int(pooled.speed_crashes.sum()):,} crashes with inappropriate speed recorded",
    )

    plots.segmented_small_multiples(
        shares,
        "factor",
        "year",
        "share",
        "zone_label",
        "segment",
        figures_dir / "f2_factor_shares.svg",
        "Share of injury crashes with each factor recorded; gaps are breaks in comparability",
        order=[
            "Alcohol",
            "Inappropriate speed",
            "Distraction or inattention",
            "Illegal manoeuvres",
        ],
        series_order=["Interurban roads", "Urban streets"],
    )
    captions["f2_factor_shares"] = _caption(
        "Injury crashes with each factor recorded, as a share of all "
        "injury crashes on interurban roads and on urban streets, Spain outside Catalonia and "
        f"the Basque Country, {report_years}; a line breaks, at a short vertical mark, where the "
        "share "
        f"rises by more than {factors.BREAK_RATIO - 1:.0%} or falls by more than "
        f"{1 - 1 / factors.BREAK_RATIO:.0%} in a year, or a year has fewer than "
        f"{factors.MIN_CRASHES} crashes",
        report_source,
    )


# --------------------------------------------------------------------------- severity


# The model table keeps DGT's Spanish name for a road type; the figure uses the English one that
# the crash-circumstances page and its tables use.
FOREST_LEVELS = {"autovía": "dual carriageway"}
# A level with more than this share of its crashes in one recording regime's records
# (``models.REGIMES``) is named in the caption beside its odds ratio refitted without them, as the
# severity page's ``MAX_REGIME_SHARE`` notes the rows of its table of locations.
CONCENTRATED_SHARE = 0.5


def _severity_figures(figures_dir: Path, captions: dict[str, str]) -> None:
    coefficients = summaries.read_model_table("q3_model_coefficients")
    n_model = int(coefficients.n.iloc[0])
    fatal_rows = coefficients[
        (coefficients.outcome == "fatal") & (coefficients.predictor != "year")
    ]
    # The levels that stand for a missing value record how the form was filled in, not what
    # happened (``is_nuisance``); they stay in the table and are left out of the figure.
    nuisance = fatal_rows[fatal_rows.is_nuisance.astype(bool)]
    table = fatal_rows[~fatal_rows.is_nuisance.astype(bool)].assign(
        level=lambda f: f.level.astype(str).replace(FOREST_LEVELS).map(_ranges)
    )
    spanish = sorted(set(table.level[table.level.str.contains("[áéíóúñ]")]))
    if spanish:
        raise ValueError(f"s1 forest plot: levels without an English label: {spanish}")
    plots.forest(
        table,
        "predictor_label",
        "level",
        "odds_ratio",
        "or_low",
        "or_high",
        figures_dir / "s1_forest_fatal.svg",
        "Odds of at least one death, by crash circumstance",
        reference_flag="is_reference",
    )
    # A level with no crash of the modelled outcome has no odds ratio, so the forest plot leaves
    # its row out; name it here rather than letting the reader wonder, and derive the sentence
    # from the table so that it follows the data on a refit.
    separated = table[table.odds_ratio.isna() & ~table.is_reference.astype(bool)]
    note = ""
    if not separated.empty:
        named = ", ".join(
            f"{row.predictor_label.lower()} '{row.level}' ({row.crashes:,} crashes)"
            for row in separated.itertuples()
        )
        plural = len(separated) > 1
        note = (
            f"; {named} {'have' if plural else 'has'} no fatal crash and "
            f"{'are' if plural else 'is'} not drawn"
        )
    # A level whose fatal crashes come from too few provinces, or whose standard error rests on a
    # few of them, has an odds ratio and no interval (``models.MIN_EVENT_PROVINCES``,
    # ``models.MIN_EFFECTIVE_DF``): its marker is drawn alone and its label says so. The caption
    # gives the intervals where they are reliable, and the note under the severity page's table of
    # locations says what makes one so. (That page's captions may run to 100 words; this one does.)
    alone = table[table.odds_ratio.notna() & table.or_low.isna()]
    reliable = " where reliable" if not alone.empty else ""
    years = coefficients[coefficients.predictor == "year"].level.astype(int)
    # The fields the regression does not read in the Catalan records, from the table, and of them
    # those the records fill in according to the outcome; those it does not read in Barcelona
    # city's; and the vehicle count, which it does not read where it holds the pedestrians struck
    # (``features.pedestrians_among_vehicles``).
    not_read = set(nuisance.predictor[nuisance.level == features.NOT_READ])
    unread = tuple(
        name
        for name in features.PREDICTORS
        if name in not_read and name in features.NOT_READ_FIELDS
    )
    city_unread = tuple(
        name
        for name in features.PREDICTORS
        if name in not_read and name in features.CITY_NOT_READ_FIELDS
    )
    vehicles_unread = not_read & set(features.PEDESTRIAN_NOT_READ_FIELDS)
    if not_read - set(unread) - set(city_unread) - vehicles_unread:
        raise ValueError(f"s1 forest plot: unexplained not-read fields: {sorted(not_read)}")
    # And the city-years outside Catalonia whose records fill some fields in according to the
    # outcome, which it does not read there (``features.city_year_rows``).
    in_cells = nuisance.level == features.NOT_READ_CITY_YEAR
    city_years = summaries.read_model_table("q3_city_year_recording")
    cells = features.city_years_not_read(city_years)
    if bool(in_cells.any()) != (len(cells) > 0) or set(nuisance.predictor[in_cells]) != {
        field for fields in cells.fields for field in fields
    }:
        raise ValueError("s1 forest plot: the city-years left unread are not the table's")
    filled = tuple(name for name in unread if name in features.OUTCOME_FILLED_FIELDS)
    others = tuple(name for name in unread if name not in features.OUTCOME_FILLED_FIELDS)
    unread_parts = [f"the Catalan {features.labels_in_text(filled)}"] if filled else []
    if city_unread:
        unread_parts.append(f"Barcelona city's {features.labels_in_text(city_unread)}")
    if len(cells):
        unread_parts.append(f"fields of {_number_word(len(cells))} city-years")
    also_unread = [f"the Catalan {features.labels_in_text(others)}"] if others else []
    if vehicles_unread:
        also_unread.append("some vehicle counts")
    unread_note = (
        f"; fields recorded according to the outcome are not read ({_join_words(unread_parts)})"
        + (f", nor {' or '.join(also_unread)}" if also_unread else "")
        if unread_parts
        else ""
    )
    # The levels with most of their crashes in one recording regime's records, beside their odds
    # ratio refitted without those records.
    refits = summaries.read_model_table("q3_regime_sensitivity")
    refits = refits[(refits.outcome == "fatal") & ~refits.is_nuisance.astype(bool)]
    held = list(
        refits[1 - refits.crashes_without / refits.crashes > CONCENTRATED_SHARE].itertuples()
    )
    early = f"{years.min()}–{features.EARLY_REGIME_LAST_YEAR}"
    records = {
        "catalonia": "Catalan",
        "basque_country": "Basque",
        "madrid_city_2016_2018": f"Madrid city's of {early}",
        "andalusia_2016_2018": f"Andalusia's of {early}",
    }
    if not {row.regime for row in held} <= set(records):
        raise ValueError(f"s1 forest plot: regimes without a name: {[r.regime for r in held]}")
    held_note = (
        "; "
        + ", ".join(
            [f"most “{held[0].level}” crashes are {records[held[0].regime]}"]
            + [f"most “{row.level}” ones {records[row.regime]}" for row in held[1:]]
        )
        + ": without those records "
        + (
            f"the odds ratio is {held[0].odds_ratio_without:.2f}"
            if len(held) == 1
            else f"the {_number_word(len(held))} odds ratios are "
            + _join_words([f"{row.odds_ratio_without:.2f}" for row in held])
        )
        if held
        else ""
    )
    captions["s1_forest_fatal"] = _caption(
        "Odds ratios of a death in injury crashes (year-adjusted logistic regression), "
        f"against reference levels (hollow), with 95% intervals{reliable}, Spain, "
        f"{years.min()}–{years.max()}; read zone and road type together in the location table"
        + note
        + ("; missing values fitted, not drawn" if len(nuisance) else "")
        + unread_note
        + held_note,
        MICRODATA_SOURCE,
        f"{n_model:,} crashes",
    )


# --------------------------------------------------------------------------- older drivers


# --------------------------------------------------------------------------- driver age per km

MOVILIA_SOURCE = "Ministerio de Transportes y Movilidad Sostenible, MOVILIA 2006 and 2007"
# The EMEF editions the kilometres pool (``emef.exposure.CONTEMPORARY_YEARS``).
EMEF_SOURCE = (
    "ATM, Idescat and Institut Metròpoli, Enquesta de mobilitat en dia feiner "
    f"{min(emef_exposure.CONTEMPORARY_YEARS)}–{max(emef_exposure.CONTEMPORARY_YEARS)}"
)
EDM_SOURCE = f"CRTM, Encuesta Domiciliaria de Movilidad {edm2018.SURVEY_YEAR} (Powered by CRTM)"
GROUP_LABELS = {
    "18-29": "18–29",
    "30-44": "30–44",
    "45-64": "45–64",
    "65+": "65 and over",
    "65-74": "65–74",
    "75+": "75 and over",
}
OLDER_GROUPS = ("65-74", "75+")


def _driver_exposure_figures(figures_dir: Path, captions: dict[str, str]) -> None:
    """Involvement per kilometre by driver age and deaths once involved, from the committed
    ``risk_*`` tables (``scripts/exposure_risk.py``): the central estimate with its 95% sampling
    interval and, as a band behind it, the range across alternative assumptions
    (``risk_national_ranges``). The figures for 65-74 and 75 and over rest on the Madrid survey's
    split of the 65-and-over kilometres at 75, so they are drawn hollow, and the caption says
    which differences the ranges leave not established."""
    from dgt_stats.exposure_risk import national

    path = TABLES_DIR / "risk_national_rates.csv"
    if not path.exists():
        log.warning("risk_national_rates.csv missing: run scripts/exposure_risk.py national")
        return
    every_profile = pd.read_csv(path)
    rates = every_profile[every_profile.method == national.CENTRAL_METHOD].set_index("group")
    ranges = pd.read_csv(TABLES_DIR / "risk_national_ranges.csv")
    ranges = ranges[ranges.measure == "involved per km"].set_index("group")
    split = pd.read_csv(TABLES_DIR / "risk_older_split.csv")
    split = split[
        (split.assumption == national.REFERENCE_SPLIT) & (split.profile == national.CENTRAL_METHOD)
    ].set_index("group")
    counts = pd.read_csv(TABLES_DIR / "risk_severity_and_licences.csv").set_index("group").involved
    rows = [
        {
            "label": GROUP_LABELS[group],
            "value": float(rates.loc[group, "involved_ratio"]),
            "low": float(rates.loc[group, "involved_ratio_low"]),
            "high": float(rates.loc[group, "involved_ratio_high"]),
            "range_low": float(ranges.loc[group, "range_min"]),
            "range_high": float(ranges.loc[group, "range_max"]),
            "kind": "focal",
        }
        for group in ("18-29", "30-44")
    ]
    rows.append(
        {
            "label": GROUP_LABELS["45-64"],
            "value": 1.0,
            "low": 1.0,
            "high": 1.0,
            "range_low": np.nan,
            "range_high": np.nan,
            "kind": "reference",
        }
    )
    rows += [
        {
            "label": GROUP_LABELS[group],
            "value": float(split.loc[group, "ratio_to_45_64"]),
            "low": float(split.loc[group, "ratio_low"]),
            "high": float(split.loc[group, "ratio_high"]),
            "range_low": float(ranges.loc[group, "range_min"]),
            "range_high": float(ranges.loc[group, "range_max"]),
            "kind": "conditional",
        }
        for group in OLDER_GROUPS
    ]
    plots.dot_interval(
        pd.DataFrame(rows),
        "label",
        "value",
        "low",
        "high",
        figures_dir / "dr1_involved_per_km.svg",
        "Car drivers involved in injury crashes per kilometre driven, against drivers aged "
        f"45–64 ({national.YEAR})",
        xlabel="Times the rate of drivers aged 45–64 (log scale)",
        reference=1.0,
        reference_label="45–64 rate",
        keep_order=True,
        reference_row=GROUP_LABELS["45-64"],
        log=True,
        style="kind",
        range_low="range_low",
        range_high="range_high",
        legend={
            "focal": "Estimate, 95% sampling interval",
            "conditional": "Also rests on Madrid's split at 75",
            "range": "Range under other assumptions",
        },
    )
    from dgt_stats.exposure_risk.ranges import end_reach, lowest_text, span_text

    shown = "; ".join(
        f"{GROUP_LABELS[group]} {ranges.loc[group, 'ratio']:.1f} "
        f"(range {span_text(ranges.loc[group, 'range_min'], ranges.loc[group, 'range_max'])})"
        for group in ("18-29", "30-44", "65-74", "75+")
    )
    # Where a range includes 1 the chart cannot say on which side of the 45-64 rate the group
    # lies, and the caption says so.
    unsettled = [
        f"at {GROUP_LABELS[group]}"
        for group in ("18-29", "30-44", *OLDER_GROUPS)
        if ranges.loc[group, "range_min"] < 1 < ranges.loc[group, "range_max"]
    ]
    where = " and ".join(unsettled)
    settled = (
        f". {where[:1].upper()}{where[1:]} the range includes 1, so a difference from drivers "
        "aged 45–64 is not established"
        if unsettled
        else ""
    )
    # Where every alternative lies above 1 but the sampling error of the profile the lowest comes
    # from takes it to 1 (``ranges.end_reach``, one rule for every age group), a higher rate is
    # only suggested, as the drivers page says.
    ends = {
        group: end_reach(ranges.loc[group], every_profile)
        for group in ("18-29", "30-44", *OLDER_GROUPS)
    }
    suggested = [
        group
        for group, end in ends.items()
        if end is not None and end["crosses"] and end["end"] > 1
    ]
    hinted = " and ".join(f"at {GROUP_LABELS[group]}" for group in suggested)
    if hinted:
        lowest = lowest_text([(GROUP_LABELS[g], str(ends[g]["profile"])) for g in suggested])
        settled += (
            f". {hinted[:1].upper()}{hinted[1:]} every alternative lies above 1, but {lowest}, so "
            "a higher rate is only suggested"
        )
    captions["dr1_involved_per_km"] = _caption(
        f"Car drivers involved in injury crashes in Spain in {national.YEAR} per kilometre driven, "
        "as ratios "
        "to drivers aged 45–64 (log scale): each estimate with its 95% sampling interval (line) "
        "and its range across alternative assumptions (band). The kilometres by age share out "
        "DGT's car kilometres with the average of the Barcelona and Madrid travel surveys' age "
        "profiles; at 65–74 and 75 and over (hollow dots) they also use the Madrid survey's split "
        "of the 65-and-over kilometres, and those figures are conditional on it. Ranges: "
        f"{shown}{settled}",
        # The estimates' sources, then the range's: the driver census behind the alternatives per
        # licence holder, and the Ministry's MOVILIA surveys and CORES's fuel series behind those
        # that give the kilometres the surveys do not cover another age mix.
        f"{TABLES_SOURCE}; {EMEF_SOURCE}; {EDM_SOURCE}; "
        f"DGT, {labels.km_release_title(national.YEAR)}; {POPULATION_SOURCE}; "
        f"DGT, Censo de conductores {national.YEAR}; {MOVILIA_SOURCE}; {FUEL_SOURCE}",
        f"{int(sum(counts[group] for group in ('18-29', '30-44', '45-64', '65+'))):,} drivers "
        "involved",
    )

    severity = pd.read_csv(TABLES_DIR / "risk_severity_and_licences.csv")
    severity = severity[severity.group != "65+"].assign(label=lambda f: f.group.map(GROUP_LABELS))
    plots.dot_interval(
        severity,
        "label",
        "killed_per_1000_involved",
        "killed_per_1000_involved_low",
        "killed_per_1000_involved_high",
        figures_dir / "dr2_killed_per_involved.svg",
        f"Car drivers killed per 1,000 involved in an injury crash, by age ({national.YEAR})",
        xlabel="Drivers killed within 30 days per 1,000 drivers involved",
        reference=float(severity.set_index("group").loc["45-64", "killed_per_1000_involved"]),
        reference_label="45–64 rate",
        keep_order=True,
        reference_row="45–64",
        integer_ticks=True,
    )
    captions["dr2_killed_per_involved"] = _caption(
        "Private-car drivers who died within 30 days per 1,000 involved in an injury crash, by "
        f"age, Spain, {national.YEAR}, with 95% intervals; no measure of driving enters the rate",
        TABLES_SOURCE,
        f"{int(severity.involved.sum()):,} drivers involved",
    )


# --------------------------------------------------------------------------- vehicles

# Two types' rates are told apart when the exact test of their ratio, corrected by Holm's method
# for every pair of types compared, passes at this level.
APART = 0.05


def _not_told_apart(ranked: pd.DataFrame) -> list[tuple[str, str]]:
    """The pairs of vehicle types whose order the crash counts do not settle: ``ranked`` holds
    the types from the highest rate per kilometre down. Each type is tested against every type
    ranked below it, since overlapping intervals of two rates are no test of their order. Were the
    two rates equal, the first type's count would be binomial given the pair's total, with the
    first type's share of the pair's kilometres as the probability; a pair is kept when that exact
    test, corrected for all the pairs together (``risk_trends.holm``), does not pass at ``APART``."""
    pairs = list(combinations([row for _, row in ranked.iterrows()], 2))
    p_values = [
        stats.binomtest(
            higher["count"],
            higher["count"] + lower["count"],
            float(higher.vehicle_km / (higher.vehicle_km + lower.vehicle_km)),
        ).pvalue
        for higher, lower in pairs
    ]
    return [
        (str(higher.label).lower(), str(lower.label).lower())
        for (higher, lower), p_value in zip(pairs, risk_trends.holm(p_values))
        if p_value >= APART
    ]


def _vehicle_figures(figures_dir: Path, captions: dict[str, str], summary) -> None:
    rates = summary("q6_rates_2022")
    (year,) = rates.year.unique()
    if year != KM_RELEASE_YEARS[0]:
        raise ValueError(f"v1 caption: the rates of {year} do not rest on the release it cites")
    # Unrounded rates in the group order of the rates table, so the printed values round like the
    # page's table.
    slope_frame = rates[rates.measure == "fatal_involvement"][
        ["label", "per_100k_vehicles", "per_billion_km"]
    ]
    plots.slope(
        slope_frame,
        "label",
        "per_100k_vehicles",
        "per_billion_km",
        figures_dir / "v1_per_vehicle_vs_per_km.svg",
        f"Vehicles in fatal crashes: the ranking per vehicle and per kilometre, {year}",
        "per 100,000 vehicles",
        "per billion km",
        highlight=["Motorcycles", "Trucks over 3,500 kg"],
    )
    # The caption reads the ranking per kilometre rank by rank: it names every pair of types whose
    # order the counts do not settle, and says that they settle every other.
    per_km = rates[rates.measure == "fatal_involvement"].sort_values(
        "per_billion_km", ascending=False
    )
    open_pairs = _not_told_apart(per_km)
    pairs = len(per_km) * (len(per_km) - 1) // 2
    if str(per_km.label.iloc[0]).lower() in {higher for higher, _ in open_pairs} or not (
        0 < len(open_pairs) < pairs / 2
    ):
        raise ValueError(
            "v1 caption: the crash counts no longer tell the first type per kilometre apart from "
            "every other, or the order of most pairs of types"
        )
    # A comma before the last "and" too, since a type's name can hold one; and a no-break space
    # that keeps a weight class on one line, as the page's own labels do.
    *earlier, last = [f"{higher} from {lower}" for higher, lower in open_pairs]
    exceptions = ", and ".join(filter(None, (", ".join(earlier), last)))
    exceptions = exceptions.replace(" kg", chr(0xA0) + "kg")
    captions["v1_per_vehicle_vs_per_km"] = _caption(
        "Vehicles of each type involved in fatal crashes (deaths within 30 days) per 100,000 "
        f"circulating vehicles (left) and per billion vehicle-kilometres (right), Spain, {year}. "
        "The vertical position shows the rank only; each rate is printed beside its point. Per "
        "kilometre the crash counts tell each type apart from every type ranked below it (exact "
        f"tests at the {APART:.0%} level, corrected by Holm's method for the {pairs} pairs), "
        f"except {exceptions} (counts and intervals by type in the rates table)",
        f"{TABLES_SOURCE}; {KM_SOURCE}",
        f"{int(per_km['count'].sum()):,} vehicles in fatal crashes",
    )


# --------------------------------------------------------------------------- policy


def _policy_figures(figures_dir: Path, captions: dict[str, str], summary) -> None:
    points = policy.INTERVENTIONS["points_licence"]
    series = summary("q8_points_series")
    series["period"] = pd.to_datetime(series.period)
    pretrends = summary("q8_points_pretrends")
    rows = pretrends.set_index("form")
    bend, shift = (rows.loc[form] for form in policy.PROJECTED_PRETRENDS)
    # The lower panel enlarges the months around the change, from the January of the year before.
    zoom_from = pd.Timestamp(year=points.date.year - 1, month=1, day=1)
    after = series[series.period >= points.date]
    if not (after.counterfactual_shift > after.counterfactual_bend).all():
        raise ValueError("p1 caption: the drop in level no longer projects above the bend")
    # The caption says the fall wears off under the bend and lasts under the drop in level.
    if not (
        float(bend.end_change) > 0
        and float(bend.months_to_zero) < points.post_months
        and float(shift.end_change) < 0
        and float(shift.mean_high) < 0
    ):
        raise ValueError("p1 caption: the two projections no longer bracket a fall that lasts")
    projection = policy.projection_names(pretrends)
    break_label = f"{points.date.day} {points.date:%B %Y}"
    plots.intervention(
        series,
        "period",
        "deaths",
        "fitted_weighted",
        "counterfactual_bend",
        figures_dir / "p1_points_series.svg",
        "Monthly road deaths around the points-based licence, "
        f"{series.period.min().year}–{series.period.max().year}",
        points.date,
        break_label,
        ylabel="Deaths (30 days)",
        # One name for each line, the same in the legend, the caption and the page.
        names={
            "observed": "Observed deaths",
            "fitted": "Fitted model, weighted over the trends",
            "counterfactual": projection["bend"],
        },
        alternative=("counterfactual_shift", projection["shift"]),
        zero_based=False,
        zoom_from=zoom_from,
    )
    captions["p1_points_series"] = _caption(
        "Monthly road deaths within 30 days, Spain, "
        f"{series.period.min():%B %Y} to {series.period.max():%B %Y} (top) and enlarged from "
        f"{zoom_from:%B %Y} (bottom), with the fitted model, weighted over "
        f"{_number_word(len(rows) - 1)} trends for the earlier months, and from {break_label} "
        f"two of their projections without the change: from a bend in "
        f"{pd.Timestamp(bend.knot1):%B %Y} (dashed), under which the fall wears off, and from a "
        f"drop in level in {pd.Timestamp(shift.knot1):%B %Y} (dotted), under which it lasts. The "
        "value axes do not start at zero. The projections are drawn without intervals; the "
        "table gives those of the step and the average change",
        SERIES_SOURCE,
        f"{int(series.deaths.sum()):,} deaths",
    )

    # The placebo chart shows the procedure of the main estimate: the trends for the earlier
    # months chosen and weighted in each window.
    placebo = summary("q8_points_calendar_placebo")
    placebo = placebo[placebo.design == "weighted"].copy()
    placebo["label"] = pd.to_datetime(placebo.break_date).dt.strftime("%Y")
    # The Julys whose windows hold the change are left out of the placebos; a note row stands in
    # each run of them, so the axis does not read as consecutive years.
    years = pd.to_datetime(placebo.break_date).dt.year
    pre, post = policy.CALENDAR_PRE_MONTHS, points.post_months
    missing = sorted(set(range(years.min(), years.max() + 1)) - set(years))
    holds_change = [
        pd.Timestamp(year=year, month=7, day=1) - pd.DateOffset(months=pre)
        <= points.date
        < pd.Timestamp(year=year, month=7, day=1) + pd.DateOffset(months=post)
        for year in missing
    ]
    if not missing or not all(holds_change):
        raise ValueError("p2: the Julys left out are no longer those whose window holds the change")
    left_out = _year_runs(missing)
    notes = pd.DataFrame(
        {
            "label": [f"{run}: left out" for run in left_out],
            "year": [int(run[:4]) for run in left_out],
            "is_true": False,
        }
    )
    placebo = (
        pd.concat([placebo.assign(year=years), notes], ignore_index=True)
        .sort_values("year", kind="stable")
        .reset_index(drop=True)
    )
    month = calendar.month_name[points.date.month]
    change = f"{month} {points.date.year}"
    plots.dot_interval(
        placebo,
        "label",
        "level_change",
        "low",
        "high",
        figures_dir / "p2_july_placebos.svg",
        f"The {month} break estimated at {change} and at the {month}s the licence cannot explain",
        xlabel="Estimated level change at 1 July (95% interval)",
        percent=True,
        reference=0.0,
        highlight="is_true",
        keep_order=True,
    )
    captions["p2_july_placebos"] = _caption(
        f"Estimated change in the level of monthly deaths at {points.date.day} {change} and at "
        f"every other {month} of {years.min()}–{years.max()} whose window avoids {change} and the "
        "pandemic, "
        f"each from the same segmented regression on {pre} months before and {post} after, its "
        f"trends for the earlier months chosen and weighted on those {pre} months, Spain, with "
        f"95% intervals; the filled marker is {change}. The Julys of "
        f"{_join_words(left_out)} are left out because their windows include {change}",
        SERIES_SOURCE,
        f"{int(placebo.n_fits.dropna().iloc[0])} fits",
    )


# --------------------------------------------------------------------------- data


# The fields of DGT's crash records in the missing-values chart, in English; the table of missing
# values keeps DGT's field names.
MISSINGNESS_FIELDS = {
    "DIA_SEMANA": "Day of the week",
    "COD_PROVINCIA": "Province",
    "COD_MUNICIPIO": "Municipality",
    "ISLA": "Island",
    "ZONA": "Zone",
    "ZONA_AGRUPADA": "Interurban or urban",
    "CARRETERA": "Road number",
    "KM": "Kilometre post",
    "SENTIDO_1F": "Direction of travel",
    "TITULARIDAD_VIA": "Road owner",
    "TIPO_VIA": "Road type",
    "TIPO_ACCIDENTE": "Crash type",
    "NUDO": "At a junction or not",
    "CONDICION_NIVEL_CIRCULA": "Traffic level",
    "CONDICION_FIRME": "Road surface",
    "CONDICION_ILUMINACION": "Lighting",
    "CONDICION_METEO": "Weather",
    "CONDICION_NIEBLA": "Fog",
    "CONDICION_VIENTO": "Strong wind",
    "VISIB_RESTRINGIDA_POR": "Restricted visibility",
    "ACERA": "Pavement",
    "TRAZADO_PLANTA": "Road alignment",
}
# The fields that describe a junction: its type and the right-of-way flags, which apply at a
# junction and, away from one, only where a value is recorded (``dgt_coding.statuses``), and the
# crossing road, which applies only at a junction. The missing-values table counts every crash and
# cannot say which crashes those are, so the chart leaves the three out.
JUNCTION_DETAIL = {"NUDO_INFO", "CARRETERA_CRUCE", *codes.PRIORI_COLUMNS}
# Fields DGT fills in only when the condition was present: an empty cell is the recorded "no".
PRESENCE_FIELDS = ("CONDICION_NIEBLA", "CONDICION_VIENTO")
# Optional fields whose empty cells DGT's dictionary does not define, named in the caption as
# fields where an empty cell may also mean there was nothing to record; each is empty in most
# crashes.
OPTIONAL_FIELDS = ("KM",)


def empty_means(column: str) -> str | None:
    """What DGT's dictionary says an empty cell of ``column`` means: ``"not applicable"`` where
    it labels an empty cell "No aplica" (the island field), ``"no"`` where it codes absence as
    '.' (the strong-wind field, whose files leave that cell empty), otherwise None."""
    labels = codes.load_dictionary().get(column, {})
    if labels.get("", "").strip().lower() == "no aplica":
        return "not applicable"
    if "." in labels:
        return "no"
    return None


def recorded_where_applicable(profile: pd.DataFrame) -> pd.DataFrame:
    """Field × year share of DGT's records with a value recorded, among the records the field
    applies to, as the chart draws it (from the missing-values table, ``missingness_by_year``).

    A value is not applicable when it is coded 998, when it is a non-coded field's own "not
    applicable" placeholder (both in ``share_not_applicable``) or when the cell is empty in a
    field whose dictionary defines an empty cell as not applicable (the island field, whose empty
    cells the table counts as empty only outside the island provinces: inside them, as its 0
    there, they are "not specified", ``codes.status``). An empty fog or strong-wind cell is the
    recorded "no". Every other empty cell, 999, an explicit
    unknown code and the placeholders count as missing. The junction type, the right-of-way flags
    and the crossing road are left out (:data:`JUNCTION_DETAIL`), and the rows run from the most
    completely recorded down.
    """
    rest = profile[~profile.column.isin(JUNCTION_DETAIL)]
    meaning = rest.column.map(empty_means)
    not_applicable = rest.share_not_applicable + rest.share_empty.where(
        meaning.eq("not applicable"), 0.0
    )
    says_no = meaning.eq("no") | rest.column.isin(PRESENCE_FIELDS)
    recorded = rest.share_observed + rest.share_empty.where(says_no, 0.0)
    applies = 1 - not_applicable
    shown = rest.assign(share=(recorded / applies).where(applies > 0))
    matrix = shown.pivot(index="column", columns="year", values="share")
    unnamed = set(matrix.index) - set(MISSINGNESS_FIELDS)
    if unnamed:
        raise ValueError(f"d1: no English name for the fields {sorted(unnamed)}")
    matrix = matrix.rename(index=MISSINGNESS_FIELDS)
    means = matrix.mean(axis=1).round(6)
    return matrix.loc[sorted(matrix.index, key=lambda row: (-means[row], row))]


def _data_figures(figures_dir: Path, captions: dict[str, str]) -> None:
    profile = pd.read_csv(TABLES_DIR / "missingness_by_year.csv")
    matrix = recorded_where_applicable(profile)
    plots.missingness_heatmap(
        matrix,
        figures_dir / "d1_missingness.svg",
        "Share of records with a value recorded where the field applies, by field and year",
    )
    columns = sorted(set(profile.column) - JUNCTION_DETAIL)
    meaning = {column: empty_means(column) for column in columns}
    empty_na = [MISSINGNESS_FIELDS[c].lower() for c in columns if meaning[c] == "not applicable"]
    optional = profile[profile.column.isin(OPTIONAL_FIELDS)].groupby("column").share_empty.mean()
    if (
        len(empty_na) != 1
        or {c for c in columns if meaning[c] == "no"} - set(PRESENCE_FIELDS)
        or not set(PRESENCE_FIELDS) <= set(columns)
        or len(optional) != len(OPTIONAL_FIELDS)
        or not (optional > 0.5).all()
        or any(empty_means(c) for c in OPTIONAL_FIELDS)
    ):
        raise ValueError("d1 caption: the fields whose empty cells it describes have changed")
    optional_names = _join_words([MISSINGNESS_FIELDS[c].lower() for c in OPTIONAL_FIELDS])
    # The island field's undocumented 0 outside the island provinces, which ``codes.status`` reads
    # as not applicable: its share of the year's crashes where it is largest.
    island = profile[profile.column == "ISLA"].set_index("year").share_not_applicable
    island_year = int(island.idxmax())
    if MISSINGNESS_FIELDS["ISLA"].lower() != empty_na[0] or float(island.max()) < 0.01:
        raise ValueError("d1 caption: the island field's code 0 is no longer read as described")
    captions["d1_missingness"] = _caption(
        "Share of DGT's crash records with a value recorded in each field, among the records "
        f"the field applies to, by year, Spain, {int(profile.year.min())}–"
        f"{int(profile.year.max())}. A value is not applicable, and is left out, when it is 998 "
        "(not applicable), when the road is 'No inventariada' (no road number) anywhere but on an "
        "interurban road coded to the State, a region or a provincial council, whose roads carry "
        f"numbers, and when, outside the Balearic and Canary provinces, the {empty_na[0]} field "
        "is empty, which DGT's dictionary defines as not applicable, or carries the code 0, "
        f"which the dictionary does not list ({island.max() * 100:.1f}% of the records of "
        f"{island_year}); inside them an empty {empty_na[0]} field or a 0 counts as missing. An "
        "empty cell in the fog or strong wind field counts as recorded, as the 'no' of a field "
        "filled in only when the condition was present. A value is missing when it is 999 (not "
        "specified), an explicit unknown code (for the visibility also "
        f"{codes.UNKNOWN_BY_OTHER_CODE['VISIB_RESTRINGIDA_POR']}, other restrictions, where a "
        f"province's records give it to more than {codes.OTHER_CODE_SHARE * 100:.0f}% of their "
        f"crashes in a year), a placeholder (a kilometre post of {codes.blank_posts()} on a road "
        "with no name; municipality 00000) or any other empty cell, although in the "
        f"{optional_names} field an empty cell may also mean there was nothing to record. The "
        "junction type, the right-of-way flags and the crossing road apply at a junction, and "
        "the first two away from one only where a value is recorded; the table this figure is "
        "drawn from cannot identify those crashes, so the three fields are not drawn",
        MICRODATA_SOURCE,
        f"{int(profile.groupby('year').rows.first().sum()):,} records as DGT publishes them, "
        "the Catalan records with placeholders for the crash's circumstances among them",
    )


# --------------------------------------------------------------------------- severity model


def _severity_model_figures(figures_dir: Path, captions: dict[str, str]) -> None:
    """Predicted against observed for the Catalan severity model, on years it was not fitted on."""
    path = TABLES_DIR / "sev_calibration.csv"
    if not path.exists():
        log.warning("sev_calibration.csv missing: run scripts/severity_model.py")
        return
    groups = pd.read_csv(path)
    groups = groups[groups.estimator.isin(["model", "road_x_crash_table"])]
    plots.calibration_comparison(
        groups,
        figures_dir / "sev1_predicted_observed.svg",
        "Predicted and observed: the share of severe crashes that were fatal",
        {"model": "the model", "road_x_crash_table": "a table by road and crash type"},
        xlabel="Predicted chance that the crash was fatal (average in the group)",
        ylabel="Share of the crashes that were fatal",
    )
    model = groups[groups.estimator == "model"]
    # The scores table names the years pooled, as the groups' table does not.
    subsets = pd.read_csv(TABLES_DIR / "sev_rolling_scores.csv").subset
    (span,) = subsets[subsets.str.fullmatch(r"\d{4}-\d{4}")].unique()
    captions["sev1_predicted_observed"] = _caption(
        "Crashes in Catalonia in which someone was killed or seriously injured, "
        f"{span.replace('-', '–')}, on "
        "the roads the model covers. Each year was predicted by a model fitted only on the "
        "years before it, with its penalty, form, roads-through-towns rule and whether each "
        "province has a starting level of its own also chosen on those years alone, from options "
        "set after earlier results on these years had been seen. The crashes are split into ten "
        "equal groups by the model's prediction "
        f"(about {int(model.n.median()):,} crashes each), and separately by the table's. Each dot "
        "is the share of a group's crashes that were fatal (someone died within 24 hours), with "
        "its 95% interval, against the group's average prediction",
        microdata_charts.CAT_SOURCE,
        int(model.n.sum()),
    )
