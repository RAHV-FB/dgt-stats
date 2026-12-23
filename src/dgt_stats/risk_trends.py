"""Counts against exposure: the same counts divided by what they can be divided by.

Two questions share this module because they share the denominators.

* **2019 to the latest year.** Did the counts change after the pandemic once they are divided by
  something?
  Deaths, hospitalised injured and injury crashes are set against residents and road fuel. Each is
  indexed to 2019, with the uncertainty of the change (``risk_index``). Deaths and the hospitalised
  are also set against their own 2013–2019 trend continued (``trend_reading``): the first asks
  whether the rate rose, the second whether it kept to the course it was on. Injury crashes are
  not, because over those years their rise is almost all a step in recorded urban crashes.
  ``trend_reading_backtest`` rebuilds that reading over earlier stretches, to show how far off
  such readings were before the pandemic; its ranges carry each stretch's own scatter, so where a
  stretch scattered more they are wider than the published reading's.
* **1993 to the latest year.** Which of the changes in the long series are structural and which
  are the pandemic? A segmented (joinpoint) log-linear trend is fitted to the deaths of 1993–2019,
  with the number and position of its turning points chosen by the data, and its last segment,
  refitted on its own years, is projected through every year from 2020: for the count and for
  deaths over road fuel.
  ``long_run_projection_sensitivity`` shows how the reading of those years moves with the choices
  behind the projection, and ``long_run_projection_backtest`` how ranges built the same way fared
  before the pandemic: ``projection_coverage`` and ``held_horizon`` say how many years ahead they
  held. Further ahead a year outside its range is not called unusual, only given its distance
  from the trend: the range assumes the last segment went on, and there it misses far more years
  than a 95% range would. A year inside its range would be inside a wider one too.
  ``as_far_off`` counts the rebuilt projections at least as far off as a year, and
  ``outside_ranges`` reads them against the published ranges, which are narrower where the
  rebuilt ones were fitted to years that scattered more.

Denominators:

* ``residents``: INE resident population on 1 July (2002 onwards), against every casualty. A rate
  per resident is a population rate, not a risk of travelling.
* ``road_fuel_tonnes``: CORES automotive petrol plus diesel sold, complete years only (1996
  onwards), against every casualty. It covers all roads and all vehicles and is the only annual
  traffic series that does; it is a proxy for vehicle-kilometres, not a count of them: fuel per
  kilometre changes, electric kilometres burn no fuel, freight and cars are mixed, and fuel bought
  in Spain is not all burnt on Spanish roads. No series in the repository measures how kilometres
  per tonne moved on all roads since 2019; ``long_run_efficiency_sensitivity`` shows how far the
  per-fuel reading moves under hypothetical drifts, and ``km_crosscheck`` sets DGT's yearly
  kilometre estimates beside fuel, step by step; DGT changed its method for 2024 and again for
  2025, so only the step from 2022 to 2023 compares estimates made by the same approach.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

from dgt_stats import dgt_coding, io_exposure, io_population, io_tables, io_traffic, rates
from dgt_stats.paths import DGT_PROCESSED_CRASHES

BASE_YEAR = 2019
FIRST_YEAR = 1993
# Two-sided coverage of every interval in this module.
COVERAGE = 0.95
# The method paper the long-run notes cite on projected ranges, and the points-licence notes beside
# the pre-trend forms, as it is cited and its DOI link; it supplies no number. An interval from one
# chosen trend leaves out the trends that fit the same years about as well but diverge when
# projected, and intervals that keep them widen where extrapolating makes them diverge, which is
# why ``held_horizon`` is measured on a backtest.
CHO_KIM_HAZLETT_2026_CITATION = "Cho, Kim and Hazlett, 2026"
CHO_KIM_HAZLETT_2026_URL = "https://doi.org/10.1017/pan.2026.10032"
NORMAL_QUANTILE = float(stats.norm.ppf(0.5 + COVERAGE / 2))
# The joinpoint search: segments at least this many years long, at most this many turning points.
MIN_SEGMENT_YEARS = 4
MAX_BREAKS = 3
# The simplest model whose QBIC is within this many points of the best is chosen.
QBIC_TOLERANCE = 2.0
# The plateau after the last turning point the long-run search finds (about 2013) and before the
# pandemic: the stretch whose scatter around its own trend measures an ordinary year.
SCATTER_YEARS = (2013, 2019)

OUTCOMES = {
    "deaths_30d": "Deaths within 30 days",
    "hospitalised_30d": "Injured and hospitalised",
    "hospitalised_without_pmv_other": (
        "Injured and hospitalised, without riders of personal mobility and other vehicles"
    ),
    "crashes": "Injury crashes",
}
# The outcomes ``trend_reading`` sets against their own trend. Injury crashes are left out: over
# the scatter window their rise is almost all a step in recorded urban crashes (2013–2016, while
# interurban ones fell, and flat from then on), so their trend would carry that step on into later
# years, which would then read as below it.
TREND_OUTCOMES = ("deaths_30d", "hospitalised_30d", "hospitalised_without_pmv_other")
# The yearbook's vehicle types whose admitted riders ``hospitalised_without_pmv_other`` leaves out.
# Personal mobility vehicles (VMP: electric scooters and the like) burn no road fuel and have a
# column of their own only from 2020, so they are left out together with the other vehicles, the
# group most likely to have held them before: the comparison then does not depend on where they
# were counted.
PMV = "VMP"
OTHER_VEHICLES = "Otros"
MOTORCYCLES = "Motocicletas"
# Denominator key -> (exposure column, label, rate per this many units of exposure).
DENOMINATORS: dict[str, tuple[str | None, str, float]] = {
    "count": (None, "Count, no denominator", 1.0),
    "residents": ("residents", "Per 100,000 residents", 1e5),
    "road_fuel": ("road_fuel_tonnes", "Per million tonnes of road fuel", 1e6),
}


def t_quantile(df: float) -> float:
    """The two-sided ``COVERAGE`` quantile of Student's t with ``df`` degrees of freedom.

    Used wherever an interval rests on a scatter factor estimated from the same few points: the
    factor is itself uncertain, and the normal quantile would treat it as known.
    """
    return float(stats.t.ppf(0.5 + COVERAGE / 2, df))


# --------------------------------------------------------------------------- inputs


def annual_outcomes() -> pd.DataFrame:
    """Injury crashes, 30-day deaths and hospitalised injured per year, national, 1993 onwards.

    With injury crashes on interurban roads and in towns (``crashes_interurban``, ``crashes_urban``: recorded
    urban crashes rose in steps that the national count inherits), and deaths within 24 hours
    (``deaths_24h``: counted directly by the police in every year, whereas DGT estimated the later
    deaths of 1993–2010 from the people admitted to hospital).

    The hospitalised are also split by zone (``hospitalised_interurban``, ``hospitalised_urban``,
    from the monthly sheets) and by the vehicle of the admitted driver or passenger (the yearbook's
    table of drivers and passengers by vehicle type; the rest are pedestrians): ``hospitalised_pmv``
    counts riders of personal mobility vehicles from the year the yearbook gives them a column,
    ``hospitalised_pmv_other`` them and the riders of other vehicles, ``hospitalised_motorcycle``
    motorcyclists, and ``hospitalised_without_pmv_other`` everyone admitted but the riders of
    personal mobility and other vehicles.
    """
    annual = io_tables.read_table("series_annual")
    zones = annual.pivot_table(
        index="year", columns=["metric", "zone"], values="value", aggfunc="first"
    )
    counted = [outcome for outcome in OUTCOMES if outcome in zones.columns.get_level_values(0)]
    out = zones.xs("all", axis=1, level="zone")[counted].copy()
    for zone in ("interurban", "urban"):
        out[f"crashes_{zone}"] = zones[("crashes", zone)]
    monthly = io_tables.read_table("series_monthly")

    def yearly(metric: str, zone: str) -> pd.Series:
        rows = monthly[(monthly.metric == metric) & (monthly.zone == zone)]
        return rows.groupby("year").value.sum(min_count=12)

    out["deaths_24h"] = yearly("deaths_24h", "all")
    for zone in ("interurban", "urban"):
        out[f"hospitalised_{zone}"] = yearly("hospitalised_30d", zone)
    users = io_tables.read_table("series_road_users")
    users = users[
        (users.population == "drivers_and_passengers")
        & (users.severity == "hospitalised_30d")
        & (users.zone == "all")
    ].pivot_table(index="year", columns="vehicle_type", values="value", aggfunc="first")
    # A personal mobility vehicle has no count before its column starts.
    parts = users.drop(columns="TOTAL").fillna({PMV: 0.0})
    # The vehicle types add up to TOTAL, or fall short of it by exactly the cyclists that the 2025
    # edition's bicycle column leaves out from 2024 and TABLA 2.2 counts as cyclists
    # (``validate.check_series_road_users``): cyclists, so none of the riders counted apart below.
    victims = io_tables.read_table("tables_victims_by_mode")
    cyclists = victims[
        (victims.unit_type == io_tables.TABLE_BICYCLES)
        & ~victims.is_total
        & victims.role.isin(["driver", "passenger"])
        & (victims.metric == "hospitalised_30d")
    ]
    left_out = (cyclists.groupby("year").value.sum() - parts[io_tables.SERIES_BICYCLES]).reindex(
        users.index
    )
    shortfall = users.TOTAL - parts.sum(axis=1)
    if not (np.isclose(shortfall, 0) | np.isclose(shortfall, left_out.fillna(np.inf))).all():
        raise ValueError("hospitalised drivers and passengers: the vehicle types do not add up")
    out["hospitalised_pmv"] = users[PMV]
    out["hospitalised_pmv_other"] = parts[PMV] + parts[OTHER_VEHICLES]
    out["hospitalised_motorcycle"] = parts[MOTORCYCLES]
    out["hospitalised_without_pmv_other"] = out.hospitalised_30d - out.hospitalised_pmv_other
    out.index = out.index.astype(int)
    out.columns.name = None
    return out


def annual_exposure() -> pd.DataFrame:
    """The two denominators by year; NA where a series has not started.

    Fuel is summed over complete years only, so a partly published final year never enters.
    """
    population = io_population.read_population()
    residents = (
        population[
            (population.province_code == io_population.NATIONAL_CODE)
            & population.all_ages
            & (population.sex == "total")
            & (population.reference == "1 July")
        ]
        .set_index("year")
        .population.rename("residents")
    )
    fuel = io_traffic.read_cores_fuel().groupby("year").road_fuel_tonnes.agg(["sum", "count"])
    road_fuel = fuel.loc[fuel["count"] == 12, "sum"].rename("road_fuel_tonnes")
    out = pd.concat([residents, road_fuel], axis=1)
    out.index = out.index.astype(int)
    return out.sort_index().astype(float)


def annual_panel() -> pd.DataFrame:
    """Outcomes and denominators on one row per year, 1993 to the last year with deaths."""
    outcomes = annual_outcomes()
    exposure = annual_exposure()
    out = outcomes.join(exposure, how="left")
    out = out[out.index >= FIRST_YEAR]
    out.index.name = "year"
    return out.reset_index()


# --------------------------------------------------------------------------- 2019 to the latest year


def year_to_year_dispersion(years: tuple[int, int] = SCATTER_YEARS) -> pd.DataFrame:
    """How much each annual count scatters around its trend, against what Poisson chance gives.

    A log-linear Poisson trend is fitted to each outcome over ``years`` and the Pearson dispersion
    is kept (at least 1). A dispersion of 8 means that a year's count has eight times the variance
    of a Poisson count of the same size: recording practice, weather and the calendar can all move
    a year, and the pure Poisson interval does not see them. Crashes, whose count depends on how
    completely slight injuries are recorded, scatter far more than deaths. One row per numerator
    in ``OUTCOMES``.

    Seven years leave five residual degrees of freedom (``df_resid``), so each factor is itself
    uncertain: ``pearson_dispersion`` is the estimate before the floor, ``dispersion_low`` and
    ``dispersion_high`` its chi-square interval, and ``t_quantile`` the Student-t quantile with
    which ``risk_index`` widens its intervals instead of the normal one.
    """
    panel = annual_panel().set_index("year").loc[years[0] : years[1]]
    t = (panel.index.to_numpy(dtype=float) - years[0]).reshape(-1, 1)
    design = sm.add_constant(t)
    records = []
    for outcome, label in OUTCOMES.items():
        fit = sm.GLM(panel[outcome].to_numpy(), design, family=sm.families.Poisson()).fit(
            scale="X2"
        )
        df = float(fit.df_resid)
        estimate = float(fit.scale)
        tail = (1 - COVERAGE) / 2
        records.append(
            {
                "outcome": outcome,
                "outcome_label": label,
                "first_year": years[0],
                "last_year": years[1],
                "dispersion": max(estimate, 1.0),
                "pearson_dispersion": estimate,
                "df_resid": int(df),
                "dispersion_low": df * estimate / float(stats.chi2.ppf(1 - tail, df)),
                "dispersion_high": df * estimate / float(stats.chi2.ppf(tail, df)),
                "t_quantile": t_quantile(df),
                "mean_count": float(panel[outcome].mean()),
            }
        )
    return pd.DataFrame.from_records(records)


def risk_index(base_year: int = BASE_YEAR) -> pd.DataFrame:
    """Each outcome under each denominator, as a rate and a ratio to 2019.

    ``rate`` carries its exact Poisson interval (``rate_poisson_low``, ``rate_poisson_high``).
    ``ratio_to_base`` is (rate this year) / (rate in ``base_year``), with a log-normal interval
    that treats both counts as Poisson and the denominators as known (``ratio_poisson_low``,
    ``ratio_poisson_high``). For the count itself the "denominator" is 1 and the ratio is the
    change in the count. Both pairs allow for chance alone and are named for it, so that a reuser
    does not read a change against them. ``ratio_low_yty`` and
    ``ratio_high_yty`` widen the ratio's interval by the numerator's ``year_to_year_dispersion``,
    so they cover an ordinary year's variation and not just Poisson chance; the pages read changes
    against these. Because that dispersion is estimated from seven years, they use the Student-t
    quantile with its residual degrees of freedom, not the normal. They are the interval of the
    change, centred on it; the same spread around 1 is the range of an ordinary year's change.
    ``p_value`` is the two-sided p-value of the same t test of no change.
    """
    panel = annual_panel().set_index("year")
    scatter = year_to_year_dispersion().set_index("outcome")
    dispersion, quantile = scatter.dispersion, scatter.t_quantile
    last_year = int(panel.index.max())
    years = range(base_year, last_year + 1)
    records = []
    for outcome, outcome_label in OUTCOMES.items():
        numerator = outcome
        for key, (column, label, per) in DENOMINATORS.items():
            base_count = float(panel.loc[base_year, numerator])
            base_exposure = 1.0 if column is None else float(panel.loc[base_year, column])
            for year in years:
                count = float(panel.loc[year, numerator])
                exposure = 1.0 if column is None else float(panel.loc[year, column])
                if column is None:
                    value, low, high = count, *rates.poisson_interval(count)
                else:
                    value, low, high = rates.rate(count, exposure, per=per)
                ratio, ratio_low, ratio_high = rates.rate_ratio(
                    count, exposure, base_count, base_exposure
                )
                error = np.sqrt(float(dispersion[numerator]) * (1 / count + 1 / base_count))
                spread = float(quantile[numerator]) * error
                if year == base_year:
                    # The year against itself: 1 whatever its count, not a ratio of two counts.
                    ratio_low = ratio_high = 1.0
                    spread = 0.0
                df = float(scatter.loc[numerator, "df_resid"])
                records.append(
                    {
                        "outcome": outcome,
                        "outcome_label": outcome_label,
                        "denominator": key,
                        "denominator_label": label,
                        "year": year,
                        "count": count,
                        "exposure": exposure if column is not None else np.nan,
                        "rate": value,
                        "rate_poisson_low": low,
                        "rate_poisson_high": high,
                        "ratio_to_base": ratio,
                        "ratio_poisson_low": ratio_low,
                        "ratio_poisson_high": ratio_high,
                        "ratio_low_yty": ratio * np.exp(-spread),
                        "ratio_high_yty": ratio * np.exp(spread),
                        "p_value": float(2 * stats.t.sf(abs(np.log(ratio)) / error, df)),
                        "index": 100 * ratio,
                    }
                )
    return pd.DataFrame.from_records(records)


def against_trend(
    window: pd.DataFrame,
    later: pd.DataFrame,
    outcome: str,
    column: str | None,
    dispersion: float,
    df: int,
) -> pd.DataFrame:
    """Each year of ``later`` against the log-linear Poisson trend of ``outcome`` over ``window``.

    The trend is fitted with the logarithm of ``column`` as an offset (none for the count) and its
    scale fixed at ``dispersion``, and continued to every year of ``later`` with that year's
    exposure. ``ratio_to_trend`` is the year's count over the trend's. The variance of its
    logarithm is the dispersion times the trend's own (x'(X'WX)⁻¹x) plus that of a year's scatter
    around it (dispersion / expected), and the interval uses Student's t with ``df`` degrees of
    freedom: ``ratio_to_trend_low`` and ``ratio_to_trend_high`` are centred on the ratio, and
    ``range_low`` and ``range_high`` are the same spread around 1, where a year on the trend would
    fall.
    """
    first = int(window.index.min())
    design = sm.add_constant(window.index.to_numpy(dtype=float) - first)
    offset = None if column is None else np.log(window[column].to_numpy(dtype=float))
    model = sm.GLM(
        window[outcome].to_numpy(dtype=float), design, family=sm.families.Poisson(), offset=offset
    )
    fit = model.fit(scale=dispersion)
    params, cov = np.asarray(fit.params), np.asarray(fit.cov_params())
    quantile = t_quantile(df)
    records = []
    for year, row in later.iterrows():
        x = np.array([1.0, float(year) - first])
        exposure = 1.0 if column is None else float(row[column])
        expected = float(np.exp(x @ params)) * exposure
        count = float(row[outcome])
        spread = quantile * float(np.sqrt(x @ cov @ x + dispersion / expected))
        ratio = count / expected
        records.append(
            {
                "year": int(year),
                "count": count,
                "exposure": exposure if column is not None else np.nan,
                "expected": expected,
                "ratio_to_trend": ratio,
                "ratio_to_trend_low": ratio * np.exp(-spread),
                "ratio_to_trend_high": ratio * np.exp(spread),
                "range_low": float(np.exp(-spread)),
                "range_high": float(np.exp(spread)),
                "trend_annual_change": float(np.exp(params[1]) - 1),
            }
        )
    return pd.DataFrame.from_records(records)


def trend_reading(
    years: tuple[int, int] = SCATTER_YEARS,
    ahead: int | None = None,
    denominators: tuple[str, ...] = tuple(DENOMINATORS),
) -> pd.DataFrame:
    """Deaths and the hospitalised (``TREND_OUTCOMES``) under each denominator against their own
    trend over ``years``, continued to every later year, or to ``ahead`` years after the trend.

    ``risk_index`` sets each later year against the base year: did the rate rise? This sets it
    against the trend the rate was on (``against_trend``): did it keep to that course? The two
    differ when the rate was moving before the base year. Each trend is fitted over the stretch
    whose scatter measures an ordinary year, with the scatter and the Student-t quantile of the
    numerator's ``year_to_year_dispersion``, as in ``risk_index``. ``trend_annual_change`` is the
    trend's yearly change; one row per outcome, denominator and year after the trend. Injury
    crashes are left out (see ``TREND_OUTCOMES``). The intervals are on the log scale, centred on
    the ratio as in ``risk_index``; the long-run projection (``project_segment``) puts the same
    variance on the count scale, so for deaths as a count its ranges differ slightly from these.
    ``denominators`` limits the reading to some of ``DENOMINATORS``, for stretches before a
    denominator's first year (``trend_reading_backtest``).
    """
    panel = annual_panel().set_index("year")
    scatter = year_to_year_dispersion(years).set_index("outcome")
    last = None if ahead is None else years[1] + ahead
    window, later = panel.loc[years[0] : years[1]], panel.loc[years[1] + 1 : last]
    frames = []
    for outcome in TREND_OUTCOMES:
        outcome_label = OUTCOMES[outcome]
        dispersion = float(scatter.loc[outcome, "dispersion"])
        df = int(scatter.loc[outcome, "df_resid"])
        for key in denominators:
            column, label, _ = DENOMINATORS[key]
            frame = against_trend(window, later, outcome, column, dispersion, df)
            frame.insert(0, "outcome", outcome)
            frame.insert(1, "outcome_label", outcome_label)
            frame.insert(2, "denominator", key)
            frame.insert(3, "denominator_label", label)
            frame.insert(4, "first_year", years[0])
            frame.insert(5, "last_year", years[1])
            frame.insert(6, "dispersion", dispersion)
            frame.insert(7, "df_resid", df)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def trend_reading_backtest() -> pd.DataFrame:
    """How the ranges of ``trend_reading`` fared before the pandemic.

    The reading is rebuilt by ``trend_reading`` itself over every earlier stretch as long as
    ``SCATTER_YEARS``, each with its own scatter factor and degrees of freedom, from the first
    stretch of the series to the last whose projected years all fall before 2020, and read one to
    ``backtest_horizon`` years ahead: as far as the latest year lies from the end of the trend. A
    denominator enters from the first stretch whose years, and the years read, all have it.
    ``horizon`` is the year less the stretch's last year, and ``outside_interval`` says whether
    the year fell outside its range; ``projection_coverage`` with ``by=("outcome",
    "denominator")`` counts how often. One row per outcome, denominator, stretch and projected
    year.

    Each stretch's ranges carry the scatter of its own years. Where a stretch scattered more than
    ``SCATTER_YEARS``, as the hospitalised did before 2013, its ranges are wider than the
    published reading's, so ranges that held here do not show that the published ones hold:
    ``outside_ranges`` reads the rebuilt ratios against the published ranges instead, and
    ``as_far_off`` counts the rebuilt readings at least as far off as a published one.
    """
    panel = annual_panel().set_index("year")
    horizon = backtest_horizon()
    span = SCATTER_YEARS[1] - SCATTER_YEARS[0]
    frames = []
    for end in range(int(panel.index.min()) + span, BASE_YEAR - horizon + 1):
        years = (end - span, end)
        stretch = panel.loc[years[0] : end + horizon]
        if stretch[list(TREND_OUTCOMES)].isna().any().any():
            raise ValueError(f"trend reading backtest: an outcome has missing years in {years}")
        keys = tuple(
            key
            for key, (column, _, _) in DENOMINATORS.items()
            if column is None or bool(stretch[column].notna().all())
        )
        frame = trend_reading(years, ahead=horizon, denominators=keys)
        frame.insert(frame.columns.get_loc("year") + 1, "horizon", frame.year - end)
        frame["outside_interval"] = (frame.ratio_to_trend < frame.range_low) | (
            frame.ratio_to_trend > frame.range_high
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def holm(p_values: list[float]) -> list[float]:
    """Holm's step-down adjustment of p-values for the number of comparisons made together."""
    order = np.argsort(p_values)
    count = len(p_values)
    adjusted = np.empty(count)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * float(p_values[index])))
        adjusted[index] = running
    return adjusted.tolist()


def detectable_change(error: float, df: float, power: float = 0.8) -> float:
    """The smallest true change, as a ratio above 1, that a two-sided t test at ``COVERAGE`` with
    standard error ``error`` on the log scale and ``df`` degrees of freedom finds with probability
    ``power`` (from the noncentral t distribution)."""
    critical = t_quantile(df)

    def shortfall(log_change: float) -> float:
        shift = log_change / error
        found = stats.nct.sf(critical, df, shift) + stats.nct.cdf(-critical, df, shift)
        return float(found) - power

    # Eight standard errors are found with near certainty; beyond them scipy's tail can fail.
    return float(np.exp(optimize.brentq(shortfall, 1e-9 * error, 8 * error)))


FREQUENCY_SEVERITY_BASE = 1996


def frequency_severity(base_year: int = FREQUENCY_SEVERITY_BASE) -> pd.DataFrame:
    """Deaths per tonne of road fuel split two ways into a frequency and a severity.

    Deaths per tonne of road fuel is the product of injury crashes per tonne (``frequency_index``)
    and deaths per injury crash (``severity_index``); it is equally the product of people admitted
    to hospital per tonne (``hospitalised_per_fuel_index``) and deaths per person admitted
    (``deaths_per_hospitalised_index``). Each pair multiplies to the third index exactly. Each is
    indexed to ``base_year`` (the first year of the fuel series) = 100. The two splits answer the
    same question with different thresholds of casualty, and they disagree: how completely slight
    injuries and admissions were recorded moves each split without moving the product, so deaths
    per tonne is the firm measure and neither split identifies how the fall divides.
    """
    panel = annual_panel().set_index("year")
    panel = panel[panel.road_fuel_tonnes.notna()]
    out = pd.DataFrame(
        {
            "crashes": panel.crashes,
            "deaths_30d": panel.deaths_30d,
            "hospitalised_30d": panel.hospitalised_30d,
            "road_fuel_tonnes": panel.road_fuel_tonnes,
        }
    )
    out["crashes_per_kt_fuel"] = out.crashes / out.road_fuel_tonnes * 1e3
    out["deaths_per_100_crashes"] = out.deaths_30d / out.crashes * 100
    out["hospitalised_per_100_crashes"] = out.hospitalised_30d / out.crashes * 100
    out["deaths_per_mt_fuel"] = out.deaths_30d / out.road_fuel_tonnes * 1e6
    out["hospitalised_per_kt_fuel"] = out.hospitalised_30d / out.road_fuel_tonnes * 1e3
    out["deaths_per_100_hospitalised"] = out.deaths_30d / out.hospitalised_30d * 100
    for column, name in (
        ("crashes_per_kt_fuel", "frequency_index"),
        ("deaths_per_100_crashes", "severity_index"),
        ("deaths_per_mt_fuel", "deaths_per_fuel_index"),
        ("hospitalised_per_kt_fuel", "hospitalised_per_fuel_index"),
        ("deaths_per_100_hospitalised", "deaths_per_hospitalised_index"),
    ):
        out[name] = out[column] / out.loc[base_year, column] * 100
    out.index.name = "year"
    return out.reset_index()


# Hypothetical yearly growth in kilometres per tonne of road fuel. They are a grid, not estimates:
# no series in the repository measures kilometres per tonne on all roads, so none of them is more
# likely than another, and the table built on them supports no conclusion about kilometres.
HYPOTHETICAL_GAINS = (0.0, 0.01, 0.02)


# DGT's kilometre estimates come from separate yearly estimation exercises, which table 6 of each
# release sets side by side ("los tres ejercicios de estimación", 2024 report, p. 14; "los cuatro
# ejercicios de estimación", 2025 report, p. 14). How each was made, from DGT's reports:
# - 2022, by the Observatorio Nacional de Seguridad Vial (KM_Recorridos_ITV_Parque.pdf in
#   KM_ITV_2022.zip): models fitted to the inspections of several years, leaving out 2020 and
#   2021 (pp. 18-19), and the model's estimate for every vehicle of the fleet (table 11, p. 24,
#   whose 'Valor Estimado' row is table 6's 2022 row);
# - 2023, by the same Observatorio (KM_REPORT_2023_URL): "el enfoque metodológico del año
#   anterior" (p. 4), with the models refitted on a partly different set of inspection years
#   (table 7, p. 12, against table 8, p. 19, of the 2022 report) and some variables changed: the
#   load in place of the maximum authorised mass, and the electric range and environmental label
#   added (p. 11, note 4);
# - 2024, by Applus IDIADA (KM_REPORT_2024_URL): "una metodología distinta a la utilizada en la
#   publicación del parque circulante de 2023" (p. 4), with the inspections of 2024 only, a new
#   filter on extreme values (p. 7) and new variables, keeping each vehicle's observed 2024 reading
#   where a valid one exists and the model's estimate elsewhere (p. 14). DGT says the changes
#   produced differences in some values (p. 4).
# - 2025, by Applus IDIADA (KM_REPORT_2025_URL): "siguiendo la metodología introducida en la
#   publicación del parque circulante de 2024", with the inspections of 2025 only (p. 4) and the
#   observed reading where a valid one exists, the model's estimate elsewhere (p. 14). Where 2024
#   gave every category's model the same variables, each model now has its own (pp. 4 and 12):
#   the number of seats in every model but the car's, standing places in the bus model, the
#   maximum authorised mass in the truck models, and the class of service only in the car, van,
#   motorcycle and bus models, so only the car model keeps the 2024 list. Its models are fitted to
#   another year's inspections, those of every category but cars with other variables, and the
#   report claims comparability only for its cleaned inspection statistics (p. 7), not for the
#   model-based kilometres, so 2025 is an exercise of its own and a step from 2024 is not read as
#   a change in travel.
# Two consecutive years with the same label were estimated by the same approach, though with
# refitted models; a step between different labels mixes any change in travel with the change of
# method. The labels describe the approach; no figure is taken from the reports.
KM_METHODS = {
    2022: "models fitted to several years of inspections; the model's estimate for every vehicle",
    2023: "models fitted to several years of inspections; the model's estimate for every vehicle",
    2024: (
        "models fitted to 2024 inspections, with a new filter and new variables; the observed "
        "reading where a valid one exists"
    ),
    2025: (
        "models fitted to 2025 inspections, with variables changed for every category but cars; "
        "the observed reading where a valid one exists"
    ),
}
KM_REPORT_2023_TITLE = (
    "Estimación de la distancia recorrida anualmente por el parque móvil para el año 2023"
)
KM_REPORT_2023_URL = (
    "https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/"
    "parque-de-vehiculos/Informe_KM_Recorridos_2023.pdf"
)
KM_REPORT_2024_TITLE = (
    "Estimación de la distancia recorrida anualmente por el parque móvil para el año 2024"
)
KM_REPORT_2024_URL = (
    "https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/"
    "parque-de-vehiculos/KM_Estimados_Publicacion_Parque2024.pdf"
)
KM_REPORT_2025_TITLE = (
    "Estimación de la distancia recorrida anualmente por el parque móvil para el año 2025"
)
KM_REPORT_2025_URL = (
    "https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/"
    "parque-de-vehiculos/KM-Parque-Movil-2025.pdf"
)
# What DGT's report on each exercise made after the change of method says the exercise changed
# besides the year of its inspections, the one description every page gives: the change in a few
# words, the changes model by model, and the report's pages that say so. The 2025 report keeps a
# separate set of variables for each vehicle type's model where the 2024 one used one set for all
# (pp. 4 and 12), so only the car model keeps the 2024 list. A page that describes a later
# exercise without an entry here stops the build until its report is read.
KM_LATER_EXERCISES = {
    2025: (
        "other variables in the model of every vehicle type but cars",
        "seats in every model but the car's, standing places in the bus model, the maximum "
        "authorised mass in the truck models, and the class of service kept only in the car, van, "
        "motorcycle and bus models",
        "pp. 4 and 12",
    ),
}

# The 2022 release's types whose fleet-weighted mean table 6 repeats to the kilometre. Light trucks
# are left out: the archived 2022 workbook gives them about 53 million vehicle-km more than table
# 5's 2022 row does, and its heavy trucks and tractor units about as many fewer, so the two do not
# class the same vehicles as light trucks, and the workbook's light-truck mean is about 20 km above
# table 6's. Heavy trucks and tractor units are one type in the 2022 workbook.
KM_SERIES_SAME_TYPES = {
    "Ciclomotor": "moped",
    "Motocicleta": "motorcycle",
    "Turismo": "car",
    "Furgoneta": "van",
    "Autobús": "bus",
}
# Table 6 rounds its means to whole kilometres.
KM_SERIES_TOLERANCE = 1.0
# Table 5 rounds each category's vehicle-km to a million (one decimal of its tens of millions) in
# every year but one, so a year's total may differ from a release's own figure by half a million
# a category.
KM_TOTAL_TOLERANCE = 0.5e6


def km_crosscheck() -> pd.DataFrame:
    """DGT's yearly kilometre estimates beside road fuel, one row per year, each with its step from
    the year before.

    Tables 5 and 6 of DGT's latest kilometre release set side by side the vehicle-kilometres and
    the mean annual kilometres per vehicle of every estimation exercise, each a separate one
    (``KM_METHODS``): DGT says the 2024 one used a different method, which changed some values,
    and the 2025 one follows the 2024 method but fits its models to the inspections of 2025, with
    other variables in the model of every vehicle type but cars (``KM_LATER_EXERCISES``). The
    years are not one series: ``comparable_with_year_before`` is true only for a year estimated by
    the same approach as the year before, and a step that crosses a change mixes any change in
    travel with the change of method. Table 6's 2022 means are checked against the 2022 release
    type by type, and table 5's totals against each release's own figure for its own year; the
    checks show where the rows come from, not that the years can be compared.

    ``car_mean_km`` is table 6's mean for cars and ``car_mean_change`` its change from the year
    before; ``billion_km`` is table 5's total and ``km_per_tonne_change`` the change from the year
    before in vehicle-kilometres per tonne of road fuel.
    """
    km_2022 = io_exposure.read_exposure("km_medios_2022")
    detail = io_exposure.read_exposure("km_medios_tipo")
    tables = io_exposure.read_exposure("km_medios_serie")
    latest = int(tables.release.max())
    series = tables[tables.release == latest]
    means = series.pivot(index="year", columns="vehicle_group", values="mean_km")
    years = [int(year) for year in means.index]
    if years != sorted(KM_METHODS):
        raise ValueError(f"km table 6: years {years} are not the exercises {sorted(KM_METHODS)}")
    first = years[0]
    by_type = km_2022.groupby("vehicle_type")[["n_vehicles", "vehicle_km"]].sum()
    for vehicle_type, group in KM_SERIES_SAME_TYPES.items():
        own = float(
            by_type.loc[vehicle_type, "vehicle_km"] / by_type.loc[vehicle_type, "n_vehicles"]
        )
        if abs(own - float(means.loc[first, group])) > KM_SERIES_TOLERANCE:
            raise ValueError(
                f"km table 6: {group} {first} mean {means.loc[first, group]:,.0f} km differs from "
                f"the {first} release's {own:,.0f} km"
            )
    vehicle_km = io_exposure.read_exposure("km_vehiculos_km")
    vehicle_km = vehicle_km[vehicle_km.release == latest]
    if sorted(vehicle_km.vehicle_group.unique()) != sorted(means.columns):
        raise ValueError("km table 5: its groups are not those of table 6")
    totals = vehicle_km.groupby("year").vehicle_km.sum()
    if [int(year) for year in totals.index] != years:
        raise ValueError(f"km table 5: years {list(totals.index)} are not table 6's {years}")
    # Each release's own vehicle-kilometres for its own year, which table 5 repeats.
    own_totals = {int(km_2022.year.iloc[0]): float(km_2022.vehicle_km.sum())}
    own_totals |= {int(year): float(part.total_km.sum()) for year, part in detail.groupby("year")}
    for year, total in own_totals.items():
        allowed = KM_TOTAL_TOLERANCE * len(means.columns)
        if abs(float(totals[year]) - total) > allowed:
            raise ValueError(
                f"km table 5: {year} total {totals[year]:,.0f} km differs from the {year} "
                f"release's {total:,.0f} km"
            )
    panel = annual_panel().set_index("year")
    records = []
    for index, year in enumerate(years):
        records.append(
            {
                "year": year,
                "method": KM_METHODS[year],
                "comparable_with_year_before": index > 0
                and KM_METHODS[year] == KM_METHODS[years[index - 1]],
                "car_mean_km": float(means.loc[year, "car"]),
                "billion_km": float(totals[year]) / 1e9,
                "road_fuel_tonnes": float(panel.loc[year, "road_fuel_tonnes"]),
            }
        )
    out = pd.DataFrame.from_records(records)
    before = out.shift()
    out["car_mean_change"] = out.car_mean_km / before.car_mean_km - 1
    fuel = out.road_fuel_tonnes / before.road_fuel_tonnes
    out["km_per_tonne_change"] = out.billion_km / before.billion_km / fuel - 1
    return out


# --------------------------------------------------------------------------- 1993 to the latest year


@dataclass
class Joinpoint:
    """A segmented log-linear Poisson trend with quasi-likelihood errors, dispersion at least 1."""

    years: np.ndarray
    breaks: tuple[int, ...]
    result: sm.genmod.generalized_linear_model.GLMResultsWrapper

    @property
    def dispersion(self) -> float:
        return float(self.result.scale)


def _design(years: np.ndarray, first: int, breaks: tuple[int, ...]) -> np.ndarray:
    t = years.astype(float)
    columns = [np.ones_like(t), t - first]
    columns += [np.clip(t - b, 0, None) for b in breaks]
    return np.column_stack(columns)


def _fit(years: np.ndarray, counts: np.ndarray, offset: np.ndarray | None, breaks) -> Joinpoint:
    """Fit one placement of the turning points, with the dispersion floored at 1.

    A Pearson dispersion below 1 in a dozen points is chance, not a series steadier than Poisson,
    so the scale is never allowed to make an interval narrower than pure Poisson noise would.
    """
    design = _design(years, int(years[0]), tuple(breaks))
    model = sm.GLM(counts, design, family=sm.families.Poisson(), offset=offset)
    result = model.fit(scale="X2")
    if result.scale < 1.0:
        result = model.fit(scale=1.0)
    return Joinpoint(years, tuple(breaks), result)


def _candidate_breaks(years: np.ndarray) -> list[int]:
    first, last = int(years[0]), int(years[-1])
    span = MIN_SEGMENT_YEARS - 1
    return [int(y) for y in years if y - first >= span and last - y >= span]


def joinpoint_search(
    years: np.ndarray, counts: np.ndarray, offset: np.ndarray | None = None
) -> tuple[Joinpoint, pd.DataFrame]:
    """Best fit for 0 to ``MAX_BREAKS`` turning points, and the chosen model.

    For each number of breaks every admissible placement is fitted and the one with the smallest
    deviance kept. The number of breaks is chosen by QBIC (BIC on the Poisson likelihood divided
    by the dispersion of the largest model, each break costing two parameters: its position and
    its slope change), taking the simplest model within ``QBIC_TOLERANCE`` of the minimum.
    """
    candidates = _candidate_breaks(years)
    best: dict[int, Joinpoint] = {}
    for k in range(MAX_BREAKS + 1):
        for breaks in itertools.combinations(candidates, k):
            gaps = np.diff([int(years[0]), *breaks, int(years[-1])])
            if (gaps < MIN_SEGMENT_YEARS - 1).any():
                continue
            fit = _fit(years, counts, offset, breaks)
            if k not in best or fit.result.deviance < best[k].result.deviance:
                best[k] = fit
    dispersion = best[max(best)].dispersion
    n = len(years)
    records = []
    for k, fit in sorted(best.items()):
        loglike = fit.result.family.loglike(counts, fit.result.mu, scale=1.0)
        records.append(
            {
                "n_breaks": k,
                "breaks": " ".join(str(b) for b in fit.breaks),
                "deviance": float(fit.result.deviance),
                "qbic": float(-2 * loglike / dispersion + np.log(n) * (2 + 2 * k)),
            }
        )
    table = pd.DataFrame.from_records(records)
    admissible = table[table.qbic <= table.qbic.min() + QBIC_TOLERANCE]
    chosen = int(admissible.n_breaks.min())
    table["chosen"] = table.n_breaks == chosen
    return best[chosen], table


def last_segment_start(fit: Joinpoint) -> int:
    """The first year of a joinpoint fit's last segment: its last turning point, or the first year
    of the fit when the search chose none (a straight line is one segment)."""
    return int(fit.breaks[-1]) if fit.breaks else int(fit.years[0])


def segment_changes(fit: Joinpoint) -> pd.DataFrame:
    """Annual percentage change in each segment, with a 95 % interval from the scaled covariance.

    The interval uses the Student-t quantile with the fit's residual degrees of freedom, because
    the dispersion is estimated. It takes the turning points as known, so the uncertainty of where
    they fall is not in it, and the years as independent, so it is too narrow where neighbouring
    years depart from the trend together.
    """
    params = fit.result.params
    cov = fit.result.cov_params()
    quantile = t_quantile(fit.result.df_resid)
    edges = [int(fit.years[0]), *fit.breaks, int(fit.years[-1])]
    records = []
    for index in range(len(edges) - 1):
        weights = np.zeros(len(params))
        weights[1] = 1.0
        weights[2 : 2 + index] = 1.0
        slope = float(weights @ params)
        se = float(np.sqrt(weights @ cov @ weights))
        records.append(
            {
                "start": edges[index],
                "end": edges[index + 1],
                "annual_change": np.exp(slope) - 1,
                "low": np.exp(slope - quantile * se) - 1,
                "high": np.exp(slope + quantile * se) - 1,
            }
        )
    return pd.DataFrame.from_records(records)


def project(
    fit: Joinpoint,
    years: np.ndarray,
    offset: np.ndarray | None = None,
    quantile: float | None = None,
) -> pd.DataFrame:
    """Expected counts on the fitted joinpoint trend for ``years``, with a prediction interval.

    The interval combines the uncertainty of the fitted line (delta method on the linear predictor)
    with overdispersed Poisson noise around it: ``var = dispersion × mu + mu² × var(eta)``, both
    from the whole fit. ``quantile`` defaults to Student's t with the fit's residual degrees of
    freedom.
    """
    design = _design(np.asarray(years), int(fit.years[0]), fit.breaks)
    eta = design @ fit.result.params
    if offset is not None:
        eta = eta + offset
    var_eta = np.einsum("ij,jk,ik->i", design, fit.result.cov_params(), design)
    mu = np.exp(eta)
    sd = np.sqrt(fit.dispersion * mu + mu**2 * var_eta)
    q = t_quantile(fit.result.df_resid) if quantile is None else quantile
    return pd.DataFrame({"year": years, "expected": mu, "low": mu - q * sd, "high": mu + q * sd})


@dataclass
class SegmentTrend:
    """A log-linear Poisson trend with quasi-likelihood errors fitted to one run of years.

    Used to project the last segment of a joinpoint trend: refitted on its own years, it carries
    the scatter of those years rather than the scatter of the whole series, which early-period
    misfit can inflate. The dispersion is floored at 1, as in ``_fit``.
    """

    first: int
    last: int
    result: sm.genmod.generalized_linear_model.GLMResultsWrapper

    @property
    def dispersion(self) -> float:
        return float(self.result.scale)

    @property
    def df(self) -> int:
        return int(self.result.df_resid)

    @property
    def annual_change(self) -> float:
        return float(np.exp(self.result.params[1]) - 1)

    def slope(self, quantile: float | None = None) -> tuple[float, float, float]:
        """The annual change and its 95 % interval, by default from Student's t with the fit's df."""
        slope, se = float(self.result.params[1]), float(self.result.bse[1])
        q = t_quantile(self.df) if quantile is None else quantile
        low, high = np.exp(slope - q * se) - 1, np.exp(slope + q * se) - 1
        return self.annual_change, float(low), float(high)


def fit_segment(years: np.ndarray, counts: np.ndarray, offset: np.ndarray | None) -> SegmentTrend:
    """A log-linear quasi-Poisson trend over ``years``, its dispersion floored at 1."""
    years = np.asarray(years)
    design = sm.add_constant((years - years[0]).astype(float))
    model = sm.GLM(counts, design, family=sm.families.Poisson(), offset=offset)
    result = model.fit(scale="X2")
    if result.scale < 1.0:
        result = model.fit(scale=1.0)
    return SegmentTrend(int(years[0]), int(years[-1]), result)


def project_segment(
    trend: SegmentTrend,
    years: np.ndarray,
    offset: np.ndarray | None = None,
    quantile: float | None = None,
) -> pd.DataFrame:
    """Expected counts on a segment's trend for ``years``, with a prediction interval.

    As ``project``: ``var = dispersion × mu + mu² × var(eta)``, here from the segment's own fit.
    ``quantile`` defaults to Student's t with the segment's residual degrees of freedom, because
    its dispersion is estimated from those few years.
    """
    years = np.asarray(years)
    design = sm.add_constant((years - trend.first).astype(float), has_constant="add")
    eta = design @ trend.result.params
    if offset is not None:
        eta = eta + offset
    var_eta = np.einsum("ij,jk,ik->i", design, trend.result.cov_params(), design)
    mu = np.exp(eta)
    sd = np.sqrt(trend.dispersion * mu + mu**2 * var_eta)
    q = t_quantile(trend.df) if quantile is None else quantile
    return pd.DataFrame({"year": years, "expected": mu, "low": mu - q * sd, "high": mu + q * sd})


# The two views of the long series: measure -> (exposure column, label, first year, numerator,
# denominator key in ``DENOMINATORS``).
LONG_RUN_MEASURES: dict[str, tuple[str | None, str, int, str, str]] = {
    "count": (None, "Deaths", FIRST_YEAR, "deaths_30d", "count"),
    "road_fuel": (
        "road_fuel_tonnes",
        "Deaths per tonne of road fuel",
        1996,
        "deaths_30d",
        "road_fuel",
    ),
}


# Deaths within 24 hours are counted by the police in every year, so the long-run trends are
# refitted on them as a check. The deaths between then and 30 days after the crash DGT estimated for
# 1993–2010 and has counted since 2011.
#
# The estimates are percentages of the people admitted to hospital, by zone and road user, that
# came from following up samples of them. They were first used in 1993 and replaced twice, for the
# crashes of 1997 and again for those of 2001: DGT, Anuario estadístico de accidentes 2001, page 4
# of the PDF,
# https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/Anuario-Estadistico-de-Accidentes/Anuario-estadistico-de-accidentes-2001.pdf
# That yearbook gives the last ones for use until 2004. The archived series shows no later change:
# outside towns the deaths added stay a level share of the people admitted from 2001 to 2010.
# The method is in the Order of 18 February 1993 (BOE 47 of 24 February 1993, annex 1, 4.5,
# https://www.boe.es/boe/dias/1993/02/24/pdfs/A06016-06020.pdf), in DGT's Anuario de accidentes 2025
# (pages 1 and 6) and in the Health Ministry's EMAT-30 study of 2004 (page 23, table 2,
# https://www.sanidad.gob.es/ciudadanos/accidentes/docs/morAccTrafico.pdf). None of them says
# that the percentages multiply the people admitted: the Order and the yearbook of 2001 speak of a
# factor on the deaths within 24 hours. The archived series shows that they do: outside towns the
# deaths added are a steady share of the people admitted, which steps in both years below, while
# their ratio to the deaths within 24 hours drifts (``tests/test_risk_trends.py``). The study takes
# the years and none of the percentages.
DEATHS_30D = "deaths_30d"
DEATHS_24H = "deaths_24h"
DEATHS_30D_FACTORS_REVISED = (1997, 2001)
# The first year whose 30-day deaths DGT counted, from the mortality records (DGT, Anuario
# estadístico de accidentes 2014, annex II, "Metodología revisada para el cálculo de fallecidos a
# 30 días"; Anuario de accidentes 2025, page 265).
DEATHS_30D_COUNTED_FROM = 2011
DEATHS_LABELS = {DEATHS_30D: "within 30 days", DEATHS_24H: "within 24 hours"}


def _numerator(numerator: str, deaths: str) -> str:
    """The measure's numerator counted with ``deaths``: 30-day deaths, or 24-hour deaths."""
    return numerator if deaths == DEATHS_30D else deaths


@cache
def _long_run_fits(last_pre_year: int = BASE_YEAR, deaths: str = DEATHS_30D):
    panel = annual_panel().set_index("year")
    fits = {}
    for key, (column, label, start, numerator, _) in LONG_RUN_MEASURES.items():
        numerator = _numerator(numerator, deaths)
        window = panel.loc[start:last_pre_year]
        years = window.index.to_numpy()
        counts = window[numerator].to_numpy(dtype=float)
        offset = None if column is None else np.log(window[column].to_numpy(dtype=float))
        fit, table = joinpoint_search(years, counts, offset)
        fits[key] = (fit, table, label, column, start)
    return panel, fits


def long_run_segments() -> pd.DataFrame:
    """The chosen turning points and each segment's annual change, for the two measures."""
    _, fits = _long_run_fits()
    frames = []
    for key, (fit, _, label, _, _) in fits.items():
        segments = segment_changes(fit)
        segments.insert(0, "measure", key)
        segments.insert(1, "measure_label", label)
        segments["dispersion"] = fit.dispersion
        frames.append(segments)
    return pd.concat(frames, ignore_index=True)


def _offset(frame: pd.DataFrame, column: str | None) -> np.ndarray | None:
    return None if column is None else np.log(frame[column].to_numpy(dtype=float))


def _segment_projection(
    panel: pd.DataFrame,
    key: str,
    start: int,
    deaths: str = DEATHS_30D,
    last_pre_year: int = BASE_YEAR,
) -> tuple[SegmentTrend, pd.DataFrame]:
    """The trend of ``start``–``last_pre_year`` refitted alone and projected to every later year.

    The projection is multiplied by each later year's fuel for the per-fuel measure, so it is in
    deaths, like ``observed``.
    """
    column = LONG_RUN_MEASURES[key][0]
    numerator = _numerator(LONG_RUN_MEASURES[key][3], deaths)
    window = panel.loc[start:last_pre_year]
    trend = fit_segment(
        window.index.to_numpy(), window[numerator].to_numpy(dtype=float), _offset(window, column)
    )
    after = panel.loc[last_pre_year + 1 :]
    projected = project_segment(trend, after.index.to_numpy(), _offset(after, column))
    projected["observed"] = after[numerator].to_numpy(dtype=float)
    return trend, projected


def _read_against_trend(frame: pd.DataFrame) -> pd.DataFrame:
    """Observed over expected, the trend's range around 1, and whether a year lies outside it.

    ``range_low`` and ``range_high`` are the prediction interval divided by the expected count: a
    year lies outside the range exactly when its ``ratio`` lies outside them.
    """
    frame = frame.copy()
    frame["ratio"] = frame.observed / frame.expected
    frame["range_low"] = frame.low / frame.expected
    frame["range_high"] = frame.high / frame.expected
    frame["outside_interval"] = (frame.observed < frame.low) | (frame.observed > frame.high)
    return frame


def long_run_series() -> pd.DataFrame:
    """Observed deaths against the pre-pandemic trend, every year, for the two measures.

    Up to 2019 ``expected`` is the fitted joinpoint trend, with its prediction interval. From 2020
    it is the projection of the last segment: the trend of the years from the last turning point
    to 2019, refitted on those years alone (``projection_start`` to 2019) and continued, with a
    prediction interval from that fit's own scatter and the Student-t quantile of its residual
    degrees of freedom (``projection_df``). Refitting the segment keeps the misfit of the early
    years out of the scatter a projected year is read against.

    Values are in deaths; for the per-fuel measure the trend is multiplied by the actual fuel of
    each year, so ``observed / expected`` reads the same way for both. ``range_low`` and
    ``range_high`` are the interval over the expected count. ``observed_rate`` and
    ``expected_rate`` give the same two as a rate, in the unit ``rate_unit`` names: deaths for the
    count, deaths per million tonnes of road fuel for the per-fuel measure (``DENOMINATORS``).

    The interval allows for the scatter of the segment's years and for the uncertainty of its
    slope, which is why it widens with the distance from the fit; it does not allow for the trend
    changing course. ``horizon`` is the year less the fit's last year (zero or less for the fitted
    years), and ``held_horizon`` how many years ahead ranges built the same way held before the
    pandemic (:func:`held_horizon` on :func:`long_run_projection_backtest`): beyond it a year
    outside its range is not read as unusual. Those rebuilt ranges carry the scatter of their own
    years, which can make them wider than the published ones, so a year read against its range
    within that horizon is also set against how far the rebuilt projections strayed
    (:func:`as_far_off`, :func:`outside_ranges`).
    """
    panel, fits = _long_run_fits()
    last_year = int(panel.index.max())
    coverage = projection_coverage(long_run_projection_backtest())
    frames = []
    for key, (fit, _, label, column, start) in fits.items():
        numerator, denominator = LONG_RUN_MEASURES[key][3:]
        fitted_window = panel.loc[start:BASE_YEAR]
        fitted = project(fit, fitted_window.index.to_numpy(), _offset(fitted_window, column))
        fitted["observed"] = fitted_window[numerator].to_numpy(dtype=float)
        trend, projected = _segment_projection(panel, key, last_segment_start(fit))
        both = pd.concat([fitted, projected], ignore_index=True)
        both = _read_against_trend(both)
        years = both.year.to_numpy()
        both["period"] = np.where(years <= BASE_YEAR, "fitted", "projected")
        both["horizon"] = years - BASE_YEAR
        both["held_horizon"] = held_horizon(coverage, key)
        both["projection_start"] = trend.first
        both["projection_annual_change"] = trend.annual_change
        both["projection_dispersion"] = trend.dispersion
        both["projection_df"] = trend.df
        both.insert(0, "measure", key)
        both.insert(1, "measure_label", label)
        both.insert(2, "numerator", numerator)
        window = panel.loc[start:last_year]
        if column is not None:
            _, per_label, per = DENOMINATORS[denominator]
            exposure = window[column].to_numpy(dtype=float)
            both["observed_rate"] = both.observed / exposure * per
            both["expected_rate"] = both.expected / exposure * per
            both["rate_unit"] = f"deaths {per_label.lower()}"
        else:
            both["observed_rate"] = both.observed
            both["expected_rate"] = both.expected
            both["rate_unit"] = "deaths"
        frames.append(both)
    return pd.concat(frames, ignore_index=True)


def long_run_projection_sensitivity() -> pd.DataFrame:
    """How the 2020 onward reading of each measure moves under other reasonable projections.

    For every measure and every year after 2019, one row per variant:

    * ``main``: the projection of ``long_run_series``;
    * ``start_<year>``: the last segment taken to start in a year where the other measure puts its
      last turning point, or a year before or after the measure's own, refitted and projected the
      same way;
    * ``deaths_24h``: deaths within 24 hours instead of 30 days, with the joinpoint search re-run
      on them and its last segment projected as in ``main``.

    ``breaks`` are the turning points of the joinpoint fit the variant uses and ``segment_start``
    the first year of the projected trend, whose ``annual_change``, ``dispersion`` and ``df`` are
    given with the ``interval_quantile`` used.
    """
    panel, fits = _long_run_fits()
    _, fits_24h = _long_run_fits(deaths=DEATHS_24H)
    last_starts = sorted({last_segment_start(fit) for fit, *_ in fits.values()})
    records = []

    def add(key, variant, label, deaths, breaks, trend_values, projected):
        frame = _read_against_trend(projected)
        start, (change, change_low, change_high), dispersion, df, quantile = trend_values
        for row in frame.itertuples(index=False):
            records.append(
                {
                    "measure": key,
                    "measure_label": LONG_RUN_MEASURES[key][1],
                    "variant": variant,
                    "variant_label": label,
                    "deaths": DEATHS_LABELS[deaths],
                    "breaks": " ".join(str(b) for b in breaks),
                    "segment_start": int(start),
                    "annual_change": float(change),
                    "annual_change_low": float(change_low),
                    "annual_change_high": float(change_high),
                    "dispersion": float(dispersion),
                    "df": int(df),
                    "interval_quantile": float(quantile),
                    "year": int(row.year),
                    "observed": float(row.observed),
                    "expected": float(row.expected),
                    "low": float(row.low),
                    "high": float(row.high),
                    "ratio": float(row.ratio),
                    "range_low": float(row.range_low),
                    "range_high": float(row.range_high),
                    "outside_interval": bool(row.outside_interval),
                }
            )

    for key, (fit, *_) in fits.items():
        own = last_segment_start(fit)
        trend, projected = _segment_projection(panel, key, own)
        values = (own, trend.slope(), trend.dispersion, trend.df, t_quantile(trend.df))
        add(key, "main", "Main projection", DEATHS_30D, fit.breaks, values, projected)
        # A turning point a year either side of the chosen one, where the search found one, and
        # each segment long enough to fit.
        shifted = {own - 1, own + 1} if fit.breaks else set()
        starts = {
            start
            for start in {*last_starts, *shifted} - {own}
            if int(fit.years[0]) <= start <= BASE_YEAR - MIN_SEGMENT_YEARS + 1
        }
        for start in sorted(starts):
            trend, projected = _segment_projection(panel, key, start)
            add(
                key,
                f"start_{start}",
                f"Last segment from {start}",
                DEATHS_30D,
                fit.breaks,
                (start, trend.slope(), trend.dispersion, trend.df, t_quantile(trend.df)),
                projected,
            )
        fit_24h = fits_24h[key][0]
        start = last_segment_start(fit_24h)
        trend, projected = _segment_projection(panel, key, start, deaths=DEATHS_24H)
        add(
            key,
            "deaths_24h",
            "Deaths within 24 hours, own turning points",
            DEATHS_24H,
            fit_24h.breaks,
            (start, trend.slope(), trend.dispersion, trend.df, t_quantile(trend.df)),
            projected,
        )
    return pd.DataFrame.from_records(records)


def backtest_horizon() -> int:
    """How many years ahead the projection backtest reads each trend: as far as the last projected
    year of ``long_run_series``, the last year with deaths, lies from the end of its fit."""
    return int(annual_panel().year.max()) - BASE_YEAR


def long_run_projection_backtest(key: str | None = None) -> pd.DataFrame:
    """How the long-run projection's ranges fared before the pandemic, for every measure of
    ``LONG_RUN_MEASURES`` (or ``key`` alone).

    The projection of ``long_run_series`` is rebuilt with the data up to each origin year ``T``
    alone: the joinpoint search on the measure's years up to ``T``, its last segment refitted on
    its own years and projected one to ``backtest_horizon()`` years ahead with the same 95%
    prediction interval. The origins run from the first whose window leaves room for a turning
    point, with a segment of ``MIN_SEGMENT_YEARS`` on each side, to the last whose projected years
    all fall before 2020. ``outside_interval`` says whether the observed year fell outside the
    range. The range assumes that the last segment goes on; the share of years outside it at each
    ``horizon`` shows how often that failed before 2020, when the trend changed course
    (:func:`projection_coverage`).
    """
    keys = tuple(LONG_RUN_MEASURES) if key is None else (key,)
    return pd.concat([_projection_backtest(name) for name in keys], ignore_index=True)


def projection_coverage(backtest: pd.DataFrame, by: tuple[str, ...] = ("measure",)) -> pd.DataFrame:
    """How often the backtest's ranges missed, by measure (the columns ``by``) and horizon, against
    a 95% range.

    One row per measure and horizon: ``years`` read at that horizon, ``outside`` the years outside
    their range, ``expected_outside`` the number a range of ``COVERAGE`` misses on average, and
    ``p_value`` the chance that such a range misses at least ``outside`` of ``years`` (an exact
    binomial test). ``held`` is true where that chance is at least 1 − ``COVERAGE``: the range
    missed no more years than chance allows. At one horizon every origin reads a different year,
    but neighbouring origins are fitted to nearly the same years and consecutive years depart from
    a trend together, so their misses are correlated and the test is approximate. ``by`` is
    ``("outcome", "denominator")`` for ``trend_reading_backtest``.
    """
    miss = 1 - COVERAGE
    records = []
    for keys, rows in backtest.groupby([*by, "horizon"]):
        years = len(rows)
        outside = int(rows.outside_interval.astype(bool).sum())
        p_value = float(stats.binom.sf(outside - 1, years, miss))
        records.append(
            {
                **dict(zip(by, keys[:-1])),
                "horizon": int(keys[-1]),
                "years": years,
                "outside": outside,
                "expected_outside": miss * years,
                "p_value": p_value,
                "held": p_value >= miss,
            }
        )
    return pd.DataFrame.from_records(records)


def held_horizon(coverage: pd.DataFrame, measure: str | None = None) -> int:
    """How many years ahead the ranges of ``measure`` held before the pandemic: the last horizon
    up to which they held at every horizon from one year ahead (:func:`projection_coverage`), or 0
    when they did not hold one year ahead. Without ``measure``, ``coverage`` holds the rows of one
    measure only."""
    rows = coverage if measure is None else coverage[coverage.measure == measure]
    rows = rows.sort_values("horizon")
    if rows.empty or list(rows.horizon) != list(range(1, len(rows) + 1)):
        raise ValueError(f"projection coverage: no run of horizons from one year for {measure}")
    failed = rows.horizon[~rows.held.astype(bool)]
    return int(failed.min()) - 1 if len(failed) else int(rows.horizon.max())


def as_far_off(
    backtest: pd.DataFrame,
    measure: str,
    horizon: int,
    ratio: float,
    key: str = "measure",
    column: str = "ratio",
) -> tuple[int, int]:
    """How common a gap of ``ratio`` from its projection was before the pandemic that far ahead:
    the number of the backtest's years at ``horizon`` that lay at least as far from their own
    projection, either way on the logarithmic scale, and the number of years read there.

    The years are the rows whose ``key`` is ``measure``, with their ratios in ``column``: the
    defaults suit :func:`long_run_projection_backtest`; for :func:`trend_reading_backtest`, pass
    one denominator's rows with ``key="outcome"`` and ``column="ratio_to_trend"``."""
    rows = backtest[(backtest[key] == measure) & (backtest.horizon == horizon)]
    if rows.empty:
        raise ValueError(f"backtest: no {measure} years {horizon} years ahead")
    gaps = np.log(rows[column].to_numpy(dtype=float))
    return int((np.abs(gaps) >= abs(np.log(float(ratio)))).sum()), len(rows)


def outside_ranges(
    backtest: pd.DataFrame, ranges: pd.DataFrame, column: str = "ratio"
) -> pd.Series:
    """Whether each backtest year's ratio to its own projection (``column``) lay outside the range
    that ``ranges`` gives at its horizon: ``ranges`` holds ``range_low`` and ``range_high``
    indexed by horizon, as the published projection or reading has them.

    The backtest's own ranges carry the scatter of the years each was fitted to; read against the
    published ranges instead, the same years show how ranges as narrow as the published ones would
    have fared. :func:`projection_coverage` counts them, given these flags as
    ``outside_interval``."""
    low = backtest.horizon.map(ranges.range_low)
    high = backtest.horizon.map(ranges.range_high)
    if low.isna().any() or high.isna().any():
        raise ValueError("backtest: a horizon has no published range to read it against")
    return (backtest[column] < low) | (backtest[column] > high)


@cache
def _projection_backtest(key: str) -> pd.DataFrame:
    """The backtest of one measure (:func:`long_run_projection_backtest`). Its joinpoint searches
    are the slowest step of the long-run tables, so each measure's is run once."""
    panel = annual_panel().set_index("year")
    column, label, first, numerator, _ = LONG_RUN_MEASURES[key]
    horizon = backtest_horizon()
    origins = range(first + 2 * (MIN_SEGMENT_YEARS - 1), BASE_YEAR - horizon + 1)
    records = []
    for origin in origins:
        window = panel.loc[first:origin]
        fit, _ = joinpoint_search(
            window.index.to_numpy(),
            window[numerator].to_numpy(dtype=float),
            _offset(window, column),
        )
        start = last_segment_start(fit)
        trend, projected = _segment_projection(panel, key, start, last_pre_year=origin)
        projected = _read_against_trend(projected[projected.year <= origin + horizon])
        for row in projected.itertuples(index=False):
            records.append(
                {
                    "measure": key,
                    "measure_label": label,
                    "origin": origin,
                    "breaks": " ".join(str(b) for b in fit.breaks),
                    "segment_start": start,
                    "annual_change": trend.annual_change,
                    "dispersion": trend.dispersion,
                    "df": trend.df,
                    "year": int(row.year),
                    "horizon": int(row.year) - origin,
                    "observed": float(row.observed),
                    "expected": float(row.expected),
                    "low": float(row.low),
                    "high": float(row.high),
                    "ratio": float(row.ratio),
                    "range_low": float(row.range_low),
                    "range_high": float(row.range_high),
                    "outside_interval": bool(row.outside_interval),
                }
            )
    return pd.DataFrame.from_records(records)


def long_run_efficiency_sensitivity() -> pd.DataFrame:
    """The per-fuel ratio to trend from 2020 under hypothetical extra drifts of the fuel proxy.

    Projecting the pre-2020 per-fuel trend assumes that whatever moved kilometres per tonne during
    its last segment went on at the same pace. This shows what an *extra* ``g`` a year from 2020
    (``HYPOTHETICAL_GAINS``) would do: dividing deaths by fuel grossed up by ``(1 + g) ** (year -
    2019)`` turns them into deaths per implied kilometre, and ``ratio`` is that rate against its
    trend. ``ratio_low`` and ``ratio_high`` are the interval of the ratio, and
    ``outside_interval`` says whether the year lies outside the trend's range. The values are
    hypothetical: no series in the repository measures kilometres per tonne on all roads since
    2019, so the table shows how much the per-fuel excess depends on that unmeasured drift, not
    what the drift was.
    """
    series = long_run_series()
    fuel = series[(series.measure == "road_fuel") & (series.period == "projected")]
    records = []
    for gain in HYPOTHETICAL_GAINS:
        for row in fuel.itertuples(index=False):
            factor = (1 + gain) ** (row.year - BASE_YEAR)
            records.append(
                {
                    "hypothetical_extra_annual_gain": gain,
                    "year": row.year,
                    "ratio": row.ratio / factor,
                    "ratio_low": row.observed / (row.high * factor),
                    "ratio_high": row.observed / (row.low * factor),
                    "outside_interval": bool(
                        row.observed / factor > row.high or row.observed / factor < row.low
                    ),
                }
            )
    return pd.DataFrame.from_records(records)


# --------------------------------------------------------------------------- measured kilometres

# The first year of the Ministry's interurban vehicle-km that is comparable with the rest: its 2008
# figures follow a new road inventory.
KM_FIRST_YEAR = io_traffic.ROAD_TRAFFIC_BREAK_YEAR
# ``per_km`` is the rate: interurban deaths over interurban vehicle-km. ``per_fuel`` divides the
# same interurban deaths by fuel sold for every road in Spain, towns included; its scope does not
# match its numerator, so it is not a rate of anything and is kept only as a diagnostic of how the
# fuel proxy behaves against measured kilometres.
KM_MEASURES = {
    "per_km": ("vehicle_km", "Interurban deaths per measured interurban vehicle-km"),
    "per_fuel": (
        "road_fuel_tonnes",
        "Interurban deaths over national road fuel (scopes differ; fuel-proxy diagnostic)",
    ),
}


def interurban_km_panel() -> pd.DataFrame:
    """Interurban deaths beside measured interurban vehicle-km and national road fuel, from 2004.

    ``vehicle_km`` is the Ministry's measured total on the interurban network of the State, the
    regions and the provincial councils (table 1.2.14). The deaths are the yearbook's interurban
    deaths, which also include interurban roads run by municipalities and other bodies; the share
    of those is measured from 2016 by ``interurban_network_coverage``. ``deaths_per_bn_km`` is the
    rate. ``km_per_tonne`` divides interurban kilometres by fuel sold for every road, towns
    included: it mixes scopes, so it is a diagnostic of how the two exposures diverge and not a
    measure of fuel economy.
    """
    traffic = io_traffic.read_road_traffic().set_index("year")
    monthly = io_tables.read_table("series_monthly")
    deaths = (
        monthly[(monthly.metric == "deaths_30d") & (monthly.zone == "interurban")]
        .groupby("year")
        .value.sum()
    )
    fuel = annual_panel().set_index("year").road_fuel_tonnes
    out = pd.DataFrame(
        {
            "deaths_interurban": deaths,
            "vehicle_km": traffic.total * 1e6,
            "road_fuel_tonnes": fuel,
        }
    ).dropna()
    out.index = out.index.astype(int)
    out["km_per_tonne"] = out.vehicle_km / out.road_fuel_tonnes
    out["deaths_per_bn_km"] = out.deaths_interurban / out.vehicle_km * 1e9
    out["comparable"] = out.index >= KM_FIRST_YEAR
    out.index.name = "year"
    return out.reset_index()


def km_trend_check(last_pre_year: int = BASE_YEAR) -> pd.DataFrame:
    """The long-run trend re-run on measured kilometres, for interurban deaths.

    The same joinpoint search as the long-run page is fitted to interurban deaths, 2008 to
    ``last_pre_year``, with measured interurban vehicle-km as exposure (``per_km``, the rate). As
    on that page, the fitted years carry the joinpoint trend, and later years the projection of
    its last segment refitted on its own years (``projection_start`` to ``last_pre_year``), with
    that year's kilometres and a Student-t prediction interval. ``ratio`` is observed over
    expected and ``range_low``/``range_high`` the interval over the expected count. The same
    deaths are also fitted with national road fuel as exposure (``per_fuel``): its scope does not
    match the numerator, so its ratios describe how the fuel proxy behaves beside the measured
    kilometres, not a rate.

    The ranges are built as the long-run projection's and, like them, assume the last segment
    went on. The series starts too late for their own backtest (no origin leaves room for a
    turning point and as many projected years before 2020), so a year is read only as inside its
    range: a range too narrow that far ahead, as the long-run backtest finds, would still hold it.
    """
    panel = interurban_km_panel().set_index("year")
    panel = panel[panel.comparable]
    records = []
    for key, (column, label) in KM_MEASURES.items():
        window = panel.loc[:last_pre_year]
        years = window.index.to_numpy()
        fit, _ = joinpoint_search(
            years,
            window.deaths_interurban.to_numpy(dtype=float),
            np.log(window[column].to_numpy(dtype=float)),
        )
        fitted = project(fit, years, np.log(window[column].to_numpy(dtype=float)))
        segment = window.loc[last_segment_start(fit) :]
        trend = fit_segment(
            segment.index.to_numpy(),
            segment.deaths_interurban.to_numpy(dtype=float),
            np.log(segment[column].to_numpy(dtype=float)),
        )
        after = panel.loc[last_pre_year + 1 :]
        projected = project_segment(
            trend, after.index.to_numpy(), np.log(after[column].to_numpy(dtype=float))
        )
        both = pd.concat([fitted, projected], ignore_index=True)
        both["observed"] = panel.deaths_interurban.to_numpy(dtype=float)
        both = _read_against_trend(both)
        last_segment = segment_changes(fit).iloc[-1]
        for row in both.itertuples(index=False):
            records.append(
                {
                    "measure": key,
                    "measure_label": label,
                    "year": int(row.year),
                    "observed": float(row.observed),
                    "expected": float(row.expected),
                    "low": float(row.low),
                    "high": float(row.high),
                    "ratio": float(row.ratio),
                    "range_low": float(row.range_low),
                    "range_high": float(row.range_high),
                    "projected": int(row.year) > last_pre_year,
                    "outside_interval": bool(row.outside_interval),
                    "breaks": " ".join(str(b) for b in fit.breaks),
                    "last_segment_start": int(last_segment.start),
                    "last_segment_annual_change": float(last_segment.annual_change),
                    "projection_start": trend.first,
                    "projection_annual_change": trend.annual_change,
                    "projection_df": trend.df,
                }
            )
    return pd.DataFrame.from_records(records)


# The columns :func:`interurban_network_coverage` reads.
COVERAGE_COLUMNS = list(
    dict.fromkeys(
        [
            "ANYO",
            "zone",
            "ZONA",
            "ZONA_AGRUPADA",
            "COD_PROVINCIA",
            "COD_MUNICIPIO",
            "CARRETERA",
            "TITULARIDAD_VIA",
            "n_deaths",
            *dgt_coding.PLACEHOLDER_FIELDS,
            "TOTAL_MU24H",
            "TOTAL_MU30DF",
        ]
    )
)


def interurban_network_coverage() -> pd.DataFrame:
    """How many interurban deaths are on roads the measured kilometres leave out, by year.

    Table 1.2.14 counts vehicle-km on the roads of the State, the regions and the provincial
    councils; the yearbook's interurban deaths also include roads run by municipalities and other
    bodies. The microdata (2016 onwards) record the road's owner (``TITULARIDAD_VIA``) and name, so
    the share of interurban deaths outside the counted networks can be measured year by year, with
    the rule of the road-type comparison (:func:`dgt_coding.on_measured_network`): the owner code,
    and in the four Catalan provinces, whose records code the owner by the outcome, and the three
    Basque provinces, whose records code the same road's owner differently from year to year, also
    the road's name. ``deaths_counted_network`` are the deaths inside the networks and
    ``deaths_outside`` the rest; ``deaths_named_in`` are the deaths the road's name puts inside
    although their owner code does not, ``deaths_named_in_basque`` the Basque ones among them (the
    rest are Catalan), and ``deaths_municipal`` and ``deaths_other_owner`` the deaths outside coded
    municipal (4) and other (5). ``deaths_placeholder`` are the deaths of the Catalan records whose
    circumstances are placeholders, most of them with no road named
    (:func:`dgt_coding.placeholder_records`): they are in neither group, and ``outside_share`` is
    ``deaths_outside`` over the deaths in the two groups. ``outside_share_rest`` is the same share
    without the Catalan and Basque provinces
    (``deaths_rest``, ``deaths_outside_rest``), whose owner codes change with the outcome or the
    year and are read by the road's name: there the owner code alone decides. Interurban is as the
    road-type comparison reads it (:func:`dgt_coding.read_as_interurban`): ``deaths_microdata``
    counts DGT's interurban zone, which ``deaths_series``, the yearbook's interurban count for the
    same year, checks, and ``deaths_read_interurban`` the deaths on Barcelona's rondes that the
    2025 records put in an urban zone and the rule reads as interurban, which the two groups count.
    """
    crashes = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=COVERAGE_COLUMNS)
    crashes = crashes[dgt_coding.read_as_interurban(crashes).to_numpy(dtype=bool)]
    dgt_zone = crashes.zone.eq("interurban").fillna(False).to_numpy(dtype=bool)
    owner = pd.to_numeric(crashes.TITULARIDAD_VIA, errors="coerce")
    deaths = crashes.n_deaths.astype(int)
    read = ~dgt_coding.placeholder_records(crashes).to_numpy(dtype=bool)
    inside = dgt_coding.on_measured_network(crashes).to_numpy(dtype=bool)
    by_owner = owner.isin(dgt_coding.NETWORK_OWNERS).fillna(False).to_numpy(dtype=bool)
    municipal = owner.eq(dgt_coding.MUNICIPAL_OWNER).fillna(False).to_numpy(dtype=bool)
    other = owner.eq(dgt_coding.OTHER_OWNER).fillna(False).to_numpy(dtype=bool)
    basque = dgt_coding.basque(crashes).to_numpy(dtype=bool)
    rest = ~(dgt_coding.catalan(crashes).to_numpy(dtype=bool) | basque)
    year = crashes.ANYO

    def total(mask: np.ndarray | None = None) -> pd.Series:
        kept = deaths if mask is None else deaths.where(mask, 0)
        return kept.groupby(year).sum()

    by_year = pd.DataFrame(
        {
            "deaths_microdata": total(dgt_zone),
            "deaths_read_interurban": total(~dgt_zone),
            "deaths_placeholder": total(~read),
            "deaths_counted_network": total(read & inside),
            "deaths_named_in": total(read & inside & ~by_owner),
            "deaths_named_in_basque": total(read & inside & ~by_owner & basque),
            "deaths_municipal": total(read & ~inside & municipal),
            "deaths_other_owner": total(read & ~inside & other),
            "deaths_outside": total(read & ~inside),
            "deaths_rest": total(read & rest),
            "deaths_outside_rest": total(read & rest & ~inside),
        }
    )
    by_year.index = by_year.index.astype(int)
    by_year["outside_share"] = by_year.deaths_outside / (
        by_year.deaths_counted_network + by_year.deaths_outside
    )
    by_year["outside_share_rest"] = by_year.deaths_outside_rest / by_year.deaths_rest
    monthly = io_tables.read_table("series_monthly")
    series = (
        monthly[(monthly.metric == "deaths_30d") & (monthly.zone == "interurban")]
        .groupby("year")
        .value.sum()
    )
    series.index = series.index.astype(int)
    by_year["deaths_series"] = series.reindex(by_year.index)
    by_year.index.name = "year"
    return by_year.reset_index().astype(
        {
            "deaths_microdata": int,
            "deaths_read_interurban": int,
            "deaths_placeholder": int,
            "deaths_counted_network": int,
            "deaths_named_in": int,
            "deaths_named_in_basque": int,
            "deaths_municipal": int,
            "deaths_other_owner": int,
            "deaths_outside": int,
            "deaths_rest": int,
            "deaths_outside_rest": int,
        }
    )
