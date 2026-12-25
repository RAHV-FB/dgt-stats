"""Seasonality and mobility: deaths by month, beside monthly traffic series.

Road deaths in Spain peak in July and August, and in April 2020, under the lockdown, they were about
two thirds below the same month of 2017–2019. This module sets each month's deaths beside the
monthly series that measure or stand in for traffic.

There is no monthly count of vehicle-kilometres on all Spanish roads. Three monthly series are
read, and only one of them is used as a denominator:

* **road fuel** (CORES automotive petrol plus diesel sold): every road and every vehicle, so it
  is the one exposure whose scope matches deaths on all roads. It is fuel sold, not kilometres
  driven: it mixes freight with private travel, and monthly sales move with when fuel is bought
  around price and tax changes. Deaths per tonne of road fuel are therefore a proxy rate and are
  labelled as one.
* **petrol** sold alone: it leaves out every diesel vehicle, so it is not the exposure of all-road
  deaths. It is kept as a traffic index shown beside deaths, never as a denominator or offset.
* **toll-motorway intensity** (average daily vehicles per kilometre of the state toll network):
  measured traffic, but on a small part of the network, so it is not the exposure of all-road
  deaths either and is kept, like petrol, only as a traffic index. Intensity rather than
  vehicle-kilometres is read because the network shrank as concessions expired, which makes
  vehicle-kilometres fall for reasons that have nothing to do with traffic.

Petrol and toll intensity appear in the seasonal profile only. The lockdown comparison divides
deaths by road fuel alone, because petrol and toll traffic were both above their baseline before
March 2020 and the toll network shrank; the changes in petrol and diesel sold are kept beside it
only to describe the mix of the fuel sold, since diesel carries most freight.

The seasonal profile is computed from every year from 2014 to the last of the yearbook series,
leaving out the two pandemic years, 2020 and 2021; each month's value is divided by the mean month
of its own year, so the trend does not leak into the season. A pooled year must hold all twelve
months of every series read, so a year that a traffic series does not yet cover in full stops the
analysis instead of entering it as part of a year. ``deaths_per_road_fuel_tonnes`` in the profile
is the deaths index divided by the road-fuel index: 100 means that month's deaths are what its
share of the year's fuel sales would predict.
"""

from __future__ import annotations

import calendar
from functools import cache

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

from dgt_stats import io_tables, io_traffic
from dgt_stats.paths import SERIES_YEAR
from dgt_stats.risk_trends import DEATHS_30D_COUNTED_FROM, t_quantile

# The years the seasonal profile pools: from 2014 to the last of the series, without the pandemic.
PROFILE_FIRST_YEAR = 2014
PANDEMIC_YEARS = (2020, 2021)
PROFILE_YEARS = tuple(
    year for year in range(PROFILE_FIRST_YEAR, SERIES_YEAR + 1) if year not in PANDEMIC_YEARS
)
LOCKDOWN_YEAR = 2020
LOCKDOWN_BASELINE = (2017, 2018, 2019)
# April 2020, the one full month under the strictest restrictions.
LOCKDOWN_MONTH = 4
# The year of Spain's general fuel discount, which ran from April to December: road fuel sold per
# day fell more from December 2022 to January 2023, after it ended, than in any ordinary year, so
# monthly sales moved with when fuel was bought. Sales also rose more from March to April 2022, when
# it began, but a hauliers' strike in the second half of March 2022 held March down as well, so that
# step alone does not show it.
FUEL_DISCOUNT_YEAR = 2022

# The monthly traffic series read beside deaths.
TRAFFIC_SERIES = {
    "road_fuel_tonnes": "Road fuel sold (petrol + diesel)",
    "petrol_tonnes": "Petrol sold only",
    "toll_intensity": "Toll-motorway traffic per km",
}
# The one series whose scope matches deaths on all roads, and so the only one used as exposure.
EXPOSURES = {"road_fuel_tonnes": TRAFFIC_SERIES["road_fuel_tonnes"]}
# The two fuels whose 2020 changes are shown beside road fuel to describe its mix; neither divides
# deaths.
FUEL_MIX = {"petrol_tonnes": "Petrol sold", "diesel_tonnes": "Diesel sold"}
OUTCOMES = {
    "deaths_all": "Deaths, all roads",
    "deaths_interurban": "Deaths, interurban roads",
    "deaths_urban": "Deaths, urban streets",
}
MONTH_NAMES = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


@cache
def monthly_panel() -> pd.DataFrame:
    """Monthly 30-day deaths by zone with the three traffic series and diesel sold, one row a month.

    Deaths come from the yearbook series (1993 onwards); fuel from January 1996; toll traffic from
    January 1990. Months where any series is missing keep NA in that column.
    """
    monthly = io_tables.read_table("series_monthly")
    deaths = monthly[monthly.metric == "deaths_30d"].pivot_table(
        index=["year", "month"], columns="zone", values="value", aggfunc="first"
    )
    deaths.columns = [f"deaths_{zone}" for zone in deaths.columns]
    deaths = deaths.reset_index()
    fuel = io_traffic.read_cores_fuel()[
        ["year", "month", "road_fuel_tonnes", "petrol_tonnes", "diesel_tonnes"]
    ]
    toll = io_traffic.read_toll_traffic()[["year", "month", "imd"]]
    toll = toll.rename(columns={"imd": "toll_intensity"})
    out = deaths.merge(fuel, on=["year", "month"], how="left").merge(
        toll, on=["year", "month"], how="left"
    )
    out = out.astype({"year": "int16", "month": "int8"})
    return out.sort_values(["year", "month"]).reset_index(drop=True)


def _days(year: int, month: int) -> int:
    """The days in a calendar month."""
    return calendar.monthrange(int(year), int(month))[1]


def _pooled(years: tuple[int, ...], columns: list[str]) -> pd.DataFrame:
    """The months of ``years`` in :func:`monthly_panel`, each year with all twelve months of every
    one of ``columns``. ``PROFILE_YEARS`` runs to the year of the series' edition, so a year that
    the deaths or a traffic series does not cover in full raises an error rather than being
    pooled as part of a year."""
    panel = monthly_panel()
    panel = panel[panel.year.isin(years)].copy()
    months = panel.groupby("year")[columns].count().reindex(sorted(set(years)), fill_value=0)
    short = months[(months < 12).any(axis=1)]
    if len(short):
        detail = "; ".join(
            f"{int(year)}: " + ", ".join(f"{column} {int(n)}" for column, n in row.items())
            for year, row in short.iterrows()
        )
        raise ValueError(f"pooled years without twelve months of every series: {detail}")
    return panel


def seasonal_profile(years: tuple[int, ...] = PROFILE_YEARS) -> pd.DataFrame:
    """Mean month index (the average month of each year = 100) for deaths and traffic.

    One row per month: the deaths indices, the three traffic indices, and for each exposure in
    ``EXPOSURES`` the deaths index divided by its index (``deaths_per_<exposure>``).
    """
    series = [*OUTCOMES, *TRAFFIC_SERIES]
    panel = _pooled(years, series)
    for column in series:
        panel[column] = panel[column] / panel.groupby("year")[column].transform("mean") * 100
    profile = panel.groupby("month")[series].mean()
    records = []
    for month, row in profile.iterrows():
        record = {"month": int(month), "month_label": MONTH_NAMES[int(month) - 1]}
        for column in series:
            record[column] = float(row[column])
        for exposure in EXPOSURES:
            record[f"deaths_per_{exposure}"] = float(row["deaths_all"] / row[exposure] * 100)
        records.append(record)
    return pd.DataFrame.from_records(records)


def month_effects(years: tuple[int, ...] = PROFILE_YEARS) -> pd.DataFrame:
    """Month effects on deaths from quasi-Poisson models with year effects, per day and per fuel.

    ``deaths ~ year + month`` with ``log(days in the month)`` as an offset gives the raw seasonality
    of deaths per day, so that February is not short by its length; ``log(road fuel)`` as the
    offset instead gives the seasonality of deaths *per tonne of road fuel sold*, the only exposure
    in ``EXPOSURES`` (fuel sold is a monthly total, so it carries the month's length). Effects are
    rate ratios against the average month (sum-to-zero contrasts), with 95 % intervals on the
    overdispersed scale. The model estimates that scale (``dispersion``) from its residuals, so the
    intervals and p-values use Student's t on its residual degrees of freedom (``df_resid``). A
    month whose interval straddles 1 under an exposure is not distinguishable from an ordinary
    month once that exposure is allowed for.

    Each interval is for its month taken alone. ``p_value`` is the two-sided p-value of the month's
    difference from the average month, and ``p_holm`` is it adjusted by Holm's method for the
    twelve months compared under the same exposure.
    ``first_year``, ``last_year``, ``n_years`` and ``years`` describe the pooled years.
    """
    panel = _pooled(years, ["deaths_all", *EXPOSURES])
    variants = {"none": None, **{key: key for key in EXPOSURES}}
    labels = {"none": "Deaths per day", **EXPOSURES}
    records = []
    for key, exposure in variants.items():
        if exposure is None:
            days = [_days(y, m) for y, m in zip(panel.year, panel.month)]
            offset = np.log(np.asarray(days, dtype=float))
        else:
            offset = np.log(panel[exposure].astype(float))
        kwargs = {"offset": offset}
        result = smf.glm(
            "deaths_all ~ C(year) + C(month, Sum)",
            data=panel,
            family=sm.families.Poisson(),
            **kwargs,
        ).fit(scale="X2")
        names = [name for name in result.params.index if name.startswith("C(month, Sum)")]
        params = result.params[names].to_numpy()
        cov = result.cov_params().loc[names, names].to_numpy()
        # The twelfth month is minus the sum of the other eleven.
        weights = np.vstack([np.eye(11), -np.ones((1, 11))])
        effects = weights @ params
        ses = np.sqrt(np.einsum("ij,jk,ik->i", weights, cov, weights))
        quantile = t_quantile(result.df_resid)
        p_values = 2 * stats.t.sf(np.abs(effects / ses), result.df_resid)
        p_holm = multipletests(p_values, method="holm")[1]
        for month in range(12):
            records.append(
                {
                    "exposure": key,
                    "exposure_label": labels[key],
                    "month": month + 1,
                    "month_label": MONTH_NAMES[month],
                    "rate_ratio": float(np.exp(effects[month])),
                    "low": float(np.exp(effects[month] - quantile * ses[month])),
                    "high": float(np.exp(effects[month] + quantile * ses[month])),
                    "p_value": float(p_values[month]),
                    "p_holm": float(p_holm[month]),
                    "dispersion": float(result.scale),
                    "df_resid": int(result.df_resid),
                    "first_year": int(min(years)),
                    "last_year": int(max(years)),
                    "n_years": len(set(years)),
                    "years": " ".join(str(year) for year in sorted(set(years))),
                }
            )
    return pd.DataFrame.from_records(records)


def month_effect_windows(exposure: str = "road_fuel_tonnes") -> pd.DataFrame:
    """Month effects per tonne of road fuel in the published years and in other sets of years.

    ``window`` is ``published`` for ``PROFILE_YEARS``; ``without_<year>`` for those years with one
    of them left out, in turn (``left_out_year``); and ``from_2011`` for every year from 2011, the
    first whose 30-day deaths DGT counted rather than estimated, to the last profile year, still
    without the pandemic years. The other columns are those of :func:`month_effects` for
    ``exposure``: how far the pattern rests on the choice of years.
    """
    span = range(min(PROFILE_YEARS), max(PROFILE_YEARS) + 1)
    pandemic = set(span) - set(PROFILE_YEARS)
    windows: list[tuple[str, tuple[int, ...], int | None]] = [("published", PROFILE_YEARS, None)]
    windows += [
        (f"without_{year}", tuple(y for y in PROFILE_YEARS if y != year), year)
        for year in PROFILE_YEARS
    ]
    counted = tuple(
        year
        for year in range(DEATHS_30D_COUNTED_FROM, max(PROFILE_YEARS) + 1)
        if year not in pandemic
    )
    windows.append((f"from_{DEATHS_30D_COUNTED_FROM}", counted, None))
    frames = []
    for window, years, dropped in windows:
        effects = month_effects(years)
        effects = effects[effects.exposure == exposure].reset_index(drop=True)
        effects.insert(0, "window", window)
        effects.insert(1, "left_out_year", pd.array([dropped] * len(effects), dtype="Int64"))
        frames.append(effects)
    return pd.concat(frames, ignore_index=True)


def month_scatter(years: tuple[int, ...] = PROFILE_YEARS) -> pd.DataFrame:
    """The month model's ``dispersion`` and residual degrees of freedom (``df_resid``) under each
    exposure (``none``: deaths per day)."""
    return month_effects(years).groupby("exposure")[["dispersion", "df_resid"]].first()


def _change(name: str, ratio: float, variance: float, scatter: pd.Series) -> dict[str, float]:
    """A ratio as a proportional change, with its 95% interval from the ``variance`` its log would
    have at a dispersion of 1 and the ``scatter`` of the month model."""
    half = t_quantile(scatter.df_resid) * float(np.sqrt(scatter.dispersion * variance))
    return {
        name: ratio - 1,
        f"{name}_low": ratio * float(np.exp(-half)) - 1,
        f"{name}_high": ratio * float(np.exp(half)) - 1,
    }


def lockdown_months(
    year: int = LOCKDOWN_YEAR, baseline: tuple[int, ...] = LOCKDOWN_BASELINE
) -> pd.DataFrame:
    """Each month of 2020 against the same month of 2017–2019, per day: deaths and road fuel sold.

    Every series is divided by the days in its month before it is compared, so February 2020, which
    had 29 days, is set against Februaries of 28. ``deaths`` is the month's count and
    ``deaths_baseline`` the count it would have had at the mean daily rate of the baseline months,
    so ``deaths_change`` is ``deaths / deaths_baseline - 1``. ``road_fuel_tonnes_change`` is the
    change in road fuel sold per day and ``deaths_per_road_fuel_tonnes_change`` the change in deaths
    per tonne of it. ``petrol_tonnes_change`` and ``diesel_tonnes_change`` describe the mix of the
    fuel sold; neither divides deaths.

    The 95% intervals (``_low``, ``_high``) allow for chance in the death counts only. Each count is
    quasi-Poisson with the dispersion of the month model (per day for deaths, per tonne of road fuel
    for deaths per tonne) and Student's t on that model's residual degrees of freedom, as the month
    effects have, and fuel sold is taken as fixed. They do not allow for any change in the
    rate that ``year`` would have seen anyway; :func:`lockdown_baselines` shows how far the choice
    of baseline moves the comparison.
    """
    panel = monthly_panel()
    panel = panel.assign(days=[_days(y, m) for y, m in zip(panel.year, panel.month)])
    before = panel[panel.year.isin(baseline)]
    current = panel[panel.year == year].set_index("month")
    scatter = month_scatter()
    records = []
    for month in range(1, 13):
        now, base = current.loc[month], before[before.month == month]
        days = int(now.days)
        deaths = float(now.deaths_all)
        daily = base.deaths_all / base.days
        reference = float(daily.mean()) * days
        ratio = deaths / reference
        # The variance of the log ratio for a dispersion of 1: the month's count, and the mean of
        # the baseline months' daily rates.
        variance = 1 / deaths + float((base.deaths_all / base.days**2).sum()) / float(
            daily.sum() ** 2
        )
        record = {
            "month": month,
            "month_label": MONTH_NAMES[month - 1],
            "days": days,
            "deaths": deaths,
            "deaths_baseline": reference,
            **_change("deaths_change", ratio, variance, scatter.loc["none"]),
        }
        for key in (*EXPOSURES, *FUEL_MIX):
            per_day = float(now[key]) / days
            record[f"{key}_change"] = per_day / float((base[key] / base.days).mean()) - 1
        for key in EXPOSURES:
            per_unit = ratio / (1 + record[f"{key}_change"])
            record.update(_change(f"deaths_per_{key}_change", per_unit, variance, scatter.loc[key]))
        records.append(record)
    return pd.DataFrame.from_records(records)


def lockdown_baselines(month: int = LOCKDOWN_MONTH, year: int = LOCKDOWN_YEAR) -> pd.DataFrame:
    """One month of 2020 against every baseline of consecutive years that ends in 2019 and starts
    within the profile years, from 2019 alone to 2014–2019.

    ``published`` marks ``LOCKDOWN_BASELINE``, the baseline the page reads; the others show how much
    the comparison rests on it. The other columns are those of :func:`lockdown_months` for
    ``month``.
    """
    records = []
    for first in sorted((y for y in PROFILE_YEARS if y < year), reverse=True):
        baseline = tuple(range(first, year))
        row = lockdown_months(year, baseline).set_index("month").loc[month]
        records.append(
            {
                "baseline_first": first,
                "baseline_last": year - 1,
                "n_years": len(baseline),
                "published": baseline == tuple(LOCKDOWN_BASELINE),
                "month": month,
                **row.to_dict(),
            }
        )
    return pd.DataFrame.from_records(records)
