"""Speed, alcohol, distraction and other concurrent factors: what DGT's factor tables can support.

DGT's speed report (``io_reports``) publishes, for Spain without Cataluña and País Vasco and for
2014–2023, the injury crashes in which the police recorded each of five *concurrent factors*
(inappropriate speed, distraction, alcohol, drugs, illegal manoeuvres; the drug series is left
out, as every change in it is a break), and for speed alone the
deaths in those crashes by road type. The officers judge every factor but alcohol: DGT counts a
crash as an alcohol crash only where every driver was tested and at least one tested positive, so
that share moves with testing too (docs/data_sources.md gives DGT's definitions and where they
stand). Two uses follow, each with its own limit.

**Speed as a severity factor.** The deaths per 100 injury crashes in which speed was recorded are
set against the same ratio for the crashes in which it was not, within the same scope. The scope's
totals come from the report's own series and, by road type, from the crash microdata restricted to
the same provinces; the microdata reproduce the report's totals exactly (``validate``). Comparing
within road type matters because speed-related crashes concentrate on conventional interurban
roads, where every crash is more often fatal. The ratio is an association: a factor that is
recorded after the fact is more likely to be investigated, and so recorded, when someone has died,
which would inflate it; unrecorded speed in the comparison group would deflate it. Neither
direction can be measured from these tables, so the page reports the ratio as what it is. Two
checks bound what the ratio can be read as: ``speed_time_of_week`` compares crashes only within
the same day of the week and hour, and ``urban_zone_parts`` shows what the report's urban roads
hold.

**Other factors across years.** A factor's share of injury crashes can only be compared between
years that recorded it the same way. ``factor_consistency`` flags every year-to-year change in a
factor's share larger than ``BREAK_RATIO`` (a rise of more than 25 %, or a fall of more than 20 %,
in a single year) as a break in comparability, and treats a change it cannot test (fewer than
``MIN_CRASHES`` crashes in either year) as a break too. The threshold is a rule, not evidence about
the cause: the data do not establish whether a break is behavioural or recording-related, and a
shift that moves every series of a zone a little in the same year breaks none of them.
``comparable_windows`` lists the runs of years between breaks, within which a change in share is
compared; ``threshold_robustness`` gives the range of thresholds over which those runs stay the
same, and ``share_trends`` a trend within each run, with an interval that takes the run's years as
independent and the correlation of neighbouring years' residuals, which shows where they are not.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from dgt_stats import io_reports, rates, risk_trends
from dgt_stats.paths import DGT_PROCESSED_CRASHES

PROCESSED_CRASHES = DGT_PROCESSED_CRASHES

# Provinces outside the speed report's scope: Barcelona, Girona, Lleida, Tarragona (Cataluña) and
# Araba/Álava, Gipuzkoa, Bizkaia (País Vasco), by INE code.
EXCLUDED_PROVINCES = frozenset({8, 17, 25, 43, 1, 20, 48})
REPORT_ROAD_TYPES = {
    "Autopista": "motorway",
    "Autovía": "dual_carriageway",
    "Resto de vías interurbanas": "other_interurban",
    "Vías urbanas": "urban",
}
ROAD_TYPE_LABELS = {
    "motorway": "Motorways",
    "dual_carriageway": "Dual carriageways",
    "other_interurban": "Other interurban roads",
    "urban": "Urban streets",
    "interurban": "All interurban roads",
    "all": "All roads",
}
FACTOR_LABELS = {
    "Conducción distraída o desatenta": "Distraction or inattention",
    "Velocidad inadecuada": "Inappropriate speed",
    "Maniobras antirreglamentarias*": "Illegal manoeuvres",
    "Alcohol": "Alcohol",
}
# The drug series is not published: every year-to-year change in it breaks the rule below, so it
# supports no comparison.
OMITTED_FACTORS = ("Drogas",)
# The speed series stop at the definitive speed report's last year. DGT's annual reports for later
# years give final counts of the crashes with speed recorded, on all roads together, with the fatal
# crashes among them but not the deaths, and the share on interurban roads in whole per cent only:
# they extend neither the ratios nor the shares by kind of road. This is the year of DGT's
# provisional report on conventional roads (its "Informe rápido" on them, v10, Table 10), which
# lists the speed infraction of many of that year's deaths as pending confirmation. All are cited as
# context only (docs/data_sources.md). The factors page holds this year after the speed report's
# last and within the crash records (``site.factors._facts``), so a definitive report for it stops
# the build until the sentences are revisited.
PROVISIONAL_SPEED_YEAR = 2025
ZONE_LABELS = {"all": "All roads", "interurban": "Interurban roads", "urban": "Urban streets"}
# A single-year change in a factor's share beyond this ratio (either way) is a break in
# comparability, whatever its cause.
BREAK_RATIO = 1.25
# The stricter ratio the factors page tries on the interurban run of illegal manoeuvres, whose
# largest one-year rise sits just under the break rule.
STRICTER_BREAK_RATIO = 1.20
# Below this many crashes in either year the change is too noisy for the rule to apply.
MIN_CRASHES = 200
# The years a series must stay down before its fall is read as one (``turning_year``).
FALL_YEARS = 2
# The shortest run given a trend: over two years a line passes through both shares and leaves
# nothing to judge it by.
MIN_TREND_YEARS = 3
# A trend's interval takes the years of its run as independent. Above this lag-one correlation of
# the fit's residuals, neighbouring years are read as going together, and the pages give the trend's
# direction but no interval. A line fitted to n independent years, n from 3 to 10, leaves −2/n on
# average and more than this less than one time in twenty (tests/test_factors.py). Staying below it
# does not show that the years are independent: with three to five years no data can exceed it, and
# years with a true correlation of 0.5 stay below it about nine times in ten over eight years and
# three in four over ten. It was set with the correlations of the published trends in view.
MAX_RESIDUAL_LAG1 = 0.25
# The records' zone codes (ZONA) within DGT's urban zone, which the report's "vías urbanas", the
# site's urban streets, cover whole.
URBAN_PARTS = {
    2: "Stretches of interurban roads through towns",
    3: "Streets",
    4: "Urban motorways and autovías",
}
# The report's days of the week, in the records' order (DIA_SEMANA 1 is Monday, 7 Sunday).
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
WEEKEND_DAYS = frozenset({6, 7})
# Night, for the share of crashes at night: the hours from 22:00 to 05:59.
NIGHT_HOURS = frozenset({22, 23, 0, 1, 2, 3, 4, 5})


def report_road_type(zone: pd.Series, tipo_via: pd.Series) -> pd.Series:
    """The report's four road types from the microdata's zone and road-type code.

    Every crash needs a zone, and an interurban one a road type too: without them it would be
    counted with the other interurban roads."""
    code = pd.to_numeric(tipo_via, errors="coerce")
    urban = zone.isin(["urban"]).to_numpy(dtype=bool)
    placed = urban | (zone.isin(["interurban"]) & code.notna()).to_numpy(dtype=bool)
    if not placed.all():
        raise ValueError(f"{int((~placed).sum()):,} crashes have no known road type")
    code = code.fillna(0).to_numpy()
    interurban = np.where(
        np.isin(code, [1, 2]),
        "motorway",
        np.where(code == 3, "dual_carriageway", "other_interurban"),
    )
    return pd.Series(np.where(urban, "urban", interurban), index=zone.index, dtype="string")


def _scoped_crashes(columns: list[str]) -> pd.DataFrame:
    """The crash records of the report's provinces, with ``columns``."""
    crashes = pd.read_parquet(PROCESSED_CRASHES, columns=["COD_PROVINCIA", *columns])
    province = pd.to_numeric(crashes.COD_PROVINCIA, errors="coerce")
    if province.isna().any():
        raise ValueError(f"{int(province.isna().sum()):,} crashes have no province")
    return crashes[~province.isin(EXCLUDED_PROVINCES)].copy()


@cache
def scoped_microdata_totals() -> pd.DataFrame:
    """Injury crashes and 30-day deaths per year and report road type, in the report's scope."""
    crashes = _scoped_crashes(["ANYO", "zone", "TIPO_VIA", "n_deaths"])
    crashes["road_type"] = report_road_type(crashes.zone, crashes.TIPO_VIA)
    out = (
        crashes.groupby(["ANYO", "road_type"])
        .agg(crashes=("ANYO", "size"), deaths=("n_deaths", "sum"))
        .reset_index()
        .rename(columns={"ANYO": "year"})
    )
    return out.astype({"year": "int16", "road_type": "string"})


def _report() -> pd.DataFrame:
    return io_reports.read_report()


def report_totals() -> pd.DataFrame:
    """The report's own totals: injury crashes and deaths per year and zone (Tables 1, 3 and 5)."""
    report = _report()
    series = report[report.breakdown == "series"]
    names = {"Siniestros con víctimas": "crashes", "Personas fallecidas": "deaths"}
    series = series[series.category.isin(names)]
    out = series.assign(
        metric=series.category.map(names), year=series.column.astype(int)
    ).pivot_table(index=["year", "zone"], columns="metric", values="value", aggfunc="first")
    return out.reset_index().astype({"year": "int16", "zone": "string"})


def speed_crashes() -> pd.DataFrame:
    """Crashes and deaths with inappropriate speed recorded, per year and report road type."""
    report = _report()
    rows = report[(report.breakdown == "road_type") & report.metric.isin(["crashes", "deaths"])]
    rows = rows[rows.category.isin(REPORT_ROAD_TYPES)]
    out = rows.assign(
        road_type=rows.category.map(REPORT_ROAD_TYPES), year=rows.column.astype(int)
    ).pivot_table(index=["year", "road_type"], columns="metric", values="value", aggfunc="first")
    out = out.reset_index().rename(columns={"crashes": "speed_crashes", "deaths": "speed_deaths"})
    return out.astype({"year": "int16", "road_type": "string"})


def pooled_years() -> tuple[int, int]:
    """The first and last of the report's years that the crash records cover too, which are the
    years of every ratio by road type."""
    report, records = report_totals().year, scoped_microdata_totals().year
    return int(max(report.min(), records.min())), int(min(report.max(), records.max()))


def _severity_row(year, road_type, speed_c, speed_d, total_c, total_d, source) -> dict:
    other_c, other_d = total_c - speed_c, total_d - speed_d
    speed_rate, speed_low, speed_high = rates.rate(speed_d, speed_c, per=100)
    other_rate, other_low, other_high = rates.rate(other_d, other_c, per=100)
    ratio, low, high = rates.rate_ratio(speed_d, speed_c, other_d, other_c)
    return {
        "year": year,
        "road_type": road_type,
        "road_type_label": ROAD_TYPE_LABELS[road_type],
        "totals_source": source,
        "speed_crashes": speed_c,
        "speed_deaths": speed_d,
        "other_crashes": other_c,
        "other_deaths": other_d,
        "share_of_crashes": speed_c / total_c,
        "share_of_deaths": speed_d / total_d if total_d else np.nan,
        "speed_deaths_per_100": speed_rate,
        "speed_low": speed_low,
        "speed_high": speed_high,
        "other_deaths_per_100": other_rate,
        "other_low": other_low,
        "other_high": other_high,
        "rate_ratio": ratio,
        "ratio_low": low,
        "ratio_high": high,
    }


def speed_severity() -> pd.DataFrame:
    """Deaths per 100 injury crashes with and without recorded speed, by year and road type.

    Zone rows (all roads, all interurban, urban) use the report's own totals and cover its years,
    2014–2023; rows by interurban road type use the microdata totals of the same scope and cover
    the years both have, 2016–2023 (``pooled_years``).
    """
    first_pooled, last_pooled = pooled_years()
    speed = speed_crashes()
    totals = report_totals().set_index(["year", "zone"])
    micro = scoped_microdata_totals().set_index(["year", "road_type"])
    records = []
    for year, group in speed.groupby("year"):
        year = int(year)
        by_type = group.set_index("road_type")
        interurban = by_type.loc[["motorway", "dual_carriageway", "other_interurban"]].sum()
        zone_speed = {
            "all": by_type[["speed_crashes", "speed_deaths"]].sum(),
            "interurban": interurban,
            "urban": by_type.loc["urban"],
        }
        for zone, values in zone_speed.items():
            total = totals.loc[(year, zone)]
            records.append(
                _severity_row(
                    year,
                    zone,
                    float(values.speed_crashes),
                    float(values.speed_deaths),
                    float(total.crashes),
                    float(total.deaths),
                    "report",
                )
            )
        if not first_pooled <= year <= last_pooled:
            continue
        for road_type in ("motorway", "dual_carriageway", "other_interurban"):
            total = micro.loc[(year, road_type)]
            row = by_type.loc[road_type]
            records.append(
                _severity_row(
                    year,
                    road_type,
                    float(row.speed_crashes),
                    float(row.speed_deaths),
                    float(total.crashes),
                    float(total.deaths),
                    "microdata",
                )
            )
    return pd.DataFrame.from_records(records)


def _long_panel(detail: pd.DataFrame) -> pd.DataFrame:
    """One row per year, road type and speed status (1 recorded, 0 not): crashes and deaths."""
    long = pd.concat(
        [
            detail[["year", "road_type", "speed_crashes", "speed_deaths"]]
            .rename(columns={"speed_crashes": "crashes", "speed_deaths": "deaths"})
            .assign(speed=1),
            detail[["year", "road_type", "other_crashes", "other_deaths"]]
            .rename(columns={"other_crashes": "crashes", "other_deaths": "deaths"})
            .assign(speed=0),
        ],
        ignore_index=True,
    )
    return long.astype({"crashes": float, "deaths": float, "road_type": str})


def _poisson(formula: str, data: pd.DataFrame):
    """A Poisson model of deaths with the log of crashes as offset."""
    return smf.glm(
        formula, data=data, family=sm.families.Poisson(), offset=np.log(data.crashes)
    ).fit()


def speed_severity_pooled() -> pd.DataFrame:
    """The ratio pooled by road type over the years the report and the crash records share
    (``pooled_years``, 2016–2023), then adjusted for road type and year.

    The pooled rows sum those years. Their intervals allow for the deaths varying from year to
    year more than a Poisson count would: the log-normal Poisson interval is widened by the
    square root of the Pearson dispersion (floored at 1) of a Poisson model of that road type's
    deaths with speed and year as terms (``dispersion``). That dispersion is estimated from the
    same few years, on the model's ``df`` residual degrees of freedom, so the interval uses
    Student's t on those degrees of freedom instead of the normal quantile
    (``risk_trends.t_quantile``), as the seasons, the vehicle ratios and the long-run comparisons do.

    The adjusted row is the speed coefficient of a quasi-Poisson model of deaths with the number
    of crashes as exposure, and road type and year as factors, with Student's t on its residual
    degrees of freedom. It assumes one ratio for every road type, which the data reject.
    ``heterogeneity_lr`` is the Poisson likelihood-ratio statistic (the drop in deviance) for
    letting the ratio differ by road type, on ``heterogeneity_df`` degrees of freedom. Under
    quasi-likelihood it is scaled by the Pearson dispersion of the model in which the ratio may
    differ (``dispersion_by_road_type``, on ``heterogeneity_df_resid`` degrees of freedom):
    ``heterogeneity_f`` is that F statistic and ``heterogeneity_p`` its p-value. ``dispersion``
    on this row is the dispersion of the common-ratio model. The adjusted ratio is therefore a
    weighted summary of unequal road-type ratios, weighted towards the road types with most
    deaths; its interval holds for that weighting and is not a range for any one road type.
    """
    from scipy import stats

    table = speed_severity()
    detail = table[
        table.road_type.isin(["motorway", "dual_carriageway", "other_interurban", "urban"])
    ]
    first, last = pooled_years()
    detail = detail[detail.year.between(first, last)]
    long = _long_panel(detail)
    records = []
    for road_type, group in detail.groupby("road_type", sort=False):
        sums = group[["speed_crashes", "speed_deaths", "other_crashes", "other_deaths"]].sum()
        total_c = sums.speed_crashes + sums.other_crashes
        total_d = sums.speed_deaths + sums.other_deaths
        row = _severity_row(
            f"{first}-{last}",
            road_type,
            sums.speed_crashes,
            sums.speed_deaths,
            total_c,
            total_d,
            "pooled",
        )
        own = _poisson("deaths ~ speed + C(year)", long[long.road_type == road_type])
        dispersion = max(1.0, float(own.pearson_chi2 / own.df_resid))
        q = risk_trends.t_quantile(own.df_resid)
        se = np.sqrt(dispersion * (1 / sums.speed_deaths + 1 / sums.other_deaths))
        row["ratio_low"] = float(row["rate_ratio"] * np.exp(-q * se))
        row["ratio_high"] = float(row["rate_ratio"] * np.exp(q * se))
        row["dispersion"] = dispersion
        row["df"] = int(own.df_resid)
        records.append(row)
    common = _poisson("deaths ~ speed + C(road_type) + C(year)", long)
    varying = _poisson("deaths ~ speed * C(road_type) + C(year)", long)
    lr = float(common.deviance - varying.deviance)
    lr_df = int(common.df_resid - varying.df_resid)
    varying_dispersion = float(varying.pearson_chi2 / varying.df_resid)
    f_statistic = lr / lr_df / varying_dispersion
    result = smf.glm(
        "deaths ~ speed + C(road_type) + C(year)",
        data=long,
        family=sm.families.Poisson(),
        offset=np.log(long.crashes),
    ).fit(scale="X2")
    coefficient, se = float(result.params["speed"]), float(result.bse["speed"])
    q = risk_trends.t_quantile(result.df_resid)
    crude = records_crude(detail)
    records.append(
        {
            "year": f"{first}-{last}",
            "road_type": "adjusted",
            "road_type_label": "All roads, adjusted for road type and year",
            "totals_source": "model",
            "rate_ratio": float(np.exp(coefficient)),
            "ratio_low": float(np.exp(coefficient - q * se)),
            "ratio_high": float(np.exp(coefficient + q * se)),
            "crude_ratio": crude,
            "dispersion": float(result.scale),
            "df": int(result.df_resid),
            "heterogeneity_lr": lr,
            "heterogeneity_df": lr_df,
            "heterogeneity_f": f_statistic,
            "heterogeneity_df_resid": int(varying.df_resid),
            "heterogeneity_p": float(stats.f.sf(f_statistic, lr_df, varying.df_resid)),
            "dispersion_by_road_type": varying_dispersion,
        }
    )
    return pd.DataFrame.from_records(records)


def records_crude(detail: pd.DataFrame) -> float:
    """The unadjusted ratio over all four road types and the same years, for comparison with the
    model."""
    sums = detail[["speed_crashes", "speed_deaths", "other_crashes", "other_deaths"]].sum()
    return float(
        (sums.speed_deaths / sums.speed_crashes) / (sums.other_deaths / sums.other_crashes)
    )


def mantel_haenszel_rate_ratio(
    events_1: pd.Series, exposure_1: pd.Series, events_0: pd.Series, exposure_0: pd.Series
) -> float:
    """The Mantel-Haenszel rate ratio of group 1 to group 0 over strata: each stratum's events
    weighted by the other group's share of its exposure, so that groups are compared only within
    the same stratum."""
    total = exposure_1 + exposure_0
    return float((events_1 * exposure_0 / total).sum() / (events_0 * exposure_1 / total).sum())


def time_of_week_cells() -> pd.DataFrame:
    """Crashes and deaths with speed recorded, and all crashes and deaths, by zone, day of the
    week and hour, over the report's years together.

    The report gives crashes and deaths with speed recorded by day and hour only for its years
    together (Tables 54–55 for urban roads, 58–59 for interurban ones), and no count of all
    crashes in the same cells. The crash records hold those counts from 2016, so each zone's cells
    in the report's years from 2016 and in its provinces are scaled to the report's own totals for
    the zone over all its years: the day-and-hour mix of the years with records stands in for the
    years before them. ``weekday`` follows the records, 1 for Monday to 7 for Sunday.
    """
    report = _report()
    rows = report[
        (report.breakdown == "day_hour")
        & report.zone.isin(["urban", "interurban"])
        & report.metric.isin(["crashes", "deaths"])
        & (report.category != "Total")
        & (report.column != "Total")
    ]
    rows = rows.assign(
        hour=rows.category.str[:2].astype(int),
        weekday=rows.column.map({day: number for number, day in enumerate(WEEKDAYS, start=1)}),
    )
    if rows.weekday.isna().any():
        raise ValueError("speed report: unexpected day labels in the day-and-hour tables")
    speed = rows.pivot_table(
        index=["zone", "weekday", "hour"], columns="metric", values="value", aggfunc="first"
    ).rename(columns={"crashes": "speed_crashes", "deaths": "speed_deaths"})
    totals = report_totals()
    first_year, last_year = int(totals.year.min()), int(totals.year.max())
    totals = totals[totals.zone.isin(["urban", "interurban"])].groupby("zone")
    totals = totals[["crashes", "deaths"]].sum()
    records = _scoped_crashes(["ANYO", "zone", "DIA_SEMANA", "HORA", "n_deaths"])
    records = records[records.ANYO.between(first_year, last_year)]
    # A crash without its cell would be left out of the mix without a word.
    if records[["zone", "DIA_SEMANA", "HORA"]].isna().any().any():
        raise ValueError("crash records without a zone, a day of the week or an hour")
    micro = (
        records.groupby(["zone", "DIA_SEMANA", "HORA"])
        .agg(crashes=("ANYO", "size"), deaths=("n_deaths", "sum"))
        .reset_index()
        .rename(columns={"DIA_SEMANA": "weekday", "HORA": "hour"})
        .astype({"zone": str, "weekday": int, "hour": int, "crashes": float, "deaths": float})
        .set_index(["zone", "weekday", "hour"])
    )
    if not micro.index.isin(speed.index).all():
        raise ValueError("crash records in a day-and-hour cell the speed report does not give")
    out = speed.join(micro, how="left").fillna({"crashes": 0.0, "deaths": 0.0}).reset_index()
    by_zone = micro.groupby(level="zone")[["crashes", "deaths"]].sum()
    out["all_crashes"] = out.crashes * out.zone.map(totals.crashes / by_zone.crashes)
    out["all_deaths"] = out.deaths * out.zone.map(totals.deaths / by_zone.deaths)
    out["other_crashes"] = out.all_crashes - out.speed_crashes
    out["other_deaths"] = out.all_deaths - out.speed_deaths
    if (out[["other_crashes", "other_deaths"]] < 0).any().any():
        raise ValueError("a day-and-hour cell has more speed crashes or deaths than in all")
    out = out.drop(columns=["crashes", "deaths"])
    return out.assign(years=f"{first_year}-{last_year}", mix_from=int(records.ANYO.min()))


def speed_time_of_week() -> pd.DataFrame:
    """The ratio by zone over the report's years, crude and compared within the same day and
    hour.

    ``crude_ratio`` is deaths per crash with speed recorded against other crashes, from the zone's
    totals; ``adjusted_ratio`` is the Mantel-Haenszel rate ratio over the day-and-hour cells of
    ``time_of_week_cells``, which compares crashes with speed recorded only with other crashes at
    the same hour of the same day of the week. ``night_share_*`` and ``weekend_share_*`` are the
    shares of each group's crashes between 22:00 and 05:59 and on Saturdays and Sundays. The
    comparison removes what the day and hour carry, and nothing else: speed is still not separated
    from the other circumstances that go with it.
    """
    cells = time_of_week_cells()
    records = []
    for zone, group in cells.groupby("zone", sort=False):
        a, t1 = group.speed_deaths, group.speed_crashes
        b, t0 = group.other_deaths, group.other_crashes
        crude = float((a.sum() / t1.sum()) / (b.sum() / t0.sum()))
        adjusted = mantel_haenszel_rate_ratio(a, t1, b, t0)
        night = group.hour.isin(NIGHT_HOURS)
        weekend = group.weekday.isin(WEEKEND_DAYS)
        records.append(
            {
                "zone": zone,
                "zone_label": ZONE_LABELS[zone],
                "years": group.years.iloc[0],
                "mix_from": int(group.mix_from.iloc[0]),
                "cells": len(group),
                "speed_crashes": float(t1.sum()),
                "speed_deaths": float(a.sum()),
                "other_crashes": float(t0.sum()),
                "other_deaths": float(b.sum()),
                "crude_ratio": crude,
                "adjusted_ratio": adjusted,
                "change": adjusted / crude - 1,
                "night_share_speed": float(t1[night].sum() / t1.sum()),
                "night_share_other": float(t0[night].sum() / t0.sum()),
                "weekend_share_speed": float(t1[weekend].sum() / t1.sum()),
                "weekend_share_other": float(t0[weekend].sum() / t0.sum()),
            }
        )
    return pd.DataFrame.from_records(records)


def urban_zone_parts() -> pd.DataFrame:
    """What the report's urban roads hold: injury crashes and 30-day deaths by the records' zone
    code, in the report's provinces, over the years of the pooled ratios.

    The report's *vías urbanas*, the site's urban streets, are the records' whole urban zone:
    streets, stretches of interurban roads through towns (*travesías*), and urban motorways and
    autovías. The report gives no speed counts by these parts, so the urban ratio cannot be split
    between them.
    """
    first, last = pooled_years()
    crashes = _scoped_crashes(["ANYO", "zone", "ZONA", "n_deaths"])
    if crashes.zone.isna().any():
        raise ValueError(f"{int(crashes.zone.isna().sum()):,} crashes have no zone")
    urban = (crashes.zone == "urban").to_numpy(dtype=bool)
    crashes = crashes[urban & crashes.ANYO.between(first, last).to_numpy(dtype=bool)]
    code = pd.to_numeric(crashes.ZONA, errors="coerce")
    if not code.isin(list(URBAN_PARTS)).all():
        raise ValueError(
            f"urban zone: unexpected zone codes {sorted(set(code) - set(URBAN_PARTS))}"
        )
    out = (
        crashes.assign(code=code.astype(int))
        .groupby("code")
        .agg(crashes=("ANYO", "size"), deaths=("n_deaths", "sum"))
        .reset_index()
        .astype({"crashes": float, "deaths": float})
    )
    out.insert(1, "part", out.code.map(URBAN_PARTS))
    out["deaths_per_100"] = 100 * out.deaths / out.crashes
    out["share_of_crashes"] = out.crashes / out.crashes.sum()
    out["share_of_deaths"] = out.deaths / out.deaths.sum()
    return out.assign(years=f"{first}-{last}")


# --------------------------------------------------------------------------- other factors


def factor_shares() -> pd.DataFrame:
    """Injury crashes with each concurrent factor recorded, and their share, per year and zone."""
    report = _report()
    rows = report[(report.breakdown == "factors") & (report.metric == "crashes")]
    # In every zone the report's factors are those read and the one left out, which the pages
    # count: a label added or dropped stops the build.
    expected = {*FACTOR_LABELS, *OMITTED_FACTORS}
    found = {zone: set(labels) for zone, labels in rows.groupby("zone").category}
    if not found or any(labels != expected for labels in found.values()):
        raise ValueError(f"speed report: factor labels {found}, expected {sorted(expected)}")
    rows = rows[~rows.category.isin(OMITTED_FACTORS)]
    rows = rows.assign(year=rows.column.astype(int), factor=rows.category.map(FACTOR_LABELS))
    totals = report_totals().set_index(["year", "zone"]).crashes
    out = rows[["year", "zone", "factor", "value"]].rename(columns={"value": "crashes"})
    out["all_crashes"] = [totals.loc[(y, z)] for y, z in zip(out.year, out.zone)]
    out["share"] = out.crashes / out.all_crashes
    out["zone_label"] = out.zone.map(ZONE_LABELS)
    out = out.sort_values(["zone", "factor", "year"]).reset_index(drop=True)
    return out.astype({"year": "int16", "zone": "string", "factor": "string"})


def turning_year(share: pd.Series) -> int:
    """The year after which a series, indexed by year, falls and stays down: the first year after
    which every share is below every share up to it, with ``FALL_YEARS`` later years or more to
    show it. A series without such a year raises, because the pages describe one."""
    share = share.sort_index()
    for year in share.index[:-FALL_YEARS]:
        if share.loc[year + 1 :].max() < share.loc[:year].min():
            return int(year)
    raise ValueError(f"no year after which every share is lower: {share.to_dict()}")


def factor_consistency(
    break_ratio: float = BREAK_RATIO,
    min_crashes: int = MIN_CRASHES,
    shares: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Every year-to-year change in each factor's share, and whether it is a break in comparability.

    ``shares`` is ``factor_shares()`` unless given (the site passes the committed table).
    """
    shares = factor_shares() if shares is None else shares
    records = []
    for (zone, factor), group in shares.groupby(["zone", "factor"], sort=False):
        group = group.sort_values("year")
        previous = None
        for row in group.itertuples(index=False):
            if previous is not None:
                ratio = row.share / previous.share if previous.share else np.nan
                small = min(row.crashes, previous.crashes) < min_crashes
                jump = bool(ratio > break_ratio or ratio < 1 / break_ratio)
                # A change that cannot be tested is not shown to be comparable either.
                is_break = small or jump
                records.append(
                    {
                        "zone": zone,
                        "zone_label": ZONE_LABELS[zone],
                        "factor": factor,
                        "from_year": int(previous.year),
                        "to_year": int(row.year),
                        "share_from": previous.share,
                        "share_to": row.share,
                        "share_ratio": ratio,
                        "too_few": small,
                        "jump": jump and not small,
                        "is_break": is_break,
                    }
                )
            previous = row
    return pd.DataFrame.from_records(records)


def comparable_windows(
    break_ratio: float = BREAK_RATIO,
    min_crashes: int = MIN_CRASHES,
    shares: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Runs of consecutive years with no break in comparability, per factor and zone.

    A single-year run whose count is below ``min_crashes`` is marked ``too_few``: it is too small
    to test against its neighbours and is not compared with anything.
    """
    shares = (factor_shares() if shares is None else shares).set_index(["zone", "factor", "year"])
    changes = factor_consistency(break_ratio, min_crashes, shares=shares.reset_index())
    records = []
    for (zone, factor), group in changes.groupby(["zone", "factor"], sort=False):
        group = group.sort_values("to_year")
        start = int(group.from_year.iloc[0])
        breaks = [int(row.to_year) for row in group.itertuples() if row.is_break]
        edges = [start, *breaks, int(group.to_year.iloc[-1]) + 1]
        for first, next_start in zip(edges, edges[1:]):
            last = next_start - 1
            years = range(first, last + 1)
            counts = [float(shares.loc[(zone, factor, y), "crashes"]) for y in years]
            first_share = float(shares.loc[(zone, factor, first), "share"])
            last_share = float(shares.loc[(zone, factor, last), "share"])
            records.append(
                {
                    "zone": zone,
                    "zone_label": ZONE_LABELS[zone],
                    "factor": factor,
                    "first_year": first,
                    "last_year": last,
                    "n_years": last - first + 1,
                    "too_few": min(counts) < min_crashes,
                    "share_first": first_share,
                    "share_last": last_share,
                    "change_in_share": last_share / first_share - 1 if first_share else np.nan,
                }
            )
    return pd.DataFrame.from_records(records)


def factor_shares_segmented(
    break_ratio: float = BREAK_RATIO, min_crashes: int = MIN_CRASHES
) -> pd.DataFrame:
    """``factor_shares`` with the comparable window each year belongs to (``segment``, from 0)."""
    shares = factor_shares()
    windows = comparable_windows(break_ratio, min_crashes)
    segments = []
    for row in shares.itertuples(index=False):
        match = windows[
            (windows.zone == row.zone)
            & (windows.factor == row.factor)
            & (windows.first_year <= row.year)
            & (windows.last_year >= row.year)
        ]
        segments.append(int(match.index[0]) if len(match) else -1)
    out = shares.assign(segment=segments)
    out["segment"] = out.groupby(["zone", "factor"]).segment.rank(method="dense").astype(int) - 1
    return out


def threshold_robustness(shares: pd.DataFrame | None = None) -> dict[str, object]:
    """How far the break rule's two thresholds can move before a run by kind of road changes.

    A run changes only when a threshold crosses one of the year-to-year changes or one of the
    yearly counts, so the range is read from them; a fall to 1/r counts as a change of r. Every
    run on interurban roads and on urban streets is the same for any break ratio from
    ``ratio_low`` (the largest change that is not a break, ``low``) up to but not including
    ``ratio_high`` (the smallest change that is one, ``high``), and for any minimum count from 1
    to ``min_crashes_high`` (the smallest yearly count, ``smallest``). ``low`` and ``high`` are
    rows of ``factor_consistency``; ``smallest`` is a row of ``shares``.
    """
    shares = factor_shares() if shares is None else shares
    changes = factor_consistency(shares=shares)
    by_road = changes[changes.zone != "all"]
    if by_road.too_few.any():
        raise ValueError("a series by kind of road has a year too small to test")
    size = np.maximum(by_road.share_ratio, 1 / by_road.share_ratio)
    steady, jumps = size[~by_road.jump], size[by_road.jump]
    counts = shares[shares.zone != "all"]
    smallest = counts.loc[counts.crashes.idxmin()]
    return {
        "ratio_low": float(steady.max()),
        "low": by_road.loc[steady.idxmax()],
        "ratio_high": float(jumps.min()) if len(jumps) else float("inf"),
        "high": by_road.loc[jumps.idxmin()] if len(jumps) else None,
        "min_crashes_high": int(smallest.crashes),
        "smallest": smallest,
    }


def share_trends(shares: pd.DataFrame | None = None) -> pd.DataFrame:
    """A log-linear trend in each factor's share within each comparable run of three years or
    more.

    A quasi-Poisson model of the crashes with the factor recorded, on year, with the log of all
    injury crashes as offset, so that its slope is a steady change in share. The Pearson
    dispersion (``pearson_dispersion``) is the variance of the shares around that trend over the
    variance chance alone would give; the interval uses it floored at 1 (``dispersion``)
    with Student's t on the run's residual degrees of freedom (``df``), because it is estimated
    from the same few years. ``trend_change`` is the fitted change in share from the run's first
    year to its last, with its 95% interval (``trend_low``, ``trend_high``); ``change_in_share``
    is the change between those two years alone, for comparison.

    The interval takes the years as independent. A share that moves in a step, or that drifts,
    leaves neighbouring years on the same side of the line, and the interval is then too narrow.
    ``residual_lag1``, the lag-one autocorrelation of the fit's Pearson residuals, shows it as far
    as so few years can; above ``MAX_RESIDUAL_LAG1`` the pages read no interval.
    """
    shares = factor_shares() if shares is None else shares
    windows = comparable_windows(shares=shares)
    table = shares.set_index(["zone", "factor", "year"]).sort_index()
    records = []
    for run in windows.itertuples(index=False):
        if run.n_years < MIN_TREND_YEARS or run.too_few:
            continue
        years = np.arange(run.first_year, run.last_year + 1)
        rows = table.loc[[(run.zone, run.factor, year) for year in years]]
        model = sm.GLM(
            rows.crashes.to_numpy(dtype=float),
            sm.add_constant((years - years[0]).astype(float)),
            family=sm.families.Poisson(),
            offset=np.log(rows.all_crashes.to_numpy(dtype=float)),
        )
        fit = model.fit(scale="X2")
        pearson = float(fit.scale)
        if pearson < 1.0:
            fit = model.fit(scale=1.0)
        slope, se = float(fit.params[1]), float(fit.bse[1])
        q = risk_trends.t_quantile(fit.df_resid)
        span = float(years[-1] - years[0])
        records.append(
            {
                "zone": run.zone,
                "zone_label": run.zone_label,
                "factor": run.factor,
                "first_year": int(run.first_year),
                "last_year": int(run.last_year),
                "n_years": int(run.n_years),
                "change_in_share": float(run.change_in_share),
                "trend_change": float(np.expm1(slope * span)),
                "trend_low": float(np.expm1((slope - q * se) * span)),
                "trend_high": float(np.expm1((slope + q * se) * span)),
                "pearson_dispersion": pearson,
                "dispersion": max(pearson, 1.0),
                "df": int(fit.df_resid),
                "residual_lag1": float(sm.tsa.acf(fit.resid_pearson, nlags=1, fft=False)[1]),
            }
        )
    return pd.DataFrame.from_records(records)
