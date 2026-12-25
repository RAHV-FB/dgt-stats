"""Where the regional microdata meet the national layer: only at a shared aggregation level.

No crash in one source is matched to a crash in another. Catalonia's file has no identifier,
Barcelona's identifier exists only in Barcelona's tables, and the DGT microdata's identifier only
in the DGT file; date, place or casualty matching would be a guess and is forbidden by the data
contract. The comparisons below are legitimate because both sides share a real key (the fourth
reads DGT's records alone):

1. **Catalonia against the DGT microdata, by province and year.** Key: the four Catalan
   demarcations, which are the provinces with INE codes 08, 17, 25 and 43, and the calendar
   year (2016-2023, the years both cover). Unit before: one crash in each source. Unit after: one
   province-year with two counts side by side. The definitions are not shown to be equal (the
   Catalan file does not state its death window; DGT publishes deaths within 24 hours and within
   30 days), so the comparison reports both DGT windows and is a reconciliation, not a merge.
2. **Catalonia per resident, by province and year.** Key: province code and year; denominator:
   INE residents on 1 July of the year (``io_population``, table 56947). Unit after: province-year. This is
   a rate per resident of the province, not a risk per trip or kilometre; it says nothing about
   who travelled where.
3. **Road type, by year** (``road_type_by_year``). Key: the calendar year. The Catalan file's
   crashes by the road type it records, beside the same crashes in DGT's records (a death or
   serious injury within 24 hours, the four Catalan provinces) by DGT's road-type code. Each
   source keeps its own coding; the table shows that the file codes motorways and dual
   carriageways as such only in some years, while DGT's records code them in every year. From
   DGT's rows alone, ``road_type_ratios`` compares the fatal share on motorways and on dual
   carriageways with that on conventional roads over all those years.
4. **Late deaths** (``late_deaths``). DGT's records alone, for the four Catalan provinces and the
   years both sources cover: how many crashes with a death within 30 days had one within 24 hours,
   by zone and for pedestrians struck, and the fatal share of the crashes with a death or serious
   injury within 24 hours under each definition. It shows how far the Catalan file's 24-hour
   definition changes a comparison between zones; no Catalan crash is matched.
5. **Barcelona against DGT's records of the city, by month** (``barcelona_vs_dgt``). Key: the
   municipality (DGT's ``COD_MUNICIPIO`` 08019, INE's code for Barcelona; the Guàrdia Urbana's
   files hold the crashes it attended in the city) and the year and month of the crash. Unit
   before: one crash in each source. Unit after: one month with each source's counts side by side,
   each under its own definitions. The Guàrdia Urbana's crash table holds every crash it attended,
   with or without a victim, and counts at 24 hours: deaths within 24 hours, serious injuries (more
   than 24 hours in hospital, with the people who died later) and slight injuries, among them the
   people who refused medical care. DGT's records hold injury crashes and count their victims at
   24 hours and at 30 days. DGT's definition (Orden INT/2223/2014, annex II.B, 1.c) counts an
   injured person who was not in hospital for more than 24 hours only if the health services
   attended them; the totals cannot show whether DGT's records of the city leave out the people
   who refused care, whom the force counts as slightly injured. Close totals are not agreement of
   the records: with no shared identifier, the counts cannot show that the two files hold the same
   crashes, nor which crashes either leaves out.

Nothing else in the national layer meets Barcelona's files: INE's table is by province rather than
municipality. Nor does Catalonia's file, which ends in 2023.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from dgt_stats import dgt_coding, io_population, risk_trends, road_class
from dgt_stats.microdata import barcelona, catalonia, quality
from dgt_stats.microdata.descriptive import CATALAN_LABELS
from dgt_stats.paths import DGT_PROCESSED_CRASHES, TABLES_DIR

PROVINCES = catalonia.DEMARCATION_PROVINCE_CODE
CAT_SOURCE = "Servei Català de Trànsit"
DGT_SOURCE = "DGT"


def dgt_catalan_counts() -> pd.DataFrame:
    columns = [
        "ANYO",
        "COD_PROVINCIA",
        "TOTAL_MU24H",
        "TOTAL_HG24H",
        "TOTAL_MU30DF",
        "TOTAL_HG30DF",
    ]
    dgt = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=columns)
    dgt = dgt[pd.to_numeric(dgt.COD_PROVINCIA, errors="coerce").isin(PROVINCES.values())].copy()
    for column in columns[2:]:
        dgt[column] = pd.to_numeric(dgt[column], errors="coerce").fillna(0)
    dgt["province_code"] = pd.to_numeric(dgt.COD_PROVINCIA).astype(int)
    dgt["fatal_30d"] = dgt.TOTAL_MU30DF > 0
    dgt["fatal_or_serious_30d"] = (dgt.TOTAL_MU30DF + dgt.TOTAL_HG30DF) > 0
    dgt["fatal_24h"] = dgt.TOTAL_MU24H > 0
    dgt["fatal_or_serious_24h"] = (dgt.TOTAL_MU24H + dgt.TOTAL_HG24H) > 0
    return (
        dgt.groupby(["ANYO", "province_code"])[
            ["fatal_30d", "fatal_or_serious_30d", "fatal_24h", "fatal_or_serious_24h"]
        ]
        .sum()
        .astype(int)
        .add_prefix("dgt_crashes_")
        .reset_index()
        .rename(columns={"ANYO": "year"})
    )


def catalonia_vs_dgt() -> pd.DataFrame:
    cat = catalonia.read()
    counts = (
        cat.assign(repeated=quality.repeated_fatal(cat))
        .groupby(["year", "province_code", "demarcation"])
        .agg(
            cat_crashes_fatal_or_serious=("fatal", "size"),
            cat_crashes_fatal=("fatal", "sum"),
            cat_crashes_fatal_repeated=("repeated", "sum"),
        )
        .reset_index()
    )
    dgt = dgt_catalan_counts()
    years = sorted(set(counts.year) & set(dgt.year))
    merged = counts[counts.year.isin(years)].merge(
        dgt, on=["year", "province_code"], how="inner", validate="one_to_one"
    )
    merged["ratio_fatal_or_serious_30d"] = (
        merged.cat_crashes_fatal_or_serious / merged.dgt_crashes_fatal_or_serious_30d
    )
    merged["ratio_fatal_30d"] = merged.cat_crashes_fatal / merged.dgt_crashes_fatal_30d
    merged["ratio_fatal_24h"] = merged.cat_crashes_fatal / merged.dgt_crashes_fatal_24h
    return merged


# Annual rates divide by the mid-year population, as every national per-resident rate does.
RESIDENTS_REFERENCE = "1 July"


def catalonia_per_resident() -> pd.DataFrame:
    cat = catalonia.read()
    counts = (
        cat.groupby(["year", "province_code", "demarcation"])
        .agg(
            crashes_fatal_or_serious=("fatal", "size"),
            crashes_fatal=("fatal", "sum"),
            deaths=("n_deaths", "sum"),
        )
        .reset_index()
    )
    population = io_population.read_population()
    population = population[
        population.all_ages
        & population.sex.eq("total")
        & population.reference.eq(RESIDENTS_REFERENCE)
    ].copy()
    population["province_code"] = pd.to_numeric(population.province_code, errors="coerce")
    population = population[population.province_code.isin(PROVINCES.values())]
    population = population[["year", "province_code", "population"]].astype(
        {"year": int, "province_code": int}
    )
    out = counts.merge(population, on=["year", "province_code"], how="inner", validate="one_to_one")
    for column in ("crashes_fatal_or_serious", "crashes_fatal", "deaths"):
        out[f"{column}_per_100k_residents"] = out[column] / out.population * 1e5
    return out


# DGT's road-type codes grouped as the national analyses group them (``road_class``): toll and free
# motorways together, autovías, and conventional roads of one or two carriageways together with
# roads for motor vehicles (code 4, "vía para automóviles"), so that DGT's own recodings between
# those codes do not show. Code 9 is an urban street.
DGT_ROAD_TYPES = {
    "autopista": ("1-2", "motorway"),
    "autovia": ("3", "dual carriageway"),
    "conventional": ("4-6", "conventional road"),
}
DGT_STREET = ("9", "urban street")
DGT_OTHER = ("other codes", "other")


def road_type_by_year() -> pd.DataFrame:
    """Crashes and fatal crashes by year and road type, as the Catalan file records them and as
    DGT's records code the same crashes (a death or serious injury within 24 hours, the years both
    hold), with whether the year is one in which the file codes motorways and dual carriageways
    (``catalonia.road_type_years``)."""
    cat = catalonia.read()
    file_rows = (
        cat.groupby(["year", "D_TIPUS_VIA"])
        .fatal.agg(crashes="size", fatal_crashes="sum")
        .reset_index()
        .rename(columns={"D_TIPUS_VIA": "road_type"})
        .assign(source=CAT_SOURCE)
    )
    file_rows["label"] = file_rows.road_type.map(CATALAN_LABELS)
    dgt = pd.read_parquet(
        DGT_PROCESSED_CRASHES,
        columns=["ANYO", "COD_PROVINCIA", "TIPO_VIA", "TOTAL_MU24H", "TOTAL_HG24H"],
    )
    dgt = dgt[pd.to_numeric(dgt.COD_PROVINCIA, errors="coerce").isin(PROVINCES.values())]
    deaths = pd.to_numeric(dgt.TOTAL_MU24H, errors="coerce").fillna(0)
    serious = pd.to_numeric(dgt.TOTAL_HG24H, errors="coerce").fillna(0)
    dgt = dgt[(deaths + serious).gt(0).to_numpy()]
    code = pd.to_numeric(dgt.TIPO_VIA, errors="coerce")
    kind = road_class.kind_of_road(code).astype(object)
    street = code.eq(int(DGT_STREET[0]))
    severe = pd.DataFrame(
        {
            "year": pd.to_numeric(dgt.ANYO, errors="coerce").astype(int),
            "road_type": kind.map({k: v[0] for k, v in DGT_ROAD_TYPES.items()})
            .mask(street, DGT_STREET[0])
            .fillna(DGT_OTHER[0]),
            "label": kind.map({k: v[1] for k, v in DGT_ROAD_TYPES.items()})
            .mask(street, DGT_STREET[1])
            .fillna(DGT_OTHER[1]),
            "fatal": pd.to_numeric(dgt.TOTAL_MU24H, errors="coerce").fillna(0).gt(0),
        }
    )
    severe = severe[severe.year.isin(set(cat.year))]
    dgt_rows = (
        severe.groupby(["year", "road_type", "label"])
        .fatal.agg(crashes="size", fatal_crashes="sum")
        .reset_index()
        .assign(source=DGT_SOURCE)
    )
    out = pd.concat([file_rows, dgt_rows], ignore_index=True)
    out["file_codes_motorways"] = out.year.isin(catalonia.road_type_years(cat))
    columns = ["source", "year", "road_type", "label", "crashes", "fatal_crashes"]
    out = out[[*columns, "file_codes_motorways"]].astype({"crashes": int, "fatal_crashes": int})
    return out.sort_values(["source", "year", "road_type"], ignore_index=True)


# The road types whose fatal share is compared with that of conventional roads, and the two ways
# of counting the crashes DGT codes on none of its road groups: left out, or as on conventional
# roads.
COMPARED_ROADS = [DGT_ROAD_TYPES["autopista"][1], DGT_ROAD_TYPES["autovia"][1]]
CONVENTIONAL_ROAD = DGT_ROAD_TYPES["conventional"][1]
ROAD_REFERENCES = {
    CONVENTIONAL_ROAD: [CONVENTIONAL_ROAD],
    "conventional or other road": [CONVENTIONAL_ROAD, DGT_OTHER[1]],
}


def road_type_ratios(by_year: pd.DataFrame) -> pd.DataFrame:
    """The fatal shares on motorways and on dual carriageways against the share on conventional
    roads, as ratios, in DGT's rows of ``road_type_by_year``, over the years both sources hold.

    The shares pool several years, and they can move between years by more than chance. The
    intervals follow the study's rule for a ratio pooled over years
    (``factors.speed_severity_pooled``): the log-normal interval of a ratio of two Poisson counts,
    widened by the square root of the Pearson dispersion (floored at 1) of a Poisson model of fatal
    crashes with road type and year as terms and crashes as exposure, with Student's t on that
    model's residual degrees of freedom. The p-value is of the same test."""
    dgt = by_year[by_year.source == DGT_SOURCE].astype({"year": int})
    years = sorted(int(year) for year in dgt.year.unique())
    counts = ["crashes", "fatal_crashes"]
    rows = []
    for road_type in COMPARED_ROADS:
        for reference, labels in ROAD_REFERENCES.items():
            yearly = pd.concat(
                {
                    group: dgt[dgt.label.isin(kinds)].groupby("year")[counts].sum()
                    for group, kinds in ((1, [road_type]), (0, labels))
                },
                names=["group"],
            ).reset_index()
            if len(yearly) != 2 * len(years):
                raise ValueError(f"DGT's rows lack {road_type} or {reference} in some year")
            model = smf.glm(
                "fatal_crashes ~ group + C(year)",
                data=yearly,
                family=sm.families.Poisson(),
                offset=np.log(yearly.crashes),
            ).fit()
            dispersion = max(1.0, float(model.pearson_chi2 / model.df_resid))
            (n_ref, fatal_ref), (n, fatal) = yearly.groupby("group")[counts].sum().to_numpy()
            ratio = (fatal / n) / (fatal_ref / n_ref)
            error = np.sqrt(dispersion * (1 / fatal + 1 / fatal_ref))
            q = risk_trends.t_quantile(model.df_resid)
            rows.append(
                {
                    "road_type": road_type,
                    "reference": reference,
                    "years": f"{years[0]}-{years[-1]}",
                    "crashes": int(n),
                    "fatal_crashes": int(fatal),
                    "fatal_share": fatal / n,
                    "crashes_reference": int(n_ref),
                    "fatal_crashes_reference": int(fatal_ref),
                    "fatal_share_reference": fatal_ref / n_ref,
                    "ratio": ratio,
                    "ratio_low": ratio * np.exp(-q * error),
                    "ratio_high": ratio * np.exp(q * error),
                    "dispersion": dispersion,
                    "df": int(model.df_resid),
                    "p_value": 2 * float(stats.t.sf(abs(np.log(ratio)) / error, model.df_resid)),
                }
            )
    return pd.DataFrame(rows)


# DGT's zone codes (``ZONA``) and its code for a pedestrian struck (``TIPO_ACCIDENTE``).
DGT_ZONES = {
    1: "interurban road",
    2: "road through a town",
    3: "urban street",
    4: "urban motorway or dual carriageway",
}
DGT_PEDESTRIAN_STRUCK = 7


def late_deaths() -> pd.DataFrame:
    """What the 24-hour definition of a fatal crash leaves out, by zone and for crashes in which a
    pedestrian was struck, in DGT's records for the four Catalan provinces over the years they
    share with the Catalan file. For each group: the crashes with a death within 30 days and how
    many of them had one within 24 hours; and, among the crashes with a death or serious injury
    within 24 hours (the population of the Catalan file), those with a death within 30 days and
    the fatal share counting deaths within 24 hours and counting deaths within 30 days. Every
    crash with a death within 24 hours is in both sets, so ``of_which_fatal_24h`` is the count
    behind the 24-hour share."""
    columns = ["ANYO", "COD_PROVINCIA", "ZONA", "TIPO_ACCIDENTE", "TOTAL_MU24H", "TOTAL_HG24H"]
    dgt = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=[*columns, "TOTAL_MU30DF"])
    dgt = dgt[pd.to_numeric(dgt.COD_PROVINCIA, errors="coerce").isin(PROVINCES.values())]
    year = pd.to_numeric(dgt.ANYO, errors="coerce")
    shared = sorted(set(catalonia.read().year) & set(year.dropna().astype(int)))
    dgt = dgt[year.isin(shared).to_numpy()]
    deaths_24h = pd.to_numeric(dgt.TOTAL_MU24H, errors="coerce").fillna(0)
    serious_24h = pd.to_numeric(dgt.TOTAL_HG24H, errors="coerce").fillna(0)
    deaths_30d = pd.to_numeric(dgt.TOTAL_MU30DF, errors="coerce").fillna(0)
    frame = pd.DataFrame(
        {
            "fatal_24h": deaths_24h.gt(0).to_numpy(),
            "fatal_30d": deaths_30d.gt(0).to_numpy(),
            "severe_24h": (deaths_24h + serious_24h).gt(0).to_numpy(),
            "zone": pd.to_numeric(dgt.ZONA, errors="coerce").map(DGT_ZONES).to_numpy(),
            "pedestrian": (
                pd.to_numeric(dgt.TIPO_ACCIDENTE, errors="coerce") == DGT_PEDESTRIAN_STRUCK
            ).to_numpy(),
        }
    )
    groups = {("all crashes", "all"): pd.Series(True, index=frame.index)}
    groups |= {("zone", label): frame.zone == label for label in DGT_ZONES.values()}
    groups |= {
        ("crash type", "pedestrian struck"): frame.pedestrian,
        ("crash type", "other"): ~frame.pedestrian,
    }
    rows = []
    for (dimension, level), mask in groups.items():
        dead = frame[mask & frame.fatal_30d]
        severe = frame[mask & frame.severe_24h]
        rows.append(
            {
                "dimension": dimension,
                "level": level,
                "years": f"{shared[0]}-{shared[-1]}",
                "crashes_fatal_30d": len(dead),
                "of_which_fatal_24h": int(dead.fatal_24h.sum()),
                "share_fatal_within_24h": dead.fatal_24h.mean() if len(dead) else float("nan"),
                "crashes_fatal_or_serious_24h": len(severe),
                "of_which_fatal_30d": int(severe.fatal_30d.sum()),
                "fatal_share_24h": severe.fatal_24h.mean() if len(severe) else float("nan"),
                "fatal_share_30d": severe.fatal_30d.mean() if len(severe) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# DGT's counts of a city's crash records, at 24 hours and at 30 days (``TOTAL_*``), under the
# names of the comparison with the Guàrdia Urbana's files.
DGT_CITY_COUNTS = {
    "dgt_victims_24h": "TOTAL_VICTIMAS_24H",
    "dgt_hospitalised_24h": "TOTAL_HG24H",
    "dgt_not_hospitalised_24h": "TOTAL_HL24H",
    "dgt_deaths_24h": "TOTAL_MU24H",
    "dgt_deaths_30d": "TOTAL_MU30DF",
}
BCN_VS_DGT_COLUMNS = [
    "year",
    "month",
    "gu_crashes",
    "gu_crashes_with_victim",
    "dgt_crashes",
    "dgt_crashes_with_victim_24h",
    "gu_victims",
    "dgt_victims_24h",
    "gu_serious_injuries",
    "dgt_hospitalised_24h",
    "gu_slight_injuries",
    "gu_refused_care",
    "gu_crashes_refused_care_only",
    "dgt_not_hospitalised_24h",
    "gu_deaths_24h",
    "dgt_deaths_24h",
    "gu_deaths_after_24h",
    "dgt_deaths_30d",
]


def dgt_city_months(years: list[int]) -> pd.DataFrame:
    """DGT's crash records of Barcelona city (``dgt_coding.BARCELONA_CITY``) by year and month:
    the records as DGT publishes them, those with a victim within 24 hours (a record without one
    counts only a death after the first day), and their victims at 24 hours with the deaths within
    30 days. The records count, as the coding audit tables do, the records with placeholders for
    the crash's circumstances (:func:`dgt_coding.placeholder_records`), which the study counts as
    deaths and not as crashes: the city's one, of 2025, has no victim within 24 hours, so the
    count of records with one, which the comparison reads, leaves it out."""
    columns = ["ANYO", "MES", "COD_MUNICIPIO", *DGT_CITY_COUNTS.values()]
    dgt = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=columns)
    city = dgt.COD_MUNICIPIO.astype("string").str.strip().eq(dgt_coding.BARCELONA_CITY)
    dgt = dgt[city.fillna(False).to_numpy(dtype=bool)]
    counts = pd.DataFrame(
        {
            name: pd.to_numeric(dgt[column], errors="coerce").fillna(0).astype(int).to_numpy()
            for name, column in DGT_CITY_COUNTS.items()
        }
    )
    counts["year"] = pd.to_numeric(dgt.ANYO, errors="coerce").astype(int).to_numpy()
    counts["month"] = pd.to_numeric(dgt.MES, errors="coerce").astype(int).to_numpy()
    counts = counts[counts.year.isin(years)]
    counts["dgt_crashes"] = 1
    counts["dgt_crashes_with_victim_24h"] = counts.dgt_victims_24h.gt(0).astype(int)
    return counts.groupby(["year", "month"]).sum().reset_index()


def guardia_urbana_months() -> pd.DataFrame:
    """The Guàrdia Urbana's crash and person tables by year and month of the crash: the crashes
    it attended and those with a victim, the victims by severity as its crash table counts them,
    and from its person table the deaths after the first 24 hours, the slightly injured who
    refused medical care and the crashes whose casualties in that table all refused it."""
    crashes = barcelona.read_crashes()
    people = barcelona.read_people()
    key = barcelona.KEY
    # The person table's dates are the crash table's (one source, one key); the month is read
    # from the crash.
    people = people[[key, "victimisation", "injury_severity"]].merge(
        crashes[[key, "year", "month"]], on=key, how="left", validate="many_to_one"
    )
    casualties = people[people.injury_severity.isin(barcelona.CASUALTY_SEVERITIES)]
    with_victim = crashes.loc[crashes.n_victims.gt(0), key]
    casualties = casualties[casualties[key].isin(with_victim)]
    refused_only = casualties.groupby(key).victimisation.agg(
        lambda v: bool((v == barcelona.REFUSED_CARE).all())
    )
    frame = crashes.assign(
        gu_crashes=1,
        gu_crashes_with_victim=crashes.n_victims.gt(0).astype(int),
        gu_crashes_refused_care_only=crashes[key].map(refused_only).fillna(False).astype(int),
    ).rename(
        columns={
            "n_victims": "gu_victims",
            "n_serious_injuries": "gu_serious_injuries",
            "n_minor_injuries": "gu_slight_injuries",
            "n_deaths": "gu_deaths_24h",
        }
    )
    sums = [
        "gu_crashes",
        "gu_crashes_with_victim",
        "gu_victims",
        "gu_serious_injuries",
        "gu_slight_injuries",
        "gu_crashes_refused_care_only",
        "gu_deaths_24h",
    ]
    out = frame.groupby(["year", "month"])[sums].sum()
    people = people.assign(
        gu_refused_care=people.victimisation.eq(barcelona.REFUSED_CARE).astype(int),
        gu_deaths_after_24h=people.victimisation.eq(barcelona.DIED_AFTER_24H).astype(int),
    )
    out = out.join(
        people.groupby(["year", "month"])[["gu_refused_care", "gu_deaths_after_24h"]].sum()
    )
    return out.fillna(0).astype(int).reset_index()


def barcelona_vs_dgt() -> pd.DataFrame:
    """The Guàrdia Urbana's counts beside DGT's records of the city, one row per month of the years
    the Guàrdia Urbana's files cover; every DGT count is zero in a month DGT's records lack."""
    gu = guardia_urbana_months()
    years = sorted(int(year) for year in gu.year.unique())
    dgt = dgt_city_months(years)
    missing = sorted(set(years) - set(dgt.year))
    if missing:
        raise ValueError(f"DGT's records hold no crash of Barcelona city in {missing}")
    grid = pd.MultiIndex.from_product([years, range(1, 13)], names=["year", "month"])
    out = (
        gu.set_index(["year", "month"])
        .join(dgt.set_index(["year", "month"]), how="outer")
        .reindex(grid)
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    return out[BCN_VS_DGT_COLUMNS]


def write() -> dict[str, pd.DataFrame]:
    by_year = road_type_by_year()
    tables = {
        "cat_vs_dgt_province_year": catalonia_vs_dgt(),
        "cat_per_resident_province_year": catalonia_per_resident(),
        "cat_road_type_by_year": by_year,
        "cat_dgt_road_type_ratios": road_type_ratios(by_year),
        "cat_dgt_late_deaths": late_deaths(),
        "bcn_vs_dgt_month": barcelona_vs_dgt(),
    }
    for name, frame in tables.items():
        frame.to_csv(TABLES_DIR / f"{name}.csv", index=False, float_format="%.6g")
    return tables
