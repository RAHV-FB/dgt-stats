"""Where the regional microdata meet the national layer: only at a shared aggregation level.

No crash in one source is matched to a crash in another. Catalonia's file has no identifier,
Barcelona's identifier exists only in Barcelona's tables, and the DGT microdata's identifier only
in the DGT file; date, place or casualty matching would be a guess and is forbidden by the data
contract. Three comparisons are legitimate because both sides share a real key:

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
   carriageways as such only in some years, while DGT's records code them in every year.
4. **Late deaths** (``late_deaths``). DGT's records alone, for the four Catalan provinces and the
   years both sources cover: how many crashes with a death within 30 days had one within 24 hours,
   by zone and for pedestrians struck, and the fatal share of the crashes with a death or serious
   injury within 24 hours under each definition. It shows how far the Catalan file's 24-hour
   definition changes a comparison between zones; no Catalan crash is matched.

Barcelona 2025 is compared with nothing. DGT's records from 2025 hold the city's crashes too, but
the Guàrdia Urbana's table holds more crashes than DGT's records of the city and neither file says
which crashes the other leaves out; INE's table is by province rather than municipality, and
Catalonia's file ends in 2023.
"""

from __future__ import annotations

import pandas as pd

from dgt_stats import io_population, road_class
from dgt_stats.microdata import catalonia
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
        cat.groupby(["year", "province_code", "demarcation"])
        .agg(cat_crashes_fatal_or_serious=("fatal", "size"), cat_crashes_fatal=("fatal", "sum"))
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
# motorways together, autovías, and conventional roads of one or two carriageways together, so that
# DGT's own recodings between those codes do not show. Code 9 is an urban street.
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
    within 24 hours (the population of the Catalan file), the fatal share counting deaths within
    24 hours and counting deaths within 30 days."""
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
                "fatal_share_24h": severe.fatal_24h.mean() if len(severe) else float("nan"),
                "fatal_share_30d": severe.fatal_30d.mean() if len(severe) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def write() -> dict[str, pd.DataFrame]:
    tables = {
        "cat_vs_dgt_province_year": catalonia_vs_dgt(),
        "cat_per_resident_province_year": catalonia_per_resident(),
        "cat_road_type_by_year": road_type_by_year(),
        "cat_dgt_late_deaths": late_deaths(),
    }
    for name, frame in tables.items():
        frame.to_csv(TABLES_DIR / f"{name}.csv", index=False, float_format="%.6g")
    return tables
