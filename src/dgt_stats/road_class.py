"""Deaths per measured vehicle-kilometre on interurban roads, motorways against conventional roads.

:func:`class_risk` divides deaths and injury crashes on autopistas and autovías (pooled) and on
conventional roads by the vehicle-kilometres the Ministry of Transport measures on the same kinds of
road (table 1.2.14 of its yearbook Los transportes y las infraestructuras), year by year. Both
numerator and denominator come from DGT's crash microdata and the Ministry's series.

**Kinds of road.** Interurban crashes are classed by road-type code (``TIPO_VIA``): autopistas are
toll and free motorways (1 and 2), autovías are code 3 and conventional roads are codes 4 to 6 (roads
for motor vehicles and conventional roads of one or two carriageways). Each class groups the codes
DGT swapped in its recodings (toll and free motorways in 2022 and 2024; codes 5 and 6 in 2021), so
the classes are stable across them. Autopistas and autovías are pooled because the table puts free
motorways with autovías and the crash data put them with toll motorways. Crashes on the other kinds
of road of the measured networks (service roads, slip roads, local tracks, cycle paths and DGT's
"other") are in neither class; the State network's kilometres leave out slip and service roads
(footnote (1) of table 1.2.16.1). :func:`class_risk` gives their deaths a row of their own, without
kilometres, and :func:`other_roads` splits that row by road-type code and community. DGT's "other"
(code 14) names no kind of road and is not kept for minor ones: most of its deaths are on numbered
roads, chiefly in the Basque records. A road's name does not fix its class (BI-631, GI-20 and N-240
carry crashes coded to both), so those crashes are not assigned to one.

**Which roads the kilometres cover.** Footnote (1) of table 1.2.14 says the kilometres are those of
the networks of the State, the autonomous communities and the provincial councils, and leave out
roads run by municipalities and other bodies. The crash records carry the owner of the road
(``TITULARIDAD_VIA``: 1 State, 2 autonomous community, 3 provincial council, cabildo or consell,
4 municipal, 5 other, 999 not specified), so the numerator is restricted to the crashes on the roads
the kilometres cover (:func:`km_coverage`). The rule is the one the share of interurban deaths
outside the measured networks also uses, and it lives in :func:`dgt_coding.on_measured_network`:
the owners in :data:`KM_COVERAGE_OWNERS`, and in the four Catalan provinces also a numbered road of
the State, the Generalitat or a Diputació, read from the road's name. Those provinces' records code
the owner by the outcome: in 2016-2024 two thirds of the non-fatal interurban crashes on numbered
roads as on a municipality's or another body's road against a fifth of the fatal ones, with codes
4 and 5 taking turns from year to year (:func:`owner_coding`), and in 2025 nearly every crash on
the State's roads as another body's. Read as it stands, the code would drop most non-fatal crashes
on networks whose kilometres are in the denominator and few fatal ones. Barcelona's rondes (B-10 and
B-20) inside the city, which the city runs, and roads without a number keep the owner code. Over
2016-2025 the restriction removes 4% of the conventional roads' deaths and 6% of their injury
crashes, and 2% and 4% of the motorways', so it matters little for deaths per kilometre and
somewhat more for injury crashes per kilometre. A rule
for another region's records belongs in :func:`dgt_coding.on_measured_network` too, so that the
road types and the coverage share keep reading one rule.

**Which crashes are interurban.** DGT's zone, except that the crashes on Barcelona's B-10 and B-20
that the 2025 records code as on urban crossings or urban motorways are read as on interurban
roads, as every other year codes them (:func:`dgt_coding.rondes_coded_urban`). One mismatch is
left: crashes on these kinds of road recorded in the urban zone (urban crossings) are in neither
numerator, while whether their kilometres are in the table is not stated; they are a few dozen
deaths a year, almost all on conventional roads. In 2025 the Catalan records code fewer of their
crashes on numbered roads as on urban crossings than any year since 2020, and no rule can tell
which of the crashes they code as interurban were on one (``dgt_audit_recodings``).

The interval of a ratio of two classes' death rates needs the variance of each death count. One
crash can kill several people, so a count of deaths varies more than a Poisson count of the same
size: its variance is estimated by the sum over crashes of each crash's deaths squared
(``deaths_squared_sum``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dgt_stats import dgt_coding, io_traffic, regions
from dgt_stats.paths import DGT_PROCESSED_CRASHES

PROCESSED_CRASHES = DGT_PROCESSED_CRASHES

AUTOPISTA_CODES = (1, 2)
AUTOVIA_CODES = (3,)
CONVENTIONAL_CODES = (4, 5, 6)

# The owners whose interurban networks table 1.2.14 measures.
KM_COVERAGE_OWNERS = dgt_coding.NETWORK_OWNERS
REGIONS = {True: "Catalonia", False: "Spain outside Catalonia"}

# The two classes with measured kilometres, and the kinds of road in table 1.2.14 that make each.
RISK_CLASSES = {
    "motorway": "Autopistas and autovías",
    "conventional": "Conventional roads",
}
RISK_KM_TYPES = {
    "motorway": ("toll_motorway", "autovia_free_motorway"),
    "conventional": ("multilane", "conventional"),
}
RISK_CLASS_OF = {"autopista": "motorway", "autovia": "motorway", "conventional": "conventional"}
# The row of the crashes on the measured networks' other kinds of road, which have no kilometres.
OTHER_CLASS = "other"
OTHER_CLASS_LABEL = "Other kinds of road (service and slip roads, tracks, other), no kilometres"
# DGT's road-type codes outside the two classes, in English; DGT's own labels in the comments.
OTHER_ROAD_TYPES = {
    7: "service road",  # Vía de servicio
    8: "slip road",  # Ramal de enlace
    9: "street",  # Calle
    10: "local track",  # Camino vecinal
    11: "enclosed area",  # Recinto delimitado
    12: "cycle path",  # Vía ciclista
    13: "cycle track",  # Senda ciclable
    14: "other",  # Otro
}
# DGT's code for a road it records only as "other".
OTHER_ROAD_TYPE = 14
# A road's name with a number, anywhere in Spain: letters and a number in Arabic numerals (N-634,
# BI-637, LU-P-1601, RM-E22, or a name written without its hyphen) or Roman ones (N-II, AS-I).
# Names without a number ("No inventariada", "S/D", a track's name) do not match. It describes the
# crashes outside the two classes in :func:`other_roads`; it decides no crash's coverage, which
# :func:`dgt_coding.on_measured_network` alone decides.
NUMBERED_NAME = r"^[A-Z]{1,4}(?:-[A-Z]{1,2}-?|-)?[0-9]|^[A-Z]{1,4}-[IVX]+[A-Z]?$"

CRASH_COLUMNS = [
    "ANYO",
    "zone",
    "ZONA",
    "COD_PROVINCIA",
    "COD_MUNICIPIO",
    "CARRETERA",
    "TIPO_VIA",
    "TITULARIDAD_VIA",
    "TOTAL_MU30DF",
]


def kind_of_road(road_type: pd.Series) -> pd.Series:
    """The kind of road by road-type code alone, whatever the zone (NA outside the three kinds)."""
    out = np.select(
        [
            road_type.isin(AUTOPISTA_CODES),
            road_type.isin(AUTOVIA_CODES),
            road_type.isin(CONVENTIONAL_CODES),
        ],
        ["autopista", "autovia", "conventional"],
        "",
    )
    return pd.Series(out, index=road_type.index, dtype="string").replace("", pd.NA)


def numbered_name(name: pd.Series) -> pd.Series:
    """Whether a road's name carries a number, anywhere in Spain (:data:`NUMBERED_NAME`)."""
    name = name.astype("string").str.strip().str.upper()
    return name.str.match(NUMBERED_NAME).fillna(False).astype(bool)


def km_coverage(frame: pd.DataFrame) -> pd.Series:
    """Whether each crash is on a road whose kilometres table 1.2.14 counts: by the owner code
    (:data:`KM_COVERAGE_OWNERS`), and in the four Catalan provinces, whose records code the owner by
    the outcome, also by the road's name (:func:`dgt_coding.on_measured_network`, the one rule)."""
    return dgt_coding.on_measured_network(frame)


def crashes() -> pd.DataFrame:
    """One row per injury crash: year, DGT's zone, whether the crash is read as interurban
    (``interurban``: DGT's interurban zone and the crashes on Barcelona's rondes that the 2025
    records code as urban, :func:`dgt_coding.rondes_coded_urban`), kind of road, owner coverage and
    deaths."""
    frame = pd.read_parquet(PROCESSED_CRASHES, columns=CRASH_COLUMNS)
    interurban = frame.zone.eq("interurban").fillna(False).astype(bool) | (
        dgt_coding.rondes_coded_urban(frame)
    )
    return frame.assign(
        interurban=interurban.to_numpy(),
        kind_of_road=kind_of_road(frame.TIPO_VIA),
        in_km_coverage=km_coverage(frame).to_numpy(),
    )


def measured_crashes(years) -> pd.DataFrame:
    """The crashes read as interurban on the measured networks (:func:`km_coverage`) in
    ``years``."""
    frame = crashes()
    keep = frame.ANYO.isin(years) & frame.interurban & frame.in_km_coverage
    return frame[keep].copy()


def class_risk() -> pd.DataFrame:
    """Deaths and injury crashes per billion vehicle-km, motorways against conventional roads.

    One row per year and class. The kilometres are table 1.2.14's: toll motorways plus autovías
    and free motorways against multi-lane plus conventional roads. The numerator (``deaths``,
    ``injury_crashes``) is the crashes of the class read as interurban on the roads those
    kilometres cover (:func:`measured_crashes`); ``deaths_squared_sum`` adds up the square of each
    crash's deaths, which estimates the variance of the death count when one crash can kill
    several people. A third row a year (:data:`OTHER_CLASS`) counts the crashes on the same
    networks' other kinds of road, which are in neither class and have no kilometres.
    """
    traffic = io_traffic.read_road_traffic().set_index("year")
    frame = measured_crashes(traffic.index)
    frame["risk_class"] = frame.kind_of_road.map(RISK_CLASS_OF).astype("object").fillna(OTHER_CLASS)
    frame["deaths"] = frame.TOTAL_MU30DF.astype(float)
    frame["deaths_squared"] = frame.deaths**2
    counts = frame.groupby(["ANYO", "risk_class"]).agg(
        deaths=("deaths", "sum"),
        deaths_squared_sum=("deaths_squared", "sum"),
        injury_crashes=("deaths", "size"),
    )
    records = []
    for (year, key), row in counts.iterrows():
        if key in RISK_KM_TYPES:
            billion_km = sum(float(traffic.loc[year, t]) for t in RISK_KM_TYPES[key]) / 1e3
            label = RISK_CLASSES[key]
        else:
            billion_km, label = np.nan, OTHER_CLASS_LABEL
        deaths = float(row.deaths)
        records.append(
            {
                "year": int(year),
                "road_class": key,
                "road_class_label": label,
                "billion_vehicle_km": billion_km,
                "deaths": deaths,
                "deaths_squared_sum": float(row.deaths_squared_sum),
                "injury_crashes": float(row.injury_crashes),
                "deaths_per_bn_km": deaths / billion_km,
                "injury_crashes_per_bn_km": float(row.injury_crashes) / billion_km,
            }
        )
    # Alphabetical: conventional, motorway, then the other kinds of road.
    out = pd.DataFrame.from_records(records).sort_values(["year", "road_class"])
    return out.reset_index(drop=True)


def other_roads() -> pd.DataFrame:
    """The crashes of :func:`class_risk`'s :data:`OTHER_CLASS` row, by kind of road and community.

    One row per year, DGT road-type code (``road_type``, named in ``road_type_label`` from
    :data:`OTHER_ROAD_TYPES`) and community of the province, over the years of the kilometres:
    the crashes read as interurban on the measured networks that are in neither class, their
    deaths, and the deaths on a road whose name carries a number (``deaths_numbered_road``,
    :data:`NUMBERED_NAME`).
    """
    years = io_traffic.read_road_traffic().year
    frame = measured_crashes(years)
    frame = frame[frame.kind_of_road.isna()]
    numbered = numbered_name(frame.CARRETERA)
    deaths = frame.TOTAL_MU30DF.astype(int)
    out = pd.DataFrame(
        {
            "year": frame.ANYO.astype(int).to_numpy(),
            "road_type": pd.to_numeric(frame.TIPO_VIA, errors="coerce").astype("Int64").to_numpy(),
            "community": regions.community(frame.COD_PROVINCIA).to_numpy(),
            "injury_crashes": 1,
            "deaths": deaths.to_numpy(),
            "deaths_numbered_road": deaths.where(numbered, 0).to_numpy(),
        }
    )
    counts = out.groupby(["year", "road_type", "community"], dropna=False).sum().reset_index()
    counts.insert(2, "road_type_label", counts.road_type.map(OTHER_ROAD_TYPES))
    return counts.sort_values(["year", "road_type", "community"]).reset_index(drop=True)


def owner_coding() -> pd.DataFrame:
    """How the road's owner is coded on interurban roads, by year, region and outcome.

    One row per year, region (the four Catalan provinces, and the rest of Spain) and outcome
    (``fatal``: a death within 30 days): injury crashes in DGT's interurban zone, those coded to an
    owner whose kilometres table 1.2.14 counts (``owner_measured``, codes 1 to 3), to a
    municipality (``owner_municipal``, 4), to another body (``owner_other``, 5) or to none
    (``owner_not_specified``), and those :func:`km_coverage` counts as on the measured networks
    (``in_km_coverage``). In the Catalan rows the share coded 4 or 5 differs between fatal and
    other crashes, and codes 4 and 5 take turns from year to year.
    """
    frame = crashes()
    frame = frame[frame.zone == "interurban"]
    owner = pd.to_numeric(frame.TITULARIDAD_VIA, errors="coerce")
    out = pd.DataFrame(
        {
            "year": frame.ANYO.astype(int).to_numpy(),
            "region": dgt_coding.catalan(frame).map(REGIONS).to_numpy(),
            "fatal": (frame.TOTAL_MU30DF.astype(int) > 0).to_numpy(),
            "crashes": 1,
            "owner_measured": owner.isin(KM_COVERAGE_OWNERS).to_numpy(dtype=bool),
            "owner_municipal": owner.eq(dgt_coding.MUNICIPAL_OWNER)
            .fillna(False)
            .to_numpy(dtype=bool),
            "owner_other": owner.eq(dgt_coding.OTHER_OWNER).fillna(False).to_numpy(dtype=bool),
            "owner_not_specified": ~owner.isin(
                (*KM_COVERAGE_OWNERS, dgt_coding.MUNICIPAL_OWNER, dgt_coding.OTHER_OWNER)
            ).to_numpy(dtype=bool),
            "in_km_coverage": frame.in_km_coverage.to_numpy(dtype=bool),
        }
    )
    counts = out.groupby(["year", "region", "fatal"]).sum()
    return counts.astype(int).reset_index()
