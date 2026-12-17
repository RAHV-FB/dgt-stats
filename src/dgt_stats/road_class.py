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
motorways with autovías and the crash data put them with toll motorways.

**Which roads the kilometres cover.** Footnote (1) of table 1.2.14 says the kilometres are those of
the networks of the State, the autonomous communities and the provincial councils, and leave out
roads run by municipalities and other bodies. The crash records carry the owner of the road
(``TITULARIDAD_VIA``: 1 State, 2 autonomous community, 3 provincial council, cabildo or consell,
4 municipal, 5 other, 999 not specified), so the numerator is restricted to the crashes on the
roads the kilometres cover (:func:`km_coverage`): those of the owners in
:data:`KM_COVERAGE_OWNERS`, and in the four Catalan provinces, whose records code the owner by the
outcome in every year and in 2025 code nearly every crash on the State's roads as another body's,
also those on a numbered road of the State, the Generalitat or a Diputació, read from the road's
name (:func:`dgt_coding.on_measured_network`). Over 2016-2025 that removes 4% of the conventional
roads' deaths and 6% of their injury crashes, and 2% and 4% of the motorways', so it matters
little for deaths per kilometre and somewhat more for injury crashes per kilometre.

**Which crashes are interurban.** DGT's zone, except that the crashes on Barcelona's B-10 and B-20
that the 2025 records code as on urban crossings or urban motorways are read as on interurban
roads, as every other year codes them (:func:`dgt_coding.rondes_coded_urban`). One mismatch is
left: crashes on these kinds of road recorded in the urban zone (urban crossings) are in neither
numerator, while whether their kilometres are in the table is not stated; they are a few dozen
deaths a year, almost all on conventional roads. In 2025 the Catalan records code fewer of their
crashes on numbered roads as on urban crossings than any year since 2020, and no rule can tell
which of the crashes they code as interurban were on one (``dgt_audit_recodings``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dgt_stats import dgt_coding, io_traffic
from dgt_stats.paths import DGT_PROCESSED_CRASHES

PROCESSED_CRASHES = DGT_PROCESSED_CRASHES

AUTOPISTA_CODES = (1, 2)
AUTOVIA_CODES = (3,)
CONVENTIONAL_CODES = (4, 5, 6)

# The owners whose interurban networks table 1.2.14 measures.
KM_COVERAGE_OWNERS = dgt_coding.NETWORK_OWNERS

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


def km_coverage(frame: pd.DataFrame) -> pd.Series:
    """Whether each crash is on a road whose kilometres table 1.2.14 counts: by the owner code
    (:data:`KM_COVERAGE_OWNERS`), and in the four Catalan provinces also by the road's name
    (:func:`dgt_coding.on_measured_network`)."""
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


def class_risk() -> pd.DataFrame:
    """Deaths and injury crashes per billion vehicle-km, motorways against conventional roads.

    One row per year and class. The kilometres are table 1.2.14's: toll motorways plus autovías
    and free motorways against multi-lane plus conventional roads. The numerator (``deaths``,
    ``injury_crashes``) is the interurban crashes of the class on roads of the owners those
    kilometres cover (:func:`km_coverage`).
    """
    traffic = io_traffic.read_road_traffic().set_index("year")
    frame = crashes()
    frame = frame[frame.ANYO.isin(traffic.index) & frame.kind_of_road.notna()].copy()
    frame["risk_class"] = frame.kind_of_road.map(RISK_CLASS_OF)
    covered = frame[frame.interurban & frame.in_km_coverage]
    counts = covered.groupby(["ANYO", "risk_class"]).agg(
        deaths=("TOTAL_MU30DF", "sum"), injury_crashes=("TOTAL_MU30DF", "size")
    )
    records = []
    for (year, key), row in counts.iterrows():
        billion_km = sum(float(traffic.loc[year, t]) for t in RISK_KM_TYPES[key]) / 1e3
        deaths = float(row.deaths)
        records.append(
            {
                "year": int(year),
                "road_class": key,
                "road_class_label": RISK_CLASSES[key],
                "billion_vehicle_km": billion_km,
                "deaths": deaths,
                "injury_crashes": float(row.injury_crashes),
                "deaths_per_bn_km": deaths / billion_km,
                "injury_crashes_per_bn_km": float(row.injury_crashes) / billion_km,
            }
        )
    return pd.DataFrame.from_records(records).sort_values(["year", "road_class"])
