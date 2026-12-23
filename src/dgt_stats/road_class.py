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
the owners in :data:`KM_COVERAGE_OWNERS`, and in the four Catalan provinces and the three Basque
provinces also a numbered road, read from the road's name (``dgt_coding.NAME_RULES``). The
Catalan records code the owner by the outcome: in 2016-2024 two thirds of the non-fatal interurban
crashes on numbered roads as on a municipality's or another body's road against a fifth of the
fatal ones, with codes 4 and 5 taking turns from year to year (:func:`owner_coding`), and in 2025
nearly every crash on the State's roads as another body's. Read as it stands, the code would drop
most non-fatal crashes on networks whose kilometres are in the denominator and few fatal ones.
There a numbered State, Generalitat or Diputació road counts; Barcelona's rondes (B-10 and B-20)
inside the city, which the city runs, and roads without a number keep the owner code. In the
records for the three Basque provinces the code follows the year, not the road
(:func:`basque_owner_coding`): the N- roads are coded to a provincial council until 2020 and to
another body from 2021, and in 2017-2020 about a tenth of the interurban crashes on numbered roads
are coded municipal. The yearbook counts the traffic of the Basque provincial councils' networks
with the regional networks' (note (2) of table 1.2.13), so there a crash is covered when its
road's name is that of a numbered road (``dgt_coding.BASQUE_NUMBERED_ROAD``), and a crash on a
road the records do not name ("No inventariada") keeps the owner code. In 2016 the records for
Álava and Gipuzkoa leave most of their roads unnamed, so there the owner code alone decides, and
it puts almost all of those crashes on a provincial council's road. Over 2016-2025 the restriction
removes 4% of the conventional roads' deaths and 5% of their injury crashes, and 1% and 4% of the
motorways', so it matters little for deaths per kilometre and somewhat more for injury crashes per
kilometre. A rule for another region's records belongs in :func:`dgt_coding.on_measured_network`
too, so that the road types and the coverage share keep reading one rule.

**Which crashes are interurban.** DGT's zone, except that the crashes on Barcelona's B-10 and B-20
that the 2025 records code as on urban crossings or urban motorways and name are read as on
interurban roads, as the other years code nearly all of them (:func:`dgt_coding.read_as_interurban`,
the rule the share of interurban deaths outside the measured networks reads too); inside the city
the records name no crash on them after October 2025, and those cannot be told from other crashes.
One mismatch is left: crashes on these kinds of road that the records put in a town are in neither
numerator, while whether their kilometres are in the table is not stated. The deaths on urban
crossings, a few dozen a year and almost all on conventional roads, are given by
:func:`class_risk`, with the deaths per kilometre that count them; those on urban motorways, one to
four a year and all on autovías, are in none of its columns. In 2025 the Catalan records code fewer
of their crashes on numbered roads as on urban crossings than any year since 2020, and no rule can
tell which of the crashes they code as interurban were on one (``dgt_audit_recodings``). The 14
Catalan records of 2025 with placeholders for the crash's circumstances
(:func:`dgt_coding.placeholder_records`) count as deaths and not as crashes: their deaths count in
the class of the road they are coded to, and they count as no injury crash. Three of them name a
numbered road, and the other eleven, which name none, are off the measured networks or urban.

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
# The groups of Basque road in :func:`basque_owner_coding`, in the table's order: the N- roads and
# the other numbered roads of ``dgt_coding.BASQUE_NUMBERED_ROAD``, and the rest. The third is
# what the records say, not what the road is: in 2016 it holds crashes on numbered roads that the
# records leave unnamed.
BASQUE_ROAD_GROUPS = {
    "N": "N- roads",
    "numbered": "A-, AP-, BI- and GI- roads",
    "unnumbered": "roads the records do not name (No inventariada)",
}
# The owner codes by the names of their columns in :func:`basque_owner_coding`.
OWNER_COLUMNS = {
    "owner_state": dgt_coding.STATE_OWNER,
    "owner_region": dgt_coding.REGIONAL_OWNER,
    "owner_provincial": dgt_coding.PROVINCIAL_OWNER,
    "owner_municipal": dgt_coding.MUNICIPAL_OWNER,
    "owner_other": dgt_coding.OTHER_OWNER,
}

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
OTHER_CLASS_LABEL = (
    "Other kinds of road (service and slip roads, local tracks, enclosed areas, cycle paths and "
    "tracks, other), no kilometres"
)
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
    "ZONA_AGRUPADA",
    "COD_PROVINCIA",
    "COD_MUNICIPIO",
    "CARRETERA",
    "TIPO_VIA",
    "TITULARIDAD_VIA",
    *dgt_coding.PLACEHOLDER_FIELDS,
    "TOTAL_MU24H",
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
    (:data:`KM_COVERAGE_OWNERS`), and also by the road's name in the four Catalan provinces, whose
    records code the owner by the outcome, and in the three Basque provinces, whose records code
    the owner of the same road differently from year to year
    (:func:`dgt_coding.on_measured_network`, the one rule)."""
    return dgt_coding.on_measured_network(frame)


def crashes() -> pd.DataFrame:
    """One row per injury crash: year, DGT's zone, whether the crash is read as interurban
    (``interurban``: DGT's interurban zone and the crashes on Barcelona's rondes that the 2025
    records code as urban, :func:`dgt_coding.read_as_interurban`), kind of road, owner coverage and
    deaths. ``crash`` is false for the Catalan records with placeholders for the crash's
    circumstances (:func:`dgt_coding.placeholder_records`), which count as deaths and not as
    crashes: their deaths count, and they count as no injury crash."""
    frame = pd.read_parquet(PROCESSED_CRASHES, columns=CRASH_COLUMNS)
    interurban = dgt_coding.read_as_interurban(frame)
    return frame.assign(
        crash=~dgt_coding.placeholder_records(frame).to_numpy(dtype=bool),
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


def crossing_crashes(years) -> pd.DataFrame:
    """The crashes on urban crossings of the measured networks (:func:`km_coverage`) in ``years``,
    less those on Barcelona's rondes that :func:`measured_crashes` reads as interurban."""
    frame = crashes()
    zone = pd.to_numeric(frame.ZONA, errors="coerce")
    crossing = zone.eq(dgt_coding.URBAN_CROSSING_ZONE).fillna(False).to_numpy(dtype=bool)
    keep = frame.ANYO.isin(years) & crossing & ~frame.interurban & frame.in_km_coverage
    return frame[keep].copy()


def class_risk() -> pd.DataFrame:
    """Deaths and injury crashes per billion vehicle-km, motorways against conventional roads.

    One row per year and class. The kilometres are table 1.2.14's: toll motorways plus autovías
    and free motorways against multi-lane plus conventional roads. The numerator (``deaths``,
    ``injury_crashes``) is the crashes of the class read as interurban on the roads those
    kilometres cover (:func:`measured_crashes`), the records whose circumstances are placeholders
    (:func:`dgt_coding.placeholder_records`) counting as deaths and not as crashes;
    ``deaths_squared_sum`` adds up the square of each record's
    deaths, which estimates the variance of the death count when one crash can kill several
    people. ``deaths_urban_crossings`` are the deaths on the same kinds of road where the networks
    run through a town (:func:`crossing_crashes`), in no numerator because the Ministry does not say
    whether its kilometres include those stretches; ``deaths_per_bn_km_with_crossings`` is the rate
    with them. A third row a year (:data:`OTHER_CLASS`) counts the crashes on the same
    networks' other kinds of road, which are in neither class and have no kilometres.
    """
    traffic = io_traffic.read_road_traffic().set_index("year")

    def risk_class(frame: pd.DataFrame) -> pd.Series:
        return frame.kind_of_road.map(RISK_CLASS_OF).astype("object").fillna(OTHER_CLASS)

    crossings = crossing_crashes(traffic.index)
    crossing_deaths = (
        crossings.TOTAL_MU30DF.astype(float).groupby([crossings.ANYO, risk_class(crossings)]).sum()
    )
    frame = measured_crashes(traffic.index)
    frame["risk_class"] = risk_class(frame)
    frame["deaths"] = frame.TOTAL_MU30DF.astype(float)
    frame["deaths_squared"] = frame.deaths**2
    counts = frame.groupby(["ANYO", "risk_class"]).agg(
        deaths=("deaths", "sum"),
        deaths_squared_sum=("deaths_squared", "sum"),
        injury_crashes=("crash", "sum"),
    )
    records = []
    for (year, key), row in counts.iterrows():
        if key in RISK_KM_TYPES:
            billion_km = sum(float(traffic.loc[year, t]) for t in RISK_KM_TYPES[key]) / 1e3
            label = RISK_CLASSES[key]
        else:
            billion_km, label = np.nan, OTHER_CLASS_LABEL
        deaths, crossing = float(row.deaths), float(crossing_deaths.get((year, key), 0.0))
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
                "deaths_urban_crossings": crossing,
                "deaths_per_bn_km_with_crossings": (deaths + crossing) / billion_km,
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
            "injury_crashes": frame.crash.astype(int).to_numpy(),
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
    other crashes, and codes 4 and 5 take turns from year to year. The records whose circumstances
    are placeholders, which count as deaths and not as crashes (``crash`` false), are left out.
    """
    frame = crashes()
    frame = frame[(frame.zone == "interurban") & frame.crash]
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


def basque_owner_coding() -> pd.DataFrame:
    """How the road's owner is coded on interurban roads in the three Basque provinces, by year
    and road.

    One row per year and group of road (``road_group``, :data:`BASQUE_ROAD_GROUPS`: the N- roads,
    the other numbered roads, and the roads the records do not name, which in 2016 hold most of
    Álava's and Gipuzkoa's crashes, those on numbered roads included): interurban injury crashes and
    their deaths, the crashes coded to each owner (:data:`OWNER_COLUMNS`: the State, the autonomous
    community, a provincial council, a municipality, another body) or to none
    (``owner_not_specified``), and the crashes and deaths :func:`km_coverage` counts as on the
    measured networks (``in_km_coverage``, ``deaths_in_km_coverage``). The same roads carry
    different codes in different years: the N- roads move from the provincial councils' code to
    another body's, and in some years part of the crashes on numbered roads are coded municipal.
    """
    frame = crashes()
    frame = frame[(frame.zone == "interurban") & dgt_coding.basque(frame)]
    owner = pd.to_numeric(frame.TITULARIDAD_VIA, errors="coerce")
    name = frame.CARRETERA.astype("string").str.strip().str.upper()
    numbered = dgt_coding.basque_numbered_road(frame)
    n_road = numbered & name.str.startswith("N-").fillna(False).astype(bool)
    deaths = frame.TOTAL_MU30DF.astype(int)
    covered = frame.in_km_coverage.to_numpy(dtype=bool)
    out = pd.DataFrame(
        {
            "year": frame.ANYO.astype(int).to_numpy(),
            "road_group": np.select([n_road, numbered], ["N", "numbered"], "unnumbered"),
            "crashes": 1,
            "deaths": deaths.to_numpy(),
            **{
                column: owner.eq(code).fillna(False).to_numpy(dtype=bool)
                for column, code in OWNER_COLUMNS.items()
            },
            "owner_not_specified": ~owner.isin(OWNER_COLUMNS.values()).to_numpy(dtype=bool),
            "in_km_coverage": covered,
            "deaths_in_km_coverage": deaths.where(covered, 0).to_numpy(),
        }
    )
    counts = out.groupby(["year", "road_group"]).sum().astype(int).reset_index()
    counts.insert(2, "road_group_label", counts.road_group.map(BASQUE_ROAD_GROUPS))
    order = counts.road_group.map({group: rank for rank, group in enumerate(BASQUE_ROAD_GROUPS)})
    counts = counts.assign(_order=order).sort_values(["year", "_order"]).drop(columns="_order")
    return counts.reset_index(drop=True)
