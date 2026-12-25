"""How the DGT crash microdata record circumstances: unrecorded values, junction and presence coding.

The DGT microdata (one row per police-recorded crash with victims, all of Spain, from 2016) are
the national layer. This module measures how its circumstance fields are filled in, and its tables
and checks are read by the models, the figures, the pages, the crash explorer and the source
comparison (:mod:`dgt_stats.source_profile`):

* **unrecorded shares** by field and province (:func:`regional_recording`,
  ``dgt_audit_regional``): the share of values "not specified", "unknown" or blank, among the
  crashes the field applies to, and how far the provinces differ;
* **the junction flag** (:func:`junction_coding`, ``dgt_audit_junction_coding``): from 2023 the
  records of the four Catalan provinces give the junction flag inverted, crashes away from a
  junction counting as at one;
* **fog and wind** (:func:`presence_coding`, ``dgt_audit_presence_coding``): these fields record a
  condition only when it was present, so an empty cell is a recorded "no"; some province-years
  code them the other way;
* **road type** (:func:`coding_by_region`, ``gen_coding_by_region``): the use of road-type codes 5,
  6 and 14 by year, for Catalonia and the rest of Spain;
* **road groups** (:func:`road_group_breaks`, ``dgt_audit_road_breaks``): the years in which one
  region's records move crashes from one road group to another, read on each group's share of its
  zone's crashes;
* **places** (:func:`place_coding`, ``dgt_audit_place_coding``): each crash-type code, the
  urban-motorway zone and some missing-value codes by year, in the places whose records code them
  their own way (Barcelona city, the rest of Catalonia, the Basque Country, Madrid city and
  Andalusia) and in the rest of Spain; and the Catalan falls
  (:func:`fall_coding`, ``dgt_audit_fall_coding``): the Catalan provinces' records give the falls
  code 9, "overturn on the carriageway", which the Servei Català de Trànsit's file confirms crash
  count by crash count, except that Barcelona city's of the first year give it mostly to the falls
  with a death or a hospital admission within 24 hours (16 of the 25 crashes so coded, as many as
  the file's falls in the city) and code 19 to most other falls, and from the next year give
  "other crash type" almost only to crashes without such an outcome
  (:func:`city_coding`, ``dgt_audit_city_coding``, which also counts the crashes in the dark that
  the city's records move from one lighting code to another in 2017); and the years in which some of
  those records code the crash type their own way (:func:`crash_type_regimes`), which the crash
  explorer names;
* **outcome** (:func:`outcome_recording`, ``dgt_audit_outcome_recording``): each field's
  unrecorded share among fatal and other crashes, in Catalonia and the rest of Spain, overall and
  within the street and interurban zones.

What the records hold of each place from year to year is read in :mod:`dgt_stats.dgt_places`: a
town's crashes, a city's people admitted to hospital, and the jumps in the codes of every field.

A cell where the field does not apply is not unrecorded (:func:`statuses`): a 998 "No aplica"
code, an empty fog or wind field, and an empty or 999 junction type or right-of-way flag in a
crash recorded away from a junction.

It also holds the rules that read the records where they code a road's owner or zone by something
other than the road. The Catalan provinces' records code the owner by the outcome, and in 2025 code
most State and Generalitat roads as another body's, and the Basque provinces' code the same road's
owner differently from year to year, so a crash there is on the measured networks when its road's
name is a numbered road's (:func:`on_measured_network`). Two rules read DGT's 2025
records where they code something new, each found in the data rather than by year: Barcelona's
rondes coded as urban roads (:func:`rondes_coded_urban`, which :func:`read_as_interurban` reads
for every analysis that splits the zones), and the Catalan deaths recorded with placeholders for
the crash's circumstances (:func:`placeholder_records`), which count as deaths and not as crashes.
:func:`recodings_by_year` counts what DGT's 2025 records code differently, and the detectors
(:func:`detector_table`, ``dgt_audit_detectors``) count, province by province and year by year, what
finds each change: the streets coded "other", the State's roads coded off the measured networks
(:func:`state_roads_coded_other`), a region's one-year recoding of its roads' owner
(:func:`owner_recodes`), the records with placeholders for the crash's circumstances in any
province (:func:`placeholder_pattern`), the island code 0 and the visibility code that stands for
"unknown"; :func:`urban_crossing_falls` reads, year by year, the Catalan records' share of crashes
on numbered roads coded as on urban crossings. :func:`detector_checks` holds each detector, and the
junction flag's, to the province-years it is expected to find, and :func:`basque_town_falls` flags
the years whose Basque crashes in towns fall far more than their interurban ones, a caveat that
stops nothing. No rule finds the rise of 2025 in the Catalan crashes on roads the records do not
name, which :func:`recodings_by_year` counts. The detector table counts the placeholder records
apart from the crashes, and the table of recodings leaves them out of every count of crashes but its
total of records; the other audit tables describe how DGT codes its records, and count its records
as published, the placeholder records among them.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from dgt_stats import codes, derive, features, regions
from dgt_stats.microdata import catalonia
from dgt_stats.microdata.ml import recording as catalan_recording
from dgt_stats.paths import DGT_PROCESSED_CRASHES, TABLES_DIR

log = logging.getLogger(__name__)

MAX_REGIONAL_SPREAD = 0.10
MIN_PROVINCE_CRASHES = 2000
CATALAN_PROVINCES = tuple(catalonia.DEMARCATION_PROVINCE_CODE.values())
UNRECORDED = ("not_specified", "unknown", "empty")

# Circumstance columns a severity model could use: every coded column of the dictionary except
# the geography codes (province, island) and the free direction field.
CANDIDATES = (
    "DIA_SEMANA",
    "ZONA",
    "ZONA_AGRUPADA",
    "TITULARIDAD_VIA",
    "TIPO_VIA",
    "TIPO_ACCIDENTE",
    "NUDO",
    "NUDO_INFO",
    "PRIORI_NORMA",
    "PRIORI_AGENTE",
    "PRIORI_SEMAFORO",
    "PRIORI_VERT_STOP",
    "PRIORI_VERT_CEDA",
    "PRIORI_HORIZ_STOP",
    "PRIORI_HORIZ_CEDA",
    "PRIORI_MARCAS",
    "PRIORI_PEA_NO_ELEV",
    "PRIORI_PEA_ELEV",
    "PRIORI_MARCA_CICLOS",
    "PRIORI_CIRCUNSTANCIAL",
    "PRIORI_OTRA",
    "CONDICION_NIVEL_CIRCULA",
    "CONDICION_FIRME",
    "CONDICION_ILUMINACION",
    "CONDICION_METEO",
    "CONDICION_NIEBLA",
    "CONDICION_VIENTO",
    "VISIB_RESTRINGIDA_POR",
    "ACERA",
    "TRAZADO_PLANTA",
)
OUTCOMES = ("TOTAL_MU24H", "TOTAL_HG24H", "TOTAL_MU30DF", "TOTAL_HG30DF", "TOTAL_VICTIMAS_30DF")


def read() -> pd.DataFrame:
    keys = ["ANYO", "MES", "ID_ACCIDENTE", "COD_PROVINCIA", "COD_MUNICIPIO"]
    return pd.read_parquet(DGT_PROCESSED_CRASHES, columns=[*keys, *CANDIDATES, *OUTCOMES])


def presence_field(column: str) -> bool:
    """A condition field that records the condition only when it was present.

    Every condition field in DGT's dictionary has a "Sin especificar" (999) code for a condition
    that was not recorded, except fog and wind. The wind field's dictionary codes absence as "."
    ("No se aprecia viento fuerte"); the fog field's lists only its two grades ("Niebla ligera",
    "Niebla intensa"). In both an empty cell is the recorded "no", not a missing value, except in
    the province-years whose records code the field another way (:func:`presence_coding`).
    """
    if column not in codes.CONDITION_COLUMNS:
        return False
    return str(codes.NOT_SPECIFIED_CODE) not in codes.labels_for(column)


# The fields that describe the junction a crash happened at: its type and how right of way was
# regulated there. For a crash NUDO places away from a junction DGT leaves the junction type empty
# and, having no "not applicable" code for the right-of-way flags, mostly writes 999 in them.
JUNCTION_FIELDS = ("NUDO_INFO", *codes.PRIORI_COLUMNS)


def junction_code() -> int:
    """NUDO's code for a crash at a junction, read from DGT's dictionary by its label."""
    found = [
        code
        for code, label in codes.labels_for("NUDO").items()
        if label.lower().startswith("en intersección")
    ]
    if len(found) != 1:
        raise ValueError(f"DGT dictionary: expected one NUDO code for a junction, found {found}")
    return int(found[0])


def statuses(frame: pd.DataFrame, columns: tuple[str, ...] = CANDIDATES) -> pd.DataFrame:
    """observed / not_specified / unknown / not_applicable / empty for each of ``columns`` (the
    candidate fields unless told otherwise).

    A cell where the field does not apply is "not applicable", whether DGT's dictionary says so
    with a code (998, as in the pavement field) or the field's own logic does: an empty presence
    field (:func:`presence_field`) is the recorded "no", and an empty or "not specified" junction
    field (:data:`JUNCTION_FIELDS`) in a crash NUDO places away from a junction does not apply. A
    junction field with a recorded value stays observed wherever NUDO places the crash, and a crash
    with no NUDO value keeps its junction fields as they are. NUDO is read as ``frame`` holds it.
    A code that says "unknown" only in some province-years (``codes.coded_unknown_otherwise``) is
    read so where ``frame`` gives the province and the year.
    """
    provinces, years = frame.get("COD_PROVINCIA"), frame.get("ANYO")
    nudo = pd.to_numeric(frame["NUDO"], errors="coerce")
    away = nudo.notna() & nudo.ne(junction_code())
    out = {}
    for column in columns:
        status = codes.status(column, frame[column], provinces, years).astype(str)
        if presence_field(column):
            status = status.replace("empty", "observed")
        if column in JUNCTION_FIELDS:
            status = status.mask(away & status.isin(["empty", "not_specified"]), "not_applicable")
        out[column] = status
    return pd.DataFrame(out, index=frame.index)


# A presence field read as one records its condition in few crashes: elsewhere fog or strong wind
# is recorded in a few per cent of a province-year's crashes at most. A province-year whose
# records give the condition to more than this share of its crashes code the field their own way
# (``presence_coding``, columns ``*_coding_break``), and a blank there is not read as absence.
MAX_PRESENCE_SHARE = 0.1
# The Catalan file's fog field (D_BOIRA): fog present ("Si") or not ("No n'hi ha").
CAT_FOG = "D_BOIRA"
CAT_FOG_PRESENT = "Si"


def presence_coding(frame: pd.DataFrame) -> pd.DataFrame:
    """How often each presence field (:func:`presence_field`) records its condition, by province
    and year, and the fog field among the crashes with a death or serious injury within 24 hours
    beside the Catalan file's for the same crashes.

    A presence field records fog or strong wind only when there was some, so a blank there is
    read as the condition's absence. That reading holds where the field is filled in for the few
    crashes with the condition, not where a province's records fill it in for a large share of
    its crashes.
    """
    present = [column for column in CANDIDATES if presence_field(column)]
    d24 = pd.to_numeric(frame.TOTAL_MU24H, errors="coerce").fillna(0)
    s24 = pd.to_numeric(frame.TOTAL_HG24H, errors="coerce").fillna(0)
    severe = (d24 + s24).gt(0)
    # The condition recorded present: a numeric dictionary code (fog's two grades, wind's "1"),
    # not a blank nor the wind field's "." for its absence.
    recorded = {
        f"{column}_recorded": pd.to_numeric(frame[column], errors="coerce").isin(
            [int(code) for code in codes.labels_for(column) if code.isdigit()]
        )
        for column in present
    }
    fog = recorded["CONDICION_NIEBLA_recorded"]
    flags = pd.DataFrame(
        {
            "province": pd.to_numeric(frame.COD_PROVINCIA, errors="coerce").astype(int),
            "year": pd.to_numeric(frame.ANYO, errors="coerce").astype(int),
            "crashes": True,
            **recorded,
            "severe_crashes": severe,
            "severe_CONDICION_NIEBLA_recorded": severe & fog,
        }
    )
    out = flags.groupby(["province", "year"]).sum().astype(int).reset_index()
    names = codes.labels_for("COD_PROVINCIA")
    out.insert(1, "province_name", [names.get(str(p), str(p)) for p in out.province])
    out.insert(3, "catalan", out.province.isin(CATALAN_PROVINCES))
    for column in present:
        out[f"{column}_share"] = out[f"{column}_recorded"] / out.crashes
        out[f"{column}_coding_break"] = out[f"{column}_share"] > MAX_PRESENCE_SHARE
    cat = pd.read_parquet(catalonia.PROCESSED, columns=["year", "province_code", CAT_FOG])
    counts = (
        pd.DataFrame(
            {
                "province": pd.to_numeric(cat.province_code, errors="coerce").astype(int),
                "year": pd.to_numeric(cat.year, errors="coerce").astype(int),
                "cat_file_severe_crashes": True,
                "cat_file_fog": cat[CAT_FOG].eq(CAT_FOG_PRESENT),
            }
        )
        .groupby(["province", "year"])
        .sum()
        .astype(int)
        .reset_index()
    )
    out = out.merge(counts, on=["province", "year"], how="left", validate="one_to_one")
    return out.sort_values(["province", "year"]).reset_index(drop=True)


# The Catalan file's junction field (D_INTER_SECCIO): within a junction, within 50 m of one, or
# between junctions ("En secció").
CAT_WITHIN_JUNCTION = "Dintre intersecció"
CAT_NEAR_JUNCTION = "Arribant o eixint intersecció fins 50m"
# How far from a junction the Catalan file's approach zone reaches, read from its label.
NEAR_JUNCTION_METRES = int(re.search(r"(\d+)\s*m$", CAT_NEAR_JUNCTION).group(1))
CAT_BETWEEN_JUNCTIONS = "En secció"


def junction_coding(frame: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """How DGT's records use the junction flag, by province and year, beside the Catalan file.

    The junction type describes a junction, so DGT records it for crashes NUDO places at one and
    leaves it empty for the others. A province-year in which most crashes recorded away from a
    junction carry a junction type has the flag the wrong way round (``junction_flag_inverted``):
    its crashes recorded at a junction then carry 999 junction fields where none apply. For the
    Catalan provinces the Servei Català de Trànsit's file, which holds the crashes with a death or
    serious injury within 24 hours, gives the same crashes' place in its own coding.
    """
    nudo = pd.to_numeric(frame["NUDO"], errors="coerce")
    at = nudo.eq(junction_code())
    away = nudo.notna() & ~at
    d24 = pd.to_numeric(frame.TOTAL_MU24H, errors="coerce").fillna(0)
    s24 = pd.to_numeric(frame.TOTAL_HG24H, errors="coerce").fillna(0)
    severe = (d24 + s24).gt(0)
    flags = pd.DataFrame(
        {
            "province": pd.to_numeric(frame.COD_PROVINCIA, errors="coerce").astype(int),
            "year": pd.to_numeric(frame.ANYO, errors="coerce").astype(int),
            "crashes": True,
            "at_junction": at,
            "at_junction_type_not_specified": at & status["NUDO_INFO"].eq("not_specified"),
            "away_from_junction": away,
            "away_with_junction_type": away & status["NUDO_INFO"].eq("observed"),
            "severe_crashes": severe,
            "severe_at_junction": severe & at,
        }
    )
    out = flags.groupby(["province", "year"]).sum().astype(int).reset_index()
    names = codes.labels_for("COD_PROVINCIA")
    out.insert(1, "province_name", [names.get(str(p), str(p)) for p in out.province])
    out.insert(3, "catalan", out.province.isin(CATALAN_PROVINCES))
    out["junction_flag_inverted"] = out.away_with_junction_type > 0.5 * out.away_from_junction
    cat = pd.read_parquet(catalonia.PROCESSED, columns=["year", "province_code", "D_INTER_SECCIO"])
    place = {
        "cat_file_within_junction": CAT_WITHIN_JUNCTION,
        "cat_file_near_junction": CAT_NEAR_JUNCTION,
        "cat_file_between_junctions": CAT_BETWEEN_JUNCTIONS,
    }
    counts = (
        pd.DataFrame(
            {
                "province": pd.to_numeric(cat.province_code, errors="coerce").astype(int),
                "year": pd.to_numeric(cat.year, errors="coerce").astype(int),
                "cat_file_severe_crashes": True,
                **{name: cat.D_INTER_SECCIO.eq(label) for name, label in place.items()},
            }
        )
        .groupby(["province", "year"])
        .sum()
        .astype(int)
        .reset_index()
    )
    out = out.merge(counts, on=["province", "year"], how="left", validate="one_to_one")
    return out.sort_values(["province", "year"]).reset_index(drop=True)


def _inverted_rows(frame: pd.DataFrame, coding: pd.DataFrame) -> pd.Series:
    """The crashes of the province-years whose junction flag reads inverted."""
    inverted = coding[coding.junction_flag_inverted]
    keys = pd.MultiIndex.from_arrays(
        [
            pd.to_numeric(frame.COD_PROVINCIA, errors="coerce").astype(int),
            pd.to_numeric(frame.ANYO, errors="coerce").astype(int),
        ]
    )
    marked = keys.isin(pd.MultiIndex.from_frame(inverted[["province", "year"]]))
    return pd.Series(marked, index=frame.index)


# DGT's count of severe Catalan crashes at a junction "matches" a place in the Catalan file's coding
# when the two differ by at most this share of the year's severe crashes. The two files hold the
# same crashes (the transfer checks' inclusion equivalence), so a coding that maps one place to the
# other gives counts this close.
MATCH_TOLERANCE = 0.01
CATALAN_PLACES = {
    "within or near a junction": ("cat_file_within_junction", "cat_file_near_junction"),
    "within a junction": ("cat_file_within_junction",),
    "between junctions": ("cat_file_between_junctions",),
}


def catalan_junction_years(coding: pd.DataFrame) -> pd.DataFrame:
    """DGT's severe crashes at a junction in the Catalan provinces, by year, against the places
    the Catalan file gives the same crashes, and which place DGT's count matches."""
    cat = coding[coding.catalan.astype(bool) & coding.cat_file_severe_crashes.notna()]
    columns = [
        "severe_crashes",
        "severe_at_junction",
        "cat_file_severe_crashes",
        "cat_file_within_junction",
        "cat_file_near_junction",
        "cat_file_between_junctions",
    ]
    year = cat.groupby("year")[columns].sum()
    year["dgt_share_at_junction"] = year.severe_at_junction / year.severe_crashes
    matches = []
    for row in year.itertuples():
        gaps = {
            place: abs(row.severe_at_junction - sum(getattr(row, c) for c in parts))
            for place, parts in CATALAN_PLACES.items()
        }
        place = min(gaps, key=gaps.get)
        matches.append(place if gaps[place] <= MATCH_TOLERANCE * row.severe_crashes else "none")
    for place, parts in CATALAN_PLACES.items():
        share = year[list(parts)].sum(axis=1) / year.cat_file_severe_crashes
        year["cat_share_" + place.replace(" ", "_")] = share
    year["dgt_at_junction_matches"] = matches
    flagged = coding[coding.catalan.astype(bool) & coding.junction_flag_inverted.astype(bool)]
    year["junction_flag_inverted"] = year.index.isin(flagged.year.unique())
    return year.reset_index()


def regional_recording(
    frame: pd.DataFrame, status: pd.DataFrame, coding: pd.DataFrame
) -> pd.DataFrame:
    """Share of unrecorded values per field and province, summarised per field.

    Each share is taken over the crashes the field applies to (every status but
    "not applicable"), so a province with fewer junction crashes, say, does not look better
    recorded for it. For the junction fields the spread is also given without the province-years
    whose junction flag reads inverted (:func:`junction_coding`), where crashes away from a
    junction count as unrecorded junction crashes; the criterion is read on every province-year.

    The three provinces with the highest share are named with any that tie with the third, and only
    where the share is above zero, and the Catalan ones among the five highest are counted only
    above the sixth share, so that a tie names and counts no province by the order of the sort.
    """
    province = pd.to_numeric(frame.COD_PROVINCIA, errors="coerce").astype(int)
    sizes = province.value_counts()
    large = sizes[sizes >= MIN_PROVINCE_CRASHES].index
    names = codes.labels_for("COD_PROVINCIA")
    catalan = province.isin(CATALAN_PROVINCES)
    inverted = _inverted_rows(frame, coding)
    rows = []
    for column in CANDIDATES:
        applies = status[column].ne("not_applicable")
        unrecorded = status[column].isin(UNRECORDED)[applies]
        by_province = unrecorded.groupby(province[applies]).mean().loc[large]
        top = by_province.sort_index().sort_values(ascending=False, kind="stable")
        named = top[(top > 0) & (top >= top.iloc[min(2, len(top) - 1)])]
        above_sixth = top[top > top.iloc[5]] if len(top) > 5 else top
        spread = float(by_province.max() - by_province.min())
        consistent_max = consistent = np.nan
        if column in JUNCTION_FIELDS:
            kept = unrecorded[~inverted[applies]]
            shares = kept.groupby(province[kept.index]).mean().reindex(large).dropna()
            consistent_max, consistent = float(shares.max()), float(shares.max() - shares.min())
        rows.append(
            {
                "field": column,
                "applies_share": float(applies.mean()),
                "unrecorded_share": float(unrecorded.mean()),
                "unrecorded_share_catalonia": float(unrecorded[catalan[applies]].mean()),
                "unrecorded_share_rest_of_spain": float(unrecorded[~catalan[applies]].mean()),
                "province_min": float(by_province.min()),
                "province_max": float(by_province.max()),
                "province_spread": spread,
                "province_max_without_inverted_junction_years": consistent_max,
                "province_spread_without_inverted_junction_years": consistent,
                "highest_provinces": "; ".join(
                    f"{names.get(str(p), p)} {v:.0%}"
                    if v >= 0.005
                    else f"{names.get(str(p), p)} {v:.2%}"
                    for p, v in named.items()
                ),
                "catalan_provinces_in_top_five": int(
                    above_sixth.index.isin(CATALAN_PROVINCES).sum()
                ),
                "provinces_compared": int(len(by_province)),
                "comparable_across_provinces": spread <= MAX_REGIONAL_SPREAD,
            }
        )
    return pd.DataFrame(rows)


PRESENCE_NAMES = {"CONDICION_NIEBLA": "fog", "CONDICION_VIENTO": "strong wind"}


def presence_breaks(presence: pd.DataFrame) -> pd.DataFrame:
    """The province-years whose records give a presence field's condition to more than
    :data:`MAX_PRESENCE_SHARE` of their crashes: field, province, years and shares."""
    rows = []
    for column in [c for c in CANDIDATES if presence_field(c)]:
        flagged = presence[presence[f"{column}_coding_break"].astype(bool)]
        for (province, name), part in flagged.groupby(["province", "province_name"]):
            rows.append(
                {
                    "field": column,
                    "province": int(province),
                    "province_name": str(name),
                    "years": [int(y) for y in part.year],
                    "share_low": float(part[f"{column}_share"].min()),
                    "share_high": float(part[f"{column}_share"].max()),
                }
            )
    return pd.DataFrame(
        rows, columns=["field", "province", "province_name", "years", "share_low", "share_high"]
    )


# ----------------------------------------------------------------------------- road owners

# Road-owner codes (``TITULARIDAD_VIA``): the State, an autonomous community, a provincial council
# (or cabildo or consell), a municipality and another body ("Otra").
STATE_OWNER, REGIONAL_OWNER, PROVINCIAL_OWNER, MUNICIPAL_OWNER, OTHER_OWNER = 1, 2, 3, 4, 5
# The owners of the networks whose kilometres the Ministry's table 1.2.14 measures.
NETWORK_OWNERS = (STATE_OWNER, REGIONAL_OWNER, PROVINCIAL_OWNER)
# A numbered road as the Catalan records name it: of the State (A-, AP- and N-, with Arabic or Roman
# numerals such as N-II, and Lleida's ring roads, LL-), of the Generalitat (C-, and the roads named
# by a province's letters, B-, GI-, L- and T-, with the local roads BV-, GIV-, LV- and TV-) or of a
# Diputació (BP-, GIP-, LP- and TP-). Roads without a number ("No inventariada", "S/D") do not
# match.
NUMBERED_ROAD = r"^(?:A|AP|N|LL|C|B|BV|BP|GI|GIV|GIP|L|LV|LP|T|TV|TP)-[0-9IVX]"
# The roads named as the State's motorways and national roads (A-, AP- and N-). Most are the
# State's, but not all: of the Catalan interurban crashes of 2016-2025 the records code one of 241
# on the N-150, 17 of 41 on the N-152 and 78 of 1,060 on the old sections of N- roads with a letter
# after the number (such as the N-141C and the N-340A) as on the State's roads, and the State's
# roads in Catalonia include others (B-23, B-30, T-11, LL-11 and the B-10 and B-20 outside Barcelona
# city). These names only count the owner codes of :func:`recodings_by_year`; they decide no
# crash's owner or network.
STATE_NAMED_ROAD = r"^(?:A|AP|N)-[0-9IVX]"
# The Generalitat's basic network, the C- roads.
GENERALITAT_ROAD = r"^C-[0-9]"
# A road's name with a number, anywhere in Spain: letters and a number in Arabic numerals (N-634,
# BI-637, LU-P-1601, RM-E22, or a name written without its hyphen) or Roman ones (N-II, AS-I).
# Names without a number ("No inventariada", "S/D", a track's name) do not match. The one pattern
# for a numbered road of any region: the counts of :func:`recodings_by_year` and
# :func:`detector_table` and ``road_class.numbered_name`` read it. It decides no crash's network,
# which :func:`on_measured_network` alone decides.
NUMBERED_NAME = r"^[A-Z]{1,4}(?:-[A-Z]{1,2}-?|-)?[0-9]|^[A-Z]{1,4}-[IVX]+[A-Z]?$"

# Barcelona city (INE municipality code, as the model reads it) and its rondes, the ring roads B-10
# and B-20.
BARCELONA_CITY = features.BARCELONA_CITY
RONDES = r"^B-(?:10|20)\b"
# The zone codes (``ZONA``): an interurban road, an urban crossing (a road through a town), a street
# and an urban motorway or dual carriageway.
INTERURBAN_ZONE = 1
URBAN_CROSSING_ZONE = 2
STREET_ZONE = 3
URBAN_MOTORWAY_ZONE = 4
# A year whose records code more than this share of the named crashes on the rondes inside
# Barcelona city as on urban crossings codes the rondes as urban roads (:func:`rondes_coded_urban`).
RONDES_URBAN_SHARE = 0.5


def _road_names(frame: pd.DataFrame) -> pd.Series:
    return frame["CARRETERA"].astype("string").str.strip().str.upper()


def _named(frame: pd.DataFrame, pattern: str) -> pd.Series:
    return _road_names(frame).str.match(pattern).fillna(False).astype(bool)


def catalan(frame: pd.DataFrame) -> pd.Series:
    """Whether each crash is in one of the four Catalan provinces."""
    return pd.to_numeric(frame.COD_PROVINCIA, errors="coerce").isin(CATALAN_PROVINCES).astype(bool)


def _barcelona_city(frame: pd.DataFrame) -> pd.Series:
    city = frame["COD_MUNICIPIO"].astype("string").str.strip().eq(BARCELONA_CITY)
    return city.fillna(False).astype(bool)


def city_rondes(frame: pd.DataFrame) -> pd.Series:
    """The crashes on Barcelona's rondes inside the city, named by their road. The city runs the
    rondes inside its bounds, and the records code most of their crashes there as on a
    municipality's or another body's road; outside the city they code most as on the State's."""
    return (_barcelona_city(frame) & _named(frame, RONDES)).rename("city_ronda")


def numbered_network_road(frame: pd.DataFrame) -> pd.Series:
    """The Catalan crashes on a numbered road of the State, the Generalitat or a Diputació, read
    from the road's name (:data:`NUMBERED_ROAD`), Barcelona's rondes inside the city excepted
    (:func:`city_rondes`)."""
    numbered = catalan(frame) & _named(frame, NUMBERED_ROAD)
    return (numbered & ~city_rondes(frame)).rename("numbered_network_road")


# The three Basque provinces (Álava, Gipuzkoa, Bizkaia), whose records the Basque traffic authority
# supplies.
BASQUE_PROVINCES = tuple(int(code) for code in features.BASQUE_PROVINCES)
# A numbered road as the Basque records name it: A-, AP- and N- roads, and the provincial councils'
# roads of Bizkaia (BI-) and Gipuzkoa (GI-); Álava's are A- roads. Roads the records do not name
# ("No inventariada") do not match: a few per cent of the interurban crashes in every year from
# 2017, but in 2016 most of Álava's and Gipuzkoa's, whose records that year name no GI- road and no
# A- road but the A-1.
BASQUE_NUMBERED_ROAD = r"^(?:A|AP|N|BI|GI)-[0-9IVX]"


# The three Basque capitals (INE municipality code and name), whose crashes in towns
# :func:`recodings_by_year` counts apart.
BASQUE_CAPITALS = {
    "vitoria_gasteiz": ("01059", "Vitoria-Gasteiz"),
    "donostia": ("20069", "Donostia/San Sebastián"),
    "bilbao": ("48020", "Bilbao"),
}


def basque(frame: pd.DataFrame) -> pd.Series:
    """Whether each crash is in one of the three Basque provinces."""
    return pd.to_numeric(frame.COD_PROVINCIA, errors="coerce").isin(BASQUE_PROVINCES).astype(bool)


def basque_numbered_road(frame: pd.DataFrame) -> pd.Series:
    """The Basque crashes on a numbered road, read from the road's name
    (:data:`BASQUE_NUMBERED_ROAD`). The Basque records code the owner of the same road differently
    from year to year (``road_class.basque_owner_coding``): the N- roads to a provincial council
    until 2020 and to another body from 2021, and about a tenth of the interurban crashes on
    numbered roads to a municipality in 2017-2020. The Ministry's yearbook counts the traffic of
    the Basque provincial councils' networks with the regional networks' (note (2) of table
    1.2.13)."""
    return (basque(frame) & _named(frame, BASQUE_NUMBERED_ROAD)).rename("basque_numbered_road")


# The rules that put a crash on the measured networks by its road's name, each for the records of
# one region whose owner code does not follow the road: the Catalan provinces' records, which code
# it by the outcome (:func:`numbered_network_road`), and the Basque provinces', which code the same
# road's owner differently from year to year (:func:`basque_numbered_road`). A rule for another
# region's records is added here, and nowhere else, so that the comparison of road types
# (``road_class.km_coverage``), the share of interurban deaths outside the networks
# (``risk_trends.interurban_network_coverage``) and the owner-coding tables
# (``road_class.owner_coding``, ``road_class.basque_owner_coding``) keep reading one rule.
NAME_RULES = (numbered_network_road, basque_numbered_road)


def on_measured_network(frame: pd.DataFrame) -> pd.Series:
    """Whether each crash is on a road of the networks whose kilometres table 1.2.14 measures, those
    of the State, the autonomous communities and the provincial councils.

    By the owner code (:data:`NETWORK_OWNERS`), and by the road's name where a rule of
    :data:`NAME_RULES` reads it: in the four Catalan provinces (:func:`numbered_network_road`) and
    the three Basque provinces (:func:`basque_numbered_road`), in every year. The Catalan records
    code the owner by the outcome: in 2016-2024 they code two thirds of the non-fatal interurban
    crashes on numbered roads as on a municipality's or another body's road, against a fifth of the
    fatal ones (a few per cent of both elsewhere), and in 2025 they code nearly every crash on the
    State's roads, and most deaths on the Generalitat's C- roads, as another body's, keeping the
    State's code almost only for crashes with a death or a hospital admission. Read by its code,
    the owner would take most non-fatal crashes, and in 2025 many deaths, off networks whose
    kilometres are counted. The Basque records code the same road's owner differently from year to
    year, so read by its code the same road would leave the networks in some years. Roads without
    a number, and Barcelona's rondes inside the city, keep the owner code."""
    owner = pd.to_numeric(frame.TITULARIDAD_VIA, errors="coerce")
    inside = owner.isin(NETWORK_OWNERS).fillna(False).astype(bool)
    for rule in NAME_RULES:
        inside = inside | rule(frame).to_numpy(dtype=bool)
    return inside.rename("on_measured_network")


# ----------------------------------------------------------------------------- 2025 recodings


def rondes_urban_years(frame: pd.DataFrame) -> list[int]:
    """The years whose records code more than :data:`RONDES_URBAN_SHARE` of the named crashes on
    the rondes inside Barcelona city as on urban crossings: 2025 alone."""
    rondes = city_rondes(frame)
    zone = pd.to_numeric(frame.ZONA[rondes], errors="coerce")
    year = pd.to_numeric(frame.ANYO[rondes], errors="coerce").astype(int)
    share = zone.eq(URBAN_CROSSING_ZONE).groupby(year).mean()
    return [int(y) for y in share.index[share > RONDES_URBAN_SHARE]]


def rondes_coded_urban(frame: pd.DataFrame) -> pd.Series:
    """The crashes on Barcelona's rondes, named by their road, that the records of the years that
    code the rondes as urban roads (:func:`rondes_urban_years`) put on an urban crossing or an urban
    motorway, inside Barcelona city or outside it.

    The records code the crashes on the B-10 and B-20 as on interurban roads in 2016-2024 (all but
    two of those outside the city). In 2025 they code nearly all of those in the city as on urban
    crossings, with the road type of an urban street, and nearly half of those on the sections
    outside it as on urban motorways or dual carriageways; inside the city they name the road until
    October 2025 and on no crash afterwards, and outside it in every month. The association
    analysis, the road-type comparison and the share of interurban deaths outside the measured
    networks read the named ones as on interurban roads, their zone in the other years
    (:func:`read_as_interurban`, ``features.zone_codes``); the unnamed ones cannot be told from
    other crashes, so no rule recovers them: inside the city the records name the road on 281
    crashes in 2025, none after October, against 574 in 2024 (``barcelona_rondes_crashes`` of
    :func:`recodings_by_year`). DGT's zone split, its yearbook's and the processed table's, keeps
    them where DGT puts them."""
    zone = pd.to_numeric(frame.ZONA, errors="coerce")
    urban = zone.isin([URBAN_CROSSING_ZONE, URBAN_MOTORWAY_ZONE]).fillna(False).astype(bool)
    year = pd.to_numeric(frame.ANYO, errors="coerce")
    in_years = year.isin(rondes_urban_years(frame)).fillna(False).astype(bool)
    return (_named(frame, RONDES) & urban & in_years).rename("ronda_coded_urban")


# DGT's grouped zone (``ZONA_AGRUPADA``) of an interurban road.
INTERURBAN_GROUP = 1


def read_as_interurban(frame: pd.DataFrame) -> pd.Series:
    """Whether each crash is on an interurban road as the study reads the zone: DGT's grouped zone,
    and the named crashes on Barcelona's rondes that the records of the years that code them as
    urban roads put in an urban zone (:func:`rondes_coded_urban`). The road-type comparison and the
    share of interurban deaths outside the measured networks read this one rule, and the association
    analysis reads the same rondes as on interurban roads (``features.zone_codes``)."""
    group = pd.to_numeric(frame.ZONA_AGRUPADA, errors="coerce").eq(INTERURBAN_GROUP)
    group = group.fillna(False).astype(bool)
    return (group | rondes_coded_urban(frame).to_numpy(dtype=bool)).rename("read_as_interurban")


# The circumstance fields the placeholder records leave "not specified" (999).
PLACEHOLDER_FIELDS = ("CONDICION_ILUMINACION", "CONDICION_METEO", "CONDICION_FIRME")


def placeholder_pattern(frame: pd.DataFrame) -> pd.Series:
    """The records, in any province, with placeholders for the crash's circumstances: lighting,
    weather and road surface all "not specified", and a death within 30 days but none within 24
    hours. The study counts those of the Catalan provinces as deaths and not as crashes
    (:func:`placeholder_records`); :func:`detector_table` counts them in every province and year,
    so that :func:`detector_checks` stops the build if one appears outside those provinces."""
    unspecified = pd.concat(
        [
            pd.to_numeric(frame[c], errors="coerce").eq(codes.NOT_SPECIFIED_CODE)
            for c in PLACEHOLDER_FIELDS
        ],
        axis=1,
    ).all(axis=1)
    later = pd.to_numeric(frame.TOTAL_MU30DF, errors="coerce").fillna(0).gt(0)
    first_day = pd.to_numeric(frame.TOTAL_MU24H, errors="coerce").fillna(0).gt(0)
    return (unspecified & later & ~first_day).fillna(False).astype(bool).rename("placeholder")


def placeholder_records(frame: pd.DataFrame) -> pd.Series:
    """The Catalan records with placeholders for the crash's circumstances
    (:func:`placeholder_pattern`).

    There are none until 2024 and 14 in 2025 (11 in Barcelona and 3 in Girona), all with one
    victim, who died after the first day, and one vehicle; none of them records a victim within
    the first 24 hours, which every other record of 2016-2025 but one does. They give a crash type
    and the road user killed, and three of them a numbered road, but their lighting, weather and
    road surface are "not specified", ten give the hour as 0 and eleven name no road. Their
    circumstances are placeholders, so the study counts their deaths and does not count them as
    crashes: the crash explorer (``crash_cells``) and the comparison of road types
    (``road_class.crashes``) count their deaths and no injury crash for them, the share of
    interurban deaths outside the measured networks counts their deaths in neither group, most of
    them naming no road, and the association analysis leaves them out
    (``features.model_crashes``). DGT's published totals, which the records are checked against,
    count them as crashes. :func:`detector_checks` holds the pattern to the Catalan provinces, one
    victim and the last year of the records."""
    return (catalan(frame) & placeholder_pattern(frame)).rename("placeholder_record")


RECODING_COLUMNS = [
    "ANYO",
    "MES",
    "COD_PROVINCIA",
    "COD_MUNICIPIO",
    "ISLA",
    "ZONA",
    "ZONA_AGRUPADA",
    "CARRETERA",
    "TIPO_VIA",
    "TITULARIDAD_VIA",
    *PLACEHOLDER_FIELDS,
    "TOTAL_MU24H",
    "TOTAL_MU30DF",
    "TOTAL_HG30DF",
]


def recodings_by_year(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The counts behind the coding changes DGT's 2025 records make, one row per year.

    * ``island_zero_mainland``: crashes outside the island provinces whose island field is the
      undocumented 0, out of ``mainland_crashes`` (``codes.status`` reads it there as "not
      applicable");
    * the Catalan provinces' interurban crashes on roads named A-, AP- or N-
      (:data:`STATE_NAMED_ROAD`): ``catalan_state_road_crashes``, ``catalan_state_road_coded_state``
      those coded as on the State's, and ``catalan_state_road_severe`` and
      ``catalan_state_road_severe_coded_state`` those with a death or a hospital admission within
      30 days;
    * their interurban deaths on the Generalitat's C- roads (:data:`GENERALITAT_ROAD`):
      ``catalan_c_road_deaths``, ``catalan_c_road_deaths_regional`` those coded as on an autonomous
      community's road and ``catalan_c_road_deaths_local_other`` those coded as on a
      municipality's or another body's;
    * their interurban crashes on numbered roads (:func:`numbered_network_road`):
      ``catalan_numbered_crashes`` and ``catalan_numbered_fatal``, and ``catalan_numbered_read_in``,
      ``catalan_numbered_fatal_read_in`` and ``catalan_numbered_deaths_read_in``, those whose owner
      code is outside :data:`NETWORK_OWNERS`, which :func:`on_measured_network` puts on the
      measured networks by the road's name; and their interurban crashes on roads they do not name
      ("No inventariada"), ``catalan_unnamed_fatal`` with a death within 30 days and
      ``catalan_unnamed_other`` without, and ``catalan_unnamed_fatal_on_networks`` and
      ``catalan_unnamed_other_on_networks`` those coded to an owner of :data:`NETWORK_OWNERS`,
      which, set against the same shares on the numbered roads they name, show whether those
      unnamed roads carry a number;
    * ``barcelona_rondes_crashes``, crashes on Barcelona's rondes inside the city named by their
      road (:func:`city_rondes`), ``barcelona_rondes_urban_crossing`` those coded as on an urban
      crossing, ``barcelona_rondes_last_month`` the last month with one, and
      ``barcelona_urban_crossing``, the city's crashes coded as on an urban crossing;
      ``rondes_outside_crashes``, the named crashes on the rondes outside the city, and
      ``rondes_outside_urban`` those coded as on an urban crossing or an urban motorway; and
      ``rondes_read_interurban``, all those :func:`rondes_coded_urban` reads as interurban;
    * ``catalan_named_crashes``, the Catalan crashes outside Barcelona city on numbered roads, the
      rondes aside, ``catalan_named_urban_crossing`` those coded as on an urban crossing and
      ``catalan_named_crossing_deaths`` their deaths within 30 days; ``rest_named_crashes`` and
      ``rest_named_urban_crossing``, the same outside Catalonia (:data:`NUMBERED_NAME`), which
      :func:`urban_crossing_falls` reads; ``catalan_crossing_crashes``, all the Catalan crashes
      outside Barcelona city coded as on an urban crossing, the rondes aside, and
      ``catalan_crossing_unnamed`` those on a road the records do not name ("No inventariada");
      ``catalan_crossings``, every Catalan crash coded as on an urban crossing, Barcelona city's
      and the rondes' included, ``catalan_crossing_other`` and ``catalan_crossing_street``
      those whose road type is in the "other" group or is an urban street
      (``derive.ROAD_GROUP_BY_TYPE``), and ``catalan_crossing_street_rondes`` those of the latter
      on Barcelona's rondes inside the city: the records code the crossings off conventional
      roads as urban streets until 2022, as "other" in 2023-2024 and as urban streets again in
      2025;
    * ``catalan_interurban_crashes``, the Catalan crashes outside Barcelona city in DGT's interurban
      zone, the rondes aside, and ``catalan_interurban_unnamed`` those on a road the records do not
      name;
      ``rest_interurban_crashes`` and ``rest_interurban_unnamed``, the same outside Catalonia; and
      ``catalan_deaths_outside``, the Catalan deaths that the share of interurban deaths outside the
      measured networks counts outside them (read as interurban, :func:`read_as_interurban`, and
      off the networks, :func:`on_measured_network`), ``catalan_deaths_outside_unnamed`` those on a
      road the records do not name;
    * ``placeholder_records`` and ``placeholder_deaths`` (:func:`placeholder_records`), and
      ``placeholder_deaths_interurban``, the deaths among them read as interurban, which the share
      of interurban deaths outside the measured networks counts in neither group, and
      ``placeholder_deaths_interurban_unnamed`` those on a road the records do not name;
    * ``basque_interurban_crashes``, ``basque_urban_crashes`` and ``basque_deaths``, the Basque
      provinces' crashes by DGT's zone and their deaths within 30 days, ``basque_urban_<capital>``
      the urban crashes of each of the three capitals (:data:`BASQUE_CAPITALS`), and
      ``urban_crashes`` Spain's crashes in DGT's urban zone;
    * ``island_crashes``, the crashes in the island provinces, and ``island_zero_islands`` and
      ``island_empty_islands`` those whose island field is 0 or empty there (``codes.status`` reads
      both as the island not recorded);
    * ``barcelona_interurban_zone``, Barcelona city's crashes in DGT's interurban zone, and
      ``barcelona_read_interurban``, those the study reads as interurban (:func:`read_as_interurban`).

    ``crashes`` counts every record of the year, as DGT's published totals do. The other counts of
    crashes count the placeholder records as none, as the analyses do, and the deaths count every
    record's.
    """
    if frame is None:
        frame = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=RECODING_COLUMNS)
    province = pd.to_numeric(frame.COD_PROVINCIA, errors="coerce")
    year = pd.to_numeric(frame.ANYO, errors="coerce").astype(int)
    island = pd.to_numeric(frame.ISLA, errors="coerce")
    mainland = ~province.isin(codes.ISLAND_PROVINCES)
    in_catalonia = catalan(frame)
    interurban = pd.to_numeric(frame.ZONA_AGRUPADA, errors="coerce").eq(1).fillna(False)
    owner = pd.to_numeric(frame.TITULARIDAD_VIA, errors="coerce")
    deaths = pd.to_numeric(frame.TOTAL_MU30DF, errors="coerce").fillna(0)
    admitted = pd.to_numeric(frame.TOTAL_HG30DF, errors="coerce").fillna(0)
    fatal = deaths.gt(0)
    severe = fatal | admitted.gt(0)
    state = in_catalonia & interurban & _named(frame, STATE_NAMED_ROAD)
    coded_state = state & owner.eq(STATE_OWNER)
    c_road = in_catalonia & interurban & _named(frame, GENERALITAT_ROAD)
    local_other = owner.isin([MUNICIPAL_OWNER, OTHER_OWNER]).fillna(False)
    numbered = interurban & numbered_network_road(frame)
    read_in = numbered & ~owner.isin(NETWORK_OWNERS).fillna(False)
    unnamed = (
        in_catalonia
        & interurban
        & frame.CARRETERA.astype("string").str.strip().eq(codes.NO_ROAD).fillna(False)
    )
    coded_on = owner.isin(NETWORK_OWNERS).fillna(False)
    city = _barcelona_city(frame)
    rondes = _named(frame, RONDES)
    zone = pd.to_numeric(frame.ZONA, errors="coerce")
    crossing = zone.eq(URBAN_CROSSING_ZONE).fillna(False)
    urban_road = zone.isin([URBAN_CROSSING_ZONE, URBAN_MOTORWAY_ZONE]).fillna(False)
    catalan_named = in_catalonia & ~city & _named(frame, NUMBERED_ROAD) & ~rondes
    rest_named = ~in_catalonia & _named(frame, NUMBERED_NAME)
    no_road = frame.CARRETERA.astype("string").str.strip().eq(codes.NO_ROAD).fillna(False)
    placeholders = placeholder_records(frame)
    road_group = derive.road_group(frame.TIPO_VIA).fillna("")
    basque = province.isin(BASQUE_PROVINCES)
    municipality = frame.COD_MUNICIPIO.astype("string").str.strip()
    islands = province.isin(codes.ISLAND_PROVINCES)
    read_interurban = read_as_interurban(frame)
    off_networks = read_interurban & ~on_measured_network(frame)
    parts = pd.DataFrame(
        {
            "crashes": True,
            "mainland_crashes": mainland,
            "island_zero_mainland": mainland & island.eq(0),
            "catalan_state_road_crashes": state,
            "catalan_state_road_coded_state": coded_state,
            "catalan_state_road_severe": state & severe,
            "catalan_state_road_severe_coded_state": coded_state & severe,
            "catalan_c_road_deaths": deaths.where(c_road, 0),
            "catalan_c_road_deaths_regional": deaths.where(c_road & owner.eq(REGIONAL_OWNER), 0),
            "catalan_c_road_deaths_local_other": deaths.where(c_road & local_other, 0),
            "catalan_numbered_crashes": numbered,
            "catalan_numbered_fatal": numbered & fatal,
            "catalan_numbered_read_in": read_in,
            "catalan_numbered_fatal_read_in": read_in & fatal,
            "catalan_numbered_deaths_read_in": deaths.where(read_in, 0),
            "catalan_unnamed_fatal": unnamed & fatal,
            "catalan_unnamed_fatal_on_networks": unnamed & fatal & coded_on,
            "catalan_unnamed_other": unnamed & ~fatal,
            "catalan_unnamed_other_on_networks": unnamed & ~fatal & coded_on,
            "barcelona_rondes_crashes": city & rondes,
            "barcelona_rondes_urban_crossing": city & rondes & crossing,
            "barcelona_urban_crossing": city & crossing,
            "rondes_outside_crashes": ~city & rondes,
            "rondes_outside_urban": ~city & rondes & urban_road,
            "rondes_read_interurban": rondes_coded_urban(frame),
            "catalan_named_crashes": catalan_named,
            "catalan_named_urban_crossing": catalan_named & crossing,
            "catalan_named_crossing_deaths": deaths.where(catalan_named & crossing, 0),
            "rest_named_crashes": rest_named,
            "rest_named_urban_crossing": rest_named & crossing,
            "catalan_crossing_crashes": in_catalonia & ~city & crossing & ~rondes,
            "catalan_crossing_unnamed": in_catalonia & ~city & crossing & no_road,
            "catalan_crossings": in_catalonia & crossing,
            "catalan_crossing_other": in_catalonia & crossing & road_group.eq("other"),
            "catalan_crossing_street": in_catalonia & crossing & road_group.eq("urban_street"),
            "catalan_crossing_street_rondes": city
            & rondes
            & crossing
            & road_group.eq("urban_street"),
            "catalan_interurban_crashes": in_catalonia & ~city & interurban & ~rondes,
            "catalan_interurban_unnamed": in_catalonia & ~city & interurban & no_road,
            "rest_interurban_crashes": ~in_catalonia & interurban,
            "rest_interurban_unnamed": ~in_catalonia & interurban & no_road,
            "catalan_deaths_outside": deaths.where(in_catalonia & off_networks & ~placeholders, 0),
            "catalan_deaths_outside_unnamed": deaths.where(
                in_catalonia & off_networks & no_road & ~placeholders, 0
            ),
            "placeholder_records": placeholders,
            "placeholder_deaths": deaths.where(placeholders, 0),
            "placeholder_deaths_interurban": deaths.where(placeholders & read_interurban, 0),
            "placeholder_deaths_interurban_unnamed": deaths.where(
                placeholders & read_interurban & no_road, 0
            ),
            "basque_interurban_crashes": basque & interurban,
            "basque_urban_crashes": basque & ~interurban,
            "basque_deaths": deaths.where(basque, 0),
            **{
                f"basque_urban_{key}": basque & ~interurban & municipality.eq(code).fillna(False)
                for key, (code, _) in BASQUE_CAPITALS.items()
            },
            "urban_crashes": ~interurban,
            "island_crashes": islands,
            "island_zero_islands": islands & island.eq(0).fillna(False),
            "island_empty_islands": islands & frame.ISLA.isna(),
            "barcelona_interurban_zone": city & zone.eq(INTERURBAN_ZONE).fillna(False),
            "barcelona_read_interurban": city & read_interurban,
        }
    )
    # The placeholder records count as deaths and not as crashes: every count of crashes but the
    # records' total leaves them out, and the deaths count them, except the deaths outside the
    # measured networks, which leave them out as the share of interurban deaths outside the
    # networks does.
    crash = ~placeholders.to_numpy(dtype=bool)
    for column in parts.columns:
        if column not in ("crashes", "placeholder_records") and "deaths" not in column:
            parts[column] = parts[column].where(crash, False)
    out = parts.groupby(year).sum().astype(int)
    month = pd.to_numeric(frame.MES, errors="coerce")
    named_city = city & rondes & pd.Series(crash, index=frame.index)
    out["barcelona_rondes_last_month"] = (
        month[named_city].groupby(year[named_city]).max().reindex(out.index).fillna(0).astype(int)
    )
    out.index.name = "year"
    return out.reset_index()


# ----------------------------------------------------------------------------- detectors
# The rules that find DGT's coding changes, each read on every year of the records, and the
# province-years each is expected to find: a year of records whose detectors find others stops
# the build (:func:`detector_checks`), so that the change is read before anything is published.

# A year whose Basque records hold this much fewer crashes in towns than the year before, while
# their interurban crashes change by less than ``BASQUE_STEADY``, is flagged by
# :func:`basque_town_falls`: the pages caveat it and :func:`write` warns, but it stops nothing.
BASQUE_URBAN_FALL = 1 / 6
BASQUE_STEADY = 0.05


def basque_town_falls(recodings: pd.DataFrame) -> list[dict[str, Any]]:
    """The years whose Basque records hold far fewer crashes in towns than the year before while
    their interurban crashes hold steady, from :func:`recodings_by_year`'s table.

    For each: the year, the fall in whole per cent (``fall``), and as (year before, year) pairs the
    crashes in towns (``urban``) and on interurban roads (``interurban``), those of each capital
    (``capitals``, by name, :data:`BASQUE_CAPITALS`) and of the three together
    (``capitals_total``), those of the other Basque towns (``rest``) and Spain's crashes in towns
    (``spain_urban``). Such a fall is caveated, not read as a change in safety: part of it can be in
    the recording, as the capitals' months and the crashes with a death or an admission among them
    show (``dgt_places.fall_recording``)."""
    table = recodings.set_index("year").sort_index()
    urban = table.basque_urban_crashes / table.basque_urban_crashes.shift() - 1
    interurban = table.basque_interurban_crashes / table.basque_interurban_crashes.shift() - 1
    years = urban.index[(urban < -BASQUE_URBAN_FALL) & (interurban.abs() < BASQUE_STEADY)]
    out: list[dict[str, Any]] = []
    for year in years:
        now, before = table.loc[year], table.loc[year - 1]

        def pair(column: str) -> tuple[int, int]:
            return int(before[column]), int(now[column])

        capitals = {name: pair(f"basque_urban_{key}") for key, (_, name) in BASQUE_CAPITALS.items()}
        total = tuple(sum(values) for values in zip(*capitals.values()))
        urban_pair = pair("basque_urban_crashes")
        out.append(
            {
                "year": int(year),
                "fall": round(-float(urban.loc[year]) * 100),
                "urban": urban_pair,
                "interurban": pair("basque_interurban_crashes"),
                "capitals": capitals,
                "capitals_total": total,
                "rest": (urban_pair[0] - total[0], urban_pair[1] - total[1]),
                "spain_urban": pair("urban_crashes"),
            }
        )
    return out


# A year whose Catalan records code as on urban crossings a share of their crashes on numbered
# roads (outside Barcelona city, the rondes aside) below ``URBAN_CROSSING_FALL`` of the lowest share
# of the reference years, while the rest of Spain's share stays within its range of those years, is
# flagged by :func:`urban_crossing_falls`. The reference years are the years since the records last
# coded no such crash, less those the rule flags, and the rule needs ``URBAN_CROSSING_YEARS`` of
# them.
URBAN_CROSSING_FALL = 0.75
URBAN_CROSSING_YEARS = 3


def urban_crossing_falls(recodings: pd.DataFrame) -> pd.DataFrame:
    """The Catalan records' share of their crashes on numbered roads coded as on urban crossings,
    read on every year against the years before, from :func:`recodings_by_year`'s table; one row
    per year.

    ``share`` is the share outside Barcelona city, the rondes aside (``catalan_named_*``), and
    ``rest_share`` the same share in the rest of Spain (``rest_named_*``). ``reference`` holds the
    years the year is read against: those since the records last coded no such crash (2017-2019,
    when they named no road on an urban crossing), less the years the rule flags, so that a change
    that lasts is flagged in every year it lasts. ``threshold`` is :data:`URBAN_CROSSING_FALL` of
    their lowest share, and ``rest_low`` and ``rest_high`` the rest of Spain's range in them; all
    three are empty where there are fewer than :data:`URBAN_CROSSING_YEARS` reference years, so the
    rule is first read on 2023. ``flagged`` marks a year whose share is below the threshold while
    the rest of Spain's is within its range: in 2016-2025, 2025 alone (6.1% against a threshold of
    8.0%). 2023's share, 10.6%, is below the lowest of 2020-2022, 11.5%, but above the threshold.
    """
    table = recodings.set_index("year").sort_index()
    share = table.catalan_named_urban_crossing / table.catalan_named_crashes
    rest = table.rest_named_urban_crossing / table.rest_named_crashes
    flagged: list[int] = []
    rows = []
    for year in table.index:
        before = table.loc[: year - 1]
        none = before.index[before.catalan_named_urban_crossing == 0]
        start = int(none.max()) + 1 if len(none) else int(table.index.min())
        reference = [int(y) for y in before.index if y >= start and int(y) not in flagged]
        row: dict[str, Any] = {
            "year": int(year),
            "share": float(share.loc[year]),
            "rest_share": float(rest.loc[year]),
            "reference": reference,
            "threshold": np.nan,
            "rest_low": np.nan,
            "rest_high": np.nan,
            "flagged": False,
        }
        if len(reference) >= URBAN_CROSSING_YEARS:
            row["threshold"] = URBAN_CROSSING_FALL * float(share.loc[reference].min())
            row["rest_low"] = float(rest.loc[reference].min())
            row["rest_high"] = float(rest.loc[reference].max())
            row["flagged"] = bool(
                row["share"] < row["threshold"]
                and row["rest_low"] <= row["rest_share"] <= row["rest_high"]
            )
        if row["flagged"]:
            flagged.append(int(year))
        rows.append(row)
    return pd.DataFrame(rows)


# The share of a province-year's interurban crashes on roads named A-, AP- or N- that its records
# code as on a road off the measured networks (a municipality's, another body's or none) above which
# :func:`state_roads_coded_other` flags it.
STATE_ROADS_OFF_SHARE = 0.5
# A region's records recode the owner of its numbered roads in a year (:func:`owner_recodes`) when
# they code at least ``OWNER_RECODE_MIN`` of its interurban crashes on numbered roads as off the
# measured networks, more than ``OWNER_RECODE_FACTOR`` times as many as in any of the
# ``OWNER_RECODE_YEARS`` years before.
OWNER_RECODE_MIN = 10
OWNER_RECODE_FACTOR = 4
OWNER_RECODE_YEARS = 3
# The share of the crashes outside the island provinces above which a year's records give the
# island code 0 there (:func:`detector_checks`).
ISLAND_ZERO_SHARE = 0.01
# The restricted visibility, whose code for other restrictions says "unknown" in some province-years
# (``codes.UNKNOWN_BY_OTHER_CODE``).
VISIBILITY = "VISIB_RESTRINGIDA_POR"

DETECTOR_COLUMNS = [
    "ANYO",
    "COD_PROVINCIA",
    "COD_MUNICIPIO",
    "ISLA",
    "ZONA",
    "ZONA_AGRUPADA",
    "CARRETERA",
    "TITULARIDAD_VIA",
    "TIPO_VIA",
    VISIBILITY,
    *PLACEHOLDER_FIELDS,
    "TOTAL_MU24H",
    "TOTAL_MU30DF",
    "TOTAL_VICTIMAS_30DF",
    "TIPO_ACCIDENTE",
    "TOTAL_VEHICULOS",
]


def detector_table(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The counts behind the detectors of DGT's coding changes, one row per province and year
    (``dgt_audit_detectors``), so that each detector can be read, and its expected province-years
    checked, on every year of the records.

    * ``street_crashes`` in the street zone, ``street_coded_other`` those coded road type 14,
      "other", ``street_read_as_street`` those ``features.streets_coded_other`` reads as urban
      streets (``streets_coded_other``: the province-year codes its streets so), and
      ``street_owner_not_specified`` those whose road's owner is "not specified" (999);
    * ``state_road_crashes``, the interurban crashes on roads named A-, AP- or N-
      (:data:`STATE_NAMED_ROAD`), ``state_road_coded_state`` those coded as the State's,
      ``state_road_coded_off`` those coded off the measured networks (a municipality's, another
      body's or none) and ``state_road_on_networks`` those the one road-owner rule puts on them
      (:func:`on_measured_network`); ``state_roads_coded_other`` flags the province-years whose
      records code more than :data:`STATE_ROADS_OFF_SHARE` of them off the networks;
    * ``numbered_crashes``, the interurban crashes on a road whose name carries a number
      (:data:`NUMBERED_NAME`), ``numbered_coded_off`` those coded off the measured networks and
      ``numbered_deaths_outside`` the deaths of those the one rule leaves off them, which
      :func:`owner_recodes` reads region by region; ``name_rule`` says whether a rule of
      :data:`NAME_RULES` reads the province's records;
    * ``placeholder_records``, the records with placeholders for the crash's circumstances in any
      province (:func:`placeholder_pattern`), and ``placeholder_single``, those with one victim, one
      death and one vehicle;
    * ``island_zero`` and ``island_empty``, the crashes whose island field is 0 or empty;
    * ``visibility_other``, ``visibility_unknown`` and ``visibility_not_specified``, the crashes
      whose restricted visibility is "other restrictions" (17), "unknown" (18) and "not specified"
      (999), and ``visibility_other_unknown``, whether the province-year gives the first code to so
      many of its crashes that it is read as "unknown" (``codes.coded_unknown_otherwise``);
    * ``pedestrian_crashes``, the crashes with a pedestrian struck, and ``pedestrian_one_vehicle``
      those with one vehicle; ``pedestrians_among_vehicles`` flags the province-years that count
      the pedestrians among the vehicles (``features.pedestrians_among_vehicles``), whose vehicle
      count the severity regressions leave unread in those crashes.

    Interurban is as the study reads it (:func:`read_as_interurban`). The records with placeholders
    count only in their own columns, in every province: ``crashes`` and every other count of
    crashes leave them out, so that ``crashes`` and ``placeholder_records`` add up to DGT's records,
    and a province outside Catalonia that held one would be seen (:func:`detector_checks`)."""
    if frame is None:
        frame = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=DETECTOR_COLUMNS)
    province = pd.to_numeric(frame.COD_PROVINCIA, errors="coerce").astype(int)
    year = pd.to_numeric(frame.ANYO, errors="coerce").astype(int)
    zone = pd.to_numeric(frame.ZONA, errors="coerce")
    road = pd.to_numeric(frame.TIPO_VIA, errors="coerce")
    owner = pd.to_numeric(frame.TITULARIDAD_VIA, errors="coerce")
    island = pd.to_numeric(frame.ISLA, errors="coerce")
    deaths = pd.to_numeric(frame.TOTAL_MU30DF, errors="coerce").fillna(0)
    visibility = pd.to_numeric(frame[VISIBILITY], errors="coerce")
    vehicles = pd.to_numeric(frame.TOTAL_VEHICULOS, errors="coerce")
    placeholders = placeholder_pattern(frame).to_numpy(dtype=bool)
    crashes = ~placeholders
    struck = features.pedestrian_struck(frame).to_numpy(dtype=bool) & crashes
    interurban = read_as_interurban(frame).to_numpy(dtype=bool) & crashes
    off = ~owner.isin(NETWORK_OWNERS).fillna(False).to_numpy(dtype=bool)
    on = on_measured_network(frame).to_numpy(dtype=bool)
    read_by_name = np.zeros(len(frame), dtype=bool)
    for rule in NAME_RULES:
        read_by_name |= rule(frame).to_numpy(dtype=bool)
    street = zone.eq(STREET_ZONE).fillna(False).to_numpy(dtype=bool) & crashes
    state = interurban & _named(frame, STATE_NAMED_ROAD).to_numpy(dtype=bool)
    numbered = interurban & _named(frame, NUMBERED_NAME).to_numpy(dtype=bool)
    single = (
        (
            pd.to_numeric(frame.TOTAL_VICTIMAS_30DF, errors="coerce").eq(1)
            & vehicles.eq(1)
            & deaths.eq(1)
        )
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    parts = pd.DataFrame(
        {
            "province": province.to_numpy(),
            "year": year.to_numpy(),
            "crashes": crashes,
            "street_crashes": street,
            "street_coded_other": street
            & road.eq(features.OTHER_ROAD_CODE).fillna(False).to_numpy(dtype=bool),
            "street_read_as_street": features.streets_coded_other(frame).to_numpy(dtype=bool)
            & crashes,
            "street_owner_not_specified": street
            & owner.eq(codes.NOT_SPECIFIED_CODE).fillna(False).to_numpy(dtype=bool),
            "state_road_crashes": state,
            "state_road_coded_state": state
            & owner.eq(STATE_OWNER).fillna(False).to_numpy(dtype=bool),
            "state_road_coded_off": state & off,
            "state_road_on_networks": state & on,
            "numbered_crashes": numbered,
            "numbered_coded_off": numbered & off,
            "numbered_deaths_outside": deaths.where(numbered & ~on, 0).to_numpy(),
            "read_by_name": read_by_name,
            "placeholder_records": placeholders,
            "placeholder_single": placeholders & single,
            "island_zero": island.eq(0).fillna(False).to_numpy(dtype=bool) & crashes,
            "island_empty": frame.ISLA.isna().to_numpy() & crashes,
            **{
                f"visibility_{name}": visibility.eq(code).fillna(False).to_numpy(dtype=bool)
                & crashes
                for name, code in (
                    ("other", codes.UNKNOWN_BY_OTHER_CODE[VISIBILITY]),
                    ("unknown", codes.EXPLICIT_UNKNOWN[VISIBILITY]),
                    ("not_specified", codes.NOT_SPECIFIED_CODE),
                )
            },
            "visibility_other_unknown": codes.coded_unknown_otherwise(
                VISIBILITY, frame[VISIBILITY], frame.COD_PROVINCIA, frame.ANYO
            ).to_numpy(dtype=bool),
            "pedestrian_crashes": struck,
            "pedestrian_one_vehicle": struck & vehicles.eq(1).fillna(False).to_numpy(dtype=bool),
            "pedestrian_not_read": features.pedestrians_among_vehicles(frame).to_numpy(dtype=bool)
            & crashes,
        }
    )
    out = parts.groupby(["province", "year"]).sum().astype(int).reset_index()
    names = codes.labels_for("COD_PROVINCIA")
    out.insert(1, "province_name", [names.get(str(p), str(p)) for p in out.province])
    out.insert(2, "community", regions.community(out.province).astype(str).to_numpy())
    read = out.groupby("province").read_by_name.sum()
    out["name_rule"] = out.province.map(read.gt(0)).astype(bool)
    out = out.drop(columns="read_by_name")
    out["streets_coded_other"] = out.street_read_as_street > 0
    out["visibility_other_unknown"] = out.visibility_other_unknown > 0
    out["state_roads_coded_other"] = out.state_road_coded_off > (
        STATE_ROADS_OFF_SHARE * out.state_road_crashes
    )
    out["pedestrians_among_vehicles"] = out.pop("pedestrian_not_read") > 0
    return out.sort_values(["province", "year"]).reset_index(drop=True)


def state_roads_coded_other(table: pd.DataFrame) -> pd.DataFrame:
    """The province-years whose records code most interurban crashes on roads named A-, AP- or N-
    as off the measured networks (``state_roads_coded_other`` of :func:`detector_table`).

    Most of these roads are the State's, coded so in 80-87% of the Catalan crashes on them a year in
    2016-2024 and 4-10% in 2025, province by province. Elsewhere such names do not always mean the
    State's road (the Basque provincial councils' A-, AP- and N- roads, Andalusia's and Aragon's
    A- roads, Navarre's), so the rule asks whether the owner code puts the crashes on the networks
    whose kilometres are measured at all. It finds the four Catalan provinces in 2025 and the
    Basque provinces of Gipuzkoa from 2021 and Bizkaia from 2022, whose N- roads are coded to
    another body; the one road-owner rule (:func:`on_measured_network`) reads every one of those
    crashes as on the networks by its road's name, which :func:`detector_checks` requires of every
    province-year the rule finds."""
    return table[table.state_roads_coded_other.astype(bool)].reset_index(drop=True)


def owner_recodes(table: pd.DataFrame) -> pd.DataFrame:
    """The region-years whose records, in the provinces no name rule reads, recode the owner of
    their numbered roads: they code at least :data:`OWNER_RECODE_MIN` of the region's interurban
    crashes on numbered roads as off the measured networks, more than :data:`OWNER_RECODE_FACTOR`
    times as many as in any of the :data:`OWNER_RECODE_YEARS` years before (from
    :func:`detector_table`). One row per region and year: the crashes on numbered roads, those coded
    off the networks that year (``coded_off``), the most of the years before (``before_max``) and
    the next year's (``after``, empty in the last year), and the deaths the owner code leaves off
    the networks (``deaths_outside``). In 2016-2025 the rule finds the Balearic Islands', the Canary
    Islands' and Navarre's records of 2019, whose roads go back to their usual owner codes the year
    after; there the owner code decides, so those crashes are off the networks."""
    rows = table[~table.name_rule.astype(bool)]
    counts = rows.groupby(["community", "year"])[
        ["numbered_crashes", "numbered_coded_off", "numbered_deaths_outside"]
    ].sum()
    out = []
    for community, part in counts.groupby(level="community", sort=True):
        part = part.droplevel("community").sort_index()
        coded = part.numbered_coded_off
        for year in part.index:
            before = coded.loc[year - OWNER_RECODE_YEARS : year - 1]
            count = int(coded.loc[year])
            if before.empty or count < OWNER_RECODE_MIN:
                continue
            if count <= OWNER_RECODE_FACTOR * int(before.max()):
                continue
            out.append(
                {
                    "community": community,
                    "year": int(year),
                    "numbered_crashes": int(part.numbered_crashes.loc[year]),
                    "coded_off": count,
                    "before_max": int(before.max()),
                    "after": float(coded.loc[year + 1]) if year + 1 in coded.index else np.nan,
                    "deaths_outside": int(part.numbered_deaths_outside.loc[year]),
                }
            )
    columns = [
        "community",
        "year",
        "numbered_crashes",
        "coded_off",
        "before_max",
        "after",
        "deaths_outside",
    ]
    return pd.DataFrame(out, columns=columns)


def owner_code_rises(table: pd.DataFrame) -> pd.DataFrame:
    """Every region-year whose records, in the provinces no name rule reads, code at least
    :data:`OWNER_RECODE_MIN` of the region's interurban crashes on numbered roads as off the
    measured networks and more than in any of the :data:`OWNER_RECODE_YEARS` years before (from
    :func:`detector_table`), the rises :func:`owner_recodes` reads: one row per region and year,
    with the crashes on numbered roads, those coded off the networks (``coded_off``), the most of
    the years before (``before_max``), ``ratio``, the first over the second, and the deaths the
    owner code leaves off the networks (``deaths_outside``). The rule flags a rise only where
    ``ratio`` exceeds :data:`OWNER_RECODE_FACTOR` and leaves the others unflagged; the data page's
    Checks section names the largest of them by ``ratio`` in the latest year and before it."""
    rows = table[~table.name_rule.astype(bool)]
    counts = rows.groupby(["community", "year"])[
        ["numbered_crashes", "numbered_coded_off", "numbered_deaths_outside"]
    ].sum()
    out = []
    for community, part in counts.groupby(level="community", sort=True):
        part = part.droplevel("community").sort_index()
        coded = part.numbered_coded_off
        for year in part.index:
            before = coded.loc[year - OWNER_RECODE_YEARS : year - 1]
            count = int(coded.loc[year])
            if before.empty or count < OWNER_RECODE_MIN or count <= int(before.max()):
                continue
            out.append(
                {
                    "community": community,
                    "year": int(year),
                    "numbered_crashes": int(part.numbered_crashes.loc[year]),
                    "coded_off": count,
                    "before_max": int(before.max()),
                    "ratio": count / int(before.max()) if int(before.max()) else np.inf,
                    "deaths_outside": int(part.numbered_deaths_outside.loc[year]),
                }
            )
    columns = [
        "community",
        "year",
        "numbered_crashes",
        "coded_off",
        "before_max",
        "ratio",
        "deaths_outside",
    ]
    return pd.DataFrame(out, columns=columns)


def _run_to_last(years: list[int], last: int) -> bool:
    """Whether ``years`` are one run of consecutive years that ends in ``last``."""
    return bool(years) and sorted(years) == list(range(min(years), last + 1))


def detector_checks(
    table: pd.DataFrame, junctions: pd.DataFrame, recodings: pd.DataFrame
) -> dict[str, bool]:
    """The province-years each detector of DGT's coding changes is expected to find, from
    :func:`detector_table`'s table, :func:`junction_coding`'s (``junctions``) and
    :func:`recodings_by_year`'s, each claim read on every year of the records. A year of records
    that breaks one of these patterns stops the build until the change is read: the junction flag
    inverted in the four Catalan provinces together from one year to the last (2023-2025); their
    streets coded "other" in one year (2024); the pedestrians struck counted among the vehicles
    there in one year (2021); the roads named A-, AP- or N- coded off the measured
    networks only where a name rule reads the records back onto them, in the Catalan provinces
    together from one year to the last (2025); a region's recoding of its numbered roads' owner
    outside those provinces lasting one year (2019); the records with placeholders for the crash's
    circumstances, counted in every province (:func:`placeholder_pattern`), all Catalan, each one
    victim, dead after the first day, in one vehicle, from one year to the last (2025: 11 in
    Barcelona and 3 in Girona); the visibility code for other restrictions in place of the one for
    "unknown" in the four Catalan provinces together, in years in which they give no crash the
    latter (2021 and 2023-2025); and the island code 0 on more than 1% of the crashes outside the
    island provinces, the rondes of Barcelona coded as urban roads and the Catalan records' fall
    in crashes on numbered roads coded as on urban crossings (:func:`urban_crossing_falls`), each
    from one year to the last (2025)."""
    last = int(table.year.max())
    catalan = set(CATALAN_PROVINCES)
    inverted = junctions[junctions.junction_flag_inverted.astype(bool)]
    inverted_years = sorted({int(y) for y in inverted.year})
    streets = table[table.streets_coded_other.astype(bool)]
    counted = table[table.pedestrians_among_vehicles.astype(bool)]
    state = state_roads_coded_other(table)
    catalan_state = state[state.province.isin(catalan)]
    catalan_state_years = sorted({int(y) for y in catalan_state.year})
    recodes = owner_recodes(table)
    holders = table[table.placeholder_records > 0]
    other_unknown = table[table.visibility_other_unknown.astype(bool)]
    usual = table[table.province.isin(catalan) & ~table.visibility_other_unknown.astype(bool)]
    rec = recodings.set_index("year").sort_index()
    zero_share = rec.island_zero_mainland / rec.mainland_crashes
    zero_years = [int(y) for y in zero_share.index[zero_share > ISLAND_ZERO_SHARE]]
    rondes_years = [int(y) for y in rec.index[rec.rondes_read_interurban > 0]]
    crossings = urban_crossing_falls(recodings)
    crossing_years = [int(y) for y in crossings.year[crossings.flagged.astype(bool)]]
    return {
        "the junction flag reads inverted in the four Catalan provinces together, in every year "
        "from the first that does to the last, and in no other province-year": set(
            inverted.province
        )
        == catalan
        and len(inverted) == len(catalan) * len(inverted_years)
        and _run_to_last(inverted_years, last),
        "the urban streets are coded 'other' in the four Catalan provinces together, in one "
        "year, and in no other province-year": set(streets.province) == catalan
        and len(streets) == len(catalan)
        and streets.year.nunique() == 1,
        "the pedestrians struck are counted among the vehicles in the four Catalan provinces "
        "together, in one year, and in no other province-year": set(counted.province) == catalan
        and len(counted) == len(catalan)
        and counted.year.nunique() == 1,
        "the roads named A-, AP- or N- are coded off the measured networks only in province-years "
        "whose records a name rule reads, which puts every one of those crashes on them": bool(
            state.name_rule.astype(bool).all()
        )
        and bool((state.state_road_on_networks == state.state_road_crashes).all()),
        "the four Catalan provinces' records code the roads named A-, AP- or N- off the networks "
        "together, from one year to the last": set(catalan_state.province) == catalan
        and len(catalan_state) == len(catalan) * len(catalan_state_years)
        and _run_to_last(catalan_state_years, last),
        "outside the provinces a name rule reads, a region's records recode their numbered roads' "
        "owner for one year, and code fewer than half as many of them off the networks the year "
        "after": bool((recodes.after < recodes.coded_off / 2).all()),
        "the records with placeholders for the crash's circumstances are all in the Catalan "
        "provinces, each with one victim, dead after the first day, and one vehicle, from one year "
        "to the last": not holders.empty
        and set(holders.province) <= catalan
        and int(holders.placeholder_single.sum()) == int(holders.placeholder_records.sum())
        and _run_to_last(sorted({int(y) for y in holders.year}), last),
        "the visibility code for other restrictions stands for 'unknown' in the four Catalan "
        "provinces together, in years in which they give no crash the code for 'unknown', which "
        "most of their crashes have in the other years, and in no other province-year": set(
            other_unknown.province
        )
        == catalan
        and len(other_unknown) == len(catalan) * other_unknown.year.nunique()
        and int(other_unknown.visibility_unknown.sum()) == 0
        and bool((usual.visibility_unknown > usual.crashes / 2).all()),
        "the island field carries the code 0 on more than 1% of the crashes outside the island "
        "provinces from one year to the last, and on fewer before": _run_to_last(zero_years, last),
        "the records code Barcelona's rondes as urban roads from one year to the last": (
            _run_to_last(rondes_years, last)
        ),
        "the Catalan records code far fewer of their crashes on numbered roads as on urban "
        "crossings than in the years since they last coded none so, while the rest of Spain's "
        "share holds, from one year to the last": _run_to_last(crossing_years, last),
    }


def coding_by_region() -> pd.DataFrame:
    """Codes whose use changes in DGT's records, by year, for Catalonia and the rest of Spain.

    Road-type code 5 (a conventional road with a dual carriageway) against code 6 (single
    carriageway), code 14 ("other"), and the junction-type field left blank or marked "not
    specified" (999). Each count is of injury crashes, so a change confined to one region shows as
    a jump in that region's row only.
    """
    dgt = pd.read_parquet(
        DGT_PROCESSED_CRASHES, columns=["ANYO", "COD_PROVINCIA", "TIPO_VIA", "NUDO_INFO"]
    )
    road = pd.to_numeric(dgt.TIPO_VIA, errors="coerce")
    junction = pd.to_numeric(dgt.NUDO_INFO, errors="coerce")
    frame = pd.DataFrame(
        {
            "year": pd.to_numeric(dgt.ANYO, errors="coerce").astype(int),
            "region": np.where(
                pd.to_numeric(dgt.COD_PROVINCIA, errors="coerce").isin(CATALAN_PROVINCES),
                "Catalonia",
                "Spain outside Catalonia",
            ),
            "road_type_5_dual_carriageway": road.eq(5),
            "road_type_6_single_carriageway": road.eq(6),
            "road_type_14_other": road.eq(14),
            "junction_type_blank": dgt.NUDO_INFO.isna(),
            "junction_type_not_specified": junction.eq(999),
        }
    )
    out = frame.groupby(["year", "region"]).agg(
        crashes=("year", "size"),
        **{
            column: (column, "sum")
            for column in frame.columns
            if column.startswith(("road_type", "junction_type"))
        },
    )
    return out.reset_index().astype({c: int for c in out.columns})


# A region's records move crashes into or out of a road group where the group's crashes and its
# share of its zone's crashes both change from one year to the next, the same way, by at least this
# share of the year before and by at least this many crashes (the share's change at the later year's
# total). Reading the share sets aside a change in the zone's crashes as a whole, and reading the
# count a change in the zone's other groups alone. A group the records empty, or fill from none, is a
# move at fewer crashes: no road type loses or gains all its crashes at the turn of a year.
MIN_BREAK_CRASHES = 150
MIN_BREAK_SHARE = 0.4
MIN_EMPTIED_CRASHES = 50
# The numbered roads named beside such a move are those whose crashes in the group change the same
# way by at least this many, while the share of the road's own crashes that the group holds changes
# by at least ``MIN_BREAK_SHARE``.
MIN_ROAD_CRASHES = 50


def road_group_breaks(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The years in which a region's records move crashes from one road group to another.

    Crashes are counted by autonomous community (:mod:`dgt_stats.regions`), zone
    (``ZONA_AGRUPADA``), road group (``derive.ROAD_GROUP_BY_TYPE``, the crash explorer's road
    types) and year; a crash with no road type is left out. Within one community and zone, a
    group's change between two consecutive years is flagged by the rule of
    :data:`MIN_BREAK_CRASHES` and :data:`MIN_BREAK_SHARE`, read on its crashes and on its share of
    the zone's; a group with no crash in one of the two years, by :data:`MIN_EMPTIED_CRASHES` in
    place of the first.

    One row per flagged group and year: the community, the zone, the year, the group with its
    crashes the year before and that year, the group that moved most the other way (the partner)
    with its crashes, the zone's crashes, and the numbered roads recoded with it
    (:data:`MIN_ROAD_CRASHES`), each with its crashes in the group the year before and that year.
    The partner is the group that takes or gives at least half of the crashes those roads move;
    where there are no such roads or no such group, the one whose crashes moved most the other way
    or, where none did, the one whose share of the zone's crashes did.
    """
    if frame is None:
        columns = ["ANYO", "COD_PROVINCIA", "ZONA_AGRUPADA", "TIPO_VIA", "CARRETERA"]
        frame = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=columns)
    counted = pd.DataFrame(
        {
            "community": regions.community(frame.COD_PROVINCIA).astype(str),
            "zone": derive.zone(frame.ZONA_AGRUPADA),
            "road_group": derive.road_group(frame.TIPO_VIA),
            "year": pd.to_numeric(frame.ANYO, errors="coerce").astype(int),
        }
    ).dropna()
    counts = (
        counted.groupby(["community", "zone", "road_group", "year"])
        .size()
        .unstack("year", fill_value=0)
    )
    numbered = _named(frame, NUMBERED_NAME).loc[counted.index]
    roads = counted[numbered].assign(road=_road_names(frame).loc[counted.index][numbered])
    years = sorted(counts.columns)
    rows = []
    for (community, zone), part in counts.groupby(level=["community", "zone"]):
        part = part.droplevel(["community", "zone"])
        total = part.sum()
        for before, after in zip(years, years[1:]):
            change = part[after] - part[before]
            # The crashes each group would have at the share of the zone's it had the year before,
            # and its change from them.
            at_share = part[before] * total[after] / total[before]
            moved = part[after] - at_share
            emptied = part[before].eq(0) | part[after].eq(0)
            least = np.where(emptied, MIN_EMPTIED_CRASHES, MIN_BREAK_CRASHES)
            large = (change.abs() >= least) & (moved.abs() >= least)
            sharp = (change.abs() >= MIN_BREAK_SHARE * part[before]) & (
                moved.abs() >= MIN_BREAK_SHARE * at_share
            )
            for group in change.index[large & sharp & (change * moved > 0)]:
                by_count = -change.drop(index=group) * np.sign(change[group])
                by_share = -moved.drop(index=group) * np.sign(change[group])
                partner = str((by_count if by_count.max() > 0 else by_share).idxmax())
                here = roads[roads.community.eq(community) & roads.zone.eq(zone)]
                sign = float(np.sign(change[group]))
                recoded = _recoded_roads(here, str(group), int(before), int(after), sign)
                if recoded:
                    names = [found["road"] for found in RECODED_ROAD.finditer(recoded)]
                    of_roads = here[here.road.isin(names) & here.year.isin([before, after])]
                    by_road = pd.crosstab(of_roads.road_group, of_roads.year)
                    shift = (by_road[after] - by_road[before]) * sign
                    others = -shift.drop(index=group)
                    if len(others) and others.max() >= shift[group] / 2:
                        partner = str(others.idxmax())
                rows.append(
                    {
                        "community": community,
                        "zone": zone,
                        "year": int(after),
                        "road_group": group,
                        "before": int(part.at[group, before]),
                        "after": int(part.at[group, after]),
                        "partner": partner,
                        "partner_before": int(part.at[partner, before]),
                        "partner_after": int(part.at[partner, after]),
                        "zone_before": int(total[before]),
                        "zone_after": int(total[after]),
                        "roads": recoded,
                    }
                )
    columns = [
        "community",
        "zone",
        "year",
        "road_group",
        "before",
        "after",
        "partner",
        "partner_before",
        "partner_after",
        "zone_before",
        "zone_after",
        "roads",
    ]
    out = pd.DataFrame(rows, columns=columns)
    return out.sort_values(["community", "year", "zone", "road_group"]).reset_index(drop=True)


def _recoded_roads(roads: pd.DataFrame, group: str, before: int, after: int, sign: float) -> str:
    """The numbered roads whose crashes the records recode into (``sign`` 1) or out of (-1) a road
    group between two years (:data:`MIN_ROAD_CRASHES`), each with its crashes in the group in the
    two years, the largest change first: "M-40 (237 to 4); M-45 (77 to 0)"."""
    both = roads[roads.year.isin([before, after])]
    crashes = both.groupby(["road", "year"]).size().unstack("year", fill_value=0)
    crashes = crashes.reindex(columns=[before, after], fill_value=0)
    inside = both[both.road_group.eq(group)].groupby(["road", "year"]).size()
    inside = inside.unstack("year", fill_value=0).reindex(
        index=crashes.index, columns=[before, after], fill_value=0
    )
    change = (inside[after] - inside[before]) * sign
    share = (inside[after] / crashes[after] - inside[before] / crashes[before]) * sign
    found = change[(change >= MIN_ROAD_CRASHES) & (share >= MIN_BREAK_SHARE)]
    order = found.sort_values(ascending=False, kind="stable").index
    return "; ".join(
        f"{road} ({int(inside.at[road, before])} to {int(inside.at[road, after])})"
        for road in order
    )


RECODED_ROAD = re.compile(r"(?P<road>[^;()]+?) \((?P<before>\d+) to (?P<after>\d+)\)")


def recoded_roads(row: pd.Series) -> list[tuple[str, int, int]]:
    """The numbered roads recoded with a row of :func:`road_group_breaks`'s table, each with its
    crashes in the row's road group the year before and that year; none where the cell is empty."""
    cell = row.roads
    if not isinstance(cell, str):
        return []
    return [
        (found["road"].strip(), int(found["before"]), int(found["after"]))
        for found in RECODED_ROAD.finditer(cell)
    ]


# --------------------------------------------------------------------------------- regional codes
# The places whose records code some fields their own way, as (name, provinces, municipality):
# Barcelona city's records give "other crash type" and the rear-end or chain collision according to
# the outcome; the rest of Catalonia gives the falls code 9 and never uses codes 5 and 10; the
# Basque Country's crash-type codes move in 2017 and in 2021-2023 (the obstacle and run-off codes,
# "other crash type", the overturn and fall codes), and its weather, surface and alignment
# "unknown" codes in 2017; Madrid city's records code almost no head-on or side collision
# before 2019, and in 2016-2018 give the urban-motorway zone and the weather, the visibility and the
# traffic level "not specified" (999) en bloc; Andalusia's records of 2016-2018 give the weather and
# the surface "unknown" more often than later. The first place that holds a crash takes it.
MADRID_CITY = features.MADRID_CITY
ANDALUSIAN_PROVINCES = tuple(int(code) for code in features.ANDALUSIAN_PROVINCES)
PLACES: tuple[tuple[str, tuple[int, ...], str | None], ...] = (
    ("Barcelona city", (8,), BARCELONA_CITY),
    ("Catalonia outside Barcelona city", CATALAN_PROVINCES, None),
    ("Basque Country", BASQUE_PROVINCES, None),
    ("Madrid city", (28,), MADRID_CITY),
    ("Andalusia", ANDALUSIAN_PROVINCES, None),
    ("rest of Spain", (), None),
)
CRASH_TYPE_CODES = tuple(range(1, 21))
FALL_CODE = 10
OVERTURN_CODE = 9
# The missing-value codes the place table counts, by field: (column, code, name).
PLACE_MISSING_CODES = (
    ("CONDICION_METEO", codes.NOT_SPECIFIED_CODE, "weather_not_specified"),
    ("CONDICION_METEO", 7, "weather_unknown"),
    ("CONDICION_FIRME", codes.NOT_SPECIFIED_CODE, "surface_not_specified"),
    ("CONDICION_FIRME", 9, "surface_unknown"),
    ("CONDICION_ILUMINACION", codes.NOT_SPECIFIED_CODE, "lighting_not_specified"),
    ("TRAZADO_PLANTA", 4, "alignment_unknown"),
    (VISIBILITY, codes.NOT_SPECIFIED_CODE, "visibility_not_specified"),
    ("CONDICION_NIVEL_CIRCULA", codes.NOT_SPECIFIED_CODE, "traffic_level_not_specified"),
)


def places(frame: pd.DataFrame) -> pd.Series:
    """Each crash's place in ``PLACES``."""
    province = pd.to_numeric(frame.COD_PROVINCIA, errors="coerce")
    municipality = frame.COD_MUNICIPIO.astype("string")
    out = pd.Series(PLACES[-1][0], index=frame.index, dtype="object")
    taken = pd.Series(False, index=frame.index)
    for name, provinces, city in PLACES[:-1]:
        rows = province.isin(provinces)
        if city is not None:
            rows &= municipality.eq(city).fillna(False).astype(bool)
        rows &= ~taken
        out[rows] = name
        taken |= rows
    return out


def place_coding(frame: pd.DataFrame) -> pd.DataFrame:
    """Crashes by place (:data:`PLACES`) and year: each crash-type code as DGT publishes it
    (``code_1`` to ``code_20``), the urban-motorway zone (``zone_4``) and the missing-value codes of
    :data:`PLACE_MISSING_CODES`. A code whose count jumps in one place's row only, or that one
    place never uses, is coded that place's own way."""
    code = pd.to_numeric(frame.TIPO_ACCIDENTE, errors="coerce")
    zone = pd.to_numeric(frame.ZONA, errors="coerce")
    parts = pd.DataFrame(
        {
            "place": places(frame),
            "year": pd.to_numeric(frame.ANYO, errors="coerce").astype(int),
            "crashes": True,
            **{f"code_{c}": code.eq(c) for c in CRASH_TYPE_CODES},
            "zone_4": zone.eq(URBAN_MOTORWAY_ZONE),
            **{
                name: pd.to_numeric(frame[column], errors="coerce").eq(value)
                for column, value, name in PLACE_MISSING_CODES
            },
        }
    )
    out = parts.groupby(["place", "year"]).sum().astype(int).reset_index()
    order = {name: i for i, (name, _, _) in enumerate(PLACES)}
    out["_order"] = out.place.map(order)
    return out.sort_values(["_order", "year"]).drop(columns="_order").reset_index(drop=True)


CAT_FALL = "Caiguda en la via"


def fall_coding(frame: pd.DataFrame) -> pd.DataFrame:
    """The Catalan provinces' crash-type codes 9 and 10 by province and year, beside the falls of
    the Servei Català de Trànsit's file.

    DGT code 9 is an overturn on the carriageway and code 10 a fall. The SCT file holds the
    crashes with a death or a hospital admission within 24 hours, and its subtype "Caiguda en la
    via" (fall on the road) marks the falls; ``severe_code_9`` counts DGT's crashes with such an
    outcome coded 9, which ``cat_file_falls`` matches where the Catalan records give the falls that
    code (``falls_match``). The SCT file covers 2016-2023.
    """
    province = pd.to_numeric(frame.COD_PROVINCIA, errors="coerce").astype(int)
    catalan = province.isin(CATALAN_PROVINCES)
    code = pd.to_numeric(frame.TIPO_ACCIDENTE, errors="coerce")
    d24 = pd.to_numeric(frame.TOTAL_MU24H, errors="coerce").fillna(0)
    s24 = pd.to_numeric(frame.TOTAL_HG24H, errors="coerce").fillna(0)
    severe = (d24 + s24).gt(0)
    parts = pd.DataFrame(
        {
            "province": province,
            "year": pd.to_numeric(frame.ANYO, errors="coerce").astype(int),
            "crashes": True,
            "code_9": code.eq(OVERTURN_CODE),
            "code_10": code.eq(FALL_CODE),
            "severe_crashes": severe,
            "severe_code_9": severe & code.eq(OVERTURN_CODE),
            "severe_code_10": severe & code.eq(FALL_CODE),
        }
    )[catalan]
    out = parts.groupby(["province", "year"]).sum().astype(int).reset_index()
    names = codes.labels_for("COD_PROVINCIA")
    out.insert(1, "province_name", [names.get(str(p), str(p)) for p in out.province])
    cat = pd.read_parquet(
        catalonia.PROCESSED, columns=["year", "province_code", "D_SUBTIPUS_ACCIDENT"]
    )
    counts = (
        pd.DataFrame(
            {
                "province": pd.to_numeric(cat.province_code, errors="coerce").astype(int),
                "year": pd.to_numeric(cat.year, errors="coerce").astype(int),
                "cat_file_severe_crashes": True,
                "cat_file_falls": cat.D_SUBTIPUS_ACCIDENT.eq(CAT_FALL),
            }
        )
        .groupby(["province", "year"])
        .sum()
        .astype(int)
        .reset_index()
    )
    out = out.merge(counts, on=["province", "year"], how="left", validate="one_to_one")
    out["falls_match"] = out.severe_code_9.eq(out.cat_file_falls).where(out.cat_file_falls.notna())
    return out.sort_values(["province", "year"]).reset_index(drop=True)


# The Servei Català de Trànsit's name for the municipality of Barcelona, in the province of
# Barcelona; DGT's records give it as ``BARCELONA_CITY``.
CAT_CITY = "Barcelona"
CITY_PROVINCE = 8
# The crash-type codes the city table counts: the overturn on the carriageway (the code the Catalan
# records give the falls), the run-off to the right of another kind and "other crash type".
CITY_CODES = (9, 19, 20)
# DGT's lighting codes for a crash in the dark on a road with artificial light: with the light on,
# and with it not on. Barcelona city's records give most of their crashes in the dark the first
# until one month, and the second from then on.
DARK_LIT, DARK_NOT_LIT = 4, 5


def city_coding(frame: pd.DataFrame) -> pd.DataFrame:
    """Barcelona city's crashes by year, and those with crash-type codes 9, 19 and 20, with and
    without a death or a hospital admission within 24 hours (``severe_``), beside the city's
    crashes and falls in the Servei Català de Trànsit's file.

    Code 9 is an overturn on the carriageway, the code the Catalan records give the falls
    (:func:`fall_coding`), code 19 a run-off to the right of another kind and code 20 "other crash
    type". ``severe_code_9`` counts the city's crashes with such an outcome coded 9, which
    ``cat_file_falls`` matches where the city's records give its falls with such an outcome that
    code (``falls_match``). The SCT file holds only the crashes with such an outcome, and covers
    2016-2023.

    ``dark_lit`` and ``dark_not_lit`` count the city's crashes in the dark on a road with artificial
    light, with the light on (lighting code 4) and not on (code 5), ``dark_lit_months`` the months
    from January in which the first outnumber the second, and ``spain_dark_not_lit`` all of Spain's
    crashes with the second.
    """
    province = pd.to_numeric(frame.COD_PROVINCIA, errors="coerce")
    municipality = frame.COD_MUNICIPIO.astype("string")
    city = province.eq(CITY_PROVINCE) & municipality.eq(BARCELONA_CITY).fillna(False).astype(bool)
    year = pd.to_numeric(frame.ANYO, errors="coerce").astype(int)
    lighting = pd.to_numeric(frame.CONDICION_ILUMINACION, errors="coerce")
    lit, not_lit = lighting.eq(DARK_LIT), lighting.eq(DARK_NOT_LIT)
    code = pd.to_numeric(frame.TIPO_ACCIDENTE, errors="coerce")
    d24 = pd.to_numeric(frame.TOTAL_MU24H, errors="coerce").fillna(0)
    s24 = pd.to_numeric(frame.TOTAL_HG24H, errors="coerce").fillna(0)
    severe = (d24 + s24).gt(0)
    columns: dict[str, pd.Series] = {
        "year": year,
        "crashes": pd.Series(True, index=frame.index),
        "severe_crashes": severe,
    }
    for number in CITY_CODES:
        columns[f"code_{number}"] = code.eq(number)
        columns[f"severe_code_{number}"] = severe & code.eq(number)
    columns["dark_lit"], columns["dark_not_lit"] = lit, not_lit
    out = pd.DataFrame(columns)[city].groupby("year").sum().astype(int).reset_index()
    dark = pd.DataFrame({"year": year, "month": pd.to_numeric(frame.MES, errors="coerce")})[city]
    more = (lit[city].astype(int) - not_lit[city].astype(int)).groupby([dark.year, dark.month])
    more = more.sum().unstack().reindex(columns=range(1, 13)).gt(0)
    out["dark_lit_months"] = out.year.map(more.cumprod(axis=1).sum(axis=1)).astype(int)
    out["spain_dark_not_lit"] = out.year.map(not_lit.groupby(year).sum()).astype(int)
    cat = pd.read_parquet(
        catalonia.PROCESSED,
        columns=["year", "province_code", "municipality", "D_SUBTIPUS_ACCIDENT"],
    )
    in_city = pd.to_numeric(cat.province_code, errors="coerce").eq(CITY_PROVINCE) & (
        cat.municipality.eq(CAT_CITY).fillna(False).astype(bool)
    )
    counts = (
        pd.DataFrame(
            {
                "year": pd.to_numeric(cat.year, errors="coerce").astype(int),
                "cat_file_severe_crashes": True,
                "cat_file_falls": cat.D_SUBTIPUS_ACCIDENT.eq(CAT_FALL),
            }
        )[in_city]
        .groupby("year")
        .sum()
        .astype(int)
        .reset_index()
    )
    out = out.merge(counts, on="year", how="left", validate="one_to_one")
    out["falls_match"] = out.severe_code_9.eq(out.cat_file_falls).where(out.cat_file_falls.notna())
    return out.sort_values("year").reset_index(drop=True)


# Once Barcelona city's records move the rear-end collisions to "other crash type", they give it
# more than this many times the share of their crashes they gave it in the first year.
BARCELONA_OTHER_FACTOR = 3
# What Barcelona city's records do with the crash type, by the outcome (:func:`city_checks`): in the
# first year more than ``CITY_FIRST_SEVERE`` of the crashes they code 9 have a death or a hospital
# admission within 24 hours, against fewer than ``CITY_RUN_OFF_SEVERE`` of those they code 19 and
# fewer than ``CITY_LATER_SEVERE`` of those they code 9 in any later year; codes 9 and 19 together
# hold within ``CITY_HELD_FACTOR`` as many crashes in each year until the city's coding settles
# (``BARCELONA_SETTLED``); and in each year of their "other crash type" (more than
# ``BARCELONA_OTHER_FACTOR`` times its first-year share) they give it to less than
# ``CITY_OTHER_RATIO`` times the share of the crashes with such an outcome that they give the others.
CITY_FIRST_SEVERE = 0.5
CITY_RUN_OFF_SEVERE = 0.01
CITY_LATER_SEVERE = 0.1
CITY_HELD_FACTOR = 1.15
CITY_OTHER_RATIO = 0.1
# The share of the crashes under one lighting code that the other holds, at most, in every year but
# that of the change (:func:`city_lighting_change`).
CITY_SWAPPED_SHARE = 0.05


def city_other_years(city: pd.DataFrame) -> list[int]:
    """The years in which Barcelona city's records give "other crash type" to more than
    ``BARCELONA_OTHER_FACTOR`` times the share of their crashes they gave it in the first year, from
    :func:`city_coding`'s table (or :func:`place_coding`'s rows for the city)."""
    t = city.set_index("year").sort_index()
    share = t[f"code_{OTHER_TYPE_CODE}"] / t.crashes
    first = int(t.index.min())
    return [
        int(year)
        for year in t.index
        if year > first
        and float(share.loc[year]) > BARCELONA_OTHER_FACTOR * float(share.loc[first])
    ]


def city_shares(city: pd.DataFrame, number: int) -> tuple[pd.Series, pd.Series]:
    """The share of Barcelona city's crashes with a death or a hospital admission within 24 hours
    that their records give code ``number`` each year, and the share of their other crashes, from
    :func:`city_coding`'s table."""
    t = city.set_index("year").sort_index()
    severe = t[f"severe_code_{number}"] / t.severe_crashes
    others = (t[f"code_{number}"] - t[f"severe_code_{number}"]) / (t.crashes - t.severe_crashes)
    return severe, others


def city_checks(city: pd.DataFrame) -> dict[str, bool]:
    """What Barcelona city's records do with the crash type according to the outcome, each claim
    with the test that finds it in :func:`city_coding`'s table. In the first year they give the
    overturn code to the falls with a death or a hospital admission within 24 hours, as every later
    year does, and code 19 to most of the others, which the later years give the overturn code;
    once they move the rear-end collisions to "other crash type", they give it almost only to
    crashes without such an outcome. A claim that stops holding stops the build."""
    t = city.set_index("year").sort_index()
    first = int(t.index.min())
    compared = t.dropna(subset=["cat_file_falls"])
    severe_9 = t.severe_code_9 / t.code_9
    severe_19 = t.severe_code_19 / t.code_19
    held = (t.code_9 + t.code_19).loc[first:BARCELONA_SETTLED]
    moved = city_other_years(city)
    severe_other, other_other = city_shares(city, OTHER_TYPE_CODE)
    return {
        "Barcelona city's crashes with a death or a hospital admission within 24 hours coded 9 are "
        "as many as the Catalan file's falls in the city in every year both cover": first
        in compared.index
        and bool(compared.falls_match.astype(bool).all()),
        "in the first year most of the city's crashes coded 9 have such an outcome and almost none "
        "of those coded 19, and in every later year few of those coded 9 do": float(
            severe_9.loc[first]
        )
        > CITY_FIRST_SEVERE
        and float(severe_19.loc[first]) < CITY_RUN_OFF_SEVERE
        and float(severe_9.loc[first + 1 :].max()) < CITY_LATER_SEVERE,
        "codes 9 and 19 together hold about as many of the city's crashes in each year from the "
        f"first to {BARCELONA_SETTLED}": len(held) > 1
        and float(held.max()) < CITY_HELD_FACTOR * float(held.min()),
        "in every year in which the city's records give 'other crash type' its larger share, they "
        "give it to a far smaller share of the crashes with such an outcome than of the others, "
        "and not in the first year": bool(moved)
        and bool((severe_other.loc[moved] < CITY_OTHER_RATIO * other_other.loc[moved]).all())
        and float(severe_other.loc[first]) >= CITY_OTHER_RATIO * float(other_other.loc[first]),
    }


def city_lighting_change(city: pd.DataFrame) -> tuple[int, int]:
    """The year and the month (1-12) from which Barcelona city's records give the crashes in the dark
    on a road with artificial light the code for light not on, where they gave the code for light on
    before, from :func:`city_coding`'s table. It raises unless almost all such crashes have the one
    code in the years before and the other in the years after, as a change of code leaves them."""
    t = city.set_index("year").sort_index()
    changed = [int(year) for year in t.index if 0 < int(t.dark_lit_months.loc[year]) < 12]
    if len(changed) != 1:
        raise ValueError(f"Barcelona city's lighting codes change in {changed}, not in one year")
    year = changed[0]
    before, after = t.loc[: year - 1], t.loc[year + 1 :]
    if (
        before.empty
        or after.empty
        or not (before.dark_lit_months == 12).all()
        or not (before.dark_not_lit < CITY_SWAPPED_SHARE * before.dark_lit).all()
        or not (after.dark_lit < CITY_SWAPPED_SHARE * after.dark_not_lit).all()
    ):
        raise ValueError("Barcelona city's records do not swap one lighting code for the other")
    return year, int(t.dark_lit_months.loc[year]) + 1


CHAIN_CODE = 5
PEDESTRIAN_CODE = 7
ANIMAL_CODE = 8
REAR_END_CODE = 4
OTHER_TYPE_CODE = 20
HEAD_ON_CODE = 1
SIDE_CODE = 3
# DGT's code for a collision with an obstacle on the carriageway, and its run-off codes (11-19: off
# the road to the left or right, with or without a collision or an overturn). The Basque Country's
# records give the first to far more crashes, and the second to far fewer, in 2017-2020 than in
# 2016 or from 2021; Madrid city's give the run-off codes to few crashes before 2019.
OBSTACLE_CODE = 6
RUN_OFF_CODES = tuple(range(11, 20))
# DGT's code for a run-off to the right of another kind, which Barcelona city's records used for
# many crashes in 2016 and almost none from 2018.
RUN_OFF_RIGHT_OTHER_CODE = 19
# The last year of Madrid city's and Andalusia's own coding (``features.EARLY_REGIME_LAST_YEAR``),
# the year Barcelona city's crash-type coding settles, and the Basque Country's year of "other".
# Until that year the Basque records give "other crash type" to several times the rest of Spain's
# share every year, and after it to about the same. In that year they also give the code for a
# pedestrian struck to about half the smallest share of any other year.
EARLY_LAST_YEAR = features.EARLY_REGIME_LAST_YEAR
BARCELONA_SETTLED = 2018
BASQUE_OTHER_YEAR = 2021
# The Basque Country's first year of a larger share of falls (code 10), and its last year of
# several times the rest of Spain's share of overturns on the carriageway (code 9): from 2022 its
# records give the fall code to a larger share of their crashes than in any earlier year, and from
# 2023 the overturn code to a far smaller one. Some of their falls may have carried code 9 until
# then, as all the Catalan records' falls do, but the Basque records use both codes in every year
# from 2017, so the two cannot be told apart crash by crash. The model reads the Basque code 9 as
# published, a run-off or overturn, and its refit without the Basque records shows what that does
# to the odds ratios.
BASQUE_FALL_FROM = 2022
BASQUE_OVERTURN_UNTIL = 2022


def run_off_share(places: pd.DataFrame, place: str) -> pd.Series:
    """The share of a place's crashes each year with one of the run-off codes (``RUN_OFF_CODES``),
    from :func:`place_coding`'s table."""
    rows = places[places.place.eq(place)].set_index("year").sort_index()
    return rows[[f"code_{code}" for code in RUN_OFF_CODES]].sum(axis=1) / rows.crashes


def basque_not_specified_year(places: pd.DataFrame) -> int:
    """The year in which the Basque Country's records give lighting, weather and road surface "not
    specified" (999) to most crashes, from :func:`place_coding`'s table: 2024, with as many crashes
    each and far more than in all their other years together (:func:`regional_break_checks`)."""
    rows = places[places.place.eq("Basque Country")].set_index("year")
    return int(rows.lighting_not_specified.idxmax())


def regional_break_checks(places: pd.DataFrame, falls: pd.DataFrame) -> dict[str, bool]:
    """The coding breaks outside the Catalan road type and junction flag that data.html lists
    and sources.html names, each with the test that finds it in :func:`place_coding`'s table
    (``places``) and :func:`fall_coding`'s (``falls``). A claim that stops holding stops the
    build."""
    t = places.set_index(["place", "year"]).sort_index()
    first, last = int(places.year.min()), int(places.year.max())

    def count(place: str, column: str) -> pd.Series:
        return t.loc[place, column]

    def share(place: str, column: str) -> pd.Series:
        return t.loc[place, column] / t.loc[place, "crashes"]

    bcn, cat = "Barcelona city", "Catalonia outside Barcelona city"
    madrid, basque, andalusia = "Madrid city", "Basque Country", "Andalusia"
    catalan = places[places.place.isin([bcn, cat])].groupby("year").sum(numeric_only=True)
    animal_years = [int(y) for y in catalan.index[catalan[f"code_{ANIMAL_CODE}"] > 0]]
    compared = falls.dropna(subset=["cat_file_falls"])
    early, late = slice(first, EARLY_LAST_YEAR), slice(EARLY_LAST_YEAR + 1, last)
    rear, other = f"code_{REAR_END_CODE}", f"code_{OTHER_TYPE_CODE}"
    basque_years = count(basque, "crashes").index
    # The Basque Country's middle years, between its first year and its year of "other", in which
    # its records give the obstacle code where the other years give the run-off codes.
    middle = slice(first + 1, BASQUE_OTHER_YEAR - 1)
    middle_years = basque_years[(basque_years > first) & (basque_years < BASQUE_OTHER_YEAR)]
    outer_years = basque_years.difference(middle_years)
    obstacle = share(basque, f"code_{OBSTACLE_CODE}")
    basque_run_off = run_off_share(places, basque)
    rest = "rest of Spain"
    overturn, fall = f"code_{OVERTURN_CODE}", f"code_{FALL_CODE}"
    pedestrian = f"code_{PEDESTRIAN_CODE}"
    blank_year = basque_not_specified_year(places)
    return {
        "the Catalan records never use the fall code or the chain-collision code": int(
            catalan[f"code_{FALL_CODE}"].sum()
        )
        == 0
        and int(catalan[f"code_{CHAIN_CODE}"].sum()) == 0,
        "the Catalan records use the animal-strike code only from one year to the last": bool(
            animal_years
        )
        and animal_years == list(range(animal_years[0], last + 1))
        and animal_years[0] > first,
        "the Catalan crashes with a death or a hospital admission within 24 hours coded 9 are as "
        "many as the Catalan file's falls in every province-year both cover": not compared.empty
        and bool(compared.falls_match.astype(bool).all()),
        "Barcelona city's records move most rear-end collisions to 'other crash type' by "
        f"{BARCELONA_SETTLED}": float(share(bcn, rear).loc[first])
        > 10 * float(share(bcn, rear).loc[BARCELONA_SETTLED:].max())
        and float(share(bcn, other).loc[first])
        < float(share(bcn, other).loc[BARCELONA_SETTLED:].min()) / BARCELONA_OTHER_FACTOR,
        "and the other run-offs to the right to the overturn code": float(
            count(bcn, f"code_{RUN_OFF_RIGHT_OTHER_CODE}").loc[first]
        )
        > 10 * float(count(bcn, f"code_{RUN_OFF_RIGHT_OTHER_CODE}").loc[BARCELONA_SETTLED:].max())
        and float(count(bcn, f"code_{OVERTURN_CODE}").loc[first])
        < float(count(bcn, f"code_{OVERTURN_CODE}").loc[BARCELONA_SETTLED:].min()) / 10,
        "Madrid city's records code almost no head-on or side collision until "
        f"{EARLY_LAST_YEAR}": all(
            float(share(madrid, f"code_{code}").loc[early].max())
            < 0.1 * float(share(madrid, f"code_{code}").loc[late].min())
            for code in (HEAD_ON_CODE, SIDE_CODE)
        ),
        f"Madrid city's records give the urban-motorway zone until {EARLY_LAST_YEAR} and almost "
        "never after": int(count(madrid, "zone_4").loc[late].sum())
        < 0.01 * int(count(madrid, "zone_4").loc[early].sum()),
        f"Madrid city's records give the weather 'not specified' to almost every crash until "
        f"{EARLY_LAST_YEAR} and to none after": float(
            share(madrid, "weather_not_specified").loc[early].min()
        )
        > 0.9
        and int(count(madrid, "weather_not_specified").loc[late].sum()) == 0,
        "Madrid city's records give the run-off codes to a far smaller share of their crashes "
        f"until {EARLY_LAST_YEAR} than in any later year": float(
            run_off_share(places, madrid).loc[early].max()
        )
        < float(run_off_share(places, madrid).loc[late].min()) / 3,
        "the Basque Country's records give no crash the fall code in the first year and some "
        "in every later one": int(count(basque, f"code_{FALL_CODE}").loc[first]) == 0
        and bool((count(basque, f"code_{FALL_CODE}").loc[first + 1 :] > 0).all()),
        "in the first year they give the chain-collision code to several times the share of "
        "any later year": float(share(basque, f"code_{CHAIN_CODE}").loc[first])
        > 3 * float(share(basque, f"code_{CHAIN_CODE}").loc[first + 1 :].max()),
        f"between the first year and {BASQUE_OTHER_YEAR} they give the obstacle code to several "
        "times the share of their other years, and the run-off codes to a fraction of it, while "
        "the rest of Spain's records hold both steady": len(middle_years) > 1
        and len(outer_years) > 1
        and float(obstacle.loc[middle].min()) > 3 * float(obstacle.loc[outer_years].max())
        and float(basque_run_off.loc[middle].max())
        < float(basque_run_off.loc[outer_years].min()) / 3
        and all(
            float(values.max()) < 1.5 * float(values.min())
            for values in (share(rest, f"code_{OBSTACLE_CODE}"), run_off_share(places, rest))
        ),
        f"in {BASQUE_OTHER_YEAR} they give 'other crash type' to more than twice the share of "
        "either neighbouring year": BASQUE_OTHER_YEAR - 1 in basque_years
        and BASQUE_OTHER_YEAR + 1 in basque_years
        and float(share(basque, other).loc[BASQUE_OTHER_YEAR])
        > 2
        * max(
            float(share(basque, other).loc[BASQUE_OTHER_YEAR - 1]),
            float(share(basque, other).loc[BASQUE_OTHER_YEAR + 1]),
        ),
        f"in {BASQUE_OTHER_YEAR} they give the code for a pedestrian struck to less than 0.6 times "
        "the smallest share of their other years, while the rest of Spain's records hold it": float(
            share(basque, pedestrian).loc[BASQUE_OTHER_YEAR]
        )
        < 0.6 * float(share(basque, pedestrian).drop(BASQUE_OTHER_YEAR).min())
        and float(share(rest, pedestrian).max()) < 1.5 * float(share(rest, pedestrian).min()),
        f"until {BASQUE_OTHER_YEAR - 1} they give 'other crash type' to more than four times the "
        f"rest of Spain's share every year, and from {BASQUE_OTHER_YEAR + 1} to less than twice "
        "it": bool(
            (
                share(basque, other).loc[: BASQUE_OTHER_YEAR - 1]
                > 4 * share(rest, other).loc[: BASQUE_OTHER_YEAR - 1]
            ).all()
        )
        and bool(
            (
                share(basque, other).loc[BASQUE_OTHER_YEAR + 1 :]
                < 2 * share(rest, other).loc[BASQUE_OTHER_YEAR + 1 :]
            ).all()
        )
        and len(share(basque, other).loc[BASQUE_OTHER_YEAR + 1 :]) > 1,
        f"until {BASQUE_OVERTURN_UNTIL} they give the overturn code to more than four times the "
        f"rest of Spain's share every year, and from {BASQUE_OVERTURN_UNTIL + 1} to less than "
        "half their lowest earlier share": bool(
            (
                share(basque, overturn).loc[:BASQUE_OVERTURN_UNTIL]
                > 4 * share(rest, overturn).loc[:BASQUE_OVERTURN_UNTIL]
            ).all()
        )
        and len(share(basque, overturn).loc[BASQUE_OVERTURN_UNTIL + 1 :]) > 0
        and float(share(basque, overturn).loc[BASQUE_OVERTURN_UNTIL + 1 :].max())
        < float(share(basque, overturn).loc[:BASQUE_OVERTURN_UNTIL].min()) / 2,
        f"from {BASQUE_FALL_FROM} they give the fall code to a fifth more of their crashes than "
        "in any earlier year, and to more than the rest of Spain's records in any year": len(
            share(basque, fall).loc[BASQUE_FALL_FROM:]
        )
        > 0
        and float(share(basque, fall).loc[BASQUE_FALL_FROM:].min())
        > 1.2 * float(share(basque, fall).loc[: BASQUE_FALL_FROM - 1].max())
        and float(share(basque, fall).loc[BASQUE_FALL_FROM:].min())
        > float(share(rest, fall).max()),
        "the Basque Country's records give the weather, surface and alignment 'unknown' to far "
        "more crashes in the first year than in any later one": all(
            float(share(basque, column).loc[first])
            > 1.5 * float(share(basque, column).loc[first + 1 :].max())
            for column in ("weather_unknown", "surface_unknown", "alignment_unknown")
        ),
        "in one year they give lighting, weather and surface 'not specified' to as many crashes "
        "each, far more than in all their other years together": len(
            {
                int(count(basque, column).loc[blank_year])
                for column in (
                    "lighting_not_specified",
                    "weather_not_specified",
                    "surface_not_specified",
                )
            }
        )
        == 1
        and int(count(basque, "lighting_not_specified").loc[blank_year])
        > 10 * int(count(basque, "lighting_not_specified").drop(blank_year).sum()),
        f"Andalusia's records give the weather and surface 'unknown' to more than twice the "
        f"share until {EARLY_LAST_YEAR} that they do in any later year": all(
            float(share(andalusia, column).loc[early].min())
            > 2 * float(share(andalusia, column).loc[late].max())
            for column in ("weather_unknown", "surface_unknown")
        ),
    }


# The rest of Spain's row of :func:`place_coding`'s table, against which the crash explorer gives
# the shares of the records that code the crash type their own way, and the places of ``PLACES``
# it leaves out, in words.
REST = "rest of Spain"
REST_LEAVES_OUT = "the Catalan provinces, the Basque Country, Madrid city and Andalusia"


# The sets of records that code the crash type their own way (:func:`crash_type_regimes`), with
# their provinces and municipality as in ``PLACES``: the four Catalan provinces', Barcelona city's
# (among them, with a coding of its own besides), Madrid city's and the Basque Country's.
CRASH_TYPE_RECORDS: dict[str, tuple[tuple[int, ...], str | None]] = {
    "catalan_provinces": (CATALAN_PROVINCES, None),
    "barcelona_city": ((8,), BARCELONA_CITY),
    "madrid_city": ((28,), MADRID_CITY),
    "basque_country": (BASQUE_PROVINCES, None),
}


def crash_type_codings(
    places: pd.DataFrame, falls: pd.DataFrame
) -> dict[str, dict[str, list[int]]]:
    """For each set of records of ``CRASH_TYPE_RECORDS``, the years of each way in which it codes
    the crash type its own way, as the claims of :func:`regional_break_checks` find them in
    :func:`place_coding`'s table (``places``) and :func:`fall_coding`'s (``falls``). If one of
    those claims no longer holds, it raises rather than name years the tables do not support.

    * The four Catalan provinces' (``falls_as_overturns``): every year. They never use the fall code
      or the chain-collision code, use the animal-strike code only from one year on, and give the
      falls the overturn code.
    * Barcelona city's: the first year (``falls_by_outcome``), in which they give the code for other
      run-offs to the right to most of the crashes that the later years give the overturn code
      (:func:`city_checks` finds that these are the falls without a death or a hospital admission
      within 24 hours), and every year from the first in which they give "other crash type" more
      than ``BARCELONA_OTHER_FACTOR`` times the first year's share, which every year from then to
      the last does (``rear_ends_as_other``): they move most rear-end collisions there, and the
      other run-offs to the right to the overturn code.
    * Madrid city's (``few_collisions``): until ``EARLY_LAST_YEAR``, with almost no head-on or side
      collision and few run-offs.
    * The Basque Country's: the first year (``no_falls``), with no fall code and many chain
      collisions; the years between it and ``BASQUE_OTHER_YEAR`` (``obstacles_for_run_offs``), with
      the obstacle code where the other years give the run-off codes; the years until
      ``BASQUE_OTHER_YEAR`` (``other_type``) and ``BASQUE_OVERTURN_UNTIL`` (``overturns``), with
      "other crash type" and the overturn several times as common as in the rest of Spain's records;
      and the years from ``BASQUE_FALL_FROM`` (``more_falls``), with more falls than in any earlier
      year.
    """
    checks = regional_break_checks(places, falls)
    failed = [claim for claim, holds in checks.items() if not holds]
    if failed:
        raise ValueError(f"the coding-break claims no longer hold: {'; '.join(failed)}")
    years = sorted(int(year) for year in places.year.unique())
    first = years[0]
    moved = city_other_years(places[places.place.eq("Barcelona city")])
    if not moved or moved != years[years.index(moved[0]) :]:
        raise ValueError(
            "Barcelona city's records do not give 'other crash type' its larger share in every "
            "year from the first that does to the last"
        )
    return {
        "catalan_provinces": {"falls_as_overturns": years},
        "barcelona_city": {"falls_by_outcome": [first], "rear_ends_as_other": moved},
        "madrid_city": {"few_collisions": [year for year in years if year <= EARLY_LAST_YEAR]},
        "basque_country": {
            "no_falls": [first],
            "obstacles_for_run_offs": [year for year in years if first < year < BASQUE_OTHER_YEAR],
            "other_type": [year for year in years if year <= BASQUE_OTHER_YEAR],
            "overturns": [year for year in years if year <= BASQUE_OVERTURN_UNTIL],
            "more_falls": [year for year in years if year >= BASQUE_FALL_FROM],
        },
    }


def crash_type_regimes(places: pd.DataFrame, falls: pd.DataFrame) -> dict[str, list[int]]:
    """The years in which each set of records of ``CRASH_TYPE_RECORDS`` codes the crash type its
    own way: every year of any of its codings (:func:`crash_type_codings`, which raises if one of
    their claims no longer holds)."""
    return {
        key: sorted({year for years in codings.values() for year in years})
        for key, codings in crash_type_codings(places, falls).items()
    }


# ------------------------------------------------------------------------------ outcome recording
# The Catalan severity model's rule for a field recorded according to the outcome
# (``microdata.ml.recording``): unrecorded in at least ``MIN_RATE`` of the crashes without the
# outcome, and its unrecorded share among the crashes with the outcome apart from that by a factor
# of ``RATIO_LIMIT`` or more. The right-of-way flags count as one field.
OUTCOME_RATIO_LIMIT = catalan_recording.RATIO_LIMIT
OUTCOME_MIN_SHARE = catalan_recording.MIN_RATE
OUTCOME_ZONES = {"all zones": None, "urban streets": 3, "interurban roads": 1}
# The weather and the road surface: outside Catalonia their missing-value levels are the ones the
# association model keeps whose unrecorded share goes with the outcome (:func:`zone_mix`).
OUTCOME_GAP_FIELDS = {"weather": "CONDICION_METEO", "surface": "CONDICION_FIRME"}


def field_group(column: str) -> str:
    """The field a column belongs to: the right-of-way flags are one field."""
    return "PRIORI_*" if column in codes.PRIORI_COLUMNS else column


def outcome_recording(frame: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """Each field's unrecorded share among the fatal crashes (a death within 30 days) and the
    others it applies to, in Catalonia and in the rest of Spain, over all zones and within the
    street and interurban zones (``OUTCOME_ZONES``).

    ``outcome_dependent`` applies the rule above to a row. Deaths are far more common on
    interurban roads, whose crashes are recorded more fully, so the all-zone shares mix the
    recording with where crashes happen; the rows within one zone keep the place fixed.
    """
    fatal = pd.to_numeric(frame.TOTAL_MU30DF, errors="coerce").fillna(0).gt(0)
    catalan = pd.to_numeric(frame.COD_PROVINCIA, errors="coerce").isin(CATALAN_PROVINCES)
    zone = pd.to_numeric(frame.ZONA, errors="coerce")
    rows = []
    for column in CANDIDATES:
        applies = status[column].ne("not_applicable")
        unrecorded = status[column].isin(UNRECORDED)
        for region, area in (("Catalonia", catalan), ("rest of Spain", ~catalan)):
            for zone_name, zone_code in OUTCOME_ZONES.items():
                mask = area & applies
                if zone_code is not None:
                    mask &= zone.eq(zone_code)
                a = float(unrecorded[mask & fatal].mean()) if (mask & fatal).any() else np.nan
                b = float(unrecorded[mask & ~fatal].mean()) if (mask & ~fatal).any() else np.nan
                ratio = a / b if b and b > 0 else np.nan
                rows.append(
                    {
                        "field": column,
                        "field_group": field_group(column),
                        "region": region,
                        "zone": zone_name,
                        "fatal_crashes": int((mask & fatal).sum()),
                        "other_crashes": int((mask & ~fatal).sum()),
                        "unrecorded_share_fatal": a,
                        "unrecorded_share_not_fatal": b,
                        "ratio_fatal_to_not_fatal": ratio,
                        "outcome_dependent": bool(
                            b >= OUTCOME_MIN_SHARE
                            and (ratio <= 1 / OUTCOME_RATIO_LIMIT or ratio >= OUTCOME_RATIO_LIMIT)
                        )
                        if np.isfinite(ratio)
                        else False,
                    }
                )
    return pd.DataFrame(rows)


def outcome_dependent_fields(
    table: pd.DataFrame, zone: str = "all zones", region: str | None = None
) -> list[str]:
    """The fields (right-of-way flags as one) recorded according to the outcome in ``zone`` of
    :func:`outcome_recording`'s table, in ``region`` or, by default, in Catalonia or the rest of
    Spain."""
    rows = table[table.zone.eq(zone) & table.outcome_dependent.astype(bool)]
    if region is not None:
        rows = rows[rows.region.eq(region)]
    return sorted(rows.field_group.unique())


def zone_mix(table: pd.DataFrame, field: str, region: str = "rest of Spain") -> bool:
    """Whether most of the gap in ``field``'s unrecorded share between the crashes with a death
    and the others in ``region`` comes from where crashes happen.

    Deaths are more common on interurban roads; the gap comes from the mix of zones when
    interurban crashes leave the field unrecorded less often than street crashes, in both groups,
    and within each of the two zones the gap, as a log ratio, is less than half as wide as over
    all zones, or both of the zone's shares are below the recording rule's minimum.
    """
    rows = table[table.field.eq(field) & table.region.eq(region)].set_index("zone")
    street, interurban = rows.loc["urban streets"], rows.loc["interurban roads"]
    shares = ("unrecorded_share_fatal", "unrecorded_share_not_fatal")
    overall = abs(math.log(float(rows.loc["all zones", "ratio_fatal_to_not_fatal"])))
    narrower = all(
        abs(math.log(float(row.ratio_fatal_to_not_fatal))) < overall / 2
        or max(float(row[share]) for share in shares) < OUTCOME_MIN_SHARE
        for row in (street, interurban)
    )
    deaths = float(interurban.fatal_crashes) / float(
        interurban.fatal_crashes + interurban.other_crashes
    ) > float(street.fatal_crashes) / float(street.fatal_crashes + street.other_crashes)
    fuller = all(float(interurban[share]) < float(street[share]) for share in shares)
    return narrower and deaths and fuller


def write() -> dict[str, pd.DataFrame]:
    """Write ``dgt_audit_regional``, ``dgt_audit_junction_coding``, ``dgt_audit_presence_coding``,
    ``dgt_audit_recodings``, ``dgt_audit_detectors``, ``dgt_audit_road_breaks``,
    ``dgt_audit_place_coding``, ``dgt_audit_fall_coding``, ``dgt_audit_city_coding``,
    ``dgt_audit_outcome_recording`` and ``gen_coding_by_region`` to ``reports/tables``.

    Then it warns of each year whose Basque crashes in towns fall far more than their interurban
    ones (:func:`basque_town_falls`), and stops if a detector of DGT's coding changes finds other
    province-years than it is expected to (:func:`detector_checks`); the tables are written first,
    so that the change can be read in them."""
    frame = read()
    status = statuses(frame)
    coding = junction_coding(frame, status)
    recodings = recodings_by_year()
    detectors = detector_table()
    tables = {
        "dgt_audit_regional": regional_recording(frame, status, coding),
        "dgt_audit_junction_coding": coding,
        "dgt_audit_presence_coding": presence_coding(frame),
        "dgt_audit_recodings": recodings,
        "dgt_audit_detectors": detectors,
        "dgt_audit_road_breaks": road_group_breaks(),
        "dgt_audit_place_coding": place_coding(frame),
        "dgt_audit_fall_coding": fall_coding(frame),
        "dgt_audit_city_coding": city_coding(frame),
        "dgt_audit_outcome_recording": outcome_recording(frame, status),
        "gen_coding_by_region": coding_by_region(),
    }
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(TABLES_DIR / f"{name}.csv", index=False, float_format="%.6g")
    for fall in basque_town_falls(recodings):
        log.warning(
            "DGT's Basque records hold %d%% fewer crashes in towns in %d than the year before "
            "(%d to %d) while their interurban crashes hold steady (%d to %d): a change in "
            "recording is not ruled out, and the pages say so",
            fall["fall"],
            fall["year"],
            *fall["urban"],
            *fall["interurban"],
        )
    failed = [
        claim for claim, holds in detector_checks(detectors, coding, recodings).items() if not holds
    ]
    if failed:
        raise ValueError(f"DGT's coding detectors find other province-years: {'; '.join(failed)}")
    return tables
