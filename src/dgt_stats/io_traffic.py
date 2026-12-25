"""Monthly road-traffic exposure series: CORES fuel consumption and state toll-motorway traffic.

The seasons page sets deaths beside traffic month by month, and the long-run trends divide deaths
by the road fuel sold each year. Two published Spanish series are monthly and reach back to the
1990s:

* **CORES** (*Corporación de Reservas Estratégicas de Productos Petrolíferos*, the body that keeps
  Spain's compulsory oil stocks and publishes the official petroleum statistics under Ley 34/1998)
  reports consumption in tonnes by product and month from January 1996. Adding the two automotive
  subtotals, ``Subtotal gasolinas auto`` and ``Subtotal gasóleos auto``, gives national road-fuel
  consumption, which covers all roads and all vehicles. Each subtotal is the sum of its products,
  the bioethanol, biodiesel and blends among them, which the reader checks; the biofuel blended
  into ordinary petrol and diesel is inside those products. CORES also publishes the biofuel's
  share of each subtotal by mass, which nothing here reads. Its legal notice requires a fixed
  source notice (``CORES_NOTICE``), with the date of last update, wherever its data are used:
  :func:`cores_notice` gives both, the date read from the workbook.
* The **Ministerio de Transportes** publishes monthly average daily intensity and
  vehicle-kilometres on the network of state toll motorways from January 1990. That is a direct
  measurement of traffic, but on 1,400-2,600 km of motorway rather than on the roads where most
  deaths happen, and the network itself changes as concessions expire.

Neither is vehicle-kilometres on all Spanish roads by month, which does not exist. What each is
and is not is set out on the site's methodology page; here they are only parsed.

A third series is annual and measured: table 1.2.14 of the Ministerio de Transportes' yearbook Los
transportes y las infraestructuras, which its Dirección General de Carreteras publishes as a
"Serie histórica" (``carreteras_<year>.pdf``), gives vehicle-kilometres on the whole interurban
network of the State, the regions and the provincial councils, by type of road, from 2004, built
from the traffic-count plans of each network. Each edition repeats every year and may revise
earlier ones (``ROAD_TRAFFIC_REVISIONS``), and its latest year is partly estimated: in the 2025
edition the regional and provincial networks keep their 2024 lengths, the latest published, and
the traffic of the administrations that sent no counts (regions, provincial councils and island
councils) is estimated from the others' growth or counts. The editions before it did the same for
their own last year (``ROAD_TRAFFIC_ESTIMATED_YEARS``), and those totals are repeated. It leaves out interurban roads run by
municipalities and other bodies, which the Ministry estimates may carry 10% of all traffic, and it
is not comparable across 2007–2008, when the road inventory was redone. It is used by
``risk_trends`` (interurban deaths per measured kilometre, the long-run page's check of road fuel as
a measure of traffic) and by ``road_class`` (deaths per measured kilometre on motorways and
conventional roads).
"""

from __future__ import annotations

import datetime as dt
import re
from functools import cache

import pandas as pd
import pymupdf

from dgt_stats.paths import CORES_FUEL_PATH, ROAD_TRAFFIC_PATH, TOLL_TRAFFIC_PATH

SPANISH_MONTHS = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}
MONTH_ABBREVIATIONS = {
    "ene": 1,
    "feb": 2,
    "mar": 3,
    "abr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "ago": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dic": 12,
}

CORES_SHEETS = {
    "Gasolinas": "Subtotal gasolinas auto",
    "Gasoleos": "Subtotal gasóleos auto",
}
CORES_COLUMNS = {"Gasolinas": "petrol_tonnes", "Gasoleos": "diesel_tonnes"}

# The words CORES's legal notice (https://www.cores.es/es/aviso-legal, section 3) requires, exactly,
# at the end of anything written with its information, plainly visible and in the type of the text
# that uses it. Where the information refers to a given date, the notice requires the date of its
# last update too.
CORES_NOTICE = "Fuente CORES (www.cores.es)"


def _text(value: object) -> str:
    return "" if pd.isna(value) else " ".join(str(value).split())


@cache
def cores_updated() -> dt.date:
    """The date of last update CORES's workbook states: "Actualizado el dd-mm-yyyy", on the cover
    sheet and again on every other sheet. A sheet without it, or with another date, stops the
    build."""
    sheets = pd.read_excel(CORES_FUEL_PATH, sheet_name=None, header=None, usecols=[0], nrows=30)
    stated: dict[str, list[str]] = {}
    for sheet, frame in sheets.items():
        cells = " | ".join(_text(value) for value in frame.to_numpy().ravel())
        stated[sheet] = re.findall(r"Actualizado el (\d{2}-\d{2}-\d{4})", cells)
    dates = {date for found in stated.values() for date in found}
    if len(dates) != 1 or not all(stated.values()):
        raise ValueError(f"CORES: the sheets do not state one date of last update: {stated}")
    return dt.datetime.strptime(dates.pop(), "%d-%m-%Y").date()


def cores_notice() -> str:
    """CORES's source notice with the date of last update: "Fuente CORES (www.cores.es), last
    updated 14 September 2026"."""
    updated = cores_updated()
    return f"{CORES_NOTICE}, last updated {updated.day} {updated:%B %Y}"


def _cores_sheet(sheet: str) -> pd.DataFrame:
    """One CORES sheet as ``year``, ``month`` and the tonnes of the automotive subtotal.

    The subtotal must equal the sum of the product columns before it (biofuels included) in every
    month, to one part in a million.
    """
    frame = pd.read_excel(CORES_FUEL_PATH, sheet_name=sheet, header=None)
    header_rows = frame.index[frame[0].map(_text) == "Año"]
    if len(header_rows) != 1:
        raise ValueError(f"CORES {sheet}: expected one 'Año' header row, found {len(header_rows)}")
    header = int(header_rows[0])
    labels = [_text(value) for value in frame.iloc[header]]
    wanted = CORES_SHEETS[sheet]
    if wanted not in labels:
        raise ValueError(f"CORES {sheet}: column {wanted!r} not found in {labels}")
    column = labels.index(wanted)
    body = frame.iloc[header + 1 :].copy()
    body["month"] = body[1].map(lambda value: SPANISH_MONTHS.get(_text(value).lower()))
    body = body[body.month.notna() & body[0].notna()]
    subtotal = pd.to_numeric(body[column], errors="coerce")
    products = body[list(range(2, column))].apply(pd.to_numeric, errors="coerce")
    gap = ((products.fillna(0).sum(axis=1) - subtotal).abs() / subtotal)[subtotal.notna()]
    if (gap > 1e-6).any():
        raise ValueError(f"CORES {sheet}: {wanted!r} is not the sum of its products")
    out = pd.DataFrame(
        {
            "year": pd.to_numeric(body[0], errors="coerce").astype("Int64"),
            "month": body.month.astype("int8"),
            CORES_COLUMNS[sheet]: subtotal,
        }
    )
    out = out[out.year.notna()]
    return out.astype({"year": "int16"}).reset_index(drop=True)


def read_cores_fuel() -> pd.DataFrame:
    """Monthly Spanish road-fuel consumption in tonnes, from January 1996.

    Columns: ``period``, ``year``, ``month``, ``petrol_tonnes``, ``diesel_tonnes`` and
    ``road_fuel_tonnes``. Months with an empty cell in either subtotal (the most recent month of one
    product before the other is published) are dropped, so the series ends where both do.
    """
    petrol = _cores_sheet("Gasolinas")
    diesel = _cores_sheet("Gasoleos")
    out = petrol.merge(diesel, on=["year", "month"], how="inner", validate="one_to_one")
    out = out.dropna(subset=["petrol_tonnes", "diesel_tonnes"])
    out["road_fuel_tonnes"] = out.petrol_tonnes + out.diesel_tonnes
    out["period"] = pd.to_datetime(pd.DataFrame({"year": out.year, "month": out.month, "day": 1}))
    out = out.sort_values("period").reset_index(drop=True)
    expected = pd.date_range(out.period.min(), out.period.max(), freq="MS")
    if not out.period.equals(pd.Series(expected)):
        raise ValueError("CORES: the monthly series has gaps or duplicates")
    return out[
        [
            "period",
            "year",
            "month",
            "petrol_tonnes",
            "diesel_tonnes",
            "road_fuel_tonnes",
        ]
    ]


def read_toll_traffic() -> pd.DataFrame:
    """Monthly traffic on the state toll-motorway network, from January 1990.

    Columns: ``period``, ``year``, ``month``, ``network_km`` (the length in service that month),
    ``imd`` (average daily intensity, vehicles) and ``veh_km_millions``. The workbook lists annual
    rows first and then monthly rows, the year appearing only on each December; both are parsed and
    only the monthly block is returned.
    """
    frame = pd.read_excel(TOLL_TRAFFIC_PATH, sheet_name=0, header=None)
    records: list[dict[str, object]] = []
    year: int | None = None
    for row in frame.itertuples(index=False):
        label = _text(row[0])
        if not label:
            continue
        parts = label.split()
        month: int | None = None
        if len(parts) == 2 and parts[0].isdigit() and len(parts[0]) == 4:
            year = int(parts[0])
            month = MONTH_ABBREVIATIONS.get(parts[1][:3].lower())
        elif len(parts) == 1:
            month = MONTH_ABBREVIATIONS.get(parts[0][:3].lower())
        if month is None or year is None:
            continue
        records.append(
            {
                "year": year,
                "month": month,
                "network_km": pd.to_numeric(row[1], errors="coerce"),
                "imd": pd.to_numeric(row[2], errors="coerce"),
                "veh_km_millions": pd.to_numeric(row[6], errors="coerce"),
            }
        )
    out = pd.DataFrame.from_records(records)
    if out.empty:
        raise ValueError("toll traffic: no monthly rows parsed")
    out = out.dropna(subset=["imd", "veh_km_millions"])
    out["period"] = pd.to_datetime(pd.DataFrame({"year": out.year, "month": out.month, "day": 1}))
    out = out.sort_values("period").drop_duplicates("period").reset_index(drop=True)
    expected = pd.date_range(out.period.min(), out.period.max(), freq="MS")
    if not out.period.equals(pd.Series(expected)):
        raise ValueError("toll traffic: the monthly series has gaps")
    return out.astype({"year": "int16", "month": "int8"})[
        ["period", "year", "month", "network_km", "imd", "veh_km_millions"]
    ]


ROAD_TRAFFIC_TABLE = "TABLA 1.2.14"
ROAD_TRAFFIC_TITLE = "TRÁFICO EN EL CONJUNTO DE LAS REDES DE CARRETERAS POR TIPO DE VÍA"
ROAD_TRAFFIC_COLUMNS = (
    "toll_motorway",
    "autovia_free_motorway",
    "multilane",
    "conventional",
)
# The yearbook's footnote (3): the 2008 figures follow a new road inventory and are not
# comparable with the years before.
ROAD_TRAFFIC_BREAK_YEAR = 2008
# How far the four types may fall short of, or exceed, the published total, in millions of
# vehicle-km. Five figures rounded to the million differ by at most 2 from their own rounded sum;
# the published 2009 row, in the 2023 and 2025 editions alike, is 5 short (249,366 against
# 249,371), and no other year is more than 1 apart.
ROAD_TRAFFIC_SUM_TOLERANCE = 5
# What each archived edition revised against the edition it replaced, found by comparing table
# 1.2.14 cell by cell when the new edition was archived (docs/data_sources.md): edition -> (the
# edition replaced, whose years ran to its own year, and the years whose figures changed). The
# replaced edition is not kept, so each new edition is compared with the current one before that
# one is retired, and recorded here; the long-run notes read the entry of the current edition.
ROAD_TRAFFIC_REVISIONS = {2025: (2023, (2021,))}
# The years whose kilometres were partly estimated in the edition that first gave them, read in the
# notes of the editions of 2022 to 2025 (tables 1.2.14 and 1.2.15; docs/data_sources.md): regional
# and provincial lengths of the year before, and traffic estimated for the administrations that
# sent no counts. No later edition the study has compared replaces those estimates, as the totals
# of these years are the same in every edition from their own on.
ROAD_TRAFFIC_ESTIMATED_YEARS = (2022, 2023, 2024, 2025)
_ROW = re.compile(r"^(\d{4})(?: \(3\))?$")


def _spanish_number(text: str) -> float:
    return float(text.replace(".", "").replace(",", "."))


def read_road_traffic() -> pd.DataFrame:
    """Annual vehicle-kilometres on the interurban network by type of road, from 2004.

    Columns: ``year``, one column per road type in millions of vehicle-km (toll motorways;
    autovías and free motorways; multi-lane roads; conventional roads), the share of heavy
    vehicles on each type (``<type>_heavy_share``), ``total`` and the heavy share of the whole
    network. Every year from the first to the last must be present, and the four types must add
    up to the published total within ``ROAD_TRAFFIC_SUM_TOLERANCE`` million vehicle-km: more than
    the table's rounding, because the published 2009 row is itself 5 million short.
    """
    document = pymupdf.open(ROAD_TRAFFIC_PATH)
    lines: list[str] | None = None
    for page in document:
        text = page.get_text()
        if ROAD_TRAFFIC_TITLE in text and ROAD_TRAFFIC_TABLE in text:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            break
    if lines is None:
        raise ValueError(f"road traffic: {ROAD_TRAFFIC_TABLE} not found in {ROAD_TRAFFIC_PATH}")
    records = []
    for index, line in enumerate(lines):
        match = _ROW.match(line)
        if not match:
            continue
        cells = lines[index + 1 : index + 11]
        try:
            values = [_spanish_number(cell) for cell in cells]
        except ValueError:
            continue
        records.append(
            {
                "year": int(match.group(1)),
                **{name: values[2 * i] for i, name in enumerate(ROAD_TRAFFIC_COLUMNS)},
                **{
                    f"{name}_heavy_share": values[2 * i + 1] / 100
                    for i, name in enumerate(ROAD_TRAFFIC_COLUMNS)
                },
                "total": values[8],
                "heavy_share": values[9] / 100,
            }
        )
    out = pd.DataFrame.from_records(records).drop_duplicates("year").sort_values("year")
    if out.empty:
        raise ValueError("road traffic: no rows parsed")
    if list(out.year) != list(range(int(out.year.min()), int(out.year.max()) + 1)):
        raise ValueError("road traffic: the annual series has gaps")
    gap = (out[list(ROAD_TRAFFIC_COLUMNS)].sum(axis=1) - out.total).abs()
    if (gap > ROAD_TRAFFIC_SUM_TOLERANCE).any():
        bad = list(out.year[gap > ROAD_TRAFFIC_SUM_TOLERANCE])
        raise ValueError(f"road traffic: types do not add up to the total in {bad}")
    return out.reset_index(drop=True)
