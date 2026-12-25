"""Readers for the published DGT tables: the yearbook series from 1993 and the yearly statistical
tables.

Every function returns a tidy ``pandas.DataFrame`` and records the sheet it came from in a
``source_sheet`` column. Sheet layouts are located by the label in the first header cell rather than
by fixed row numbers so that small layout shifts in future releases are caught as parse errors.
"""

from __future__ import annotations

import logging
from pathlib import Path

import openpyxl
import pandas as pd

from dgt_stats import agebands
from dgt_stats.paths import (
    DGT_STAGING_DIR,
    SERIES_PATH,
    TABLE_WORKBOOK_YEARS,
    TABLE_YEARS,
    tables_raw_path,
)

log = logging.getLogger(__name__)

MONTH_ABBREVIATIONS = (
    "Ene.",
    "Feb.",
    "Mar.",
    "Abr.",
    "May.",
    "Jun.",
    "Jul.",
    "Ago.",
    "Sep.",
    "Oct.",
    "Nov.",
    "Dic.",
)
MONTH_NAMES = (
    "Enero",
    "Febrero",
    "Marzo",
    "Abril",
    "Mayo",
    "Junio",
    "Julio",
    "Agosto",
    "Septiembre",
    "Octubre",
    "Noviembre",
    "Diciembre",
)

# Monthly sheets in the series workbook: sheet -> (metric, zone).
MONTHLY_SHEETS: dict[str, tuple[str, str]] = {
    "M_I-U_Meses": ("deaths_30d", "all"),
    "M_I_Meses": ("deaths_30d", "interurban"),
    "M_U_Meses": ("deaths_30d", "urban"),
    "HG_I-U_Meses": ("hospitalised_30d", "all"),
    "HG_I_Meses": ("hospitalised_30d", "interurban"),
    "HG_U_Meses": ("hospitalised_30d", "urban"),
    "HL_I-U_Meses": ("non_hospitalised_30d", "all"),
    "HL_I_Meses": ("non_hospitalised_30d", "interurban"),
    "HL_U_Meses": ("non_hospitalised_30d", "urban"),
    "Vict_I-U_Meses": ("victims_30d", "all"),
    "Vict_I_Meses": ("victims_30d", "interurban"),
    "Vict_U_Meses": ("victims_30d", "urban"),
    "Fallec_24h_I_U": ("deaths_24h", "all"),
    "Fallec_24h_I": ("deaths_24h", "interurban"),
    "Fallec_24h_U": ("deaths_24h", "urban"),
}

# Driver / occupant death sheets by vehicle type: sheet -> (population, severity, zone).
ROAD_USER_SHEETS: dict[str, tuple[str, str, str]] = {
    "Cond-Pasj_MU_I-U": ("drivers_and_passengers", "deaths_30d", "all"),
    "Cond-Pasj_MU_I": ("drivers_and_passengers", "deaths_30d", "interurban"),
    "Cond-Pasj_MU_U": ("drivers_and_passengers", "deaths_30d", "urban"),
    "Cond-Pasj_HG_I-U": ("drivers_and_passengers", "hospitalised_30d", "all"),
    "Cond-Pasj_HG_I": ("drivers_and_passengers", "hospitalised_30d", "interurban"),
    "Cond-Pasj_HG_U": ("drivers_and_passengers", "hospitalised_30d", "urban"),
    "Cond-Pasj_HL_I-U": ("drivers_and_passengers", "non_hospitalised_30d", "all"),
    "Cond-Pasj_HL_I": ("drivers_and_passengers", "non_hospitalised_30d", "interurban"),
    "Cond-Pasj_HL_U": ("drivers_and_passengers", "non_hospitalised_30d", "urban"),
    "Cond_MU_I-U": ("drivers", "deaths_30d", "all"),
    "Cond_MU_I": ("drivers", "deaths_30d", "interurban"),
    "Cond_MU_U": ("drivers", "deaths_30d", "urban"),
    "Cond_HG_I-U": ("drivers", "hospitalised_30d", "all"),
    "Cond_HG_I": ("drivers", "hospitalised_30d", "interurban"),
    "Cond_HG_U": ("drivers", "hospitalised_30d", "urban"),
    "Cond_HL_I-U": ("drivers", "non_hospitalised_30d", "all"),
    "Cond_HL_I": ("drivers", "non_hospitalised_30d", "interurban"),
    "Cond_HL_U": ("drivers", "non_hospitalised_30d", "urban"),
}

# The series' column for cyclists, and the name for them in TABLA 2.2 and 4.1.1.
SERIES_BICYCLES = "Bicicletas"
TABLE_BICYCLES = "Bicicleta"

_WORKBOOKS: dict[Path, openpyxl.Workbook] = {}


def _workbook(path: Path) -> openpyxl.Workbook:
    """Open a workbook once per process; ``close_workbooks`` releases the file handles."""
    if path not in _WORKBOOKS:
        _WORKBOOKS[path] = openpyxl.load_workbook(path, read_only=True, data_only=True)
    return _WORKBOOKS[path]


def close_workbooks() -> None:
    """Close every cached read-only workbook and drop it from the cache."""
    for workbook in _WORKBOOKS.values():
        workbook.close()
    _WORKBOOKS.clear()


def _rows(path: Path, sheet: str) -> list[tuple]:
    return [tuple(row) for row in _workbook(path)[sheet].iter_rows(values_only=True)]


def _text(value: object) -> str:
    return "" if value is None else " ".join(str(value).split())


def _find_header(rows: list[tuple], first_cell: str) -> int:
    for index, row in enumerate(rows):
        if row and _text(row[0]).lower() == first_cell.lower():
            return index
    raise ValueError(f"header row starting with {first_cell!r} not found")


def _number(value: object) -> float | None:
    """Numeric cell or ``None``; the series workbook uses '.' for not-available."""
    if value is None or (isinstance(value, str) and value.strip() in {"", ".", "-"}):
        return None
    return float(value)


def _has_number(cells: tuple) -> bool:
    return any(isinstance(cell, (int, float)) for cell in cells)


def _year_rows(rows: list[tuple], header_index: int) -> list[tuple]:
    """The rows below the header that start with a year. Numbers under any other label raise: a
    year with a note beside it, for one, would be left out of the series."""
    body = []
    for row in rows[header_index + 1 :]:
        try:
            year = int(row[0])
        except (IndexError, TypeError, ValueError):
            if _has_number(row[1:]):
                raise ValueError(f"series: numbers in a row labelled {_text(row[0])!r}") from None
            continue
        body.append((year, *row[1:]))
    return body


# --------------------------------------------------------------------------- series workbook


def read_series_annual() -> pd.DataFrame:
    """Annual national totals from 1993: crashes by zone, victims by severity, and DGT rate table."""
    frames: list[pd.DataFrame] = []

    rows = _rows(SERIES_PATH, "Acc_Vict")
    header = _find_header(rows, "Años")
    for year, total, _, interurban, _, urban, *_ in _year_rows(rows, header):
        frames.append(
            pd.DataFrame(
                {
                    "year": year,
                    "metric": "crashes",
                    "zone": ["all", "interurban", "urban"],
                    "value": [_number(total), _number(interurban), _number(urban)],
                    "source_sheet": "Acc_Vict",
                }
            )
        )

    rows = _rows(SERIES_PATH, "Vict_I-U")
    header = _find_header(rows, "Años")
    for year, total, deaths, hosp, non_hosp, *_ in _year_rows(rows, header):
        frames.append(
            pd.DataFrame(
                {
                    "year": year,
                    "metric": [
                        "victims_30d",
                        "deaths_30d",
                        "hospitalised_30d",
                        "non_hospitalised_30d",
                    ],
                    "zone": "all",
                    "value": [_number(total), _number(deaths), _number(hosp), _number(non_hosp)],
                    "source_sheet": "Vict_I-U",
                }
            )
        )

    rows = _rows(SERIES_PATH, "Tasas_Acc_Vic")
    header = _find_header(rows, "Años")
    rate_metrics = (
        "vehicle_fleet",
        "crashes_per_10k_vehicles",
        "deaths_per_10k_vehicles",
        "deaths_per_1k_crashes",
        "injured_per_1k_crashes",
        "deaths_per_10k_population",
    )
    for year, *values in _year_rows(rows, header):
        frames.append(
            pd.DataFrame(
                {
                    "year": year,
                    "metric": list(rate_metrics),
                    "zone": "all",
                    "value": [_number(v) for v in values[: len(rate_metrics)]],
                    "source_sheet": "Tasas_Acc_Vic",
                }
            )
        )

    out = pd.concat(frames, ignore_index=True)
    return out.astype(
        {"year": "int16", "metric": "string", "zone": "string", "source_sheet": "string"}
    )


def read_series_monthly() -> pd.DataFrame:
    """Every monthly sheet stacked: year × month × metric × zone."""
    frames: list[pd.DataFrame] = []
    for sheet, (metric, zone) in MONTHLY_SHEETS.items():
        rows = _rows(SERIES_PATH, sheet)
        header = _find_header(rows, "Años")
        labels = [_text(cell) for cell in rows[header][1:13]]
        if tuple(labels) != MONTH_ABBREVIATIONS:
            raise ValueError(f"{sheet}: unexpected month header {labels}")
        for year, *values in _year_rows(rows, header):
            months = [_number(v) for v in values[:12]]
            total = _number(values[12]) if len(values) > 12 else None
            frames.append(
                pd.DataFrame(
                    {
                        "year": year,
                        "month": range(1, 13),
                        "metric": metric,
                        "zone": zone,
                        "value": months,
                        "annual_total": total,
                        "source_sheet": sheet,
                    }
                )
            )
    out = pd.concat(frames, ignore_index=True)
    return out.astype(
        {
            "year": "int16",
            "month": "int8",
            "metric": "string",
            "zone": "string",
            "source_sheet": "string",
        }
    )


def read_series_road_users() -> pd.DataFrame:
    """Driver (and passenger) casualties by vehicle type × year × zone, from 1993.

    The columns are as published. From 2024 the ``Bicicletas`` column of the 2025 edition leaves
    out some cyclists that ``TOTAL`` counts, so the columns no longer add up to it there
    (``validate.check_series_road_users``); cyclists are counted from the microdata or TABLA 2.2.
    """
    records: list[dict[str, object]] = []
    for sheet, (population, severity, zone) in ROAD_USER_SHEETS.items():
        rows = _rows(SERIES_PATH, sheet)
        header = _find_header(rows, "Años")
        types = {
            column: _text(cell)
            for column, cell in enumerate(rows[header])
            if column and _text(cell)
        }
        for year, *values in _year_rows(rows, header):
            for column, vehicle_type in types.items():
                records.append(
                    {
                        "year": year,
                        "population": population,
                        "severity": severity,
                        "vehicle_type": vehicle_type,
                        "is_total": vehicle_type.upper() == "TOTAL",
                        "zone": zone,
                        "value": _number(values[column - 1]),
                        "source_sheet": sheet,
                    }
                )
    out = pd.DataFrame.from_records(records)
    return out.astype(
        {
            "year": "int16",
            "population": "string",
            "severity": "string",
            "vehicle_type": "string",
            "zone": "string",
            "source_sheet": "string",
        }
    )


# --------------------------------------------------------------------------- province and month tables

PROVINCE_TABLE_METRICS = (
    "crashes",
    "fatal_crashes",
    "deaths_30d",
    "hospitalised_30d",
    "non_hospitalised_30d",
)


# The years whose province and month tables (TABLA 1.1 and 3.1) the microdata are reconciled with:
# every yearly workbook, which from 2020 share one layout.
PROVINCE_MONTH_TABLE_YEARS = TABLE_WORKBOOK_YEARS


def read_table_1_1(year: int) -> pd.DataFrame:
    """TABLA 1.1: one year's crashes and victims by province and zone."""
    rows = _rows(tables_raw_path(year), "TABLA 1.1")
    header = _find_header(rows, "PROVINCIAS")
    zones = ("interurban", "urban", "all")
    frames: list[pd.DataFrame] = []
    for row in rows[header + 2 :]:
        name = _text(row[0])
        if not name:
            continue
        values = [_number(v) for v in row[1:16]]
        if all(v is None for v in values):
            continue
        for zone_index, zone in enumerate(zones):
            block = values[zone_index * 5 : zone_index * 5 + 5]
            frames.append(
                pd.DataFrame(
                    {
                        "year": year,
                        "province": name,
                        "is_total": name.upper() == "TOTAL",
                        "zone": zone,
                        "metric": list(PROVINCE_TABLE_METRICS),
                        "value": block,
                        "source_sheet": "TABLA 1.1",
                    }
                )
            )
    out = pd.concat(frames, ignore_index=True)
    return out.astype(
        {
            "year": "int16",
            "province": "string",
            "zone": "string",
            "metric": "string",
            "source_sheet": "string",
        }
    )


MONTH_TABLE_METRICS = (
    "crashes",
    "fatal_crashes",
    "victims_30d",
    "deaths_30d",
    "hospitalised_30d",
    "non_hospitalised_30d",
)


def read_table_3_1(year: int) -> pd.DataFrame:
    """TABLA 3.1: one year's crashes and victims by month and zone."""
    rows = _rows(tables_raw_path(year), "TABLA 3.1")
    header = _find_header(rows, "MES")
    zones = ("interurban", "urban", "all")
    frames: list[pd.DataFrame] = []
    for row in rows[header + 3 :]:
        name = _text(row[0])
        if not name:
            continue
        month = MONTH_NAMES.index(name) + 1 if name in MONTH_NAMES else None
        values = [_number(v) for v in row[1:19]]
        if all(v is None for v in values):
            continue
        if month is None and name.upper() != "TOTAL":
            raise ValueError(f"TABLA 3.1 {year}: {name!r} is neither a month nor the total")
        for zone_index, zone in enumerate(zones):
            block = values[zone_index * 6 : zone_index * 6 + 6]
            frames.append(
                pd.DataFrame(
                    {
                        "year": year,
                        "month_name": name,
                        "month": month,
                        "is_total": name.upper() == "TOTAL",
                        "zone": zone,
                        "metric": list(MONTH_TABLE_METRICS),
                        "value": block,
                        "source_sheet": "TABLA 3.1",
                    }
                )
            )
    out = pd.concat(frames, ignore_index=True)
    return out.astype(
        {
            "year": "int16",
            "month_name": "string",
            "month": "Int8",
            "zone": "string",
            "metric": "string",
            "source_sheet": "string",
        }
    )


# TABLA 2.3's zone blocks and the columns of each, by header. The crashes "con heridos" are those
# with no death within 30 days: with the fatal ones they add up to the crashes "con víctimas".
VEHICLE_TABLE_ZONES = {
    "Total": "all",
    "Vías interurbanas": "interurban",
    "Vías urbanas": "urban",
}
VEHICLE_TABLE_METRICS = {
    "Accidentes con víctimas": "crashes",
    "Accidentes mortales a 30 días": "fatal_crashes",
    "Accidentes con heridos": "non_fatal_crashes",
}


def read_province_tables_all(years: tuple[int, ...] = PROVINCE_MONTH_TABLE_YEARS) -> pd.DataFrame:
    out = pd.concat([read_table_1_1(year) for year in years], ignore_index=True)
    close_workbooks()
    return out


def read_month_tables_all(years: tuple[int, ...] = PROVINCE_MONTH_TABLE_YEARS) -> pd.DataFrame:
    out = pd.concat([read_table_3_1(year) for year in years], ignore_index=True)
    close_workbooks()
    return out


# The yearly workbooks, from 2020, publish the vehicle tables 2.2 and 2.3 in one layout.
VEHICLE_TABLE_YEARS = TABLE_WORKBOOK_YEARS
UNIT_ROLES = ("total", "driver", "passenger", "pedestrian")
UNIT_VICTIM_METRICS = (
    "involved",
    "victims_30d",
    "deaths_30d",
    "hospitalised_30d",
    "non_hospitalised_30d",
)


def read_table_2_3(year: int) -> pd.DataFrame:
    """TABLA 2.3: units (vehicles and pedestrians) involved, by type, zone and crash severity.

    The yearly workbooks from 2020 share the layout: one row per unit type, three zone blocks of
    three severity columns (injury crashes, 30-day fatal crashes, crashes with injured only). The
    headers are checked, because the columns are read by position.
    """
    rows = _rows(tables_raw_path(year), "TABLA 2.3")
    header = _find_header(rows, "TIPO VEHÍCULO")
    zone_labels = [_text(cell) for cell in rows[header][1:10:3]]
    column_labels = [_text(cell) for cell in rows[header + 1][1:10]]
    if zone_labels != list(VEHICLE_TABLE_ZONES) or column_labels != 3 * list(VEHICLE_TABLE_METRICS):
        raise ValueError(f"TABLA 2.3 {year}: unexpected headers {zone_labels} {column_labels}")
    frames: list[pd.DataFrame] = []
    for row in rows[header + 2 :]:
        name = _text(row[0])
        if not name:
            continue
        values = [_number(v) for v in row[1:10]]
        if all(v is None for v in values):
            continue
        for zone_index, zone in enumerate(VEHICLE_TABLE_ZONES.values()):
            block = values[zone_index * 3 : zone_index * 3 + 3]
            frames.append(
                pd.DataFrame(
                    {
                        "year": year,
                        "unit_type": name,
                        "is_total": name.upper() == "TOTAL",
                        "zone": zone,
                        "metric": list(VEHICLE_TABLE_METRICS.values()),
                        "value": block,
                        "source_sheet": "TABLA 2.3",
                    }
                )
            )
        if name.upper() == "TOTAL":
            break
    out = pd.concat(frames, ignore_index=True)
    return out.astype(
        {
            "year": "int16",
            "unit_type": "string",
            "zone": "string",
            "metric": "string",
            "source_sheet": "string",
        }
    )


def read_units_by_type_all(years: tuple[int, ...] = VEHICLE_TABLE_YEARS) -> pd.DataFrame:
    out = pd.concat([read_table_2_3(year) for year in years], ignore_index=True)
    close_workbooks()
    return out


def read_table_2_2(year: int) -> pd.DataFrame:
    """TABLA 2.2: victims by means of transport, role (driver, passenger, pedestrian) and zone.

    2020–2022 publish one sheet with the interurban and urban blocks side by side; from 2023 it is
    split into ``2.2.I`` and ``2.2.U``. Each zone block is four role blocks of five columns: units
    involved, victims, deaths, hospitalised and non-hospitalised (30-day definitions).
    """
    path = tables_raw_path(year)
    names = {_sheet_key(name): name for name in _workbook(path).sheetnames}
    sheets = [("2.2", None)] if "2.2" in names else [("2.2.I", "interurban"), ("2.2.U", "urban")]
    frames: list[pd.DataFrame] = []
    for key, zone in sheets:
        rows = _rows(path, names[key])
        header = _find_header(rows, "CLASES DE USUARIOS")
        if zone is None:
            if _text(rows[header][1]).lower() != "vías interurbanas":
                raise ValueError(f"TABLA 2.2 {year}: expected interurban and urban blocks")
            zones: tuple[str, ...] = ("interurban", "urban")
        else:
            zones = (zone,)
        width = len(UNIT_ROLES) * len(UNIT_VICTIM_METRICS)
        for row in rows[header + 1 :]:
            name = _text(row[0])
            if not name or not isinstance(row[1], (int, float)):
                if _has_number(row[1:]):
                    raise ValueError(f"TABLA 2.2 {year}: {name!r} has numbers but no units")
                continue
            values = [_number(v) for v in row[1 : 1 + width * len(zones)]]
            for zone_index, block_zone in enumerate(zones):
                for role_index, role in enumerate(UNIT_ROLES):
                    start = zone_index * width + role_index * len(UNIT_VICTIM_METRICS)
                    frames.append(
                        pd.DataFrame(
                            {
                                "year": year,
                                "unit_type": name,
                                "is_total": name.upper() == "TOTAL",
                                "zone": block_zone,
                                "role": role,
                                "metric": list(UNIT_VICTIM_METRICS),
                                "value": values[start : start + len(UNIT_VICTIM_METRICS)],
                                "source_sheet": names[key],
                            }
                        )
                    )
            if name.upper() == "TOTAL":
                break
    out = pd.concat(frames, ignore_index=True)
    return out.astype(
        {
            "year": "int16",
            "unit_type": "string",
            "zone": "string",
            "role": "string",
            "metric": "string",
            "source_sheet": "string",
        }
    )


def read_victims_by_mode_all(years: tuple[int, ...] = VEHICLE_TABLE_YEARS) -> pd.DataFrame:
    out = pd.concat([read_table_2_2(year) for year in years], ignore_index=True)
    close_workbooks()
    return out


# --------------------------------------------------------------------------- driver tables from 2014

DRIVER_SEX_LABELS = {
    "v": "male",
    "hombre": "male",
    "hombres": "male",
    "m": "female",
    "mujer": "female",
    "mujeres": "female",
    "desconocido": "unknown",
    "se desconoce": "unknown",
}
DRIVER_SEVERITIES = ("deaths_30d", "hospitalised_30d", "non_hospitalised_30d")
DRIVER_SEVERITY_HEADERS = ("fallecidos", "heridos hospitalizados", "heridos no hospitalizados")
DRIVER_TOTAL_LABELS = {"total", "totales"}
DRIVER_ZONES = {"I": "interurban", "U": "urban"}
CHILD_BAND = "0-14"


def _sheet_key(name: object) -> str:
    return _text(name).upper().removeprefix("TABLA ").strip()


def _rows_any(path: Path, sheet_key: str) -> list[tuple]:
    """Rows of the sheet whose name (without the 'TABLA ' prefix) is ``sheet_key``.

    Legacy ``.xls`` workbooks (2014) go through pandas/xlrd, everything else through openpyxl.
    """
    if path.suffix == ".xls":
        with pd.ExcelFile(path) as book:
            names = {_sheet_key(name): name for name in book.sheet_names}
            frame = book.parse(names[sheet_key], header=None)
        return [
            tuple(None if pd.isna(value) else value for value in row)
            for row in frame.itertuples(index=False)
        ]
    names = {_sheet_key(name): name for name in _workbook(path).sheetnames}
    return _rows(path, names[sheet_key])


def _driver_band(parsed: tuple[int, int | None] | None) -> str:
    if parsed is None:
        return agebands.UNKNOWN
    key = agebands.band_for(parsed[0], parsed[1], agebands.DGT_BANDS)
    if key is None and parsed[1] is not None and parsed[1] <= 14:
        return CHILD_BAND
    if key is None:
        raise ValueError(f"driver table: age {parsed} outside the driver bands")
    return key


def _driver_header(rows: list[tuple]) -> int:
    for index, row in enumerate(rows):
        if len(row) > 2 and _text(row[2]).lower() in DRIVER_TOTAL_LABELS:
            return index
    raise ValueError("driver table: header row with 'Total' in the third column not found")


def _driver_body(rows: list[tuple], first_index: int) -> tuple[list[tuple[str, str, tuple]], tuple]:
    """``[(age_label, sex, row), ...]`` for the data rows, and the published grand-total row.

    Per-age total rows and the grand-total group are skipped; the last total-like row of the sheet
    is returned so callers can verify the parsed sum against the published total.
    """
    body: list[tuple[str, str, tuple]] = []
    grand_total: tuple | None = None
    current: str | None = None
    for row in rows[first_index:]:
        first, second = _text(row[0]), _text(row[1]) if len(row) > 1 else ""
        if first.lower() in DRIVER_TOTAL_LABELS and not second:
            grand_total = row
            continue
        if first.lower() in DRIVER_TOTAL_LABELS:
            current = None  # the grand-total group (2015 onwards): rows by sex, then 'Total'
        elif first:
            current = first
        sex = DRIVER_SEX_LABELS.get(second.lower())
        if current is None and second.lower() == "total":
            grand_total = row
        if current is None or sex is None:
            continue
        body.append((current, sex, row))
    if grand_total is None:
        raise ValueError("driver table: grand total row not found")
    return body, grand_total


def _cyclists_counted_twice(year: int, zone: str, frame: pd.DataFrame) -> dict[str, float]:
    """By severity, how many drivers the bicycle column of table 4.1.1 (``frame``) holds beyond the
    cyclist drivers of TABLA 2.2, where the yearbook series' columns fall short of its ``TOTAL``
    by as many; 0 elsewhere.

    The 2024 workbook's interurban sheet is so: 5 drivers killed, 5 hospitalised and 13 not
    hospitalised, the cyclists the series' own bicycle column leaves out. Both comparisons are
    needed. The first alone would accept any slip of the bicycle column, and the second alone a slip
    of another column that one of the bicycle column makes up for.
    """
    if year not in VEHICLE_TABLE_YEARS:
        return dict.fromkeys(DRIVER_SEVERITIES, 0.0)
    column = frame[frame.vehicle_type == TABLE_BICYCLES].groupby("severity").value.sum()
    victims = read_table_2_2(year)
    cyclists = (
        victims[
            (victims.unit_type == TABLE_BICYCLES)
            & (victims.role == "driver")
            & (victims.zone == zone)
        ]
        .groupby("metric")
        .value.sum()
    )
    series = read_series_road_users()
    drivers = series[
        (series.year == year) & (series.population == "drivers") & (series.zone == zone)
    ]
    twice = {}
    for severity in DRIVER_SEVERITIES:
        block = drivers[drivers.severity == severity]
        shortfall = block.value[block.is_total].sum() - block.value[~block.is_total].sum()
        beyond = column.get(severity, 0.0) - cyclists.get(severity, 0.0)
        twice[severity] = float(beyond) if beyond == shortfall else 0.0
    return twice


def read_table_4_1_1(year: int) -> pd.DataFrame:
    """Table 4.1.1: driver victims by age band, sex and vehicle type, interurban and urban.

    One row per age × sex × vehicle type × severity (killed, hospitalised, not hospitalised, all
    30-day). Sexes are recorded as published (male, female, unknown). Totals by age and sex are not
    stored, they are sums; the vehicle ``Total`` is stored as published. The parsed rows must
    reproduce the published grand total of each severity, and the vehicle types must add up to
    ``Total``. They do in every sheet but 2024's interurban one, whose bicycle column is too high
    by the drivers of :func:`_cyclists_counted_twice`, the only excess accepted.
    """
    frames: list[pd.DataFrame] = []
    for suffix, zone in DRIVER_ZONES.items():
        sheet = f"4.1.1.{suffix}"
        rows = _rows_any(_driver_table_path(year), sheet)
        header = _driver_header(rows)
        blocks: list[tuple[int, str]] = [
            (column, _text(label))
            for column, label in enumerate(rows[header])
            if column >= 2 and _text(label)
        ]
        sub = [_text(cell).lower() for cell in rows[header + 1]]
        for column, _ in blocks:
            if tuple(sub[column : column + 3]) != DRIVER_SEVERITY_HEADERS:
                raise ValueError(f"table 4.1.1 {year} {zone}: severity headers moved")
        body, grand_total = _driver_body(rows, header + 2)
        records: list[dict[str, object]] = []
        for age_label, sex, row in body:
            parsed = agebands.parse_age_label(age_label)
            for column, vehicle in blocks:
                is_total = vehicle.lower() in DRIVER_TOTAL_LABELS
                for offset, severity in enumerate(DRIVER_SEVERITIES):
                    records.append(
                        {
                            "year": year,
                            "zone": zone,
                            "age_label": age_label,
                            "age_low": None if parsed is None else parsed[0],
                            "age_high": None if parsed is None else parsed[1],
                            "band": _driver_band(parsed),
                            "sex": sex,
                            "vehicle_type": "Total" if is_total else vehicle,
                            "is_total": is_total,
                            "severity": severity,
                            "value": _number(row[column + offset]) or 0.0,
                            "source_sheet": sheet,
                        }
                    )
        frame = pd.DataFrame.from_records(records)
        parsed = frame[frame.is_total].groupby("severity").value.sum()
        for offset, severity in enumerate(DRIVER_SEVERITIES):
            published = _number(grand_total[blocks[0][0] + offset])
            if parsed[severity] != published:
                raise ValueError(
                    f"table 4.1.1 {year} {zone}: parsed {severity} {parsed[severity]} != "
                    f"published {published}"
                )
        excess = frame[~frame.is_total].groupby("severity").value.sum() - parsed
        if excess.any():
            twice = _cyclists_counted_twice(year, zone, frame)
            for severity in DRIVER_SEVERITIES:
                if excess[severity] != twice[severity]:
                    raise ValueError(
                        f"table 4.1.1 {year} {zone}: the vehicle types do not add up, {severity} "
                        f"{excess[severity]:+.0f} on the total"
                    )
        frames.append(frame)
    return _driver_frame(pd.concat(frames, ignore_index=True))


def read_table_4_2(year: int) -> pd.DataFrame:
    """Table 4.2: drivers involved in injury crashes by age band, sex and vehicle type, by zone."""
    frames: list[pd.DataFrame] = []
    for suffix, zone in DRIVER_ZONES.items():
        sheet = f"4.2.{suffix}"
        rows = _rows_any(_driver_table_path(year), sheet)
        header = _driver_header(rows)
        columns = [
            (column, _text(label))
            for column, label in enumerate(rows[header])
            if column >= 2 and _text(label)
        ]
        body, grand_total = _driver_body(rows, header + 1)
        records: list[dict[str, object]] = []
        for age_label, sex, row in body:
            parsed = agebands.parse_age_label(age_label)
            for column, vehicle in columns:
                is_total = vehicle.lower() in DRIVER_TOTAL_LABELS
                records.append(
                    {
                        "year": year,
                        "zone": zone,
                        "age_label": age_label,
                        "age_low": None if parsed is None else parsed[0],
                        "age_high": None if parsed is None else parsed[1],
                        "band": _driver_band(parsed),
                        "sex": sex,
                        "vehicle_type": "Total" if is_total else vehicle,
                        "is_total": is_total,
                        "value": _number(row[column]) or 0.0,
                        "source_sheet": sheet,
                    }
                )
        frame = pd.DataFrame.from_records(records)
        parsed_total = frame[frame.is_total].value.sum()
        published = _number(grand_total[columns[0][0]])
        if parsed_total != published:
            raise ValueError(
                f"table 4.2 {year} {zone}: parsed total {parsed_total} != published {published}"
            )
        if frame[~frame.is_total].value.sum() != parsed_total:
            raise ValueError(f"table 4.2 {year} {zone}: the vehicle types do not add up")
        frames.append(frame)
    return _driver_frame(pd.concat(frames, ignore_index=True))


def read_table_4_4_fled(year: int) -> pd.DataFrame:
    """Table 4.4 (I and U): drivers involved in injury crashes, of every vehicle type, by age group
    (both sexes), and how many of them left the scene ("Fugado"). One row per zone and age group.

    The sheet holds three blocks over the same drivers: by the age of their licence ("Total
    Antigüedad" is every driver), by whether they fled, and by whether they held a licence. Its age
    groups are coarser than table 4.2's (0-13, 14-17, 18-24, 25-44, 45-64, 65-74, 75 and over,
    unrecorded). Each block's total row must match the published row total, and the fled and
    not-fled drivers must add up to every driver. Read from the raw workbook; no staging."""
    records: list[dict[str, object]] = []
    for suffix, zone in DRIVER_ZONES.items():
        sheet = f"4.4.{suffix}"
        rows = _rows_any(_driver_table_path(year), sheet)
        header = next(
            i
            for i, row in enumerate(rows)
            if len(row) > 3 and _text(row[2]).lower().startswith("de 0 a")
        )
        ages = [
            (column, _text(label))
            for column, label in enumerate(rows[header])
            if column >= 2 and _text(label) and _text(label).lower() not in DRIVER_TOTAL_LABELS
        ]
        published_total = next(
            column
            for column, label in enumerate(rows[header])
            if _text(label).lower() in DRIVER_TOTAL_LABELS
        )

        def block_total(label: str) -> tuple:
            """The 'Total' row (both sexes) of the block whose first row is labelled ``label``."""
            start = next(i for i, row in enumerate(rows) if _text(row[0]) == label)
            for row in rows[start : start + 4]:
                if _text(row[1]).lower() in DRIVER_TOTAL_LABELS:
                    return row
            raise ValueError(f"table 4.4 {year} {zone}: no total row in block {label!r}")

        every, fled, stayed = (
            block_total(label) for label in ("Total Antigüedad", "Fugado", "No fugado")
        )
        for row in (every, fled, stayed):
            parsed = sum(_number(row[column]) or 0.0 for column, _ in ages)
            if parsed != _number(row[published_total]):
                raise ValueError(f"table 4.4 {year} {zone}: age groups do not add up")
        for column, label in ages:
            involved = _number(every[column]) or 0.0
            if (_number(fled[column]) or 0.0) + (_number(stayed[column]) or 0.0) != involved:
                raise ValueError(f"table 4.4 {year} {zone}: fled and not fled differ from {label}")
            parsed = agebands.parse_age_label(label)
            records.append(
                {
                    "year": year,
                    "zone": zone,
                    "band": agebands.UNKNOWN
                    if parsed is None
                    else f"{parsed[0]}+"
                    if parsed[1] is None
                    else f"{parsed[0]}-{parsed[1]}",
                    "involved": involved,
                    "fled": _number(fled[column]) or 0.0,
                    "source_sheet": sheet,
                }
            )
    return pd.DataFrame.from_records(records)


def _driver_table_path(year: int) -> Path:
    return tables_raw_path(year, 4)


def _driver_frame(frame: pd.DataFrame) -> pd.DataFrame:
    types = {
        "year": "int16",
        "zone": "string",
        "age_label": "string",
        "age_low": "Int16",
        "age_high": "Int16",
        "band": "string",
        "sex": "string",
        "vehicle_type": "string",
        "source_sheet": "string",
    }
    if "severity" in frame:
        types["severity"] = "string"
    return frame.astype(types)


def read_driver_victims_all(years: tuple[int, ...] = TABLE_YEARS) -> pd.DataFrame:
    out = pd.concat([read_table_4_1_1(year) for year in years], ignore_index=True)
    close_workbooks()
    return out


def read_drivers_involved_all(years: tuple[int, ...] = TABLE_YEARS) -> pd.DataFrame:
    out = pd.concat([read_table_4_2(year) for year in years], ignore_index=True)
    close_workbooks()
    return out


# --------------------------------------------------------------------------- driver infractions 6.1

INFRACTION_BLOCKS = ("speed", "driver", "door", "lighting", "load", "summary")
INFRACTION_VEHICLES = {
    "total": "total",
    "bicicleta": "bicycle",
    "vmp": "vmp",
    "ciclomotor": "moped",
    "motocicleta": "motorcycle",
    "turismo": "car",
    "furgoneta": "van",
    "camión hasta": "light_truck",
    "camión más": "heavy_truck",
    "autobús": "bus",
    "otro vehículo": "other",
    "se desconoce": "unknown",
    "sin dato": "unknown",
    "peatón": None,  # 2015 only, all zeros
}
# Item labels that identify their block; the shared ones (none, unknown, total) take the current
# block, and a repeated item advances to the next block.
INFRACTION_ITEMS = {
    "infracción de velocidad": ("speed", "speed_infraction"),
    "marcha lenta": ("speed", "too_slow"),
    "ninguna infracción de velocidad": ("speed", "none"),
    "no respetar señal de stop": ("driver", "stop_sign"),
    "no respetar paso para peatones": ("driver", "pedestrian_crossing"),
    "no respetar otra regulación": ("driver", "other_priority"),
    "circular en sentido contrario": ("driver", "wrong_way"),
    "invadir parcialmente": ("driver", "partial_wrong_side"),
    "adelantar antirreglamentariamente": ("driver", "overtaking"),
    "no mantener el intervalo": ("driver", "safety_distance"),
    "otra infracción": ("driver", "other_infraction"),
    "apertura de puertas": ("door", "door_opening"),
    "incorrecta utilización del alumbrado": ("lighting", "lighting"),
    "exceso, mal acondicionamiento": ("load", "load"),
    "alguna infracción": ("summary", "any"),
}
INFRACTION_SHARED = {
    "ninguna infracción": "none",
    "se desconoce": "unknown",
    "se ignora": "unknown",
    "total": "total",
}
INFRACTION_PREFIXES = (
    "infracciones de velocidad",
    "infracciones del conductor",
    "infracciones de apertura de puerta",
    "infracciones de alumbrado",
    "infracciones de carga del vehículo",
    "resumen de infracciones",
)


def _infraction_key(label: str) -> str:
    text = " ".join(label.lower().split())
    for prefix in INFRACTION_PREFIXES:
        if text.startswith(prefix + " "):
            text = text[len(prefix) + 1 :]
            break
    return text


def _classify_infraction(text: str, current: str, seen: set[tuple[str, str]]) -> tuple[str, str]:
    """(block, item) for a row label given the current block and the items already recorded."""
    for pattern, (block, item) in INFRACTION_ITEMS.items():
        if text.startswith(pattern):
            return block, item
    if text.startswith("total conductores") or text.startswith("total resumen"):
        return "summary", "total"
    for pattern, item in INFRACTION_SHARED.items():
        if text == pattern or text.startswith(pattern + " "):
            block = current
            if (block, item) in seen:
                block = INFRACTION_BLOCKS[min(INFRACTION_BLOCKS.index(block) + 1, 5)]
            return block, item
    raise ValueError(f"table 6.1: unknown row label {text!r}")


def read_table_6_1(year: int, zone: str) -> pd.DataFrame:
    """TABLA 6.1.I / 6.1.U: drivers involved by vehicle type × infraction, one year and zone.

    Long format: ``year``, ``zone``, ``block`` (speed, driver, door, lighting, load, summary),
    ``item``, ``vehicle_group``, ``value``. The block totals are the drivers involved. Rows are
    located by label, so the four layouts from 2014 parse the same way, and so are the vehicle
    columns: their groups must add up to the total in every row, or a column was not recognised.
    """
    zone_code = {"interurban": "I", "urban": "U"}[zone]
    rows = _rows_any(tables_raw_path(year, 6), f"6.1.{zone_code}")
    header_index = next(
        i for i, row in enumerate(rows) if any("bicicleta" in _text(c).lower() for c in row)
    )
    columns: dict[int, str] = {}
    for index, cell in enumerate(rows[header_index]):
        text = _text(cell).lower()
        if not text:
            continue
        for pattern, group in INFRACTION_VEHICLES.items():
            if text.startswith(pattern):
                if group is not None:
                    columns[index] = group
                break
    if "total" not in columns.values() or "car" not in columns.values():
        raise ValueError(f"table 6.1 {year} {zone}: vehicle columns not found")
    first_value = min(columns)
    records: list[dict[str, object]] = []
    current = "speed"
    seen: set[tuple[str, str]] = set()
    for row in rows[header_index + 1 :]:
        label_cells = [_text(c) for c in row[:first_value] if isinstance(c, str) and _text(c)]
        values = [_number(row[i]) if i < len(row) else None for i in columns]
        if not label_cells or all(v is None for v in values):
            continue
        text = _infraction_key(label_cells[-1])
        if text.startswith("debido a"):
            break
        block, item = _classify_infraction(text, current, seen)
        current = block
        seen.add((block, item))
        for (index, group), value in zip(columns.items(), values):
            records.append(
                {
                    "year": year,
                    "zone": zone,
                    "block": block,
                    "item": item,
                    "vehicle_group": group,
                    "value": 0.0 if value is None else float(value),
                }
            )
        if item == "total" and block != "summary":
            current = INFRACTION_BLOCKS[INFRACTION_BLOCKS.index(block) + 1]
    out = pd.DataFrame.from_records(records)
    keys = ["year", "zone", "block", "item", "vehicle_group"]
    if out.duplicated(keys).any():
        raise ValueError(f"table 6.1 {year} {zone}: a row was assigned to a block twice")
    wide = out.pivot(index=["block", "item"], columns="vehicle_group", values="value")
    if (wide.drop(columns="total").sum(axis=1) != wide.total).any():
        raise ValueError(f"table 6.1 {year} {zone}: the vehicle groups do not add up to the total")
    return out.astype(
        {
            "year": "int16",
            "zone": "string",
            "block": "string",
            "item": "string",
            "vehicle_group": "string",
        }
    )


def read_driver_infractions_all(years: tuple[int, ...] = TABLE_YEARS) -> pd.DataFrame:
    frames = [read_table_6_1(year, zone) for year in years for zone in ("interurban", "urban")]
    out = pd.concat(frames, ignore_index=True)
    close_workbooks()
    return out


# --------------------------------------------------------------------------- staging layer

TABLE_BUILDERS = {
    "series_annual": read_series_annual,
    "series_monthly": read_series_monthly,
    "series_road_users": read_series_road_users,
    "tables_province": read_province_tables_all,
    "tables_month": read_month_tables_all,
    "tables_units_by_type": read_units_by_type_all,
    "tables_victims_by_mode": read_victims_by_mode_all,
    "tables_driver_victims": read_driver_victims_all,
    "tables_drivers_involved": read_drivers_involved_all,
    "tables_driver_infractions": read_driver_infractions_all,
}


def staging_path(name: str) -> Path:
    return DGT_STAGING_DIR / f"{name}.parquet"


def build_tables(force: bool = False) -> list[Path]:
    """Write every published-table frame to ``data/staging/dgt`` as Parquet."""
    written: list[Path] = []
    DGT_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    for name, builder in TABLE_BUILDERS.items():
        target = staging_path(name)
        if target.exists() and not force:
            log.info("tables %s: exists, skipping", name)
            written.append(target)
            continue
        frame = builder()
        frame.to_parquet(target, index=False)
        log.info("tables %s: %s rows -> %s", name, f"{len(frame):,}", target.name)
        written.append(target)
    close_workbooks()
    return written


def read_table(name: str) -> pd.DataFrame:
    return pd.read_parquet(staging_path(name))
