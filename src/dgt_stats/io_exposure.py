"""Readers for exposure denominators: the driver census and the ITV kilometre estimates."""

from __future__ import annotations

import logging
from pathlib import Path

import openpyxl
import pandas as pd

from dgt_stats import agebands
from dgt_stats.paths import (
    CENSUS_TABLES_2025_PATH,
    CENSUS_YEARS,
    DGT_STAGING_DIR,
    KM_MEAN_2022_PATH,
    KM_RELEASE_YEARS,
    census_age_raw_path,
    census_raw_path,
    census_tables_raw_path,
    km_raw_path,
)

log = logging.getLogger(__name__)

SEX_CODES = {"V": "male", "M": "female"}

# Driver census by age: the encoding of each year's text file (``paths.CENSUS_YEARS``) and the
# published class × age sheets by sex.
CENSUS_AGE_ENCODINGS = {2023: "latin-1", 2024: "latin-1", 2025: "utf-8-sig"}
CENSUS_AGE_TABLE_YEARS = tuple(range(2014, 2024))
CENSUS_AGE_SHEETS = {"P_6_1_1_7": "total", "P_6_1_2_7": "male", "P_6_1_3_7": "female"}
CENSUS_TOTAL_ROWS = {"TOTAL GENERAL", "TOTAL CENSO"}
# The published class × age tables give the holders of a car licence (B, or a class that
# requires it) by sex and age in two layouts. In the years of CENSUS_CLASS_COMBINATION_YEARS each
# row is one combination of licence classes held, and the rows add up to the row TOTAL; 2014's
# tables put some combinations together as "Otras". From 2021 each permit group is one block of
# rows that counts every driver once, and the "Permisos B" block has a row of drivers without a
# B permit ("Sin permiso grupo B"), so the holders are the census total less that row
# (:func:`read_b_permit_tables`). That layout is read for the years up to the last whose licence
# holders of any class also come from the tables (:data:`CENSUS_AGE_TABLE_YEARS`,
# :func:`licence_holders_by_age`); later years come from the text files.
CENSUS_CLASS_COMBINATION_YEARS = tuple(range(2015, 2021))
CENSUS_B_TABLE_YEARS = (2021, 2022, 2023)
WITHOUT_B_ROW = "Sin permiso grupo B"

KM_VEHICLE_TYPES = (
    "Ciclomotor",
    "Motocicleta",
    "Turismo",
    "Furgoneta",
    "Camión hasta 3.500Kg",
    "Camión más de 3.500Kg",
    "Autobús",
)


def read_census_year(year: int) -> pd.DataFrame:
    """One census extract: drivers by province, sex, licence class and year.

    Each driver is counted once, under one class, so the file sums to the number of licensed
    drivers, not to the number of permits. The class (``CLASE_PERMISO``) is not the highest one held
    and DGT's specification of the file does not say which it is; the year
    (``DESC_ANTIG_PERMISO``) counts fewer drivers than DGT's tables date by each driver's earliest
    issue. No result uses either (docs/data_sources.md).
    """
    raw = pd.read_csv(census_raw_path(year), sep="|", dtype=str, encoding="utf-8-sig")
    raw.columns = [column.strip() for column in raw.columns]
    for column in raw.columns:
        raw[column] = raw[column].str.strip()
    out = pd.DataFrame(
        {
            "census_year": year,
            "province_code": raw["COD_PROVINCIA"],
            "sex_code": raw["IND_SEXO"],
            "sex": raw["IND_SEXO"].map(SEX_CODES),
            "licence_class": raw["CLASE_PERMISO"],
            "licence_year": raw["DESC_ANTIG_PERMISO"],
            "n_drivers": pd.to_numeric(raw["NUM_CONDUCTORES"]).astype("int32"),
        }
    )
    if out["sex"].isna().any():
        raise ValueError(f"census {year}: unexpected sex code")
    return out.astype(
        {
            "census_year": "int16",
            "province_code": "string",
            "sex_code": "string",
            "sex": "string",
            "licence_class": "string",
            "licence_year": "string",
        }
    )


def read_census_all(years: tuple[int, ...] = CENSUS_YEARS) -> pd.DataFrame:
    return pd.concat([read_census_year(year) for year in years], ignore_index=True)


def _fine_band(low: int | None, high: int | None) -> str:
    key = agebands.band_for(low, high, agebands.DGT_BANDS)
    if key is None:
        raise ValueError(f"age interval {low}-{high} is outside the driver bands")
    return key


def read_census_age_year(year: int) -> pd.DataFrame:
    """Driver census by province × sex × age band for 2023–2025 (pipe-delimited text).

    ``n_drivers`` is the full census (people holding a driving permit or a moped / agricultural
    licence, counted once), which equals the published census total; ``n_permit_holders`` counts
    permit holders only and ``n_licence_only`` licence holders, some of whom also hold a permit.
    """
    if year not in CENSUS_AGE_ENCODINGS:
        raise ValueError(f"census by age {year}: its text encoding is not in CENSUS_AGE_ENCODINGS")
    raw = pd.read_csv(
        census_age_raw_path(year), sep="|", dtype=str, encoding=CENSUS_AGE_ENCODINGS[year]
    )
    raw.columns = [column.strip() for column in raw.columns]
    for column in raw.columns:
        raw[column] = raw[column].str.strip()
    parsed = [agebands.parse_age_label(label) for label in raw["EDAD"]]
    out = pd.DataFrame(
        {
            "census_year": year,
            "province_code": raw["COD_PROVINCIA"].str.zfill(2),
            "sex": raw["IND_SEXO"].map(SEX_CODES),
            "age_label": raw["EDAD"],
            "age_low": pd.array(
                [None if item is None else item[0] for item in parsed], dtype="Int16"
            ),
            "age_high": pd.array(
                [None if item is None else item[1] for item in parsed], dtype="Int16"
            ),
            "band": [agebands.UNKNOWN if item is None else _fine_band(*item) for item in parsed],
            "n_permit_holders": pd.to_numeric(raw["NUM_PERMISOS"]).astype("int64"),
            "n_licence_only": pd.to_numeric(raw["NUM_LICENCIAS"]).astype("int64"),
            "n_drivers": pd.to_numeric(raw["NUM_LICENCIAS_PERMISOS"]).astype("int64"),
        }
    )
    if out.sex.isna().any():
        raise ValueError(f"census by age {year}: unexpected sex code")
    lower = out[["n_permit_holders", "n_licence_only"]].max(axis=1)
    upper = out.n_permit_holders + out.n_licence_only
    if ((out.n_drivers < lower) | (out.n_drivers > upper)).any():
        raise ValueError(f"census by age {year}: total outside [max(permits, licences), sum]")
    return out.astype(
        {
            "census_year": "int16",
            "province_code": "string",
            "sex": "string",
            "age_label": "string",
            "band": "string",
        }
    )


def read_census_age_all(years: tuple[int, ...] = CENSUS_YEARS) -> pd.DataFrame:
    return pd.concat([read_census_age_year(year) for year in years], ignore_index=True)


def b_permit_holders_by_age(year: int, province_code: str | None = None) -> pd.DataFrame:
    """Holders of a B (car) permit by sex (male, female, total) and fine age band, national or for
    one province (``province_code``, two digits).

    It is the population licensed to drive a car; the census total (``n_drivers``) also counts
    people whose only permit is for a moped or motorcycle and holders of the LCM and LVA licences.
    National counts follow the split of :func:`licence_holders_by_age`: the published tables
    (:func:`read_b_permit_tables`) for :data:`CENSUS_B_TABLE_YEARS`, the census text files
    (:func:`read_b_permit_text`) from 2024. Counts by province exist only in the text files
    (2023-2025). Read from the raw files, so it needs no staging.
    """
    if province_code is None and year in CENSUS_B_TABLE_YEARS:
        return read_b_permit_tables(year)
    return read_b_permit_text(year, province_code)


def read_b_permit_text(year: int, province_code: str | None = None) -> pd.DataFrame:
    """Holders of a B (car) permit from ``NUM_PERMISOS_B`` of the census text file, which only the
    text-file years carry; columns as :func:`b_permit_holders_by_age`."""
    if year not in CENSUS_AGE_ENCODINGS:
        raise ValueError(f"B-permit holders by age: no census text file for {year}")
    raw = pd.read_csv(
        census_age_raw_path(year), sep="|", dtype=str, encoding=CENSUS_AGE_ENCODINGS[year]
    )
    raw.columns = [column.strip() for column in raw.columns]
    if province_code is not None:
        raw = raw[raw["COD_PROVINCIA"].str.strip().str.zfill(2) == province_code]
        if raw.empty:
            raise ValueError(f"B-permit holders by age {year}: no rows for {province_code}")
    parsed = [agebands.parse_age_label(label.strip()) for label in raw["EDAD"]]
    frame = pd.DataFrame(
        {
            "sex": raw["IND_SEXO"].str.strip().map(SEX_CODES),
            "band": [agebands.UNKNOWN if item is None else _fine_band(*item) for item in parsed],
            "n_b_permit_holders": pd.to_numeric(raw["NUM_PERMISOS_B"].str.strip()),
            "n_permit_holders": pd.to_numeric(raw["NUM_PERMISOS"].str.strip()),
        }
    )
    if frame.sex.isna().any():
        raise ValueError(f"B-permit holders by age {year}: unexpected sex code")
    if (frame.n_b_permit_holders > frame.n_permit_holders).any():
        raise ValueError(f"B-permit holders by age {year}: more B permits than permit holders")
    by_sex = frame.groupby(["sex", "band"]).n_b_permit_holders.sum().reset_index()
    total = frame.groupby("band").n_b_permit_holders.sum().reset_index().assign(sex="total")
    out = pd.concat([by_sex, total], ignore_index=True).assign(year=year)
    return out[["year", "sex", "band", "n_b_permit_holders"]].astype(
        {"year": "int16", "sex": "string", "band": "string", "n_b_permit_holders": "int64"}
    )


def read_census_age_tables(year: int) -> pd.DataFrame:
    """Published census by licence class × age band (sheets P.6.1.1.7 and the men/women variants).

    Only the census total row is kept (``TOTAL GENERAL`` up to 2020, ``Total censo`` from 2021): one
    row per sex × age band with the number of drivers. The parsed bands must sum to the published
    total column, otherwise the reader raises.
    """
    workbook = openpyxl.load_workbook(census_tables_raw_path(year), read_only=True, data_only=True)
    records: list[dict[str, object]] = []
    try:
        for sheet, sex in CENSUS_AGE_SHEETS.items():
            rows = [tuple(row) for row in workbook[sheet].iter_rows(values_only=True)]
            texts = [
                [" ".join(str(cell).split()) if cell is not None else "" for cell in row]
                for row in rows
            ]
            header_index = next(
                i for i, row in enumerate(texts) if any(cell.startswith("15 a 17") for cell in row)
            )
            total_index = max(
                i for i, row in enumerate(texts) if row and row[0].upper() in CENSUS_TOTAL_ROWS
            )
            header, total = texts[header_index], rows[total_index]
            published_total = None
            parsed_sum = 0
            for column, label in enumerate(header):
                if label.lower().startswith("total"):
                    published_total = float(total[column])
                    continue
                if not label or label.upper() == "CLASES":
                    continue
                parsed = agebands.parse_age_label(label)
                value = int(total[column] or 0)
                parsed_sum += value
                records.append(
                    {
                        "census_year": year,
                        "sex": sex,
                        "age_label": label,
                        "age_low": None if parsed is None else parsed[0],
                        "age_high": None if parsed is None else parsed[1],
                        "band": agebands.UNKNOWN if parsed is None else _fine_band(*parsed),
                        "n_drivers": value,
                        "source_sheet": sheet,
                    }
                )
            if published_total is None or parsed_sum != published_total:
                raise ValueError(
                    f"census tables {year} {sheet}: bands sum to {parsed_sum}, "
                    f"published total {published_total}"
                )
    finally:
        workbook.close()
    out = pd.DataFrame.from_records(records)
    return out.astype(
        {
            "census_year": "int16",
            "sex": "string",
            "age_label": "string",
            "age_low": "Int16",
            "age_high": "Int16",
            "band": "string",
            "n_drivers": "int64",
            "source_sheet": "string",
        }
    )


# Licence classes that entitle their holder to drive a car: B and every class that requires it.
# The other classes in the census tables are for mopeds and motorcycles (A, A1, A2, AM) and the
# LCM and LVA licences.
CAR_LICENCE_CLASSES = frozenset(
    {"B", "B+E", "BTP", "C1", "C1+E", "C", "C+E", "D1", "D1+E", "D", "D+E"}
)
_CENSUS_CLASSES = CAR_LICENCE_CLASSES | {"A", "A1", "A2", "AM", "LCM", "LVA"}


def car_licence_holders_from_tables(year: int) -> pd.DataFrame:
    """Holders of a car licence by sex (male, female) and fine age band, national, from the
    published census tables of a year that lists every combination of licence classes held, one
    row each (sheets P.6.1.2.7 and P.6.1.3.7, 2015-2020): the rows above ``TOTAL`` whose
    combination includes a class of :data:`CAR_LICENCE_CLASSES`. The rows must add up to
    ``TOTAL``, otherwise the reader raises; so does a year whose sheets group the classes
    (2014's "Otras"; from 2021 the same sheets give car-licence holders as one group, "Permisos
    B", and the census text files give them from 2023, :func:`b_permit_holders_by_age`). Car-licence
    holders by sex and age are therefore published for every year from 2015, in three layouts."""
    workbook = openpyxl.load_workbook(census_tables_raw_path(year), read_only=True, data_only=True)
    records: list[dict[str, object]] = []
    try:
        for sheet, sex in CENSUS_AGE_SHEETS.items():
            if sex == "total":
                continue
            rows = [tuple(row) for row in workbook[sheet].iter_rows(values_only=True)]
            texts = [
                [" ".join(str(cell).split()) if cell is not None else "" for cell in row]
                for row in rows
            ]
            header_index = next(
                i for i, row in enumerate(texts) if any(cell.startswith("15 a 17") for cell in row)
            )
            total_index = next(
                (
                    i
                    for i, row in enumerate(texts)
                    if i > header_index and row and row[0].upper() == "TOTAL"
                ),
                None,
            )
            if total_index is None:
                raise ValueError(f"census tables {year} {sheet}: no TOTAL row of class rows")
            header = texts[header_index]
            classes = [texts[i] for i in range(header_index + 1, total_index) if texts[i][0]]
            for row in classes:
                if not set(row[0].split(",")) <= _CENSUS_CLASSES:
                    raise ValueError(
                        f"census tables {year} {sheet}: {row[0]!r} is not a combination of "
                        "licence classes"
                    )
            car = [row for row in classes if set(row[0].split(",")) & CAR_LICENCE_CLASSES]
            for column, label in enumerate(header):
                if column == 0 or not label or label.lower().startswith("total"):
                    continue
                parsed = agebands.parse_age_label(label)
                if sum(_count(row, column) for row in classes) != _count(
                    texts[total_index], column
                ):
                    raise ValueError(
                        f"census tables {year} {sheet}: class rows do not add up to TOTAL at "
                        f"{label}"
                    )
                records.append(
                    {
                        "year": year,
                        "sex": sex,
                        "band": agebands.UNKNOWN if parsed is None else _fine_band(*parsed),
                        "n_car_licence_holders": sum(_count(row, column) for row in car),
                    }
                )
    finally:
        workbook.close()
    return pd.DataFrame.from_records(records).astype(
        {"year": "int16", "sex": "string", "band": "string", "n_car_licence_holders": "int64"}
    )


def _count(row: list[str], column: int) -> int:
    """A count cell of a census table row read as text. An empty cell is 0, and so is ".", which the
    women's sheets print for a class combination no one of that age holds: the rows add up to
    ``TOTAL`` only if it is read so, which :func:`car_licence_holders_from_tables` checks."""
    text = row[column] if column < len(row) else ""
    return 0 if text in ("", ".") else int(float(text))


def read_census_age_tables_all(
    years: tuple[int, ...] = CENSUS_AGE_TABLE_YEARS,
) -> pd.DataFrame:
    return pd.concat([read_census_age_tables(year) for year in years], ignore_index=True)


def read_b_permit_tables(year: int) -> pd.DataFrame:
    """Holders of a B (car) permit by sex (male, female, total) and fine age band, national, from
    the published class × age tables (:data:`CENSUS_B_TABLE_YEARS`).

    Each driver is counted once in every block of rows of those sheets, so the drivers holding a B
    or B+E permit are the census total (``Total censo``) less the row ``Sin permiso grupo B``: a
    count of drivers, as ``NUM_PERMISOS_B`` of the text files is, not of permits. Both rows must
    add up over the bands to their published total, the count may not be negative or exceed the
    census total in any band, and no one under 18 may hold one; otherwise the reader raises.
    Columns as :func:`b_permit_holders_by_age`.
    """
    if year not in CENSUS_B_TABLE_YEARS:
        raise ValueError(
            "B-permit holders by age: the census tables are read by their row "
            f"{WITHOUT_B_ROW!r} for {', '.join(map(str, CENSUS_B_TABLE_YEARS))}, not {year}"
        )
    workbook = openpyxl.load_workbook(census_tables_raw_path(year), read_only=True, data_only=True)
    records: list[dict[str, object]] = []
    try:
        for sheet, sex in CENSUS_AGE_SHEETS.items():
            rows = [tuple(row) for row in workbook[sheet].iter_rows(values_only=True)]
            texts = [
                [" ".join(str(cell).split()) if cell is not None else "" for cell in row]
                for row in rows
            ]
            header = next(row for row in texts if any(cell.startswith("15 a 17") for cell in row))
            total = rows[
                max(i for i, row in enumerate(texts) if row and row[0].upper() in CENSUS_TOTAL_ROWS)
            ]
            without = [i for i, row in enumerate(texts) if WITHOUT_B_ROW in row[:2]]
            if len(without) != 1:
                raise ValueError(f"census tables {year} {sheet}: no single row {WITHOUT_B_ROW!r}")
            without_b = rows[without[0]]
            sums = {"total": 0, "without": 0}
            for column, label in enumerate(header):
                if label.lower().startswith("total"):
                    published = {"total": total[column], "without": without_b[column]}
                    continue
                if not label or label.upper() == "CLASES":
                    continue
                parsed = agebands.parse_age_label(label)
                band = agebands.UNKNOWN if parsed is None else _fine_band(*parsed)
                everyone, no_b = int(total[column] or 0), int(without_b[column] or 0)
                sums["total"] += everyone
                sums["without"] += no_b
                holders = everyone - no_b
                if holders < 0 or (band == "15-17" and holders != 0):
                    raise ValueError(f"census tables {year} {sheet} {label}: {holders} B holders")
                records.append({"sex": sex, "band": band, "n_b_permit_holders": holders})
            for name, value in sums.items():
                if float(published[name] or 0) != value:
                    raise ValueError(
                        f"census tables {year} {sheet}: the {name} row sums to {value} over the "
                        f"bands, published {published[name]}"
                    )
    finally:
        workbook.close()
    frame = pd.DataFrame.from_records(records)
    out = frame.groupby(["sex", "band"]).n_b_permit_holders.sum().reset_index().assign(year=year)
    by_sex = out[out.sex != "total"]
    total_rows = out[out.sex == "total"]
    return pd.concat([by_sex, total_rows], ignore_index=True)[
        ["year", "sex", "band", "n_b_permit_holders"]
    ].astype({"year": "int16", "sex": "string", "band": "string", "n_b_permit_holders": "int64"})


def licence_holders_by_age() -> pd.DataFrame:
    """Licensed drivers by year (2014–2025), sex (male, female, total) and fine age band, national.

    2014–2023 come from the published class × age tables (one publication type for the whole
    series), 2024–2025 from the text files summed over provinces; ``source`` says which. In 2023 and
    2025, which both cover, the same drivers fall in slightly different age bands in the two, by at
    most 0.8 % of a band, and neither source says why; ``validate.check_census_age`` checks that
    each year's totals are equal and that no band differs by more than 1 %.
    """
    tables = read_census_age_tables_all()
    from_tables = (
        tables.groupby(["census_year", "sex", "band"], observed=True)
        .n_drivers.sum()
        .reset_index()
        .assign(source="census_tables")
    )
    text = read_census_age_all()
    text = text[text.census_year > max(CENSUS_AGE_TABLE_YEARS)]
    by_sex = (
        text.groupby(["census_year", "sex", "band"], observed=True).n_drivers.sum().reset_index()
    )
    total = (
        text.groupby(["census_year", "band"], observed=True)
        .n_drivers.sum()
        .reset_index()
        .assign(sex="total")
    )
    from_text = pd.concat([by_sex, total], ignore_index=True).assign(source="census_text")
    out = pd.concat([from_tables, from_text], ignore_index=True).rename(
        columns={"census_year": "year"}
    )
    order = {key: i for i, key in enumerate([*agebands.DGT_BANDS, agebands.UNKNOWN])}
    out["band_order"] = out.band.map(order)
    out = out.sort_values(["year", "sex", "band_order"]).drop(columns="band_order")
    return out.reset_index(drop=True).astype(
        {"year": "int16", "sex": "string", "band": "string", "source": "string"}
    )


def read_census_province_totals_2025() -> pd.DataFrame:
    """Published 2025 census by province of residence and sex (sheet P_6_1_1_10)."""
    workbook = openpyxl.load_workbook(CENSUS_TABLES_2025_PATH, read_only=True, data_only=True)
    rows = [tuple(row) for row in workbook["P_6_1_1_10"].iter_rows(values_only=True)]
    workbook.close()
    header = next(i for i, row in enumerate(rows) if row and str(row[0]).strip() == "PROVINCIAS")
    records = []
    for row in rows[header + 1 :]:
        if not row or row[0] is None:
            continue
        name = " ".join(str(row[0]).split())
        records.append(
            {
                "province": name,
                "is_total": name.lower() == "total",
                "drivers_excluding_licences": row[3],
                "licence_only": row[6],
                "men": row[7],
                "women": row[8],
                "total": row[9],
                "source_sheet": "P_6_1_1_10",
            }
        )
    out = pd.DataFrame.from_records(records)
    for column in ("drivers_excluding_licences", "licence_only", "men", "women", "total"):
        out[column] = pd.to_numeric(out[column]).astype("int64")
    return out.astype({"province": "string", "source_sheet": "string"})


def read_km_mean_2022() -> pd.DataFrame:
    """Fleet size and mean annual km by vehicle type and age band for 2022, plus vehicle-km."""
    workbook = openpyxl.load_workbook(KM_MEAN_2022_PATH, read_only=True, data_only=True)
    rows = [tuple(row) for row in workbook["Hoja1"].iter_rows(values_only=True)]
    workbook.close()
    band_row = next(i for i, row in enumerate(rows) if row and row[1] == "De 0 a 4 años")
    bands = [cell for cell in rows[band_row][1:] if cell is not None]
    records = []
    for row in rows[band_row + 1 :]:
        if not row or row[0] not in KM_VEHICLE_TYPES:
            continue
        for index, band in enumerate(bands):
            n_vehicles = row[1 + 2 * index]
            mean_km = row[2 + 2 * index]
            records.append(
                {
                    "year": 2022,
                    "vehicle_type": row[0],
                    "age_band": band,
                    "n_vehicles": int(n_vehicles),
                    "mean_km_year": float(mean_km),
                    "vehicle_km": int(n_vehicles) * float(mean_km),
                    "source_sheet": "Hoja1",
                }
            )
    out = pd.DataFrame.from_records(records)
    if len(out) != len(KM_VEHICLE_TYPES) * len(bands):
        raise ValueError("km mean table: unexpected number of strata")
    return out.astype(
        {"year": "int16", "vehicle_type": "string", "age_band": "string", "source_sheet": "string"}
    )


# DGT's kilometre releases from 2024 group the fleet by the owner's age. The bands are its own; the
# company row has no age and is kept as a row of its own rather than being spread over the others.
KM_OWNER_CATEGORIES = {
    "Ciclomotores": "moped",
    "Motocicletas": "motorcycle",
    "Turismos": "car",
    "Furgonetas": "van",
    "Camiones (hasta 3.500Kg MMA)": "light_truck",
    "Camiones (desde 3.500Kg MMA)": "heavy_truck",
    "Tractores industriales": "tractor_unit",
    "Autobuses": "bus",
}
KM_OWNER_COMPANY = "Vehículo a nombre de empresa"
KM_OWNER_TOTALS = {
    "TURISMOS": "car",
    "FURGONETAS": "van",
    "CAMIONES <= 3500KG": "light_truck",
    "CICLOMOTORES": "moped",
    "CAMIONES > 3500KG": "heavy_truck",
    "MOTOCICLETAS": "motorcycle",
    "TRACTORES INDUSTRIALES": "tractor_unit",
    "AUTOBUSES": "bus",
}
# The owner-age table leaves out the vehicles whose owner's age DGT could not classify; the check
# below allows for that and no more.
KM_OWNER_TOLERANCE = 0.005


def _km_release_years(name: str) -> tuple[int, ...]:
    """The kilometre releases whose table ``name`` is archived (:func:`paths.km_raw_path`)."""
    return tuple(year for year in KM_RELEASE_YEARS if km_raw_path(name, year).exists())


def _detail_sheet(year: int) -> str:
    """The name of a release's sheet of detail for its own year."""
    return f"Detalle {year}"


def read_km_by_owner_age(year: int) -> pd.DataFrame:
    """Vehicles and annual kilometres by vehicle category and the owner's age band, in the release
    for ``year``.

    DGT's *Kilómetros anualizados recorridos por el parque móvil* publishes this table in the
    additional material of its releases from 2024. It is the only Spanish source that puts
    distance driven and a person's age in the same cell, and it does it for the whole circulating
    fleet rather than for a survey sample. What it is not is the *driver's* age: a car registered
    to a person of 75 may be driven by someone else, and the vehicles registered to companies carry
    no age at all. The reader keeps the company row so that the share of kilometres it holds is
    visible wherever the table is used.

    The parsed rows are reconciled against the same release's fleet and kilometres by category
    (its detail sheet for its own year) within 0.5 %, the margin left by the owners DGT could not
    classify.
    """
    detail = pd.read_excel(
        km_raw_path("km_edad_propietario", year), sheet_name=_detail_sheet(year), header=0
    )
    detail.columns = ["category_es", "owner_band", "n_vehicles", "total_km", "mean_km"]
    unknown = set(detail.category_es.unique()) - set(KM_OWNER_CATEGORIES)
    if unknown:
        raise ValueError(f"km by owner age: unexpected vehicle categories {sorted(unknown)}")
    out = pd.DataFrame(
        {
            "year": year,
            "vehicle_group": detail.category_es.map(KM_OWNER_CATEGORIES),
            "category_es": detail.category_es,
            "owner_band": detail.owner_band.astype(str).str.strip(),
            "n_vehicles": pd.to_numeric(detail.n_vehicles).astype("int64"),
            "total_km": pd.to_numeric(detail.total_km).astype("int64"),
            "mean_km": pd.to_numeric(detail.mean_km).astype("float64"),
        }
    )
    out["is_company"] = out.owner_band == KM_OWNER_COMPANY
    # Each owner band is kept at the driver tables' own cuts (DGT_BANDS), so that the analysis can
    # sum whole source bands without splitting one; the mopeds' 15 and 16-17 both fall in 15-17.
    out["band"] = [
        None if company else _fine_band(*agebands.parse_age_label(_owner_label(label)))
        for label, company in zip(out.owner_band, out.is_company)
    ]
    published = read_km_means(year).set_index("vehicle_group")
    parsed = out.groupby("vehicle_group")[["n_vehicles", "total_km"]].sum()
    for group, row in parsed.iterrows():
        for column in ("n_vehicles", "total_km"):
            reference = float(published.loc[group, column])
            if abs(row[column] - reference) / reference > KM_OWNER_TOLERANCE:
                raise ValueError(
                    f"km by owner age: {group} {column} {row[column]:,.0f} is more than "
                    f"{KM_OWNER_TOLERANCE:.1%} from the published {reference:,.0f}"
                )
    return out.astype(
        {
            "year": "int16",
            "vehicle_group": "string",
            "category_es": "string",
            "owner_band": "string",
            "band": "string",
        }
    )


def _owner_label(label: str) -> str:
    """DGT's owner bands as an age label ``parse_age_label`` understands."""
    text = str(label).strip()
    if text.endswith("+"):
        return f"{text[:-1]} y más"
    if "-" in text:
        low, high = text.split("-", 1)
        return f"de {low} a {high}"
    return f"de {text} a {text}"


def read_km_by_owner_age_all() -> pd.DataFrame:
    return pd.concat(
        [read_km_by_owner_age(year) for year in _km_release_years("km_edad_propietario")],
        ignore_index=True,
    )


def read_km_means(year: int) -> pd.DataFrame:
    """Vehicles, total and mean annual kilometres by vehicle category in the release for ``year``
    (the detail sheet for its own year of the workbook that holds the release's table 6)."""
    frame = pd.read_excel(
        km_raw_path("km_medios_tipo", year), sheet_name=_detail_sheet(year), header=0
    )
    frame.columns = ["category_es", "n_vehicles", "total_km", "mean_km"]
    unknown = set(frame.category_es.unique()) - set(KM_OWNER_TOTALS)
    if unknown:
        raise ValueError(f"km means {year}: unexpected categories {sorted(unknown)}")
    out = pd.DataFrame(
        {
            "year": year,
            "vehicle_group": frame.category_es.map(KM_OWNER_TOTALS),
            "category_es": frame.category_es,
            "n_vehicles": pd.to_numeric(frame.n_vehicles).astype("int64"),
            "total_km": pd.to_numeric(frame.total_km).astype("int64"),
            "mean_km": pd.to_numeric(frame.mean_km).astype("float64"),
        }
    )
    return out.astype({"year": "int16", "vehicle_group": "string", "category_es": "string"})


def read_km_means_all() -> pd.DataFrame:
    return pd.concat(
        [read_km_means(year) for year in _km_release_years("km_medios_tipo")], ignore_index=True
    )


# The column headings of the releases' tables 5 and 6, whitespace collapsed, and their groups.
KM_SERIES_CATEGORIES = {
    "Ciclomotores": "moped",
    "Motocicletas": "motorcycle",
    "Turismos": "car",
    "Furgonetas": "van",
    "Camiones (hasta 3.500Kg MMA)": "light_truck",
    "Camiones (más de 3.500Kg MMA)": "heavy_truck",
    "Autobuses": "bus",
    "Tractores Industriales": "tractor_unit",
}


def _km_year_table(path, sheet: str, value: str) -> pd.DataFrame:
    """A release's table with one row per year and one column per vehicle category, long."""
    frame = pd.read_excel(path, sheet_name=sheet, header=0)
    frame.columns = [" ".join(str(column).split()) for column in frame.columns]
    unknown = set(frame.columns) - {"Año", *KM_SERIES_CATEGORIES}
    if unknown:
        raise ValueError(f"km {sheet}: unexpected columns {sorted(unknown)}")
    long = frame.melt(id_vars="Año", var_name="category_es", value_name=value)
    return pd.DataFrame(
        {
            "year": pd.to_numeric(long["Año"]).astype("int16"),
            "vehicle_group": long.category_es.map(KM_SERIES_CATEGORIES),
            "category_es": long.category_es,
            value: pd.to_numeric(long[value]).astype("float64"),
        }
    )


def read_km_mean_series(release: int) -> pd.DataFrame:
    """Mean annual kilometres by vehicle category for each year a release covers (its table 6).

    Table 6 of DGT's releases from 2024 (sheet ``Tabla 6``) sets out the mean annual km per vehicle
    of each of DGT's estimation exercises side by side: 2022, 2023 and 2024 in the 2024 release,
    and 2025 too in the 2025 one. They are not one series (``risk_trends.KM_METHODS``): the 2024
    exercise used a different method, and the 2025 one follows it but fits its models to the
    inspections of 2025, with other variables in the model of every vehicle type but cars
    (``risk_trends.KM_LATER_EXERCISES``). Its 2022 values for mopeds, motorcycles,
    cars, vans and buses equal the 2022 release's fleet-weighted means (``km_crosscheck`` checks
    this, which shows where the row comes from, not that the years compare), and each release
    repeats the earlier ones' rows (``validate.check_km_releases``). ``release`` is the year of
    the release the row is read from.
    """
    out = _km_year_table(km_raw_path("km_medios_tipo", release), "Tabla 6", "mean_km")
    out.insert(0, "release", release)
    return out.astype({"release": "int16", "vehicle_group": "string", "category_es": "string"})


def read_km_mean_series_all() -> pd.DataFrame:
    return pd.concat(
        [read_km_mean_series(year) for year in _km_release_years("km_medios_tipo")],
        ignore_index=True,
    )


# Table 5 gives vehicle-kilometres in units of ten million.
KM_TABLE_5_UNIT = 1e7


def read_km_vehicle_km(release: int) -> pd.DataFrame:
    """Vehicle-kilometres by vehicle category for each year a release covers (its table 5, sheet
    ``Tabla 5``), in kilometres. DGT publishes them in tens of millions; the 2025 release rounds
    them to one decimal, a million kilometres, except for 2023. ``release`` is the year of the
    release. Each year's row is checked against that year's own release where the study holds it
    (``validate.check_km_table_5``)."""
    out = _km_year_table(km_raw_path("km_vehiculos_km", release), "Tabla 5", "vehicle_km")
    out["vehicle_km"] = out.vehicle_km * KM_TABLE_5_UNIT
    out.insert(0, "release", release)
    return out.astype({"release": "int16", "vehicle_group": "string", "category_es": "string"})


def read_km_vehicle_km_all() -> pd.DataFrame:
    return pd.concat(
        [read_km_vehicle_km(year) for year in _km_release_years("km_vehiculos_km")],
        ignore_index=True,
    )


EXPOSURE_BUILDERS = {
    "censo_conductores": read_census_all,
    "censo_provincias_2025": read_census_province_totals_2025,
    "censo_edad": read_census_age_all,
    "censo_edad_tablas": read_census_age_tables_all,
    "conductores_por_edad": licence_holders_by_age,
    "km_medios_2022": read_km_mean_2022,
    "km_edad_propietario": read_km_by_owner_age_all,
    "km_medios_tipo": read_km_means_all,
    "km_medios_serie": read_km_mean_series_all,
    "km_vehiculos_km": read_km_vehicle_km_all,
}


def staging_path(name: str) -> Path:
    return DGT_STAGING_DIR / f"{name}.parquet"


def build_exposure(force: bool = False) -> list[Path]:
    written: list[Path] = []
    DGT_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    for name, builder in EXPOSURE_BUILDERS.items():
        target = staging_path(name)
        if target.exists() and not force:
            log.info("exposure %s: exists, skipping", name)
            written.append(target)
            continue
        frame = builder()
        frame.to_parquet(target, index=False)
        log.info("exposure %s: %s rows -> %s", name, f"{len(frame):,}", target.name)
        written.append(target)
    return written


def read_exposure(name: str) -> pd.DataFrame:
    return pd.read_parquet(staging_path(name))
