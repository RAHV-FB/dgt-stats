"""Reconciliation checks between the staging layer and the published DGT totals.

Each check returns :class:`Result` rows. ``run_all`` writes them to ``reports/tables/validation.csv``
together with a per-year missingness profile of the crash microdata.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from dgt_stats import codes, io_exposure, io_microdata, io_reports, io_tables, risk_trends, vehicles
from dgt_stats.paths import MICRODATA_YEARS, TABLES_DIR

log = logging.getLogger(__name__)

VALIDATION_PATH = TABLES_DIR / "validation.csv"
MISSINGNESS_PATH = TABLES_DIR / "missingness_by_year.csv"

# How far apart the two figures of a check may lie, as a share of the published one, in the three
# checks that allow a gap (:data:`TOLERANCE_CHECKS`): the drivers of an age band in the census, as
# long as a year's two totals are equal; the vehicles involved; and the drivers of table 6.1, all of
# them and those whose vehicle type is known.
CENSUS_AGE_TOLERANCE = 0.01
VEHICLE_TABLE_TOLERANCE = 0.001
INFRACTION_TABLE_TOLERANCE = 0.015
INFRACTION_KNOWN_TOLERANCE = 0.005
# The years whose drivers by age DGT publishes both as tables and as text files. The 2025 tables are
# read by age for this check alone (the staging layer holds those of 2014-2023).
CENSUS_AGE_CHECK_YEARS = (2023, 2025)
# Table 4.2's columns for the drivers of a vehicle whose type is not known, as the yearly workbooks
# name them, in lower case (table 6.1's are ``io_tables.INFRACTION_VEHICLES``' "unknown").
UNKNOWN_VEHICLE_TYPES = ("se desconoce", "sin especificar")
# Blocks of table 6.1 that publish a total: only speed and the table itself in 2014–2015, all six
# from 2016 (the four remaining blocks are listed under one heading in the early years).
INFRACTION_BLOCKS = 6
EARLY_INFRACTION_BLOCKS = 2

VICTIM_COLUMNS = {
    "deaths_30d": "TOTAL_MU30DF",
    "hospitalised_30d": "TOTAL_HG30DF",
    "non_hospitalised_30d": "TOTAL_HL30DF",
    "victims_30d": "TOTAL_VICTIMAS_30DF",
}


@dataclass
class Result:
    check: str
    year: int | None
    unit: str
    expected: float | None
    actual: float | None
    passed: bool
    note: str = ""


def _normalise_province(name: str) -> str:
    """'Balears, Illes' (dictionary) and 'Balears (Illes)' (tables) become the same key."""
    text = " ".join(str(name).split())
    if ", " in text:
        head, tail = text.split(", ", 1)
        text = f"{head} ({tail})"
    return text.lower()


def _province_names(frame: pd.DataFrame) -> pd.Series:
    labels = codes.labels_for("COD_PROVINCIA")
    return frame["COD_PROVINCIA"].astype("Int64").astype(str).map(labels).map(_normalise_province)


# --------------------------------------------------------------------------- checks


def check_row_counts(crashes: pd.DataFrame, annual: pd.DataFrame) -> list[Result]:
    """rows per year equal the yearbook crash totals."""
    expected = annual[(annual.metric == "crashes") & (annual.zone == "all")].set_index("year").value
    actual = crashes.groupby("ANYO").size()
    return [
        Result(
            "row_count",
            int(year),
            "crashes",
            float(expected.loc[year]),
            float(actual.get(year, 0)),
            expected.loc[year] == actual.get(year, 0),
            "" if year in actual.index else "year missing from staging layer",
        )
        for year in MICRODATA_YEARS
    ]


def check_victim_totals(
    crashes: pd.DataFrame, annual: pd.DataFrame, monthly: pd.DataFrame
) -> list[Result]:
    """30-day victim sums per year equal the yearbook; 24-hour deaths equal the 24 h series."""
    results: list[Result] = []
    sums = crashes.groupby("ANYO")[list(VICTIM_COLUMNS.values())].sum()
    sums = sums.reindex(list(MICRODATA_YEARS), fill_value=0)
    for metric, column in VICTIM_COLUMNS.items():
        expected = (
            annual[(annual.metric == metric) & (annual.zone == "all")].set_index("year").value
        )
        for year, actual in sums[column].items():
            results.append(
                Result(
                    "victim_total",
                    int(year),
                    metric,
                    float(expected.loc[year]),
                    float(actual),
                    expected.loc[year] == actual,
                )
            )
    deaths_24h = (
        monthly[(monthly.metric == "deaths_24h") & (monthly.zone == "all")]
        .groupby("year")
        .annual_total.first()
    )
    actual_24h = (
        crashes.groupby("ANYO")["TOTAL_MU24H"].sum().reindex(list(MICRODATA_YEARS), fill_value=0)
    )
    for year, actual in actual_24h.items():
        results.append(
            Result(
                "victim_total",
                int(year),
                "deaths_24h",
                float(deaths_24h.loc[year]),
                float(actual),
                deaths_24h.loc[year] == actual,
            )
        )
    return results


def check_province_month_tables(
    crashes: pd.DataFrame, province_table: pd.DataFrame, month_table: pd.DataFrame
) -> list[Result]:
    """Each year's province and month totals equal that year's TABLA 1.1 and TABLA 3.1, for every
    year whose tables are staged (``io_tables.PROVINCE_MONTH_TABLE_YEARS``)."""
    results: list[Result] = []
    for year_number in sorted(set(province_table.year) | set(month_table.year)):
        year = crashes[crashes.ANYO == year_number].copy()
        year["province"] = _province_names(year)

        table = province_table[
            (province_table.year == year_number)
            & (~province_table.is_total)
            & (province_table.zone == "all")
        ]
        for metric, column in (("crashes", None), ("deaths_30d", "TOTAL_MU30DF")):
            expected = table[table.metric == metric].assign(
                key=lambda d: d.province.map(_normalise_province)
            )
            expected = expected.set_index("key").value
            actual = (
                year.groupby("province").size()
                if column is None
                else year.groupby("province")[column].sum()
            )
            for province, value in expected.items():
                got = actual.get(province)
                results.append(
                    Result(
                        "table_1_1_province",
                        int(year_number),
                        f"{metric}:{province}",
                        float(value),
                        None if got is None else float(got),
                        got is not None and value == got,
                    )
                )

        table = month_table[
            (month_table.year == year_number)
            & (~month_table.is_total)
            & (month_table.zone == "all")
        ]
        for metric, column in (("crashes", None), ("deaths_30d", "TOTAL_MU30DF")):
            expected = table[table.metric == metric].set_index("month").value
            actual = (
                year.groupby("MES").size() if column is None else year.groupby("MES")[column].sum()
            )
            for month, value in expected.items():
                got = actual.get(month)
                results.append(
                    Result(
                        "table_3_1_month",
                        int(year_number),
                        f"{metric}:{int(month):02d}",
                        float(value),
                        None if got is None else float(got),
                        got is not None and value == got,
                    )
                )
    return results


def check_code_domains(crashes: pd.DataFrame) -> list[Result]:
    """every non-empty value of each coded column is a code of its list (``codes.allowed_codes``):
    one its sheet of the dictionary gives, the missing markers 999 and 998 among them only where the
    sheet gives them, or one of the few codes the study knows and the dictionary leaves out."""
    results: list[Result] = []
    for column in codes.CATEGORICAL_COLUMNS:
        allowed = codes.allowed_codes(column)
        observed = crashes[column].dropna().unique()
        unexpected = sorted({key for key in map(codes._code_key, observed) if key not in allowed})
        results.append(
            Result(
                "code_domain",
                None,
                column,
                0.0,
                float(len(unexpected)),
                not unexpected,
                "" if not unexpected else "unexpected codes: " + ", ".join(unexpected),
            )
        )
    return results


def check_island_codes(crashes: pd.DataFrame) -> list[Result]:
    """the island field names an island only in the island provinces, and there only one of the
    crash's own province, in every year of the records.

    Two rows a year, each expecting no crash: outside the island provinces
    (``codes.ISLAND_PROVINCES``) a crash whose island field names an island, and inside them one
    whose island lies in another province (``codes.ISLAND_PROVINCE``). The note counts the crashes
    with no island named, by the undocumented code 0 and by an empty cell: outside the island
    provinces ``codes.status`` reads both as "not applicable" and inside them both as "not
    specified", so a file that gives a blank where another gives 0 is read the same way.
    """
    results: list[Result] = []
    province = pd.to_numeric(crashes.COD_PROVINCIA, errors="coerce")
    island = pd.to_numeric(crashes.ISLA, errors="coerce")
    year = pd.to_numeric(crashes.ANYO, errors="coerce")
    islands = province.isin(codes.ISLAND_PROVINCES)
    named = island.isin(list(codes.ISLAND_PROVINCE)).fillna(False).astype(bool)
    zero = island.eq(0).fillna(False).astype(bool)
    blank = crashes.ISLA.isna()
    elsewhere = named & island.map(codes.ISLAND_PROVINCE).ne(province)
    for number in MICRODATA_YEARS:
        in_year = year.eq(number)
        for unit, rows, wrong in (
            ("mainland:island named", in_year & ~islands, named),
            ("island provinces:island of another province", in_year & islands, elsewhere),
        ):
            count = int((rows & wrong).sum())
            results.append(
                Result(
                    "island_code",
                    int(number),
                    unit,
                    0.0,
                    float(count),
                    count == 0,
                    f"no island named: {int((rows & zero).sum())} coded 0, "
                    f"{int((rows & blank).sum())} empty",
                )
            )
    return results


def check_census(census: pd.DataFrame, province_table: pd.DataFrame) -> list[Result]:
    """the 2025 census extract equals the published province table, in total and by province."""
    results: list[Result] = []
    labels = codes.labels_for("COD_PROVINCIA")
    extract = census[census.census_year == 2025].copy()
    extract["province"] = (
        extract.province_code.astype(int).astype(str).map(labels).map(_normalise_province)
    )
    actual = extract.groupby("province").n_drivers.sum()
    table = province_table.copy()
    table["key"] = table.province.map(_normalise_province)

    total_expected = float(table[table.is_total].total.iloc[0])
    total_actual = float(extract.n_drivers.sum())
    results.append(
        Result(
            "census_2025",
            2025,
            "drivers:total",
            total_expected,
            total_actual,
            total_actual == total_expected,
            f"difference {total_actual - total_expected:+.0f}",
        )
    )
    for _, row in table[~table.is_total].iterrows():
        got = actual.get(row.key)
        expected = float(row.total)
        results.append(
            Result(
                "census_2025",
                2025,
                f"drivers:{row.key}",
                expected,
                None if got is None else float(got),
                got is not None and got == expected,
                "" if got is None else f"difference {got - expected:+.0f}",
            )
        )
    return results


# The checks fall into two groups. These ask whether the yearbook series adds up (its road-user
# columns against the ``TOTAL`` column of the same sheet) and whether the kilometre releases repeat
# one another (one release's table 6 against another's, and the latest release's table 5 against
# each release's own vehicle-kilometres). The others compare DGT's files with totals and codes DGT
# publishes, and are the reconciliation checks.
CONSISTENCY_CHECKS = ("series_road_users", "km_table_6_release", "km_table_5_release")
# The reconciliation checks whose two sides are both DGT tables: the yearbook's driver tables
# against the series or against one another, and the driver census's text files against its
# published tables. The rest of them check the crash records.
DRIVER_TABLE_CHECKS = ("driver_deaths", "table_6_1_drivers", "census_age", "census_2025")
# The reconciliation checks that let the two figures differ within a tolerance: the census by age,
# the drivers of table 6.1 and the vehicles involved. In every other one they must be equal.
TOLERANCE_CHECKS = ("census_age", "table_6_1_drivers", "table_2_3_vehicles")
# The checks of the crash records' crashes, victims and deaths against DGT's published totals.
CRASH_TOTAL_CHECKS = (
    "row_count",
    "victim_total",
    "table_1_1_province",
    "table_3_1_month",
    "table_2_2_deaths",
    "speed_report_scope",
)
# The words of the note on a series row whose bicycle column leaves out cyclists.
LEFT_OUT_NOTE = "column leaves out"
SERIES_ROLES = {"drivers": ("driver",), "drivers_and_passengers": ("driver", "passenger")}


def check_series_road_users(road_users: pd.DataFrame, victims: pd.DataFrame) -> list[Result]:
    """the yearbook series' driver and occupant columns add up to their ``TOTAL``, or fall short of
    it by exactly the cyclists its bicycle column leaves out.

    One row per sheet (population, severity, zone) and year: ``expected`` is the published
    ``TOTAL`` and ``actual`` the sum of the vehicle columns. In the 2025 edition the
    ``Bicicletas`` column leaves out, from 2024, cyclists that ``TOTAL`` counts and that TABLA 2.2
    counts as cyclists. No column of the series names them, in the workbook or in the series
    tables of the yearbook's PDF (DGT, *Anuario estadístico de accidentes 2025*; its address and
    pages are in docs/data_sources.md), which fall short in the same way. That PDF prints an
    unlabelled column headed "43" only in three tables of the drivers and vehicles involved in
    2025 (53, 59 and 59.1), whose drivers and vehicles the workbook's TABLA 6.1.I, 8.1.I and 8.1.U
    count as bicycles; its table 54 leaves such drivers out of its columns and its total. A year
    whose columns fall short passes only if the shortfall equals TABLA 2.2's cyclists of the same
    roles, zone and severity less the series column, which may not exceed them, and the note
    records it; so cyclists are counted from the microdata or TABLA 2.2, never from the series
    column.

    The bicycle column stands on both sides of that comparison, so what a pass establishes is that
    ``TOTAL`` less the other columns equals TABLA 2.2's cyclists. An error in the bicycle column
    that keeps it below them would only change the shortfall in the note: tests/test_validate.py
    pins the national ones.
    """
    results: list[Result] = []
    bicycles = victims[(victims.unit_type == io_tables.TABLE_BICYCLES) & ~victims.is_total]
    keys = ["year", "population", "severity", "zone"]
    for (year, population, severity, zone), block in road_users.groupby(keys):
        values = block.value.fillna(0)
        total = float(values[block.is_total].sum())
        parts = float(values[~block.is_total].sum())
        shortfall = total - parts
        note = ""
        passed = shortfall == 0
        if shortfall != 0 and int(year) in set(bicycles.year):
            zones = ("interurban", "urban") if zone == "all" else (zone,)
            counted = bicycles[
                (bicycles.year == year)
                & bicycles.role.isin(SERIES_ROLES[population])
                & bicycles.zone.isin(zones)
                & (bicycles.metric == severity)
            ].value.sum()
            column = float(values[block.vehicle_type == io_tables.SERIES_BICYCLES].sum())
            left_out = float(counted) - column
            passed = shortfall == left_out and left_out > 0
            note = (
                f"the {io_tables.SERIES_BICYCLES} {LEFT_OUT_NOTE} {left_out:.0f} "
                f"cyclist{'' if left_out == 1 else 's'} that TOTAL and TABLA 2.2 count"
            )
        results.append(
            Result(
                "series_road_users",
                int(year),
                f"{population}:{severity}:{zone}",
                total,
                parts,
                passed,
                note,
            )
        )
    return results


def check_driver_tables(driver_victims: pd.DataFrame, road_users: pd.DataFrame) -> list[Result]:
    """driver deaths in tables 4.1.1 equal the yearbook series of driver deaths, by zone.

    It compares the tables' ``Total``. That their vehicle columns add up to it is required where
    they are read (``io_tables.read_table_4_1_1``, and ``read_table_4_2`` for the drivers involved).
    """
    results: list[Result] = []
    deaths = driver_victims[driver_victims.is_total & (driver_victims.severity == "deaths_30d")]
    actual = deaths.groupby(["year", "zone"]).value.sum()
    expected = (
        road_users[
            (road_users.population == "drivers")
            & (road_users.severity == "deaths_30d")
            & road_users.is_total
        ]
        .set_index(["year", "zone"])
        .value
    )
    for year in sorted(deaths.year.unique()):
        for zone in ("interurban", "urban", "all"):
            got = (
                float(actual.get((year, "interurban"), 0) + actual.get((year, "urban"), 0))
                if zone == "all"
                else float(actual.get((year, zone), 0))
            )
            want = expected.get((year, zone))
            results.append(
                Result(
                    "driver_deaths",
                    int(year),
                    f"driver_deaths:{zone}",
                    None if want is None else float(want),
                    got,
                    want is not None and float(want) == got,
                )
            )
    return results


def check_census_age(census_tables: pd.DataFrame, census_text: pd.DataFrame) -> list[Result]:
    """each year's census text file agrees with that year's published age table per band.

    The same drivers fall in slightly different age bands in the two sources: their totals are
    equal, and above every age limit the text file has as many drivers as the table or more.
    Neither source says why. So a band passes only within 1 % (``CENSUS_AGE_TOLERANCE``), and only
    while the year's two totals are equal. A year of ``CENSUS_AGE_CHECK_YEARS`` that either source
    lacks raises.
    """
    results: list[Result] = []
    for year in CENSUS_AGE_CHECK_YEARS:
        tables = census_tables[(census_tables.census_year == year) & (census_tables.sex == "total")]
        text = census_text[census_text.census_year == year].groupby("band").n_drivers.sum()
        if tables.empty or text.empty:
            raise ValueError(f"the {year} driver census by age lacks its tables or its text file")
        surplus = float(text.sum()) - float(tables.n_drivers.sum())
        rule = f"tolerance {CENSUS_AGE_TOLERANCE:.0%} a band while the totals are equal"
        if surplus:
            rule += f", and they differ by {surplus:+.0f}"
        for row in tables.itertuples():
            got = text.get(row.band)
            expected = float(row.n_drivers)
            tolerance = CENSUS_AGE_TOLERANCE * expected
            results.append(
                Result(
                    "census_age",
                    year,
                    f"drivers:{row.band}",
                    expected,
                    None if got is None else float(got),
                    got is not None and surplus == 0 and abs(got - expected) <= tolerance,
                    rule if got is None else f"difference {got - expected:+.0f}; {rule}",
                )
            )
    return results


def census_age_tables() -> pd.DataFrame:
    """The published drivers by age of every year they are checked in: the staging layer's and, read
    from its workbook, the latest year's."""
    layer = io_exposure.read_exposure("censo_edad_tablas")
    more = sorted(set(CENSUS_AGE_CHECK_YEARS) - set(layer.census_year))
    return pd.concat([layer, *map(io_exposure.read_census_age_tables, more)], ignore_index=True)


# --------------------------------------------------------------------------- missingness


PROFILE_COLUMNS = codes.CATEGORICAL_COLUMNS + (
    "COD_MUNICIPIO",
    "CARRETERA",
    "KM",
    "CARRETERA_CRUCE",
)


def _placeholder_states(column: str, group: pd.DataFrame) -> pd.Series:
    """Missing state of each row of a non-coded field; ``observed`` where no placeholder is used.

    The four non-coded fields carry no 999 or 998 (see ``codes.TEXT_PLACEHOLDERS``). ``KM``'s fill
    values count only where there is no road: km 0 and km 1000 are real km posts of a named road,
    and a road is named on 4,427 of the 14,339 rows carrying 0 and 116 of the 43,478 carrying 1000
    or 9999. A road "No inventariada" is "not specified", not "not applicable", on an interurban
    crash coded to an owner whose roads carry a number (``codes.NUMBERED_OWNERS``): 944 crashes in
    2016, 863 of them Álava's and Gipuzkoa's, and 90 to 137 a year after. On an interurban crash
    coded to a municipality, another body or no stated owner it stays "not applicable" (1,040
    crashes in 2016 and 1,026 in 2025), in the Catalan records too, whose owner code follows the
    outcome: they code few crashes on unnamed roads to the networks' owners even among the fatal
    ones, so most of those roads carry no number (``codes.TEXT_PLACEHOLDERS``).
    """
    series = group[column]
    states = pd.Series("observed", index=series.index, dtype="object")
    text = series.astype("string").str.strip()
    for value, state in codes.TEXT_PLACEHOLDERS.get(column, {}).items():
        states[text.eq(value)] = state
    if column == "CARRETERA":
        interurban = pd.to_numeric(group["ZONA_AGRUPADA"], errors="coerce").eq(1)
        owner = pd.to_numeric(group["TITULARIDAD_VIA"], errors="coerce")
        numbered = interurban & owner.isin(codes.NUMBERED_OWNERS)
        states[text.eq(codes.NO_ROAD).fillna(False) & numbered.fillna(False)] = "not_specified"
    numeric = pd.to_numeric(series, errors="coerce")
    for value, state in codes.NUMERIC_PLACEHOLDERS.get(column, {}).items():
        placeholder = numeric.eq(value)
        if column == "KM":
            placeholder &= group["CARRETERA"].astype("string").str.strip().eq(codes.NO_ROAD)
        states[placeholder] = state
    states[series.isna()] = "empty"
    return states


def missingness_profile(crashes: pd.DataFrame) -> pd.DataFrame:
    """Share of empty / 999 / 998 / explicit-unknown values per year and column.

    The coded columns are classified by their code list, the island field with the province
    (:func:`codes.status`: outside the island provinces its undocumented 0 is "not applicable", and
    inside them a 0 or an empty cell is "not specified") and the restricted visibility with the
    province and the year (its code 17 is "unknown" where a province-year's records use it so:
    :func:`codes.coded_unknown_otherwise`). The four non-coded columns have no code list and use
    placeholders instead, which count as not observed: see ``codes.TEXT_PLACEHOLDERS`` and
    ``codes.NUMERIC_PLACEHOLDERS``; :func:`_placeholder_states` says when "No inventariada" is a
    road name not specified.
    """
    records = []
    for year, group in crashes.groupby("ANYO"):
        n = len(group)
        for column in PROFILE_COLUMNS:
            series = group[column]
            if column in codes.CATEGORICAL_COLUMNS:
                state = codes.status(
                    column, series, provinces=group.COD_PROVINCIA, years=group.ANYO
                )
                counts = state.value_counts()
                records.append(
                    {
                        "year": int(year),
                        "column": column,
                        "rows": n,
                        "share_empty": counts.get("empty", 0) / n,
                        "share_not_specified": counts.get("not_specified", 0) / n,
                        "share_not_applicable": counts.get("not_applicable", 0) / n,
                        "share_unknown": counts.get("unknown", 0) / n,
                    }
                )
            else:
                counts = _placeholder_states(column, group).value_counts()
                records.append(
                    {
                        "year": int(year),
                        "column": column,
                        "rows": n,
                        "share_empty": counts.get("empty", 0) / n,
                        "share_not_specified": counts.get("not_specified", 0) / n,
                        "share_not_applicable": counts.get("not_applicable", 0) / n,
                        "share_unknown": 0.0,
                    }
                )
    out = pd.DataFrame.from_records(records)
    out["share_observed"] = 1 - out[
        ["share_empty", "share_not_specified", "share_not_applicable", "share_unknown"]
    ].sum(axis=1)
    return out.round(4)


def check_vehicle_tables(
    crashes: pd.DataFrame, units: pd.DataFrame, victims: pd.DataFrame
) -> list[Result]:
    """Checks 9 and 10: the yearbook vehicle tables against the microdata, from 2020.

    TABLA 2.3 vehicles involved (its total less pedestrians) must be within 0.1 % of the microdata
    ``TOTAL_VEHICULOS`` sum (exact in 2020–2022 and 2025; in 2023 and 2024 the microdata sum is 48
    and 66 vehicles below the published table). The check cannot see that the Catalan records of
    2021 count the pedestrians struck among the vehicles (``features.pedestrians_among_vehicles``):
    the table holds them too, among its units of unknown type, 3,794 that year against 719 in 2020
    and 1,221 in 2022. TABLA 2.2 deaths by means of transport, summed over drivers, passengers and
    pedestrians and over both zones, must equal the microdata ``TOT_*_MU30DF`` columns exactly for
    every vehicle group.
    """
    results: list[Result] = []
    pedestrian_units = vehicles.VEHICLE_GROUPS["pedestrian"]["units"]
    for year in sorted(units.year.unique()):
        year_crashes = crashes[crashes.ANYO == year]
        block = units[(units.year == year) & (units.zone == "all") & (units.metric == "crashes")]
        expected = float(block[block.is_total].value.sum()) - float(
            block[block.unit_type.isin(pedestrian_units)].value.sum()
        )
        actual = float(year_crashes["TOTAL_VEHICULOS"].sum())
        results.append(
            Result(
                "table_2_3_vehicles",
                int(year),
                "vehicles",
                expected,
                actual,
                abs(actual - expected) <= VEHICLE_TABLE_TOLERANCE * expected,
                f"difference {actual - expected:+.0f}; tolerance {VEHICLE_TABLE_TOLERANCE:.1%}",
            )
        )
    deaths = victims[
        (victims.metric == "deaths_30d") & (victims.role == "total") & ~victims.is_total
    ]
    for year in sorted(deaths.year.unique()):
        year_crashes = crashes[crashes.ANYO == year]
        year_deaths = deaths[deaths.year == year]
        for group, spec in vehicles.VEHICLE_GROUPS.items():
            expected = float(year_deaths[year_deaths.unit_type.isin(spec["units"])].value.sum())
            actual = float(year_crashes[str(spec["microdata"])].fillna(0).sum())
            results.append(
                Result("table_2_2_deaths", int(year), group, expected, actual, expected == actual)
            )
    return results


def check_driver_infractions(
    infractions: pd.DataFrame, drivers_involved: pd.DataFrame
) -> list[Result]:
    """the driver-infraction table 6.1 describes the drivers of table 4.2.

    The blocks that publish a total agree with each other, and the expected number of them is
    present: two in 2014–2015, where the source gives a total only for the speed block and for the
    table as a whole, six from 2016. That total is within 1.5 % of the drivers involved in table
    4.2 for the same year and zone (equal in 2014–2015, 0.2–1.1 % lower after). At least half of
    each shortfall is drivers whose vehicle type is not known, of whom table 6.1 lists fewer, and
    neither table says why; without them the two totals must agree within 0.5 % (they are at most
    0.34 % apart). The known types are compared as one sum: a single type can be further off.
    """
    results: list[Result] = []
    totals = infractions[(infractions.item == "total") & (infractions.vehicle_group == "total")]
    keys = ["year", "zone"]
    involved = drivers_involved[drivers_involved.is_total].groupby(keys).value.sum()
    # The drivers of a vehicle of unknown type: a column of its own in both tables, but for 2014,
    # when table 6.1 has none and table 4.2's is empty.
    untyped = drivers_involved.vehicle_type.str.casefold().isin(UNKNOWN_VEHICLE_TYPES)
    unknown_involved = drivers_involved[untyped].groupby(keys).value.sum()
    unknown_infractions = (
        infractions[(infractions.item == "total") & (infractions.vehicle_group == "unknown")]
        .groupby(keys)
        .value.first()
    )
    for (year, zone), block in totals.groupby(["year", "zone"]):
        values = block.set_index("block").value
        expected_blocks = EARLY_INFRACTION_BLOCKS if year <= 2015 else INFRACTION_BLOCKS
        results.append(
            Result(
                "table_6_1_drivers",
                int(year),
                f"{zone}:blocks_agree",
                float(values.iloc[0]),
                float(values.max()),
                bool(values.nunique() == 1 and len(values) == expected_blocks),
                f"{len(values)} of {expected_blocks} blocks publish a total",
            )
        )
        expected = float(involved.get((year, zone), float("nan")))
        actual = float(values.iloc[0])
        gap = actual - expected
        unknown = float(unknown_involved.get((year, zone), 0.0))
        unknown_gap = float(unknown_infractions.get((year, zone), 0.0)) - unknown
        results.append(
            Result(
                "table_6_1_drivers",
                int(year),
                f"{zone}:table_4_2",
                expected,
                actual,
                bool(
                    abs(gap) <= INFRACTION_TABLE_TOLERANCE * expected
                    and abs(gap - unknown_gap) <= INFRACTION_KNOWN_TOLERANCE * (expected - unknown)
                ),
                f"difference {gap:+.0f}, {unknown_gap:+.0f} of it in vehicles of unknown type; "
                f"tolerance {INFRACTION_TABLE_TOLERANCE:.1%}, and "
                f"{INFRACTION_KNOWN_TOLERANCE:.1%} without those vehicles",
            )
        )
    return results


# Provinces outside DGT's speed-factor report: Catalonia's four and the Basque Country's three.
SPEED_REPORT_EXCLUDED_PROVINCES = frozenset({8, 17, 25, 43, 1, 20, 48})
SPEED_REPORT_METRICS = {"Siniestros con víctimas": "crashes", "Personas fallecidas": "deaths"}


def check_speed_report_scope(crashes: pd.DataFrame, report: pd.DataFrame) -> list[Result]:
    """the microdata without Catalonia and the Basque Country equal the speed report's totals.

    The speed report publishes its own totals of injury crashes and 30-day deaths per year and
    zone for its scope. Where the microdata cover the same years, restricting them to the same
    provinces must reproduce those totals exactly; that is what licenses dividing the report's
    speed-related counts by microdata totals for road types the report does not total.
    """
    series = report[(report.breakdown == "series") & report.category.isin(SPEED_REPORT_METRICS)]
    province = pd.to_numeric(crashes.COD_PROVINCIA, errors="coerce")
    scoped = crashes[~province.isin(SPEED_REPORT_EXCLUDED_PROVINCES)]
    zone = pd.to_numeric(scoped.ZONA_AGRUPADA, errors="coerce").map({1: "interurban", 2: "urban"})
    deaths = pd.to_numeric(scoped.TOTAL_MU30DF, errors="coerce").fillna(0)
    frame = pd.DataFrame({"year": scoped.ANYO.astype(int), "zone": zone, "deaths": deaths})
    by_zone = frame.groupby(["year", "zone"]).agg(
        crashes=("deaths", "size"), deaths=("deaths", "sum")
    )
    totals = frame.groupby("year").agg(crashes=("deaths", "size"), deaths=("deaths", "sum"))
    results: list[Result] = []
    for row in series.itertuples(index=False):
        year = int(row.column)
        if year not in set(frame.year):
            continue
        metric = SPEED_REPORT_METRICS[row.category]
        if row.zone == "all":
            actual = float(totals.loc[year, metric])
        else:
            actual = float(by_zone.loc[(year, row.zone), metric])
        results.append(
            Result(
                "speed_report_scope",
                year,
                f"{row.zone}:{metric}",
                float(row.value),
                actual,
                actual == float(row.value),
                "Spain without Catalonia and the Basque Country",
            )
        )
    return results


def check_km_releases(series: pd.DataFrame) -> list[Result]:
    """each kilometre release repeats the earlier releases' table 6 unchanged.

    ``series`` is table 6 of every archived release (``io_exposure.read_km_mean_series_all``): the
    mean annual km by category of each estimation exercise. Each later release repeats the earlier
    exercises' rows; one row per year and category that two releases share, with the earlier
    release's value as ``expected`` and the latest release's as ``actual``. A revision would fail
    the check, and the kilometres the study reads would then need a decision on which release to
    keep.
    """
    latest = int(series.release.max())
    current = series[series.release == latest].set_index(["year", "vehicle_group"]).mean_km
    results: list[Result] = []
    for release, table in series[series.release < latest].groupby("release"):
        for row in table.itertuples(index=False):
            got = current.get((row.year, row.vehicle_group))
            results.append(
                Result(
                    "km_table_6_release",
                    int(row.year),
                    f"{row.vehicle_group}:{int(release)} against {latest}",
                    float(row.mean_km),
                    None if got is None else float(got),
                    got is not None and float(got) == float(row.mean_km),
                    "mean annual km per vehicle, table 6",
                )
            )
    return results


# Table 5 gives each category's vehicle-kilometres in tens of millions to this many decimals (all
# but the years a release repeats from an exercise the study holds no release of).
KM_TABLE_5_DECIMALS = 1


def check_km_table_5(
    vehicle_km: pd.DataFrame, detail: pd.DataFrame, first_release: pd.DataFrame
) -> list[Result]:
    """the latest kilometre release's table 5 repeats each release's own vehicle-kilometres.

    ``vehicle_km`` is table 5 of every archived release (``io_exposure.read_km_vehicle_km_all``):
    the vehicle-kilometres by category of every estimation exercise. A release's own figures for
    its own year are its detail sheet (``detail``, ``io_exposure.read_km_means_all``: vehicles and
    total km by the same eight categories) or, for the first release, its fleet and mean km by
    vehicle type and age (``first_release``, ``io_exposure.read_km_mean_2022``). That release's
    types match table 5's categories only for the five of ``risk_trends.KM_SERIES_SAME_TYPES``: it
    puts heavy trucks and tractor units together, and table 5 counts a little more of the trucks'
    kilometres among the heavy ones and as much less among the light ones than it does, so its
    trucks are checked only within its total.

    Values are in table 5's unit, tens of millions of km. One row per year and category that both
    give, with the release's own figure as ``expected`` and table 5's as ``actual``, which must be
    that figure rounded to table 5's decimal (within half of it); and one row per year for the
    total, which may differ by that rounding in every category. A year the study holds a release
    for but table 5 lacks fails. The study holds no release of DGT's 2023 estimates, so table 5's
    2023 has no row: that year's vehicle-kilometres rest on the latest release alone.
    """
    latest = int(vehicle_km.release.max())
    unit = io_exposure.KM_TABLE_5_UNIT
    half = 0.5 * 10.0**-KM_TABLE_5_DECIMALS
    table = vehicle_km[vehicle_km.release == latest].set_index(["year", "vehicle_group"]).vehicle_km
    first = first_release.groupby("vehicle_type").vehicle_km.sum()
    own = {
        int(first_release.year.iloc[0]): (
            {group: float(first[name]) for name, group in risk_trends.KM_SERIES_SAME_TYPES.items()},
            float(first.sum()),
        )
    }
    # The categories in table 5's order.
    order = list(io_exposure.KM_SERIES_CATEGORIES.values())
    for year, part in detail.groupby("year"):
        by_group = part.set_index("vehicle_group").total_km.astype(float)
        by_group = by_group.reindex(sorted(by_group.index, key=order.index))
        own[int(year)] = (by_group.to_dict(), float(by_group.sum()))
    results: list[Result] = []
    for year, (by_group, total) in sorted(own.items()):
        unit_name = f"{year} release against {latest}"
        if year not in table.index.get_level_values("year"):
            results.append(
                Result("km_table_5_release", year, f"total:{unit_name}", total / unit, None, False)
            )
            continue
        row = table.loc[year] / unit
        for group, value in by_group.items():
            got = row.get(group)
            results.append(
                Result(
                    "km_table_5_release",
                    year,
                    f"{group}:{unit_name}",
                    value / unit,
                    None if got is None else float(got),
                    got is not None and abs(float(got) - value / unit) <= half,
                    f"vehicle-km in tens of millions, table 5's rounding ±{half:g}",
                )
            )
        allowed = half * len(row)
        results.append(
            Result(
                "km_table_5_release",
                year,
                f"total:{unit_name}",
                total / unit,
                float(row.sum()),
                abs(float(row.sum()) - total / unit) <= allowed,
                f"vehicle-km in tens of millions, table 5's rounding ±{allowed:g}",
            )
        )
    return results


# --------------------------------------------------------------------------- runner


def unequal_checks(validation: pd.DataFrame) -> pd.DataFrame:
    """The reconciliation checks (every check but :data:`CONSISTENCY_CHECKS`) whose two figures
    differ, with the difference (``gap``, actual less expected) and its size over the expected
    figure (``relative_gap``). Those that pass do so within a tolerance, which only
    :data:`TOLERANCE_CHECKS` allow."""
    rows = validation[~validation.check.isin(CONSISTENCY_CHECKS)]
    rows = rows[rows.expected != rows.actual]
    gap = rows.actual - rows.expected
    return rows.assign(gap=gap, relative_gap=gap.abs() / rows.expected)


def run_checks(crashes: pd.DataFrame | None = None) -> pd.DataFrame:
    if crashes is None:
        crashes = io_microdata.read_all()
    annual = io_tables.read_table("series_annual")
    monthly = io_tables.read_table("series_monthly")
    province_table = io_tables.read_table("tables_province")
    month_table = io_tables.read_table("tables_month")
    census = io_exposure.read_exposure("censo_conductores")
    census_table = io_exposure.read_exposure("censo_provincias_2025")
    driver_victims = io_tables.read_table("tables_driver_victims")
    road_users = io_tables.read_table("series_road_users")
    census_age_text = io_exposure.read_exposure("censo_edad")
    units = io_tables.read_table("tables_units_by_type")
    victims = io_tables.read_table("tables_victims_by_mode")
    infractions = io_tables.read_table("tables_driver_infractions")
    drivers_involved = io_tables.read_table("tables_drivers_involved")
    speed_report = io_reports.read_report()
    km_series = io_exposure.read_exposure("km_medios_serie")
    km_vehicle_km = io_exposure.read_exposure("km_vehiculos_km")
    km_detail = io_exposure.read_exposure("km_medios_tipo")
    km_first = io_exposure.read_exposure("km_medios_2022")

    results: list[Result] = []
    results += check_row_counts(crashes, annual)
    results += check_victim_totals(crashes, annual, monthly)
    results += check_province_month_tables(crashes, province_table, month_table)
    results += check_code_domains(crashes)
    results += check_island_codes(crashes)
    results += check_census(census, census_table)
    results += check_driver_tables(driver_victims, road_users)
    results += check_series_road_users(road_users, victims)
    results += check_census_age(census_age_tables(), census_age_text)
    results += check_vehicle_tables(crashes, units, victims)
    results += check_driver_infractions(infractions, drivers_involved)
    results += check_speed_report_scope(crashes, speed_report)
    results += check_km_releases(km_series)
    results += check_km_table_5(km_vehicle_km, km_detail, km_first)
    return pd.DataFrame([asdict(result) for result in results])


def run_all(output_dir: Path = TABLES_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    crashes = io_microdata.read_all()
    results = run_checks(crashes)
    # Years and counts are whole numbers, held as floats because a check of every year has no
    # year: written without a decimal point, as 2016 and 102362, not 2016.0 and 102362.0.
    results.to_csv(output_dir / VALIDATION_PATH.name, index=False, float_format="%.15g")
    summary = results.groupby("check").passed.agg(["size", "sum"])
    for check, (size, passed) in summary.iterrows():
        log.info("validate %-20s %4d checks, %4d passed", check, size, passed)
    failed = results[~results.passed]
    if not failed.empty:
        log.warning("validate: %d checks failed", len(failed))

    profile = missingness_profile(crashes)
    profile.to_csv(output_dir / MISSINGNESS_PATH.name, index=False)
    log.info("validate: wrote %s and %s", VALIDATION_PATH.name, MISSINGNESS_PATH.name)
    return results, profile
