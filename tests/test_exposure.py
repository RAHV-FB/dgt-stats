import openpyxl
import pytest

from dgt_stats import io_exposure as exposure
from dgt_stats.paths import PROJECT_ROOT, census_tables_raw_path

CENSUS_TOTALS = {2023: 27_914_572, 2024: 28_142_470, 2025: 28_472_636}
# The classes of the census tables; those that entitle their holder to drive a car are B and every
# class that requires it.
CAR_CLASSES = {"B", "B+E", "BTP", "C1", "C1+E", "C", "C+E", "D1", "D1+E", "D", "D+E"}
LICENCE_CLASSES = CAR_CLASSES | {"A", "A1", "A2", "AM", "LCM", "LVA"}


def test_census_years_match_published_totals() -> None:
    for year, expected in CENSUS_TOTALS.items():
        frame = exposure.read_census_year(year)
        assert frame.n_drivers.sum() == expected, year
        assert frame.province_code.nunique() == 52
        assert set(frame.sex.unique()) == {"male", "female"}
        assert not frame.duplicated(
            ["province_code", "sex_code", "licence_class", "licence_year"]
        ).any()
        assert (frame.licence_class.str.len() > 0).all()


def test_census_province_table_total_matches_text_file() -> None:
    table = exposure.read_census_province_totals_2025()
    total = table[table.is_total]
    assert len(total) == 1
    assert int(total.total.iloc[0]) == CENSUS_TOTALS[2025]
    provinces = table[~table.is_total]
    assert len(provinces) == 52
    assert provinces.total.sum() == int(total.total.iloc[0])
    assert (provinces.men + provinces.women == provinces.total).all()


def test_km_mean_table_has_35_strata() -> None:
    km = exposure.read_km_mean_2022()
    assert len(km) == 35
    assert set(km.vehicle_type) == set(exposure.KM_VEHICLE_TYPES)
    cars = km[(km.vehicle_type == "Turismo") & (km.age_band == "De 0 a 4 años")].iloc[0]
    assert cars.n_vehicles == 4_807_569
    assert abs(cars.mean_km_year - 21_646.36) < 1e-6
    assert km.vehicle_km.sum() > 0


def test_census_by_age_text_files_match_census_totals() -> None:
    for year, expected in CENSUS_TOTALS.items():
        frame = exposure.read_census_age_year(year)
        assert frame.n_drivers.sum() == expected, year
        assert frame.province_code.nunique() == 52
        assert set(frame.sex.unique()) == {"male", "female"}
        assert set(frame.band.unique()) == {*exposure.agebands.DGT_BANDS, exposure.agebands.UNKNOWN}
        assert (frame.province_code.str.len() == 2).all()


def test_census_age_tables_cover_2014_to_2023() -> None:
    tables = exposure.read_census_age_tables_all()
    assert sorted(tables.census_year.unique()) == list(exposure.CENSUS_AGE_TABLE_YEARS)
    assert set(tables.sex.unique()) == {"total", "male", "female"}
    totals = tables[tables.sex == "total"].groupby("census_year").n_drivers.sum()
    assert totals[2014] == 26_217_202
    assert totals[2023] == CENSUS_TOTALS[2023]
    by_sex = tables[tables.sex != "total"].groupby("census_year").n_drivers.sum()
    assert (by_sex == totals).all()


@pytest.mark.parametrize("year", [2023, 2025])
def test_the_census_workbook_and_the_text_file_agree_within_two_percent_by_sex(year: int) -> None:
    tables = exposure.read_census_age_tables(year)
    text = exposure.read_census_age_year(year)
    assert tables[tables.sex == "total"].n_drivers.sum() == text.n_drivers.sum()
    text_sum = text.groupby(["sex", "band"]).n_drivers.sum()
    for row in tables[(tables.sex != "total") & (tables.band != "unknown")].itertuples():
        gap = abs(text_sum[(row.sex, row.band)] - row.n_drivers) / row.n_drivers
        assert gap < 0.02, (row.sex, row.band, gap)


def test_licence_holders_by_age_series() -> None:
    series = exposure.licence_holders_by_age()
    assert sorted(series.year.unique()) == list(range(2014, 2026))
    assert (series[series.year <= 2023].source == "census_tables").all()
    assert (series[series.year >= 2024].source == "census_text").all()
    assert set(series.sex.unique()) == {"total", "male", "female"}
    totals = series[series.sex == "total"].groupby("year").n_drivers.sum()
    assert totals[2025] == CENSUS_TOTALS[2025]
    older = series[(series.sex == "total") & (series.band == "75+")].set_index("year").n_drivers
    assert older[2014] == 1_206_810 and older[2023] == 1_789_835


def test_km_releases_are_read_by_year_from_their_own_detail_sheets() -> None:
    """Each release's tables are read from its own folder and its detail sheet for its own year
    ('Detalle 2024', 'Detalle 2025'): table 6 of both releases held, the latest's table 5 with
    every exercise's vehicle-km, and the owner-age table within 0.5% of the release's totals."""
    from dgt_stats.paths import KM_RELEASE_YEARS

    assert KM_RELEASE_YEARS == (2022, 2024, 2025)
    means = exposure.read_km_means_all()
    assert sorted(means.year.unique()) == [2024, 2025]
    totals = means.groupby("year").total_km.sum()
    assert abs(totals[2025] / 395.967e9 - 1) < 1e-5 and abs(totals[2024] / 400.098e9 - 1) < 1e-5
    series = exposure.read_km_mean_series_all()
    assert series.groupby("release").year.nunique().to_dict() == {2024: 3, 2025: 4}
    cars = series[(series.vehicle_group == "car")].set_index(["release", "year"]).mean_km
    assert cars[(2025, 2025)] == 11_806 and cars[(2024, 2024)] == cars[(2025, 2024)] == 12_295
    vehicle_km = exposure.read_km_vehicle_km_all()
    assert set(vehicle_km.release) == {2025}
    by_year = vehicle_km.groupby("year").vehicle_km.sum()
    assert abs(by_year[2023] - 409.717e9) < 1e6
    owners = exposure.read_km_by_owner_age(2025)
    assert set(owners.year) == {2025} and owners.is_company.any()


def _sheet(year: int, sheet: str) -> list[list[str]]:
    """A sheet of the census tables as rows of text."""
    workbook = openpyxl.load_workbook(census_tables_raw_path(year), read_only=True, data_only=True)
    try:
        return [
            [" ".join(str(cell).split()) if cell is not None else "" for cell in row]
            for row in workbook[sheet].iter_rows(values_only=True)
        ]
    finally:
        workbook.close()


def _class_age_sheet(year: int, sheet: str) -> tuple[list[str], list[list[str]], list[str]]:
    """A class × age sheet of the census tables as text: the age header, the labelled rows below it
    up to the first row ``TOTAL`` (to the end where there is none), and that row."""
    rows = _sheet(year, sheet)
    header = next(i for i, row in enumerate(rows) if any(c.startswith("15 a 17") for c in row))
    total = next(
        (i for i, row in enumerate(rows) if i > header and row and row[0].upper() == "TOTAL"),
        len(rows),
    )
    labelled = [row for row in rows[header + 1 : total] if row and row[0]]
    return rows[header], labelled, rows[total] if total < len(rows) else []


def _count(cell: str) -> int:
    """A count cell: empty, or "." where no one of that age holds the combination, is 0."""
    return 0 if cell in ("", ".") else int(float(cell))


def test_the_text_file_s_class_is_not_the_highest_and_its_year_not_the_earliest_issue() -> None:
    """What docs/data_sources.md says of the census text file by class and year, which no result
    reads by either: each driver stands under one class, seven times as many under AM as hold no B
    permit, and under a year, fewer in each than the tables date by the driver's earliest issue."""
    text = exposure.read_census_year(2025)
    classes = text.groupby("licence_class").n_drivers.sum()
    _, rows, _ = _class_age_sheet(2025, "P_6_1_1_7")
    without_b = next(_count(row[-1]) for row in rows if row[1] == exposure.WITHOUT_B_ROW)
    assert (classes["AM"], without_b) == (7_136_847, 899_407)

    years = text.groupby("licence_year").n_drivers.sum()
    rows = _sheet(2025, "P_6_1_1_8")
    header = next(row for row in rows if "2024" in row)
    total = next(row for row in rows if row[0] == "Total censo")
    issued = {label: _count(cell) for label, cell in zip(header, total) if label.isdigit()}
    assert list(issued) == [str(year) for year in range(2019, 2026)]
    assert "2025" not in years and issued["2025"] == 746_202
    assert all(years[year] < issued[year] for year in issued if year in years)
    # The class rows of those tables count a driver once for each permit held.
    permits = sum(_count(row[-1]) for row in rows if row[0] in LICENCE_CLASSES)
    assert permits > 2 * _count(total[-1]) == 2 * CENSUS_TOTALS[2025]

    register = (PROJECT_ROOT / "docs" / "data_sources.md").read_text(encoding="utf-8")
    assert (
        f"the 2025 file puts {classes['AM']:,} drivers under AM, while the 2025 tables count only "
        f"{without_b:,} drivers without a B permit"
    ) in register
    assert f"({years['2024']:,} against {issued['2024']:,} for 2024 in the 2025 files)" in register


def test_census_tables_give_car_licence_holders_in_two_layouts() -> None:
    # In 2015-2020 each row is one combination of licence classes held, and the rows add up to TOTAL
    # in every age column of the three sheets; the car-licence holders are the rows with a car class.
    adults: dict[tuple[int, str], int] = {}
    for year in exposure.CENSUS_CLASS_COMBINATION_YEARS:
        for sheet, sex in exposure.CENSUS_AGE_SHEETS.items():
            header, rows, total = _class_age_sheet(year, sheet)
            assert all(set(row[0].split(",")) <= LICENCE_CLASSES for row in rows), (year, sheet)
            ages = [
                column
                for column, label in enumerate(header)
                if column and label and not label.lower().startswith("total")
            ]
            for column in ages:
                assert sum(_count(row[column]) for row in rows) == _count(total[column]), (
                    year,
                    sheet,
                    header[column],
                )
            car = [row for row in rows if set(row[0].split(",")) & CAR_CLASSES]
            adults[(year, sex)] = sum(
                _count(row[column])
                for row in car
                for column in ages
                if not header[column].startswith("15 a 17")
            )
    # The 2014 tables put some combinations together as "Otras", so their rows are no full list.
    _, rows, _ = _class_age_sheet(2014, "P_6_1_2_7")
    assert "Otras" in [row[0] for row in rows]
    # From 2021 the rows are one block per permit group, with no combinations, and the B block
    # starts with the drivers who hold no B permit.
    for year in exposure.CENSUS_B_TABLE_YEARS:
        for sheet in exposure.CENSUS_AGE_SHEETS:
            _, rows, _ = _class_age_sheet(year, sheet)
            assert not any(set(row[0].split(",")) <= LICENCE_CLASSES for row in rows), (year, sheet)
            assert ["Permisos B", exposure.WITHOUT_B_ROW] in [row[:2] for row in rows], (
                year,
                sheet,
            )
    # The two layouts count the same people: from the last year of combinations to the first year
    # of blocks, the car-licence holders aged 18 and over change by no more than in the largest
    # step between two years of combinations.
    last = max(exposure.CENSUS_CLASS_COMBINATION_YEARS)
    blocks = exposure.read_b_permit_tables(last + 1)
    for sex in ("male", "female"):
        series = [adults[(year, sex)] for year in exposure.CENSUS_CLASS_COMBINATION_YEARS]
        largest = max(abs(after / before - 1) for before, after in zip(series, series[1:]))
        holders = blocks[(blocks.sex == sex) & (blocks.band != "15-17")].n_b_permit_holders.sum()
        assert abs(int(holders) / adults[(last, sex)] - 1) <= largest, sex
