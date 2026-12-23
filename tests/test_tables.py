from collections.abc import Callable

import pandas as pd
import pytest

from dgt_stats import io_tables as tables
from dgt_stats import vehicles
from dgt_stats.paths import PROJECT_ROOT, TABLE_CHAPTER_YEARS, tables_raw_path


@pytest.fixture(scope="module")
def annual():
    return tables.read_series_annual()


def test_series_annual_headline_totals(annual) -> None:
    def value(year: int, metric: str, zone: str = "all") -> float:
        row = annual[(annual.year == year) & (annual.metric == metric) & (annual.zone == zone)]
        assert len(row) == 1, (year, metric, zone)
        return float(row.value.iloc[0])

    assert value(2024, "crashes") == 101_996
    assert value(2024, "crashes", "interurban") == 35_772
    assert value(2024, "crashes", "urban") == 66_224
    assert value(2024, "deaths_30d") == 1_785
    assert value(1993, "deaths_30d") == 6_378
    assert value(2020, "crashes") == 72_959
    assert value(2024, "vehicle_fleet") == 36_241_784
    # The 2025 edition adds 2025 and leaves every earlier total as it was.
    assert value(2025, "crashes") == 103_591
    assert value(2025, "crashes", "interurban") == 35_975
    assert value(2025, "crashes", "urban") == 67_616
    assert value(2025, "deaths_30d") == 1_775
    assert value(2025, "hospitalised_30d") == 9_888
    assert value(2025, "vehicle_fleet") == 37_045_841
    assert annual.year.min() == 1993 and annual.year.max() == 2025


def test_series_monthly_sums_match_annual_totals(annual) -> None:
    monthly = tables.read_series_monthly()
    deaths = monthly[(monthly.metric == "deaths_30d") & (monthly.zone == "all")]
    sums = deaths.groupby("year").value.sum()
    totals = deaths.groupby("year").annual_total.first()
    assert (sums == totals).all()
    expected = annual[(annual.metric == "deaths_30d")].set_index("year").value
    assert (sums == expected.loc[sums.index]).all()
    assert set(monthly.metric.unique()) == {
        "deaths_30d",
        "hospitalised_30d",
        "non_hospitalised_30d",
        "victims_30d",
        "deaths_24h",
    }


def test_series_road_users() -> None:
    users = tables.read_series_road_users()
    row = users[
        (users.year == 2024)
        & (users.population == "drivers")
        & (users.severity == "deaths_30d")
        & (users.zone == "all")
        & (users.vehicle_type == "Motocicletas")
    ]
    assert float(row.value.iloc[0]) == 415
    vmp_1993 = users[(users.year == 1993) & (users.vehicle_type == "VMP") & (users.zone == "all")]
    assert vmp_1993.value.isna().all()


def test_series_bicycle_column_leaves_out_cyclists_from_2024() -> None:
    """The 2025 edition's Bicicletas column holds 75 deaths in 2025 and 85 in 2024 while TOTAL counts
    the 79 and 90 cyclists TABLA 2.2 and the microdata count, so the columns fall short of TOTAL by
    4 and 5; in 2023 and before they add up."""
    users = tables.read_series_road_users()
    deaths = users[
        (users.population == "drivers_and_passengers")
        & (users.severity == "deaths_30d")
        & (users.zone == "all")
    ]
    shortfall = deaths.groupby("year").apply(
        lambda b: b.value[b.is_total].sum() - b.value[~b.is_total].fillna(0).sum(),
        include_groups=False,
    )
    bicycles = deaths[deaths.vehicle_type == "Bicicletas"].set_index("year").value
    assert bicycles[2025] == 75 and bicycles[2024] == 85
    assert shortfall[2025] == 4 and shortfall[2024] == 5
    assert (shortfall.loc[:2023] == 0).all()


@pytest.mark.parametrize(
    ("year", "crashes", "deaths", "hospitalised"),
    [(2024, 101_996, 1_785, 9_561), (2025, 103_591, 1_775, 9_888)],
)
def test_province_and_month_tables(year: int, crashes: int, deaths: int, hospitalised: int) -> None:
    province = tables.read_table_1_1(year)
    assert set(province.year) == {year}
    total = province[province.is_total & (province.zone == "all")].set_index("metric").value
    assert total["crashes"] == crashes
    assert total["deaths_30d"] == deaths
    assert total["hospitalised_30d"] == hospitalised
    provinces = province[
        ~province.is_total & (province.zone == "all") & (province.metric == "crashes")
    ]
    assert len(provinces) == 52
    assert provinces.value.sum() == crashes

    month = tables.read_table_3_1(year)
    total = month[month.is_total & (month.zone == "all")].set_index("metric").value
    assert total["crashes"] == crashes
    assert total["deaths_30d"] == deaths
    months = month[~month.is_total & (month.zone == "all") & (month.metric == "deaths_30d")]
    assert list(months.month) == list(range(1, 13))
    assert months.value.sum() == deaths


def test_province_and_month_tables_cover_every_yearly_workbook() -> None:
    assert tables.PROVINCE_MONTH_TABLE_YEARS == tables.VEHICLE_TABLE_YEARS
    assert tables.PROVINCE_MONTH_TABLE_YEARS[0] == 2020
    assert tables.PROVINCE_MONTH_TABLE_YEARS[-1] == max(tables.TABLE_YEARS)


def test_tables_2024_units() -> None:
    units = tables.read_table_2_3(2024)
    total = units[units.is_total & (units.zone == "all")].set_index("metric").value
    assert total["crashes"] == 190_508
    # The third column, "accidentes con heridos", counts the crashes without a death within 30
    # days: with the fatal ones it adds up to all of them for every type and zone.
    counts = units.pivot(index=["unit_type", "zone"], columns="metric", values="value")
    assert (counts.fatal_crashes + counts.non_fatal_crashes == counts.crashes).all()
    pedestrians = units[
        (units.unit_type == "Peatón") & (units.zone == "all") & (units.metric == "crashes")
    ]
    assert float(pedestrians.value.iloc[0]) == 14_110
    assert set(units.year) == {2024}


@pytest.fixture(scope="module")
def driver_victims() -> pd.DataFrame:
    return tables.read_driver_victims_all()


@pytest.fixture(scope="module")
def drivers_involved() -> pd.DataFrame:
    return tables.read_drivers_involved_all()


DRIVER_DEATHS_INTERURBAN = {2014: 836, 2015: 884, 2020: 701, 2024: 935, 2025: 921}


def test_driver_victims_every_year_reconciles_with_the_series(driver_victims) -> None:
    victims = driver_victims
    assert sorted(victims.year.unique()) == list(tables.TABLE_YEARS)
    assert set(victims.sex.unique()) == {"male", "female", "unknown"}
    assert set(victims.severity.unique()) == set(tables.DRIVER_SEVERITIES)
    deaths = victims[victims.is_total & (victims.severity == "deaths_30d")]
    by_year = deaths[deaths.zone == "interurban"].groupby("year").value.sum()
    for year, expected in DRIVER_DEATHS_INTERURBAN.items():
        assert by_year[year] == expected, year
    series = tables.read_series_road_users()
    expected = (
        series[
            (series.population == "drivers") & (series.severity == "deaths_30d") & series.is_total
        ]
        .set_index(["year", "zone"])
        .value
    )
    actual = deaths.groupby(["year", "zone"]).value.sum()
    for (year, zone), value in actual.items():
        assert value == expected[(year, zone)], (year, zone)
    bands = set(victims.band.unique())
    assert bands == {*tables.agebands.DGT_BANDS, tables.CHILD_BAND, tables.agebands.UNKNOWN}


def test_the_vehicle_columns_add_up_but_for_the_cyclists_of_2024(
    driver_victims, drivers_involved
) -> None:
    """In tables 4.1.1 and 4.2 the vehicle columns add up to ``Total`` in every year, zone and
    severity but the three of 2024's interurban 4.1.1. Its bicycle column holds 5, 5 and 13 drivers
    more than TABLA 2.2 counts cyclists, the ones the series' bicycle column leaves out."""

    def sums(frame: pd.DataFrame, *keys: str) -> pd.DataFrame:
        kind = frame.is_total.map({True: "total", False: "columns"})
        return frame.assign(kind=kind).pivot_table(
            index=list(keys), columns="kind", values="value", aggfunc="sum"
        )

    cells = sums(driver_victims, "year", "zone", "severity")
    involved = sums(drivers_involved, "year", "zone")
    assert len(cells) + len(involved) == 96
    assert (involved["columns"] == involved.total).all()
    off = cells[cells["columns"] != cells.total]
    severities = list(tables.DRIVER_SEVERITIES)
    assert list(off.index) == [(2024, "interurban", severity) for severity in severities]
    assert off["columns"].tolist() == [940, 3_319, 33_250]
    assert off.total.tolist() == [935, 3_314, 33_237]

    def cyclists(frame: pd.DataFrame, severity: str, where: pd.Series) -> list[float]:
        rows = frame[where & (frame.year == 2024) & (frame.zone == "interurban")]
        return rows.groupby(severity).value.sum().loc[severities].tolist()

    column = driver_victims.vehicle_type == "Bicicleta"
    assert cyclists(driver_victims, "severity", column) == [69, 356, 2_020]
    victims = tables.read_table_2_2(2024)
    counted = (victims.unit_type == "Bicicleta") & (victims.role == "driver")
    assert cyclists(victims, "metric", counted) == [64, 351, 2_007]
    users = tables.read_series_road_users()
    left_in = (users.vehicle_type == "Bicicletas") & (users.population == "drivers")
    assert cyclists(users, "severity", left_in) == [59, 346, 1_994]
    assert (
        "too high by exactly the 5, 5 and 13 interurban drivers the series leaves out, as if it "
        "counted them twice: 69 killed, 356 hospitalised and 2,020 not hospitalised, against 64, "
        "351 and 2,007 in TABLA 2.2.I."
    ) in _register()


def _register() -> str:
    text = (PROJECT_ROOT / "docs" / "data_sources.md").read_text(encoding="utf-8")
    return " ".join(text.split())


def test_the_2024_workbook_prints_a_vehicle_column_it_does_not_label() -> None:
    """TABLA 8.3 of 2024 heads its last column only "43", and its totals include it; 2025's has no
    such column. docs/data_sources.md gives its counts."""

    def sheet(year: int) -> list[list[str]]:
        frame = pd.read_excel(tables_raw_path(year), sheet_name="TABLA 8.3", header=None, dtype=str)
        return frame.fillna("").values.tolist()

    rows = sheet(2024)
    header = next(row for row in rows if "Turismo" in row)
    column, total = header.index("43"), header.index("Total")
    totals = [[int(cell) for cell in row[total:]] for row in rows if row[1] == "Total"]
    assert all(row[0] == sum(row[1:]) for row in totals)
    interurban, urban, both = (row[column - total] for row in totals)
    assert (interurban, urban, both) == (24, 63, 87)
    assert (
        f"({both} vehicles: {interurban} on interurban and {urban} on urban roads)" in _register()
    )
    assert not any("43" in row for row in sheet(2025)[:3])


def test_only_chapter_4_of_2015_to_2018_leaves_the_year_out_of_its_titles() -> None:
    """What docs/data_sources.md says of the chapter workbooks' titles, which no reader uses."""
    for year in TABLE_CHAPTER_YEARS:
        capitals = 2015 <= year <= 2018
        for chapter in (4, 6):
            sheets = pd.read_excel(
                tables_raw_path(year, chapter), sheet_name=None, header=None, nrows=3, dtype=str
            )
            for name, frame in sheets.items():
                title, *rest = [cell for cell in frame.fillna("").to_numpy().ravel() if cell]
                assert title.isupper() == capitals, (year, name)
                dated = f"Año {year}".casefold() in " ".join([title, *rest[:1]]).casefold()
                assert dated == (not capitals or chapter == 6), (year, name)


def test_drivers_involved_every_year(drivers_involved) -> None:
    involved = drivers_involved
    assert sorted(involved.year.unique()) == list(tables.TABLE_YEARS)
    totals = involved[involved.is_total].groupby(["year", "zone"]).value.sum()
    assert totals[(2024, "interurban")] == 61_428
    assert totals[(2014, "urban")] == 95_943
    assert (involved.value >= 0).all()
    assert not involved.is_total.all()


def test_vehicle_tables_from_2020_and_both_2_2_layouts() -> None:
    units = tables.read_units_by_type_all()
    assert sorted(units.year.unique()) == list(tables.VEHICLE_TABLE_YEARS)
    total_2022 = units[(units.year == 2022) & units.is_total & (units.zone == "all")]
    assert total_2022.set_index("metric").value["crashes"] == 183_078
    assert total_2022.set_index("metric").value["fatal_crashes"] == 2_940
    labels = set(units.unit_type) - {"Total"}
    assert labels == set(vehicles.UNIT_TO_GROUP), labels ^ set(vehicles.UNIT_TO_GROUP)

    single = tables.read_table_2_2(2022)  # one sheet, interurban and urban side by side
    split = tables.read_table_2_2(2024)  # 2.2.I and 2.2.U
    assert set(single.zone) == set(split.zone) == {"interurban", "urban"}
    assert set(single.source_sheet) == {"TABLA 2.2"}
    assert set(split.source_sheet) == {"TABLA 2.2.I", "TABLA 2.2.U"}
    deaths = single[single.is_total & (single.metric == "deaths_30d") & (single.role == "total")]
    assert deaths.set_index("zone").value.to_dict() == {"interurban": 1_273.0, "urban": 473.0}
    roles = single[single.metric == "deaths_30d"].pivot_table(
        index=["zone", "unit_type"], columns="role", values="value", aggfunc="sum"
    )
    assert (roles.driver + roles.passenger + roles.pedestrian == roles.total).all()
    assert set(single.unit_type) - {"Total"} == set(vehicles.UNIT_TO_GROUP)

    victims = tables.read_victims_by_mode_all()
    assert sorted(victims.year.unique()) == list(tables.VEHICLE_TABLE_YEARS)
    totals = (
        victims[victims.is_total & (victims.metric == "deaths_30d") & (victims.role == "total")]
        .set_index(["year", "zone"])
        .value.to_dict()
    )
    assert totals == {
        (2020, "interurban"): 975.0,
        (2020, "urban"): 395.0,
        (2021, "interurban"): 1_116.0,
        (2021, "urban"): 417.0,
        (2022, "interurban"): 1_273.0,
        (2022, "urban"): 473.0,
        (2023, "interurban"): 1_288.0,
        (2023, "urban"): 518.0,
        (2024, "interurban"): 1_291.0,
        (2024, "urban"): 494.0,
        (2025, "interurban"): 1_279.0,
        (2025, "urban"): 496.0,
    }
    # TABLA 2.2 counts 79 cyclists killed in 2025, the series' bicycle column 75.
    bikes = victims[
        (victims.year == 2025)
        & (victims.unit_type == "Bicicleta")
        & (victims.metric == "deaths_30d")
        & (victims.role == "total")
    ]
    assert bikes.value.sum() == 79


Rows = list[tuple]


def _change_sheet(
    monkeypatch: pytest.MonkeyPatch, sheet: str, change: Callable[[Rows], Rows]
) -> None:
    """Have the readers see one sheet's rows changed. ``sheet`` is its name in capitals, without
    'TABLA'."""
    read = tables._rows

    def changed(path, name: str) -> Rows:
        rows = read(path, name)
        return change(rows) if tables._sheet_key(name) == sheet else rows

    monkeypatch.setattr(tables, "_rows", changed)


def _cells(old: str, new: str | None) -> Callable[[Rows], Rows]:
    """Rows in which every cell that reads ``old`` reads ``new``."""
    return lambda rows: [
        tuple(new if tables._text(cell) == old else cell for cell in row) for row in rows
    ]


def _bicycles_without_units(rows: Rows) -> Rows:
    return [(row[0], "-", *row[2:]) if tables._text(row[0]) == "Bicicleta" else row for row in rows]


def _one_more_in_hospital(rows: Rows) -> Rows:
    first = next(i for i, row in enumerate(rows) if tables._text(row[1]).lower() == "hombre")
    row = rows[first]
    return [*rows[:first], (*row[:3], (row[3] or 0) + 1, *row[4:]), *rows[first + 1 :]]


@pytest.mark.parametrize(
    ("sheet", "change", "read", "message"),
    [
        (
            "ACC_VICT",
            _cells("2025", "2025 (p)"),
            tables.read_series_annual,
            r"numbers in a row labelled '2025 \(p\)'",
        ),
        (
            "3.1",
            _cells("Marzo", "Mar."),
            lambda: tables.read_table_3_1(2024),
            "'Mar.' is neither a month nor the total",
        ),
        (
            "2.3",
            _cells("Accidentes con heridos", "Accidentes graves"),
            lambda: tables.read_table_2_3(2024),
            "TABLA 2.3 2024: unexpected headers",
        ),
        (
            "2.2.I",
            _bicycles_without_units,
            lambda: tables.read_table_2_2(2024),
            "'Bicicleta' has numbers but no units",
        ),
        (
            "4.1.1.I",
            _one_more_in_hospital,
            lambda: tables.read_table_4_1_1(2025),
            "table 4.1.1 2025 interurban: parsed hospitalised_30d",
        ),
        (
            "4.2.I",
            _cells("Furgoneta", None),
            lambda: tables.read_table_4_2(2025),
            "table 4.2 2025 interurban: the vehicle types do not add up",
        ),
        (
            "6.1.I",
            _cells("Furgoneta", "Monovolumen"),
            lambda: tables.read_table_6_1(2025, "interurban"),
            "table 6.1 2025 interurban: the vehicle groups do not add up",
        ),
    ],
    ids=("series", "3.1", "2.3", "2.2", "4.1.1", "4.2", "6.1"),
)
def test_a_row_or_column_a_reader_does_not_know_stops_it(
    sheet: str,
    change: Callable[[Rows], Rows],
    read: Callable[[], pd.DataFrame],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The readers find rows and columns by their labels. One whose label they do not know must
    not be left out, or taken for another, without a word."""
    read()
    _change_sheet(monkeypatch, sheet, change)
    with pytest.raises(ValueError, match=message):
        read()


def _killed(more: dict[str, int]) -> Callable[[Rows], Rows]:
    """Table 4.1.1 with this many more drivers of each vehicle killed, in its first row of men."""

    def change(rows: Rows) -> Rows:
        header = [tables._text(cell) for cell in rows[tables._driver_header(rows)]]
        first = next(i for i, row in enumerate(rows) if tables._text(row[1]).lower() == "hombre")
        row = list(rows[first])
        for vehicle, number in more.items():
            row[header.index(vehicle)] = (row[header.index(vehicle)] or 0) + number
        return [*rows[:first], tuple(row), *rows[first + 1 :]]

    return change


@pytest.mark.parametrize(
    ("year", "more"),
    [
        (2024, {"Bicicleta": 1}),
        (2022, {"Bicicleta": 1}),
        (2024, {"Turismo sin remolque": 1}),
        (2024, {"Bicicleta": 1, "Turismo sin remolque": -1}),
    ],
)
def test_no_other_excess_of_the_vehicle_columns_passes(
    year: int, more: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one excess allowed is the cyclists that two other tables explain, so a slip of any
    column stops the reader, in the sheet with that excess too, even where two slips cancel."""
    _change_sheet(monkeypatch, "4.1.1.I", _killed(more))
    with pytest.raises(
        ValueError, match=f"table 4.1.1 {year} interurban: the vehicle types do not"
    ):
        tables.read_table_4_1_1(year)


def test_road_user_columns_are_read_under_their_own_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An empty column in the middle of a sheet moves the later ones one place to the right.
    published = tables.read_series_road_users()
    _change_sheet(monkeypatch, "COND_MU_I-U", lambda rows: [(*r[:3], None, *r[3:]) for r in rows])
    pd.testing.assert_frame_equal(tables.read_series_road_users(), published)


def test_vehicle_groups_cover_every_source_once() -> None:
    units = [unit for spec in vehicles.VEHICLE_GROUPS.values() for unit in spec["units"]]
    assert len(units) == len(set(units)) == 22
    columns = [spec["microdata"] for spec in vehicles.VEHICLE_GROUPS.values()]
    assert len(columns) == len(set(columns)) == 12
    assert vehicles.KM_GROUPS == (
        "moped",
        "motorcycle",
        "car",
        "van",
        "light_truck",
        "heavy_truck",
        "bus",
    )


def test_driver_infractions_every_layout() -> None:
    latest = tables.read_table_6_1(2024, "interurban")
    totals = latest[(latest.item == "total") & (latest.vehicle_group == "total")]
    assert set(totals.block) == set(tables.INFRACTION_BLOCKS)
    assert totals.value.nunique() == 1 and totals.value.iloc[0] == 61_318
    speed = latest[(latest.block == "speed") & (latest.vehicle_group == "total")].set_index("item")
    assert speed.value["speed_infraction"] == 4_473 and speed.value["unknown"] == 30_115
    assert (
        latest[
            (latest.item == "speed_infraction") & (latest.vehicle_group == "motorcycle")
        ].value.iloc[0]
        == 894
    )
    assert "vmp" in set(latest.vehicle_group)

    oldest = tables.read_table_6_1(2014, "interurban")  # .xls, block headings as rows
    assert set(oldest.block) == {"speed", "driver", "door", "lighting", "load", "summary"}
    speed_2014 = oldest[(oldest.block == "speed") & (oldest.vehicle_group == "total")].set_index(
        "item"
    )
    assert speed_2014.value["speed_infraction"] == 7_702 and speed_2014.value["total"] == 58_976
    summary_2014 = oldest[
        (oldest.block == "summary") & (oldest.vehicle_group == "total")
    ].set_index("item")
    assert summary_2014.value["none"] == 25_023 and summary_2014.value["unknown"] == 7_143
    assert "vmp" not in set(oldest.vehicle_group) and "unknown" not in set(oldest.vehicle_group)

    two_columns = tables.read_table_6_1(2015, "urban")  # block in one column, item in the next
    summary_2015 = two_columns[
        (two_columns.block == "summary") & (two_columns.vehicle_group == "total")
    ]
    assert set(summary_2015.item) == {"none", "any", "unknown", "total"}
    prefixed = tables.read_table_6_1(2017, "urban")  # block name prefixed to every label
    driver = prefixed[(prefixed.block == "driver") & (prefixed.vehicle_group == "total")]
    assert set(driver.item) >= {
        "stop_sign",
        "safety_distance",
        "other_infraction",
        "none",
        "unknown",
        "total",
    }

    everything = tables.read_driver_infractions_all()
    assert sorted(everything.year.unique()) == list(tables.TABLE_YEARS)
    per_table = everything[(everything.item == "total") & (everything.vehicle_group == "total")]
    assert per_table.groupby(["year", "zone"]).value.nunique().eq(1).all()
    recent = everything[(everything.year >= 2016) & (everything.vehicle_group == "total")]
    for (year, zone, block), rows in recent.groupby(["year", "zone", "block"]):
        items = rows.set_index("item").value
        expected = items["total"]
        if block == "summary":
            assert items["any"] + items["none"] + items["unknown"] == expected, (year, zone)
        elif block == "speed":
            assert items.drop(index="total").sum() == expected, (year, zone)
        else:
            assert items.drop(index="total").sum() == expected, (year, zone, block)
