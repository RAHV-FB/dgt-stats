import pandas as pd
import pytest

from dgt_stats import codes, io_exposure, io_microdata, validate
from dgt_stats.paths import MICRODATA_YEARS, PROJECT_ROOT, TABLE_YEARS, TABLES_DIR

pytestmark = pytest.mark.skipif(
    not io_microdata.all_years_path().exists(),
    reason="run `python scripts/ingest.py all` first",
)


@pytest.fixture(scope="module")
def results() -> pd.DataFrame:
    return validate.run_checks()


FAMILIES = {
    "census_2025",
    "census_age",
    "code_domain",
    "driver_deaths",
    "island_code",
    "km_table_5_release",
    "km_table_6_release",
    "row_count",
    "series_road_users",
    "speed_report_scope",
    "table_1_1_province",
    "table_2_2_deaths",
    "table_2_3_vehicles",
    "table_3_1_month",
    "table_6_1_drivers",
    "victim_total",
}


def test_every_check_family_is_present_and_every_check_passes(results: pd.DataFrame) -> None:
    # A family that vanished or came back empty would otherwise pass unnoticed.
    sizes = results.groupby("check").size()
    assert set(sizes.index) == FAMILIES
    assert (sizes > 0).all()
    failed = results[~results.passed]
    assert failed.empty, failed.to_string()


def test_the_notes_name_the_regions_in_english(results: pd.DataFrame) -> None:
    # The file is offered as a download, in English like every other: the speed report's scope, as
    # the dictionary's description of the tables read from it, and no region by its Spanish name.
    scope = results[results.check == "speed_report_scope"]
    assert set(scope.note) == {"Spain without Catalonia and the Basque Country"}
    for path in sorted(TABLES_DIR.glob("*.csv")):
        text = path.read_text(encoding="utf-8")
        assert "Cataluña" not in text and "País Vasco" not in text, path.name


def test_row_counts_cover_every_microdata_year(results: pd.DataFrame) -> None:
    rows = results[results.check == "row_count"]
    assert sorted(rows.year) == list(MICRODATA_YEARS)


def test_the_island_field_is_checked_against_the_province_in_every_year(
    results: pd.DataFrame,
) -> None:
    rows = results[results.check == "island_code"]
    assert sorted(set(rows.year)) == list(MICRODATA_YEARS)
    assert len(rows) == 2 * len(MICRODATA_YEARS) and rows.passed.all()
    # The note counts the crashes with no island named, by the code 0 and by an empty cell: in
    # 2025 a quarter of the crashes outside the island provinces carry the 0, and in the island
    # provinces the 0 and the empty cell both mark the island not recorded.
    notes = rows.set_index(["year", "unit"]).note
    assert notes[(2025, "mainland:island named")].startswith("no island named: 23371 coded 0")
    assert notes[(2025, "island provinces:island of another province")] == (
        "no island named: 169 coded 0, 531 empty"
    )
    assert notes[(2016, "island provinces:island of another province")] == (
        "no island named: 0 coded 0, 376 empty"
    )


def test_the_island_check_fails_an_island_outside_its_province() -> None:
    frame = pd.DataFrame(
        {
            "ANYO": [2025] * 6,
            "COD_PROVINCIA": [28, 28, 7, 7, 38, 35],
            # A mainland crash on Mallorca, and a Balearic one on Tenerife, are both wrong; a 0
            # and an empty cell name no island, and Tenerife in its own province is right.
            "ISLA": [1, 0, 10, None, 10, 7],
        }
    )
    results = {(r.year, r.unit): r for r in validate.check_island_codes(frame) if r.year == 2025}
    mainland = results[(2025, "mainland:island named")]
    islands = results[(2025, "island provinces:island of another province")]
    assert (mainland.actual, mainland.passed) == (1.0, False)
    assert mainland.note == "no island named: 1 coded 0, 0 empty"
    assert (islands.actual, islands.passed) == (1.0, False)
    assert islands.note == "no island named: 0 coded 0, 1 empty"


def test_an_unnamed_road_counts_as_unrecorded_only_where_a_numbered_road_was_coded() -> None:
    """ "No inventariada" marks the urban crashes, where no road name applies, and so it does on an
    interurban road coded to a municipality or another body; on an interurban road coded to the
    State, a region or a provincial council it leaves a numbered road unnamed."""
    group = pd.DataFrame(
        {
            "CARRETERA": ["No inventariada"] * 5 + ["N-1"],
            "ZONA_AGRUPADA": [1, 1, 1, 2, 1, 1],
            "TITULARIDAD_VIA": [3, 1, 4, 3, 5, 1],
        }
    )
    states = validate._placeholder_states("CARRETERA", group)
    assert list(states) == [
        "not_specified",
        "not_specified",
        "not_applicable",
        "not_applicable",
        "not_applicable",
        "observed",
    ]


def test_kilometre_post_0_counts_as_unrecorded_only_where_no_road_is_named() -> None:
    """From 2021 the Basque records write km post 0 on crashes in towns whose post they left empty
    before; on a named road 0 is a real post, as 1000 is."""
    group = pd.DataFrame(
        {
            "CARRETERA": ["No inventariada"] * 4 + ["N-1", "N-340", "A-8"],
            "KM": [0.0, 9999.0, 1000.0, None, 0.0, 1000.0, 12.4],
        }
    )
    states = validate._placeholder_states("KM", group)
    assert list(states) == ["not_specified"] * 3 + ["empty"] + ["observed"] * 3


def test_a_code_outside_its_fields_list_fails_the_check() -> None:
    """A 999 is "not specified" in the fields whose sheet lists it, and no code of the zone's."""
    good = {
        column: [sorted(codes.allowed_codes(column))[0]] for column in codes.CATEGORICAL_COLUMNS
    }
    frame = pd.DataFrame(good).assign(CONDICION_METEO=999)
    assert all(result.passed for result in validate.check_code_domains(frame))
    failed = [r for r in validate.check_code_domains(frame.assign(ZONA=999)) if not r.passed]
    assert [(r.check, r.unit) for r in failed] == [("code_domain", "ZONA")]


def test_the_visibility_profile_reads_code_17_as_unknown_in_the_catalan_records() -> None:
    """The share of crashes with the restricted visibility unrecorded no longer alternates from
    2021 with the code the Catalan records give an unknown one."""
    crashes = io_microdata.read_all()
    profile = validate.missingness_profile(crashes)
    seen = profile[profile.column == "VISIB_RESTRINGIDA_POR"].set_index("year")
    unrecorded = 1 - seen.share_observed
    assert unrecorded.loc[2021:].between(0.27, 0.30).all()
    code_17 = pd.to_numeric(crashes.VISIB_RESTRINGIDA_POR, errors="coerce").eq(17)
    catalan = pd.to_numeric(crashes.COD_PROVINCIA).isin([8, 17, 25, 43])
    for year in (2021, 2023, 2024, 2025):
        rows = crashes.ANYO.eq(year)
        assert (code_17 & catalan & rows).sum() / rows.sum() > 0.08


def test_census_checks_cover_every_province(results: pd.DataFrame) -> None:
    census = results[results.check == "census_2025"]
    assert len(census) >= 52
    assert census.passed.all()


def test_missingness_profile_shape() -> None:
    profile = validate.missingness_profile(io_microdata.read_all())
    assert set(profile.year) == set(MICRODATA_YEARS)
    assert len(profile) == len(MICRODATA_YEARS) * len(validate.PROFILE_COLUMNS)
    assert ((profile.share_observed >= 0) & (profile.share_observed <= 1)).all()
    weather_2016 = profile[(profile.year == 2016) & (profile.column == "CONDICION_METEO")].iloc[0]
    assert abs(weather_2016.share_not_specified - 0.10) < 0.01


def test_province_name_normalisation() -> None:
    assert validate._normalise_province("Balears, Illes") == validate._normalise_province(
        "Balears (Illes)"
    )
    assert validate._normalise_province("Coruña, A") == "coruña (a)"


def test_driver_deaths_cover_every_year_and_zone(results: pd.DataFrame) -> None:
    rows = results[results.check == "driver_deaths"]
    assert len(rows) == len(TABLE_YEARS) * 3
    assert rows.passed.all()


def test_province_and_month_tables_reconcile_every_yearly_workbook(
    results: pd.DataFrame,
) -> None:
    from dgt_stats.io_tables import PROVINCE_MONTH_TABLE_YEARS

    for check in ("table_1_1_province", "table_3_1_month"):
        rows = results[results.check == check]
        assert sorted(rows.year.unique()) == list(PROVINCE_MONTH_TABLE_YEARS), check
        assert rows.passed.all(), check


def test_series_road_user_columns_add_up_but_for_the_cyclists_left_out(
    results: pd.DataFrame,
) -> None:
    """From 2024 the 2025 edition's bicycle column falls short of TOTAL by exactly the cyclists
    TABLA 2.2 counts beyond it (the code-43 gap), and every earlier year adds up. The check cannot
    see an error in that column, which is on both sides of it, so the national gaps are pinned: the
    ones data.html prints and docs/data_sources.md gives."""
    rows = results[results.check == "series_road_users"]
    gap = rows[rows.expected != rows.actual]
    assert sorted(gap.year.unique()) == [2024, 2025]
    assert gap.note.str.contains("leaves out").all() and gap.passed.all()
    assert (rows[rows.year < 2024].expected == rows[rows.year < 2024].actual).all()
    national = gap.assign(short=gap.expected - gap.actual).set_index(["year", "unit"]).short
    severities = ("deaths_30d", "hospitalised_30d", "non_hospitalised_30d")
    for year, short in {2024: (5, 13, 61), 2025: (4, 25, 143)}.items():
        for severity, expected in zip(severities, short, strict=True):
            unit = f"drivers_and_passengers:{severity}:all"
            assert national[(year, unit)] == expected, (year, unit)
    register = (PROJECT_ROOT / "docs" / "data_sources.md").read_text(encoding="utf-8")
    assert (
        "in 2025 by 4 deaths, 25 hospitalised and 143 not hospitalised among drivers and "
        "passengers, in 2024 by 5, 13 and 61."
    ) in " ".join(register.split())


def test_series_road_user_check_fails_a_gap_the_cyclists_do_not_explain() -> None:
    users = pd.DataFrame(
        {
            "year": [2025] * 3,
            "population": ["drivers"] * 3,
            "severity": ["deaths_30d"] * 3,
            "zone": ["all"] * 3,
            "vehicle_type": ["Bicicletas", "Turismos", "TOTAL"],
            "is_total": [False, False, True],
            "value": [75.0, 600.0, 680.0],
        }
    )
    victims = pd.DataFrame(
        {
            "year": [2025, 2025],
            "unit_type": ["Bicicleta", "Bicicleta"],
            "is_total": [False, False],
            "zone": ["interurban", "urban"],
            "role": ["driver", "driver"],
            "metric": ["deaths_30d", "deaths_30d"],
            "value": [50.0, 29.0],
        }
    )
    explained = validate.check_series_road_users(users, victims)
    assert len(explained) == 1 and not explained[0].passed  # gap 5, cyclists left out 4
    users.loc[users.vehicle_type == "TOTAL", "value"] = 679.0
    assert validate.check_series_road_users(users, victims)[0].passed
    # A bicycle column above TABLA 2.2's 79 cyclists leaves none out, although the totals agree.
    users.loc[users.vehicle_type == "Bicicletas", "value"] = 81.0
    assert not validate.check_series_road_users(users, victims)[0].passed


def test_km_releases_repeat_the_earlier_table_6(results: pd.DataFrame) -> None:
    rows = results[results.check == "km_table_6_release"]
    assert sorted(rows.year.unique()) == [2022, 2023, 2024]
    assert len(rows) == 3 * 8 and rows.passed.all()


def test_km_table_5_repeats_each_releases_own_vehicle_km(results: pd.DataFrame) -> None:
    # Every release the study holds is checked in its own year: in total, and by category where
    # it has table 5's (the detail sheets of 2024 and 2025) or shares one (five 2022 types).
    rows = results[results.check == "km_table_5_release"]
    assert rows.passed.all()
    totals = rows[rows.unit.str.startswith("total:")]
    assert sorted(totals.year) == [2022, 2024, 2025]
    by_year = rows[~rows.unit.str.startswith("total:")].groupby("year").size()
    assert by_year.to_dict() == {2022: 5, 2024: 8, 2025: 8}
    assert set(rows.unit.str.split(":").str[1]) == {
        "2022 release against 2025",
        "2024 release against 2025",
        "2025 release against 2025",
    }
    # In tens of millions of km: 2022's total, 406.449 bn in table 5 and 406.4494 bn in the 2022
    # release; 2025's cars, 28,914.4 against 289,143,794,419 km in the detail sheet.
    total_2022 = totals.set_index("year").loc[2022]
    assert total_2022.actual == pytest.approx(40_644.9)
    assert total_2022.expected == pytest.approx(40_644.939, abs=1e-3)
    cars = rows.set_index("unit").loc["car:2025 release against 2025"]
    assert cars.actual == pytest.approx(28_914.4)
    assert cars.expected == pytest.approx(28_914.3794419)


def test_km_table_5_fails_a_revised_category_or_a_missing_year() -> None:
    vehicle_km = io_exposure.read_exposure("km_vehiculos_km")
    detail = io_exposure.read_exposure("km_medios_tipo")
    first = io_exposure.read_exposure("km_medios_2022")
    assert all(r.passed for r in validate.check_km_table_5(vehicle_km, detail, first))
    # A category revised by more than table 5's rounding fails, and so does its year's total.
    cars_2024 = (vehicle_km.year == 2024) & (vehicle_km.vehicle_group == "car")
    revised = vehicle_km.assign(
        vehicle_km=vehicle_km.vehicle_km.where(~cars_2024, vehicle_km.vehicle_km + 0.5e7)
    )
    failed = {r.unit for r in validate.check_km_table_5(revised, detail, first) if not r.passed}
    assert failed == {"car:2024 release against 2025", "total:2024 release against 2025"}
    # A year the study holds a release for but table 5 lacks fails.
    missing = vehicle_km[vehicle_km.year != 2024]
    failed = [r.unit for r in validate.check_km_table_5(missing, detail, first) if not r.passed]
    assert failed == ["total:2024 release against 2025"]


def test_the_consistency_checks_are_named_apart_from_the_reconciliations(
    results: pd.DataFrame,
) -> None:
    # The checks of DGT's files against one another are counted apart from the reconciliations
    # with its published totals; the bicycle note's words find the years the series falls short.
    families = set(results.check)
    assert set(validate.CONSISTENCY_CHECKS) <= families
    assert families - set(validate.CONSISTENCY_CHECKS)
    users = results[results.check == "series_road_users"]
    noted = users.note.fillna("").str.contains(validate.LEFT_OUT_NOTE)
    assert sorted(set(users.year[noted])) == sorted(set(users.year[users.expected != users.actual]))


# ------------------------------------------------------------------ tolerances


def _failed(checks: list[validate.Result]) -> set[str]:
    return {result.unit for result in checks if not result.passed}


def test_only_three_checks_of_published_totals_let_the_figures_differ(
    results: pd.DataFrame,
) -> None:
    """The pages say what is exact and what passes within a tolerance: every other check of a
    published total or code has equal figures, and none of the three goes near its tolerance."""
    assert set(validate.TOLERANCE_CHECKS) | set(validate.DRIVER_TABLE_CHECKS) <= FAMILIES
    assert set(validate.CRASH_TOTAL_CHECKS) <= FAMILIES
    assert not set(validate.CRASH_TOTAL_CHECKS) & {
        *validate.TOLERANCE_CHECKS,
        *validate.DRIVER_TABLE_CHECKS,
        *validate.CONSISTENCY_CHECKS,
    }
    apart = validate.unequal_checks(results)
    assert set(apart.check) == set(validate.TOLERANCE_CHECKS)
    assert not set(apart.check) & set(validate.CONSISTENCY_CHECKS)
    furthest = apart.groupby("check").relative_gap.max()
    assert furthest["census_age"] < validate.CENSUS_AGE_TOLERANCE
    assert furthest["table_6_1_drivers"] < validate.INFRACTION_TABLE_TOLERANCE
    assert furthest["table_2_3_vehicles"] < validate.VEHICLE_TABLE_TOLERANCE
    assert (apart.gap == apart.actual - apart.expected).all() and (apart.gap != 0).all()
    # The records and table 6.1 fall short of the table they are compared with, never above it.
    short = apart[apart.check != "census_age"]
    assert (short.gap < 0).all()
    # Each of their rows says how far apart the figures are and how far they may be.
    assert apart.note.str.startswith("difference ").all()
    assert apart.note.str.contains("tolerance ").all()


def test_the_2025_census_must_equal_its_published_table() -> None:
    census = io_exposure.read_exposure("censo_conductores")
    table = io_exposure.read_exposure("censo_provincias_2025")
    assert not _failed(validate.check_census(census, table))
    # One driver more in one province is not the published census.
    row = census.index[(census.census_year == 2025) & (census.province_code == "28")][0]
    census.loc[row, "n_drivers"] += 1
    assert _failed(validate.check_census(census, table)) == {"drivers:total", "drivers:madrid"}


def test_the_census_by_age_is_checked_in_every_year_that_both_sources_cover(
    results: pd.DataFrame,
) -> None:
    """The published tables and the text files give the drivers by age of 2023 and of 2025 both;
    a year that one of them lacks stops the checks instead of leaving its rows out."""
    checked = results[results.check == "census_age"]
    assert checked.groupby("year").size().to_dict() == {2023: 15, 2025: 15}
    tables, text = validate.census_age_tables(), io_exposure.read_exposure("censo_edad")
    assert set(tables.census_year) & set(text.census_year) == {*validate.CENSUS_AGE_CHECK_YEARS}
    with pytest.raises(ValueError, match="the 2025 driver census by age lacks"):
        validate.check_census_age(tables[tables.census_year != 2025], text)


@pytest.mark.parametrize("year", validate.CENSUS_AGE_CHECK_YEARS)
def test_the_census_by_age_must_hold_the_same_drivers_in_nearly_the_same_bands(year: int) -> None:
    tables = validate.census_age_tables()
    tables = tables[tables.census_year.isin(validate.CENSUS_AGE_CHECK_YEARS)]
    text = io_exposure.read_exposure("censo_edad")
    assert not _failed(validate.check_census_age(tables, text))
    census = text[text.census_year == year]
    (older,) = census.n_drivers[census.band == "75+"].nlargest(1).index
    # Moving 2% of a band's drivers to the next one fails both bands.
    moved = text.copy()
    band = census[census.band == "70-74"].n_drivers
    shift = int(0.02 * band.sum())
    (younger,) = band.nlargest(1).index
    assert moved.loc[younger, "n_drivers"] > shift
    moved.loc[younger, "n_drivers"] -= shift
    moved.loc[older, "n_drivers"] += shift
    failed = _failed(validate.check_census_age(tables, moved))
    assert failed == {"drivers:70-74", "drivers:75+"}
    # A driver too many in all, and no band can be said to hold the same drivers.
    more = text.copy()
    more.loc[older, "n_drivers"] += 1
    checks = [r for r in validate.check_census_age(tables, more) if r.year == year]
    assert not any(result.passed for result in checks)
    assert all(result.note.endswith("and they differ by +1") for result in checks)


def test_table_6_1_may_fall_short_of_4_2_mostly_in_vehicles_of_unknown_type() -> None:
    from dgt_stats import io_tables

    infractions = io_tables.read_table("tables_driver_infractions")
    involved = io_tables.read_table("tables_drivers_involved")
    assert not _failed(validate.check_driver_infractions(infractions, involved))
    urban = (infractions.year == 2023) & (infractions.zone == "urban")
    totals = urban & (infractions["item"] == "total")
    all_drivers = totals & (infractions.vehicle_group == "total")
    total = float(infractions[all_drivers].value.iloc[0])

    def failed(change: float) -> dict[str, str]:
        fewer = infractions.assign(value=infractions.value.mask(all_drivers, total + change))
        checks = validate.check_driver_infractions(fewer, involved)
        return {f"{r.year} {r.unit}": r.note for r in checks if not r.passed}

    # The published table is 851 drivers short, 0.8%. Another 0.4% keeps the whole within 1.5%, but
    # none of it is in vehicles of unknown type, so the known types are more than 0.5% apart.
    (note,) = failed(-0.004 * total).values()
    assert set(failed(-0.004 * total)) == {"2023 urban:table_4_2"}
    assert note.startswith("difference -1284, ") and "of it in vehicles of unknown type" in note
    # A table more than 1.5% short fails whatever the vehicles of the missing drivers.
    unknown = totals & (infractions.vehicle_group == "unknown")
    typed_as_unknown = infractions.assign(
        value=infractions.value.mask(all_drivers | unknown, infractions.value - 0.01 * total)
    )
    checks = validate.check_driver_infractions(typed_as_unknown, involved)
    assert {f"{r.year} {r.unit}" for r in checks if not r.passed} == {"2023 urban:table_4_2"}


def test_table_5_and_table_6_give_a_2023_fleet_between_those_of_2022_and_2024() -> None:
    """No check covers table 5's 2023, whose own release the study does not hold: the vehicle-km
    of 2023 rest on the 2025 release alone. The fleet they imply with table 6's mean kilometres
    lies between those of the years beside it for every type, which is plausible, not a check."""
    vehicle_km = io_exposure.read_exposure("km_vehiculos_km")
    means = io_exposure.read_exposure("km_medios_serie")
    keys = ["vehicle_group", "year"]
    latest = means[means.release == means.release.max()]
    fleet = (vehicle_km.set_index(keys).vehicle_km / latest.set_index(keys).mean_km).unstack()
    assert len(fleet) == 8 and fleet[[2022, 2023, 2024]].notna().all().all()
    between = fleet[[2022, 2024]]
    assert (fleet[2023] > between.min(axis=1)).all() and (fleet[2023] < between.max(axis=1)).all()
