import pandas as pd
import pytest

from dgt_stats import io_microdata, validate
from dgt_stats.paths import MICRODATA_YEARS, TABLE_YEARS

pytestmark = pytest.mark.skipif(
    not io_microdata.all_years_path().exists(),
    reason="run `python scripts/ingest.py all` first",
)


@pytest.fixture(scope="module")
def results() -> pd.DataFrame:
    return validate.run_checks()


FAMILIES = {
    "census_2025",
    "census_age_2023",
    "code_domain",
    "driver_deaths",
    "island_code",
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
    TABLA 2.2 counts beyond it (the code-43 gap), and every earlier year adds up."""
    rows = results[results.check == "series_road_users"]
    gap = rows[rows.expected != rows.actual]
    assert sorted(gap.year.unique()) == [2024, 2025]
    assert gap.note.str.contains("leaves out").all() and gap.passed.all()
    deaths = rows[(rows.unit == "drivers_and_passengers:deaths_30d:all")].set_index("year")
    assert deaths.loc[2025, "expected"] - deaths.loc[2025, "actual"] == 4
    assert deaths.loc[2024, "expected"] - deaths.loc[2024, "actual"] == 5
    assert (rows[rows.year < 2024].expected == rows[rows.year < 2024].actual).all()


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


def test_km_releases_repeat_the_earlier_table_6(results: pd.DataFrame) -> None:
    rows = results[results.check == "km_table_6_release"]
    assert sorted(rows.year.unique()) == [2022, 2023, 2024]
    assert len(rows) == 3 * 8 and rows.passed.all()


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
