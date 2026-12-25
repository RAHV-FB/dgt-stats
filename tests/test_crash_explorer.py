"""The crash explorer's table (``explore_dgt_crashes.csv``) and the data file the page reads.

The table must reconcile exactly with DGT's published yearly totals, its road-user deaths must
add up to its deaths, it must hold no empty cell, the deaths of the records with placeholders for a
crash's circumstances must be the ones no fatal crash holds, and the JSON the page loads must decode
back to the table row for row. Its road types follow the documented grouping, and the moves between
road types it names (``dgt_audit_road_breaks.csv``) are found by a rule that a change in crashes does
not trigger. The changes it names in the towns the records cover are those of the table that counts
their crashes (``dgt_audit_town_coverage.csv``). It reads the Catalan overturn code as a fall, as the
association analysis does, and
the records it names as coding the crash type their own way, with their years and what they do in
them, are those the checks on the DGT microdata audit's place and city tables find
(``dgt_coding.crash_type_codings`` and ``dgt_coding.city_checks``).
"""

from __future__ import annotations

import re

import pandas as pd
import pytest
from scipy import stats

from dgt_stats import crash_cells, derive, dgt_coding, dgt_places, features, labels, regions
from dgt_stats.paths import DGT_PROCESSED_CRASHES, PROJECT_ROOT, TABLES_DIR

TABLE = TABLES_DIR / f"{crash_cells.NAME}.csv"
BREAKS = TABLES_DIR / "dgt_audit_road_breaks.csv"
PLACES = TABLES_DIR / "dgt_audit_place_coding.csv"
FALLS = TABLES_DIR / "dgt_audit_fall_coding.csv"
CITY = TABLES_DIR / "dgt_audit_city_coding.csv"
TOWNS = TABLES_DIR / "dgt_audit_town_coverage.csv"
needs_table = pytest.mark.skipif(
    not TABLE.exists(), reason="run `python scripts/analyse.py tables` first"
)
needs_breaks = pytest.mark.skipif(
    not BREAKS.exists(), reason="run `python scripts/microdata.py analyse` first"
)
needs_places = pytest.mark.skipif(
    not (PLACES.exists() and FALLS.exists()),
    reason="run `python scripts/microdata.py analyse` first",
)
needs_city = pytest.mark.skipif(
    not CITY.exists(), reason="run `python scripts/microdata.py analyse` first"
)


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return pd.read_csv(TABLE)


def test_every_province_belongs_to_one_community() -> None:
    assert sorted(regions.COMMUNITY_BY_PROVINCE) == list(range(1, 53))
    assert len(regions.COMMUNITIES) == 19
    every = [code for codes in regions.COMMUNITIES.values() for code in codes]
    assert len(every) == len(set(every)) == 52
    # The four Catalan provinces as the rest of the analysis names them.
    assert {str(code) for code in regions.COMMUNITIES["Catalonia"]} == set(
        features.CATALAN_PROVINCES
    )
    assert regions.COMMUNITY_BY_PROVINCE[28] == "Madrid"
    assert regions.COMMUNITY_BY_PROVINCE[48] == "Basque Country"
    out = regions.community(pd.Series([8, 41, 52], dtype="Int16"))
    assert list(out) == ["Catalonia", "Andalusia", "Melilla"]
    with pytest.raises(ValueError, match="53"):
        regions.community(pd.Series([1, 53]))


def test_the_groupings_cover_every_code() -> None:
    assert set(crash_cells.ROAD_TYPES) == set(derive.ROAD_GROUP_BY_TYPE.values())
    # Conventional roads are codes 4 to 6 together, as the source register says, since the
    # Catalan records switch from code 5 to code 6 in 2021; dual carriageways are the autovías.
    groups = derive.ROAD_GROUP_BY_TYPE
    assert {code for code, group in groups.items() if group == "conventional"} == {4, 5, 6}
    assert {code for code, group in groups.items() if group == "dual_carriageway"} == {3}
    register = " ".join((PROJECT_ROOT / "docs" / "data_sources.md").read_text("utf-8").split())
    assert "conventional roads are taken as codes 4 to 6 together" in register
    assert sorted(crash_cells.CRASH_TYPE_BY_CODE) == list(range(1, 21))
    run_off = [
        code for code, name in crash_cells.CRASH_TYPE_BY_CODE.items() if name == "Run-off road"
    ]
    assert run_off == list(range(11, 20))
    # Every other crash type keeps DGT's own label.
    for code, name in crash_cells.CRASH_TYPE_BY_CODE.items():
        if code not in run_off:
            assert name == labels.ENGLISH["TIPO_ACCIDENTE"][str(code)]
    grouped = [c for _, columns in crash_cells.ROAD_USERS.values() for c in columns]
    assert sorted(grouped) == sorted(labels.ROAD_USER_TYPES)


def _crashes(**columns) -> pd.DataFrame:
    base = {
        "ANYO": [2020, 2020, 2020, 2021],
        "COD_PROVINCIA": [8, 17, 28, 28],
        "road_group": ["urban_street", "urban_street", pd.NA, "motorway"],
        "TIPO_ACCIDENTE": pd.array([7, 7, 12, pd.NA], dtype="Int16"),
        "fatal": [True, False, True, False],
        "n_deaths": [2, 0, 1, 0],
    }
    base.update({column: [0, 0, 0, 0] for column in labels.ROAD_USER_TYPES})
    base["TOT_PEAT_MU30DF"] = [2, 0, 0, 0]
    base["TOT_VMP_MU30DF"] = pd.array([pd.NA, pd.NA, 1, 0], dtype="Int16")
    # The fields that find the records with placeholders for a crash's circumstances.
    base.update({column: [1, 1, 1, 1] for column in dgt_coding.PLACEHOLDER_FIELDS})
    base["TOTAL_MU24H"] = [2, 0, 1, 0]
    base["TOTAL_MU30DF"] = [2, 0, 1, 0]
    base.update(columns)
    return pd.DataFrame(base)


def test_cells_add_up_crashes_and_keep_unrecorded_codes() -> None:
    out = crash_cells.crash_cells(_crashes())
    assert list(out.columns) == [*crash_cells.DIMENSIONS, *crash_cells.COUNTS]
    first = out.iloc[0]
    # Barcelona and Girona fall in one Catalan cell; a missing code counts as not recorded.
    assert tuple(first[list(crash_cells.DIMENSIONS)]) == (
        2020,
        "Catalonia",
        "Urban streets",
        "Pedestrian struck",
    )
    assert (first.injury_crashes, first.fatal_crashes, first.deaths_30d) == (2, 1, 2)
    assert first.deaths_pedestrians == 2
    madrid = out[(out.community == "Madrid") & (out.year == 2020)].iloc[0]
    assert (madrid.road_type, madrid.crash_type) == ("Not recorded", "Run-off road")
    assert madrid.deaths_other == 1
    later = out[out.year == 2021].iloc[0]
    assert (later.road_type, later.crash_type) == ("Motorways", "Not recorded")
    assert len(out) == 3 and out.injury_crashes.sum() == 4


def test_a_record_with_placeholders_counts_its_death_and_no_crash() -> None:
    # Girona's record holds a death after the first day and placeholders for the crash's
    # circumstances: its death counts in the Catalan cell, and it counts as no crash.
    placeholder = {
        "fatal": [True, True, True, False],
        "n_deaths": [2, 1, 1, 0],
        "TOTAL_MU24H": [2, 0, 1, 0],
        "TOTAL_MU30DF": [2, 1, 1, 0],
        "TOT_PEAT_MU30DF": [2, 1, 0, 0],
        **{column: [1, 999, 1, 1] for column in dgt_coding.PLACEHOLDER_FIELDS},
    }
    out = crash_cells.crash_cells(_crashes(**placeholder))
    first = out.iloc[0]
    assert (first.community, first.injury_crashes, first.fatal_crashes) == ("Catalonia", 1, 1)
    assert (first.deaths_30d, first.deaths_pedestrians) == (3, 3)
    # Its death is also given on its own, and no other record's is.
    assert first.placeholder_deaths == 1 and out.placeholder_deaths.sum() == 1
    assert crash_cells.crash_cells(_crashes()).placeholder_deaths.sum() == 0
    # A cell that held only such records would have deaths and no crash, and stops the build.
    alone = _crashes(**placeholder).iloc[[1, 2, 3]]
    with pytest.raises(ValueError, match="placeholders"):
        crash_cells.crash_cells(alone)


def test_cells_refuse_a_code_with_no_group_and_deaths_that_do_not_add_up() -> None:
    with pytest.raises(ValueError, match="TIPO_ACCIDENTE"):
        crash_cells.crash_cells(_crashes(TIPO_ACCIDENTE=pd.array([7, 7, 12, 99], dtype="Int16")))
    with pytest.raises(ValueError, match="add up"):
        crash_cells.crash_cells(_crashes(n_deaths=[2, 0, 1, 1]))


@needs_table
def test_the_table_has_one_row_per_non_empty_cell(table: pd.DataFrame) -> None:
    assert list(table.columns) == [*crash_cells.DIMENSIONS, *crash_cells.COUNTS]
    assert not table.duplicated(list(crash_cells.DIMENSIONS)).any()
    assert (table.injury_crashes >= 1).all()
    assert (table[list(crash_cells.COUNTS)] >= 0).all().all()
    assert (table.fatal_crashes <= table.injury_crashes).all()
    # A fatal crash had at least one death, and the deaths of a cell that belong to no fatal crash
    # are those of its records with placeholders for a crash's circumstances.
    in_fatal = table.deaths_30d - table.placeholder_deaths
    assert (in_fatal >= table.fatal_crashes).all()
    assert ((in_fatal > 0) == (table.fatal_crashes > 0)).all()
    assert table.year.min() == 2016
    assert list(table.year.drop_duplicates()) == list(range(2016, table.year.max() + 1))
    assert set(table.community) == set(regions.COMMUNITIES)
    assert set(table.road_type) <= {*crash_cells.ROAD_TYPES.values(), crash_cells.NOT_RECORDED}
    assert set(table.crash_type) <= {*crash_cells.CRASH_TYPES, crash_cells.NOT_RECORDED}


@needs_table
def test_the_table_reconciles_with_the_published_yearly_totals(table: pd.DataFrame) -> None:
    # Its deaths are DGT's; its crashes are DGT's less the records with placeholders for a
    # crash's circumstances, which DGT counts as crashes (14 in 2025, none before).
    published = pd.read_csv(TABLES_DIR / "risk_annual_panel.csv").set_index("year")
    recodings = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").set_index("year")
    held = recodings.placeholder_records
    assert held[held > 0].to_dict() == {2025: 14}
    # Each of those records holds one death, all in Catalonia, which the table also gives apart.
    placeholders = table[table.placeholder_deaths > 0]
    assert set(placeholders.community) == {"Catalonia"} and set(placeholders.year) == {2025}
    assert placeholders.placeholder_deaths.sum() == recodings.loc[2025, "placeholder_deaths"] == 14
    yearly = table.groupby("year")[["injury_crashes", "deaths_30d"]].sum()
    assert set(yearly.index) <= set(published.index)
    for year, row in yearly.iterrows():
        assert row.injury_crashes == published.loc[year, "crashes"] - held.get(year, 0), year
        assert row.deaths_30d == published.loc[year, "deaths_30d"], year


@needs_table
def test_road_user_deaths_add_up_to_the_deaths(table: pd.DataFrame) -> None:
    by_user = table[list(crash_cells.ROAD_USERS)].sum(axis=1)
    assert (by_user == table.deaths_30d).all()


@needs_table
@pytest.mark.skipif(not DGT_PROCESSED_CRASHES.exists(), reason="no processed DGT records")
def test_the_committed_table_is_what_the_records_give(table: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(crash_cells.crash_cells(), table, check_dtype=False)


@needs_table
def test_the_data_file_decodes_back_to_the_table(table: pd.DataFrame) -> None:
    from dgt_stats.site import tool_crashes

    payload = tool_crashes.data_files()[tool_crashes.DATA_FILE]
    lists = [payload["years"], payload["regions"], payload["roads"], payload["types"]]
    assert payload["regions"] == [c for c in regions.COMMUNITIES if c in set(table.community)]
    assert payload["users"] == [label for label, _ in crash_cells.ROAD_USERS.values()]
    decoded = pd.DataFrame(
        [[lists[i][row[i]] for i in range(4)] + row[4:] for row in payload["rows"]],
        columns=[*crash_cells.DIMENSIONS, *crash_cells.COUNTS],
    )
    pd.testing.assert_frame_equal(decoded, table, check_dtype=False)
    assert all(row[4] > 0 for row in payload["rows"])
    assert payload["z"] == pytest.approx(stats.norm.ppf(0.975), abs=1e-15)
    assert payload["minSupport"] == tool_crashes.MIN_SUPPORT
    # The crash-type menu has a name for each type, in the same order: the type's own, but for the
    # ones too wide for the closed list, which get a shorter one that no other type has.
    menu = dict(zip(payload["types"], payload["typeMenu"], strict=True))
    assert {name: shown for name, shown in menu.items() if shown != name} == tool_crashes.MENU_NAMES
    assert len(set(menu.values())) == len(menu)
    assert all(shown.lower() in name.lower() for name, shown in tool_crashes.MENU_NAMES.items())


@needs_table
@needs_breaks
def test_the_data_file_names_every_move_between_road_types(table: pd.DataFrame) -> None:
    from dgt_stats.site import tool_crashes

    payload = tool_crashes.data_files()[tool_crashes.DATA_FILE]
    moves = pd.read_csv(BREAKS)
    # One entry per region and year of the table, naming the road types that moved.
    named = [(payload["regions"][b["region"]], b["year"]) for b in payload["breaks"]]
    assert sorted(named) == sorted(set(zip(moves.community, moves.year)))
    for entry in payload["breaks"]:
        community = payload["regions"][entry["region"]]
        rows = moves[(moves.community == community) & (moves.year == entry["year"])]
        groups = {*rows.road_group, *rows.partner}
        assert [payload["roads"][road] for road in entry["roads"]] == [
            label for key, label in crash_cells.ROAD_TYPES.items() if key in groups
        ]
        assert entry["name"] == regions.possessive(community)
        # A road type is named as holding none only where the table has no crash on it that
        # year and some the year before.
        for road in entry["none"]:
            cells = table[
                (table.community == community) & (table.road_type == payload["roads"][road])
            ]
            assert cells[cells.year == entry["year"]].empty
            assert not cells[cells.year == entry["year"] - 1].empty
    # Among them, the regions outside Catalonia, both years of Madrid's motorways, and the Catalan
    # urban streets of the year that records none.
    assert {("Basque Country", 2017), ("Murcia", 2017), ("Valencian Community", 2022)} <= set(named)
    assert [
        b["year"]
        for b in payload["breaks"]
        if payload["regions"][b["region"]] == "Madrid"
        and payload["roads"].index("Motorways") in b["roads"]
    ] == [2024, 2025]
    nones = [
        (payload["regions"][b["region"]], payload["roads"][road])
        for b in payload["breaks"]
        for road in b["none"]
    ]
    assert nones == [("Balearic Islands", "Dual carriageways"), ("Catalonia", "Urban streets")]
    # And for how long: the Balearic records code no crash as on a dual carriageway from the year of
    # their move to the last, the Catalan ones only one year without a crash on an urban street.
    last = int(table.year.max())
    empty = {payload["regions"][b["region"]]: b["empty"] for b in payload["breaks"] if b["none"]}
    assert empty == {"Balearic Islands": list(range(2022, last + 1)), "Catalonia": [2024]}
    assert all(b["empty"] == [] for b in payload["breaks"] if not b["none"])
    (islands,) = (
        b for b in payload["breaks"] if payload["regions"][b["region"]] == "Balearic Islands"
    )
    assert [payload["roads"][road] for road in islands["roads"]] == [
        "Dual carriageways",
        "Motorways",
    ]


@needs_table
@pytest.mark.skipif(not TOWNS.exists(), reason="run `python scripts/microdata.py analyse` first")
def test_the_data_file_names_every_change_in_the_towns_covered() -> None:
    from dgt_stats.site import tool_crashes

    payload = tool_crashes.data_files()[tool_crashes.DATA_FILE]
    assert payload["roads"][payload["streets"]] == "Urban streets"
    moves = dgt_places.region_moves(pd.read_csv(TOWNS))
    assert [(payload["regions"][move["region"]], move["year"]) for move in payload["towns"]] == [
        (move.community, move.year) for move in moves.itertuples()
    ]
    by_place = {(payload["regions"][m["region"]], m["year"]): m for m in payload["towns"]}
    # A town that enters the records, and one that leaves them: the region's crashes in towns
    # rise and fall through it, against those of the year before.
    islands = by_place["Canary Islands", 2019]
    assert islands["name"] == "the Canary Islands'"
    assert islands["text"] == (
        "through Las Palmas de Gran Canaria, crashes in towns rise by 800 in 2019, 53% of those of "
        "2018"
    )
    assert by_place["Castile and León", 2020]["text"] == (
        "through Burgos, crashes in towns fall by 190 in 2020, 12% of those of 2019"
    )
    assert by_place["Valencian Community", 2022]["text"].startswith(
        "through Elche, Gandia and Alicante, crashes in towns rise by 918 in 2022, "
    )


def _records(counts: dict[tuple, int]) -> pd.DataFrame:
    """Crash records with ``n`` rows for each (year, province, zone code, road code) and, where the
    key has a fifth part, on the road it names; the others are on no named road."""
    keys = [(*key, "No inventariada")[:5] for key in counts]
    rows = [key for key, n in zip(keys, counts.values()) for _ in range(n)]
    columns = ["ANYO", "COD_PROVINCIA", "ZONA_AGRUPADA", "TIPO_VIA", "CARRETERA"]
    return pd.DataFrame(rows, columns=columns)


def test_a_move_between_road_groups_is_flagged_and_a_change_in_crashes_is_not() -> None:
    counts = {
        # Madrid, interurban: 400 crashes move from conventional roads (6) to "other" (14) in
        # 2021 while the zone's total stays put. The 2020 fall in every group is no move.
        (2019, 28, 1, 6): 1_600, (2019, 28, 1, 14): 800,
        (2020, 28, 1, 6): 1_000, (2020, 28, 1, 14): 500,
        (2021, 28, 1, 6): 600, (2021, 28, 1, 14): 900,
        # Murcia, urban: the crashes on streets (9) double and those on other roads hold, so the
        # latter's share of the zone halves without a move.
        (2020, 30, 2, 9): 2_000, (2020, 30, 2, 14): 400,
        (2021, 30, 2, 9): 5_000, (2021, 30, 2, 14): 400,
        # Andalusia, interurban: codes 5 and 6 trade crashes, inside one group.
        (2020, 41, 1, 5): 1_000, (2020, 41, 1, 6): 1_000,
        (2021, 41, 1, 5): 100, (2021, 41, 1, 6): 1_900,
    }  # fmt: skip
    out = dgt_coding.road_group_breaks(_records(counts))
    assert list(out.columns) == [
        "community", "zone", "year", "road_group", "before", "after", "partner",
        "partner_before", "partner_after", "zone_before", "zone_after", "roads",
    ]  # fmt: skip
    assert out[["community", "zone", "year", "road_group", "partner"]].values.tolist() == [
        ["Madrid", "interurban", 2021, "conventional", "other"],
        ["Madrid", "interurban", 2021, "other", "conventional"],
    ]
    row = out.iloc[0]
    assert (row.before, row.after, row.zone_before, row.zone_after) == (1_000, 600, 1_500, 1_500)
    assert (out.roads == "").all()


def test_a_move_is_flagged_in_a_year_when_the_zone_changes_more() -> None:
    # 300 crashes coded "other" (14), of which there were none, in a year when the zone's total
    # falls by 1,000: the group's share of the zone shows the move that its total would hide. The
    # dual carriageways (3), half as many as the year before, lose a third of their share: too
    # little to tell from the fall in crashes.
    counts = {
        (2019, 8, 1, 6): 3_000, (2019, 8, 1, 3): 1_000,
        (2020, 8, 1, 6): 2_200, (2020, 8, 1, 3): 500, (2020, 8, 1, 14): 300,
    }  # fmt: skip
    out = dgt_coding.road_group_breaks(_records(counts))
    assert out[["year", "road_group", "before", "after", "partner"]].values.tolist() == [
        [2020, "other", 0, 300, "conventional"]
    ]


def test_a_change_that_is_small_or_opposite_in_the_count_or_the_share_is_no_move() -> None:
    """The crashes coded "other" (14) in four regions, each under one limit of the rule alone."""
    counts = {
        # Madrid: 160 crashes fewer, a third of the group's, while its share falls by two thirds.
        (2020, 28, 1, 14): 500, (2020, 28, 1, 6): 2_000,
        (2021, 28, 1, 14): 340, (2021, 28, 1, 6): 4_660,
        # Murcia: half as many, but 100 crashes, while its share falls by 300 crashes' worth.
        (2020, 30, 1, 14): 200, (2020, 30, 1, 6): 1_800,
        (2021, 30, 1, 14): 100, (2021, 30, 1, 6): 3_900,
        # Andalusia: 240 crashes fewer, 90 of them beyond the fall in the zone's crashes.
        (2020, 41, 1, 14): 300, (2020, 41, 1, 6): 1_700,
        (2021, 41, 1, 14): 60, (2021, 41, 1, 6): 940,
        # Asturias: 150 crashes more, while the group's share falls by 250 crashes' worth.
        (2020, 33, 1, 14): 200, (2020, 33, 1, 6): 800,
        (2021, 33, 1, 14): 350, (2021, 33, 1, 6): 2_650,
    }  # fmt: skip
    assert dgt_coding.road_group_breaks(_records(counts)).empty


def test_a_group_emptied_or_filled_is_a_move_at_fewer_crashes() -> None:
    """No road type loses or gains every crash at the turn of a year, so 50 crashes are enough
    where the group has none in one of the two years, and the road recoded names the partner, not
    the conventional roads, whose crashes rise by more. With one crash left it is no move, nor
    with fewer than 50 to lose."""

    def counts(before: int, after: int) -> dict[tuple, int]:
        return {
            (2021, 7, 1, 3, "Ma-20"): before, (2021, 7, 1, 2, "Ma-20"): 1,
            (2021, 7, 1, 6): 800, (2021, 7, 1, 2): 100,
            (2022, 7, 1, 3, "Ma-20"): after, (2022, 7, 1, 2, "Ma-20"): 35,
            (2022, 7, 1, 6): 900, (2022, 7, 1, 2): 120,
        }  # fmt: skip

    (row,) = dgt_coding.road_group_breaks(_records(counts(60, 0))).itertuples()
    assert (row.road_group, row.before, row.after) == ("dual_carriageway", 60, 0)
    assert (row.partner, row.roads) == ("motorway", "MA-20 (60 to 0)")
    assert (row.partner_before, row.partner_after) == (101, 155)
    assert dgt_coding.road_group_breaks(_records(counts(60, 1))).empty
    assert dgt_coding.road_group_breaks(_records(counts(49, 0))).empty


def test_the_partner_of_a_move_is_read_on_the_shares_where_no_count_moves_the_other_way() -> None:
    counts = {
        (2020, 48, 2, 9): 1_800, (2020, 48, 2, 14): 200,
        (2021, 48, 2, 9): 2_000, (2021, 48, 2, 14): 500,
    }  # fmt: skip
    (row,) = dgt_coding.road_group_breaks(_records(counts)).itertuples()
    assert (row.road_group, row.partner) == ("other", "urban_street")
    assert (row.partner_before, row.partner_after) == (1_800, 2_000)


def test_the_roads_recoded_with_a_move_are_named() -> None:
    """A numbered road is named where the records recode it: many of its crashes enter or leave the
    group, and with them a large part of its own. A road that only has fewer crashes is not."""
    counts = {
        # The M-40 and the M-45 go from motorways (2) to autovías (3); the A-6 stays an autovía.
        (2023, 28, 1, 2, "M-40"): 240, (2023, 28, 1, 2, "M-45"): 80, (2023, 28, 1, 2, "M-50"): 200,
        (2023, 28, 1, 3, "A-6"): 900, (2023, 28, 1, 3, "M-40"): 5,
        (2024, 28, 1, 2, "M-40"): 4, (2024, 28, 1, 2, "M-50"): 130,
        (2024, 28, 1, 3, "M-40"): 230, (2024, 28, 1, 3, "M-45"): 80, (2024, 28, 1, 3, "A-6"): 910,
    }  # fmt: skip
    (row,) = [
        row
        for _, row in dgt_coding.road_group_breaks(_records(counts)).iterrows()
        if row.road_group == "motorway"
    ]
    assert row.roads == "M-40 (240 to 4); M-45 (80 to 0)"
    assert dgt_coding.recoded_roads(row) == [("M-40", 240, 4), ("M-45", 80, 0)]
    assert dgt_coding.recoded_roads(row.replace(row.roads, float("nan"))) == []


@pytest.mark.skipif(not DGT_PROCESSED_CRASHES.exists(), reason="no processed DGT records")
def test_the_rule_finds_the_years_the_study_names() -> None:
    """The rule reads every region, zone and year. Among what it finds are the Catalan records'
    interurban moves of 2020 and 2021, years in which the zone's total changes by more than the
    move, and the two years between which Madrid's records recode two of its ring roads."""
    out = dgt_coding.road_group_breaks()
    found = {
        (community, zone, road_group): sorted(part.year)
        for (community, zone, road_group), part in out.groupby(["community", "zone", "road_group"])
    }
    assert found == {
        ("Balearic Islands", "interurban", "dual_carriageway"): [2022],
        ("Basque Country", "interurban", "conventional"): [2017],
        ("Basque Country", "interurban", "other"): [2017, 2021],
        ("Basque Country", "urban", "other"): [2021, 2024],
        ("Catalonia", "interurban", "other"): [2020, 2021, 2023, 2024, 2025],
        ("Catalonia", "urban", "conventional"): [2023],
        ("Catalonia", "urban", "other"): [2023, 2024, 2025],
        ("Catalonia", "urban", "urban_street"): [2024, 2025],
        ("Madrid", "interurban", "motorway"): [2024, 2025],
        ("Madrid", "urban", "dual_carriageway"): [2019],
        ("Murcia", "urban", "other"): [2017],
        ("Valencian Community", "urban", "other"): [2022],
    }
    rows = out.set_index(["community", "zone", "road_group", "year"]).sort_index()
    madrid = rows.loc[("Madrid", "interurban", "motorway")]
    assert madrid[["before", "after"]].values.tolist() == [[596, 311], [311, 535]]
    assert [dgt_coding.recoded_roads(row) for _, row in madrid.iterrows()] == [
        [("M-40", 237, 4), ("M-45", 77, 0)],
        [("M-40", 4, 191), ("M-45", 0, 79)],
    ]
    jump = rows.loc[("Catalonia", "interurban", "other", 2020)]
    assert (jump.before, jump.after) == (0, 232)
    assert jump.zone_before - jump.zone_after > 10 * jump.after


@needs_breaks
@pytest.mark.skipif(not DGT_PROCESSED_CRASHES.exists(), reason="no processed DGT records")
def test_the_committed_moves_are_what_the_records_give() -> None:
    pd.testing.assert_frame_equal(
        dgt_coding.road_group_breaks(),
        pd.read_csv(BREAKS, keep_default_na=False),
        check_dtype=False,
    )


@needs_table
def test_the_page_says_what_the_conventional_road_codes_are_and_names_its_rates_by_their_base() -> (
    None
):
    from dgt_stats.site import tool_crashes

    page = tool_crashes.page_crash_explorer({})
    text = " ".join(re.sub(r"<[^>]+>", "", page).split())
    # DGT's code 4 is a "vía para automóviles", a road for motor vehicles; codes 5 and 6 are the
    # conventional roads with one carriageway and with two.
    assert (
        "conventional roads codes 4–6 (roads for motor vehicles, vías para automóviles, and "
        "conventional roads with one carriageway or two)"
    ) in text
    assert '<span lang="es">vías para automóviles</span>' in page
    # Both rates are per 100 injury crashes, never per person, vehicle or kilometre.
    rates = {
        key: label for key, label in tool_crashes.OUTCOMES if key in ("fatal_share", "deaths_rate")
    }
    assert rates == {
        "fatal_share": "Fatal per 100 injury crashes",
        "deaths_rate": "Deaths per 100 injury crashes",
    }
    assert "Shares are among recorded injury crashes" in text


@needs_table
def test_the_page_gives_dgt_s_definition_of_an_injury_and_the_long_run_page_s_denominators() -> (
    None
):
    from dgt_stats.site import tool_crashes

    page = tool_crashes.page_crash_explorer({})
    text = " ".join(re.sub(r"<[^>]+>", "", page).split())
    # Not everyone hurt counts: DGT's definition, in the words of the definitions it links to.
    rule = (
        "counts an injured person who was not in hospital for more than 24 hours only if the "
        "health services attended them"
    )
    assert (
        "from the crash records of DGT, Spain's traffic authority: crashes in which at least one "
        "person was killed or injured. DGT's definition "
        f"{rule} (definitions). A fatal crash is one with at least one death within 30 days."
    ) in text
    site = PROJECT_ROOT / "site"
    definitions = (site / "data.html").read_text(encoding="utf-8")
    assert rule in " ".join(definitions.split())
    # The long-run trends divide deaths by residents and by road fuel, and on interurban roads by
    # the kilometres measured there; no table of theirs divides them by vehicles.
    assert (
        "the long-run trends set deaths against residents, road fuel sold and, on interurban "
        "roads, the kilometres measured."
    ) in text
    index = pd.read_csv(TABLES_DIR / "risk_index.csv")
    deaths = index[index.outcome == "deaths_30d"]
    assert set(deaths.denominator) == {"count", "residents", "road_fuel"}
    kilometres = pd.read_csv(TABLES_DIR / "longrun_km_panel.csv")
    assert {"deaths_interurban", "vehicle_km"} <= set(kilometres.columns)


@needs_table
def test_the_data_file_names_the_latest_records_changes() -> None:
    from dgt_stats.site import tool_crashes

    payload = tool_crashes.data_files()[tool_crashes.DATA_FILE]
    changes = payload["recodings"]
    assert payload["regions"][payload["catalonia"]] == "Catalonia"
    assert payload["regions"][payload["basque"]] == "Basque Country"
    # The Barcelona rondes' year and the Basque year with far fewer crashes in towns, read from
    # the data page's recodings table.
    recodings = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").set_index("year")
    assert changes["rondes"] == [
        int(y) for y in recodings.index[recodings.rondes_read_interurban > 0]
    ]
    urban = recodings.basque_urban_crashes
    capitals = recodings[[f"basque_urban_{key}" for key in dgt_coding.BASQUE_CAPITALS]].sum(axis=1)
    # The records show part of the fall to be in the recording, for two of the three capitals.
    coverage = pd.read_csv(TOWNS)
    names = [name for _, name in dgt_coding.BASQUE_CAPITALS.values()]
    evidence = dgt_places.recording_evidence(coverage, names, 2025)
    assert len(evidence) == 2 and not any("Bilbao" in clause for clause in evidence)
    falls = [
        {
            "year": int(year),
            "fall": round(-(urban.loc[year] / urban.loc[year - 1] - 1) * 100),
            # The three capitals' towns lose more crashes than the region's towns together.
            "where": "all of it in Vitoria-Gasteiz, Donostia/San Sebastián and Bilbao"
            if capitals.loc[year - 1] - capitals.loc[year] >= urban.loc[year - 1] - urban.loc[year]
            else "",
            "recording": ", and ".join(evidence),
        }
        for year in [fall["year"] for fall in changes["basque"]]
    ]
    assert changes["basque"] == falls and [fall["year"] for fall in falls] == [2025]
    assert falls[0]["where"]
    # The records with placeholders for a crash's circumstances: whose they are and their year.
    held = recodings.placeholder_records
    assert changes["placeholders"] == {
        "name": "Catalonia's",
        "years": [int(year) for year in held.index[held > 0]],
    }


def test_the_catalan_overturn_code_counts_as_a_fall() -> None:
    # Code 9 is an overturn on the carriageway, except in the four Catalan provinces' records,
    # which never use the fall code and give falls code 9: there it counts as a fall.
    out = crash_cells.crash_cells(
        _crashes(
            COD_PROVINCIA=[8, 25, 28, 28],
            TIPO_ACCIDENTE=pd.array([9, 9, 9, 10], dtype="Int16"),
        )
    )
    fall = crash_cells.CRASH_TYPE_BY_CODE[10]
    overturn = crash_cells.CRASH_TYPE_BY_CODE[9]
    assert overturn == "Overturn" and fall.startswith("Fall")
    kinds = out.groupby(["community", "crash_type"]).injury_crashes.sum().to_dict()
    assert kinds == {("Catalonia", fall): 2, ("Madrid", overturn): 1, ("Madrid", fall): 1}


@needs_table
@needs_places
def test_the_table_counts_falls_and_overturns_as_the_audit_codes_them(table: pd.DataFrame) -> None:
    # The Catalan falls are the crashes the Catalan provinces' records code 9 or 10, and no
    # Catalan crash counts as an overturn; elsewhere both are DGT's codes as published.
    places = pd.read_csv(PLACES)
    catalan = places.place.isin(["Barcelona city", "Catalonia outside Barcelona city"])
    fall = crash_cells.CRASH_TYPE_BY_CODE[dgt_coding.FALL_CODE]
    overturn = crash_cells.CRASH_TYPE_BY_CODE[dgt_coding.OVERTURN_CODE]
    years = sorted(set(places.year))

    def explored(rows: pd.DataFrame, kind: str) -> list[int]:
        counts = rows[rows.crash_type == kind].groupby("year").injury_crashes.sum()
        return counts.reindex(years, fill_value=0).astype(int).tolist()

    def audited(rows: pd.DataFrame, *codes: int) -> list[int]:
        counts = rows.groupby("year")[[f"code_{code}" for code in codes]].sum().sum(axis=1)
        return counts.reindex(years).astype(int).tolist()

    in_catalonia = table.community == "Catalonia"
    assert explored(table[in_catalonia], fall) == audited(
        places[catalan], dgt_coding.OVERTURN_CODE, dgt_coding.FALL_CODE
    )
    assert explored(table[in_catalonia], overturn) == [0] * len(years)
    assert explored(table[~in_catalonia], fall) == audited(places[~catalan], dgt_coding.FALL_CODE)
    assert explored(table[~in_catalonia], overturn) == audited(
        places[~catalan], dgt_coding.OVERTURN_CODE
    )
    # Every crash is still counted once: the yearly totals are the audit's records less those
    # with placeholders for a crash's circumstances, which count as no crash.
    held = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").set_index("year").placeholder_records
    records = places.groupby("year").crashes.sum()
    assert table.groupby("year").injury_crashes.sum().tolist() == (
        (records - held.reindex(records.index, fill_value=0)).tolist()
    )


def _share(places: pd.DataFrame, place: str, *codes: int) -> pd.Series:
    """The share of a place's crashes each year with one of ``codes``, from the place table."""
    rows = places[places.place == place].set_index("year")
    return rows[[f"code_{code}" for code in codes]].sum(axis=1) / rows.crashes


@needs_places
def test_the_records_that_code_the_crash_type_their_own_way_follow_the_checks() -> None:
    places, falls = pd.read_csv(PLACES), pd.read_csv(FALLS)
    years = sorted(int(year) for year in places.year.unique())
    first = years[0]
    other_year, overturn_year = dgt_coding.BASQUE_OTHER_YEAR, dgt_coding.BASQUE_OVERTURN_UNTIL
    fall_from = dgt_coding.BASQUE_FALL_FROM
    codings = dgt_coding.crash_type_codings(places, falls)
    # The Catalan provinces' every year. Barcelona city's in the first year, whose records give
    # the falls without a death or a hospital admission within 24 hours the code for other run-offs
    # to the right, and from the year they start moving rear-end collisions to "other crash type".
    # Madrid city's until its own coding ends. The Basque Country's in the first year, in the years
    # between it and the year of "other crash type", in the years their "other crash type" and
    # overturn are far more common than in the rest of Spain's records, and in the years of more
    # falls than any earlier year's.
    assert codings == {
        "catalan_provinces": {"falls_as_overturns": years},
        "barcelona_city": {"falls_by_outcome": [first], "rear_ends_as_other": years[1:]},
        "madrid_city": {
            "few_collisions": [year for year in years if year <= dgt_coding.EARLY_LAST_YEAR]
        },
        "basque_country": {
            "no_falls": [first],
            "obstacles_for_run_offs": [year for year in years if first < year < other_year],
            "other_type": [year for year in years if year <= other_year],
            "overturns": [year for year in years if year <= overturn_year],
            "more_falls": [year for year in years if year >= fall_from],
        },
    }
    assert dgt_coding.crash_type_regimes(places, falls) == {
        "catalan_provinces": years,
        "barcelona_city": years,
        "madrid_city": [year for year in years if year <= dgt_coding.EARLY_LAST_YEAR],
        "basque_country": years,
    }
    city = places[places.place == "Barcelona city"].set_index("year")
    other = city[f"code_{dgt_coding.OTHER_TYPE_CODE}"] / city.crashes
    assert (other.loc[first + 1 :] > dgt_coding.BARCELONA_OTHER_FACTOR * other.loc[first]).all()

    # The Basque Country's "other crash type" and overturn: more than four times the rest of
    # Spain's share in each year until their last, and later less than twice it and less than half
    # their lowest earlier share; their falls, a fifth more from the first year of more falls than
    # in any earlier year; and the obstacle code in the middle years.
    def against_rest(code: int) -> pd.Series:
        return _share(places, "Basque Country", code) / _share(places, "rest of Spain", code)

    other_ratio, overturn_ratio = (
        against_rest(dgt_coding.OTHER_TYPE_CODE),
        against_rest(dgt_coding.OVERTURN_CODE),
    )
    assert (other_ratio.loc[:other_year] > 4).all() and (
        other_ratio.loc[other_year + 1 :] < 2
    ).all()
    assert (overturn_ratio.loc[:overturn_year] > 4).all()
    overturns = _share(places, "Basque Country", dgt_coding.OVERTURN_CODE)
    assert overturns.loc[overturn_year + 1 :].max() < overturns.loc[:overturn_year].min() / 2
    basque_falls = _share(places, "Basque Country", dgt_coding.FALL_CODE)
    assert basque_falls.loc[fall_from:].min() > 1.2 * basque_falls.loc[: fall_from - 1].max()
    obstacle = _share(places, "Basque Country", dgt_coding.OBSTACLE_CODE)
    middle = codings["basque_country"]["obstacles_for_run_offs"]
    assert obstacle.loc[middle].min() > 3 * obstacle.drop(index=middle).max()

    def changed(place: str, year: int, code: int, value: int) -> pd.DataFrame:
        out = places.copy()
        out.loc[(out.place == place) & (out.year == year), f"code_{code}"] = value
        return out

    # A claim that stops holding stops the list: the Basque "other crash type" of its year no
    # longer stands out; the Basque overturns of the last year go down to the rest of Spain's
    # share, or those of the next year up to that year's; the Basque falls of the first year of
    # more falls go back to the year before's.
    basque = places[places.place == "Basque Country"].set_index("year")
    rest_share = _share(places, "rest of Spain", dgt_coding.OVERTURN_CODE)
    for broken in (
        changed(
            "Basque Country",
            other_year,
            dgt_coding.OTHER_TYPE_CODE,
            int(basque.loc[other_year - 1, f"code_{dgt_coding.OTHER_TYPE_CODE}"]),
        ),
        changed(
            "Basque Country",
            other_year,
            dgt_coding.PEDESTRIAN_CODE,
            int(basque.loc[other_year - 1, f"code_{dgt_coding.PEDESTRIAN_CODE}"]),
        ),
        changed(
            "Basque Country",
            overturn_year,
            dgt_coding.OVERTURN_CODE,
            int(rest_share.loc[overturn_year] * basque.loc[overturn_year, "crashes"]),
        ),
        changed(
            "Basque Country",
            overturn_year + 1,
            dgt_coding.OVERTURN_CODE,
            int(basque.loc[overturn_year, f"code_{dgt_coding.OVERTURN_CODE}"]),
        ),
        changed(
            "Basque Country",
            fall_from,
            dgt_coding.FALL_CODE,
            int(basque.loc[fall_from - 1, f"code_{dgt_coding.FALL_CODE}"]),
        ),
    ):
        with pytest.raises(ValueError, match="coding-break claims"):
            dgt_coding.crash_type_codings(broken, falls)

    def back_to_the_first_share(year: int) -> pd.DataFrame:
        out = places.copy()
        row = (out.place == "Barcelona city") & (out.year == year)
        code = f"code_{dgt_coding.OTHER_TYPE_CODE}"
        out.loc[row, code] = int(other.loc[first] * float(out.loc[row, "crashes"].iloc[0]))
        return out

    # Barcelona city's own "other crash type" runs from the first year that has it to the last: a
    # later start is followed, a year in between that falls back is not taken for a regime of its
    # own. The first year stays one of the city's own.
    later = dgt_coding.crash_type_codings(back_to_the_first_share(first + 1), falls)
    assert later["barcelona_city"] == {
        "falls_by_outcome": [first],
        "rear_ends_as_other": [year for year in years if year > first + 1],
    }
    with pytest.raises(ValueError, match="Barcelona city"):
        dgt_coding.crash_type_regimes(back_to_the_first_share(first + 3), falls)


@needs_city
def test_the_city_table_finds_barcelona_city_s_crash_types_by_outcome() -> None:
    city = pd.read_csv(CITY)
    checks = dgt_coding.city_checks(city)
    assert all(checks.values()), [claim for claim, holds in checks.items() if not holds]
    t = city.set_index("year")
    first = int(t.index.min())
    # In the first year the city's crashes coded 9 with a death or a hospital admission within 24
    # hours are the Catalan file's falls in the city, and almost no crash coded 19 has one.
    assert t.loc[first, "severe_code_9"] == t.loc[first, "cat_file_falls"]
    assert t.loc[first, "severe_code_19"] < 0.01 * t.loc[first, "code_19"]
    held = (t.code_9 + t.code_19).loc[first : dgt_coding.BARCELONA_SETTLED]
    assert held.max() < 1.15 * held.min()
    assert dgt_coding.city_other_years(city) == [int(year) for year in t.index if year > first]

    def changed(year: int, **values: int) -> pd.DataFrame:
        out = city.copy()
        for column, value in values.items():
            out.loc[out.year == year, column] = value
        return out

    def failed(table: pd.DataFrame) -> list[str]:
        return [claim for claim, holds in dgt_coding.city_checks(table).items() if not holds]

    # Each claim stops holding when the table stops showing it: a first-year overturn code that
    # most crashes without such an outcome carry; a first-year code 19 that such crashes carry;
    # codes 9 and 19 that no longer hold the same crashes; a falls count off the Catalan file's;
    # and a later year that gives "other crash type" as often to such crashes as to the others.
    later = first + 1
    assert any(
        "most of the city's crashes coded 9" in claim
        for claim in failed(changed(first, code_9=int(t.loc[first, "severe_code_9"]) * 4))
    )
    assert any(
        "almost none of those coded 19" in claim
        for claim in failed(changed(first, severe_code_19=int(t.loc[first, "code_19"]) // 10))
    )
    assert any(
        "codes 9 and 19 together" in claim
        for claim in failed(changed(later, code_9=int(t.loc[later, "code_9"]) * 2))
    )
    assert any(
        "Catalan file's falls" in claim for claim in failed(changed(first, falls_match=False))
    )
    share = t.loc[later, "code_20"] / t.loc[later, "crashes"]
    assert any(
        "'other crash type'" in claim
        for claim in failed(
            changed(later, severe_code_20=int(share * t.loc[later, "severe_crashes"]))
        )
    )


@needs_city
@pytest.mark.skipif(not DGT_PROCESSED_CRASHES.exists(), reason="no processed DGT records")
def test_the_committed_city_table_is_what_the_records_give() -> None:
    pd.testing.assert_frame_equal(
        dgt_coding.city_coding(dgt_coding.read()), pd.read_csv(CITY), check_dtype=False
    )


def _line(entry: dict, first: int, last: int) -> str:
    """The note for one set of records as the page script writes it for one region and the years
    ``first`` to ``last``: a sentence for each part those years include, the first naming the
    records, with the exceptions those years include."""

    def during(item: dict) -> bool:
        return any(first <= year <= last for year in item["years"])

    def clause(item: dict) -> str:
        exceptions = [
            exception["text"] for exception in item.get("exceptions", []) if during(exception)
        ]
        return ", ".join([item["text"], *exceptions]) + item.get("tail", "")

    sentences = []
    for index, part in enumerate(part for part in entry["parts"] if during(part)):
        subject = f"{entry['name']} records" if index == 0 else "they"
        opening = f"{part['lead']} {subject}" if part["lead"] else subject
        sentences.append(f"{opening[0].upper()}{opening[1:]} {clause(part)}")
    return ". ".join(sentences) + " (coding breaks)."


@needs_table
@needs_places
@needs_city
def test_the_data_file_names_the_records_that_code_the_crash_type_their_own_way() -> None:
    from dgt_stats.site import tool_crashes

    payload = tool_crashes.data_files()[tool_crashes.DATA_FILE]
    places, falls, city = pd.read_csv(PLACES), pd.read_csv(FALLS), pd.read_csv(CITY)
    regimes = dgt_coding.crash_type_regimes(places, falls)
    codings = dgt_coding.crash_type_codings(places, falls)
    entries = {entry["key"]: entry for entry in payload["typeRegimes"]}
    assert {key: entry["years"] for key, entry in entries.items()} == regimes
    # Each set of records sits in its own region of the explorer.
    regions_of = {key: payload["regions"][entry["region"]] for key, entry in entries.items()}
    assert regions_of == {
        "catalan_provinces": "Catalonia",
        "barcelona_city": "Catalonia",
        "madrid_city": "Madrid",
        "basque_country": "Basque Country",
    }
    for key, (provinces, _) in dgt_coding.CRASH_TYPE_RECORDS.items():
        assert set(regions.community(pd.Series(provinces))) == {regions_of[key]}, key
    years = sorted(int(year) for year in places.year.unique())
    first, last = years[0], years[-1]
    assert [entries[key]["when"] for key in regimes] == [
        "in every year",
        "in every year",
        f"in {first}–{dgt_coding.EARLY_LAST_YEAR}",
        "in every year",
    ]
    # Each part holds in the years of one of the records' codings, which together are their years;
    # its sentence opens with those years unless they are every year.
    for key, entry in entries.items():
        assert [part["years"] for part in entry["parts"]][-len(codings[key]) :] == list(
            codings[key].values()
        )
        assert sorted({year for part in entry["parts"] for year in part["years"]}) == regimes[key]
        for part in entry["parts"]:
            assert (part["lead"] == "") == (part["years"] == years), (key, part)
    basque = entries["basque_country"]["parts"]
    assert [part["lead"] for part in basque] == [
        f"in {first}",
        f"in {first + 1}–{dgt_coding.BASQUE_OTHER_YEAR - 1}",
        f"in {first}–{dgt_coding.BASQUE_OTHER_YEAR}",
        f"in {first}–{dgt_coding.BASQUE_OVERTURN_UNTIL}",
        f"from {dgt_coding.BASQUE_FALL_FROM}",
    ]

    def pct(value: float, decimals: int = 0) -> str:
        return f"{round(float(value) * 100, decimals):.{decimals}f}%"

    def span(values: pd.Series, decimals: int = 0) -> str:
        low, high = pct(values.min(), decimals), pct(values.max(), decimals)
        return low if low == high else f"{low}–{high}"

    # What the Basque records do, with the shares of the place table: the obstacle code where the
    # other years and the rest of Spain's records give the run-off codes, "other crash type" and
    # the overturn several times as common as in the rest of Spain's records, and more falls from
    # one year than in any earlier year.
    run_off_codes = range(11, 20)
    obstacle = _share(places, "Basque Country", dgt_coding.OBSTACLE_CODE)
    run_off = _share(places, "Basque Country", *run_off_codes)
    middle = codings["basque_country"]["obstacles_for_run_offs"]
    assert (
        f"code for a collision with an obstacle to {span(obstacle.loc[middle])} of their crashes "
        f"a year and the run-off codes to {span(run_off.loc[middle])}, against "
        f"{span(obstacle.drop(index=middle))} and {span(run_off.drop(index=middle))} in their other "
        f"years and {span(_share(places, 'rest of Spain', dgt_coding.OBSTACLE_CODE))} and "
        f"{span(_share(places, 'rest of Spain', *run_off_codes))} in the rest of Spain's records"
    ) in basque[1]["text"]
    other = _share(places, "Basque Country", dgt_coding.OTHER_TYPE_CODE)
    other_rest = _share(places, "rest of Spain", dgt_coding.OTHER_TYPE_CODE)
    until = dgt_coding.BASQUE_OTHER_YEAR
    struck = _share(places, "Basque Country", dgt_coding.PEDESTRIAN_CODE)
    # The years before the Basque peak and the peak year itself are given apart, as the coding
    # breaks give them: the peak is more than twice either neighbouring year's share.
    assert (
        f"“other crash type” to {span(other.loc[: until - 1])} of their crashes a year until "
        f"{until - 1} and to {pct(other.loc[until])} in {until}, against "
        f"{span(other_rest.loc[:until])} in the rest of Spain's records and "
        f"{span(other.loc[until + 1 :])} in their own from {until + 1}; in {until} they give the "
        f"code for a pedestrian struck to {pct(struck.loc[until])}, against "
        f"{span(struck.drop(until))} in their other years"
    ) in basque[2]["text"]
    assert float(struck.loc[until]) < 0.6 * float(struck.drop(until).min())
    assert float(other.loc[until]) > 2 * max(
        float(other.loc[until - 1]), float(other.loc[until + 1])
    )
    overturn = _share(places, "Basque Country", dgt_coding.OVERTURN_CODE)
    overturn_rest = _share(places, "rest of Spain", dgt_coding.OVERTURN_CODE)
    until = dgt_coding.BASQUE_OVERTURN_UNTIL
    assert (
        f"code for an overturn to {span(overturn.loc[:until], 1)} of their crashes a year, "
        f"against {span(overturn_rest.loc[:until], 1)} in the rest of Spain's records and "
        f"{span(overturn.loc[until + 1 :], 1)} in their own from {until + 1}"
    ) in basque[3]["text"]
    basque_falls = _share(places, "Basque Country", dgt_coding.FALL_CODE)
    rest_falls = _share(places, "rest of Spain", dgt_coding.FALL_CODE)
    since = dgt_coding.BASQUE_FALL_FROM
    # To a tenth of a per cent, against the rest of Spain's shares in the same years: in whole per
    # cents the gap, which narrows in the later years (12.7% against 10.2% in 2025), would read
    # wider than it is.
    assert (
        f"give the fall code to {span(basque_falls.loc[since:], 1)} of their crashes a year, "
        f"against at most {pct(basque_falls.loc[: since - 1].max(), 1)} in their earlier years and "
        f"{span(rest_falls.loc[since:], 1)} in the rest of Spain's records (outside the Catalan "
        "provinces, the Basque Country, Madrid city and Andalusia) in the same years"
    ) == basque[4]["text"]
    assert float(basque_falls.loc[since:].min()) > float(rest_falls.loc[since:].max())
    assert pct(basque_falls.loc[2025], 1) == "12.7%" and pct(rest_falls.loc[2025], 1) == "10.2%"
    # Madrid city's run-off codes, few until its own coding ends.
    madrid = _share(places, "Madrid city", *run_off_codes)
    early = dgt_coding.EARLY_LAST_YEAR
    assert (
        f"run-off codes to {span(madrid.loc[:early])} of their crashes a year, against "
        f"{span(madrid.loc[early + 1 :])} after"
    ) in entries["madrid_city"]["parts"][0]["text"]
    # Barcelona city's: the crash type by the outcome in every year; in the first year the falls
    # under the overturn code or the code for other run-offs to the right; from the next "other
    # crash type", with the shares of the city table.
    city_parts = entries["barcelona_city"]["parts"]
    assert city_parts[0]["text"].startswith("give the crash type according to the outcome")
    assert (
        "code for other run-offs to the right, which counts as a run-off here"
        in city_parts[1]["text"]
    )
    t = city.set_index("year").loc[first + 1 :]
    severe = t.severe_code_20 / t.severe_crashes
    others = (t.code_20 - t.severe_code_20) / (t.crashes - t.severe_crashes)
    assert (
        f"to at most {pct(severe.max(), 1)} of their crashes with a death or a hospital admission "
        f"within 24 hours a year and to {span(others)} of the others"
    ) in city_parts[2]["text"]
    # The Catalan provinces' line and reading leave out Barcelona city's records of the first
    # year, and only where a selection includes it.
    catalan = entries["catalan_provinces"]
    exception = f"except Barcelona city's records of {first}"
    assert [e["years"] for e in catalan["parts"][0]["exceptions"]] == [[first]]
    assert [e["years"] for e in catalan["reading"]["exceptions"]] == [[first]]
    assert exception in _line(catalan, first, first)
    assert exception not in _line(catalan, first + 1, last)
    assert _line(catalan, first + 1, last).endswith(
        "give falls the code for an overturn on the carriageway; the code for an overturn counts "
        "as a fall here (coding breaks)."
    )
    # Barcelona city's line says what the selected years' records do.
    assert f"In {first} they give" not in _line(entries["barcelona_city"], first + 1, last)
    assert f"In {first} they give the code for an overturn" in _line(
        entries["barcelona_city"], first, first
    )
    assert f"From {first + 1} they give most falls" not in _line(
        entries["barcelona_city"], first, first
    )
    # Only the Catalan provinces' and Barcelona city's entries carry a reading for Spain-level
    # views: how the explorer reads the overturn code, and the city's crash type by the outcome.
    assert [key for key, entry in entries.items() if "reading" in entry] == [
        "catalan_provinces",
        "barcelona_city",
    ]
    assert entries["barcelona_city"]["reading"]["text"] == (
        "Barcelona city's records give the crash type according to the outcome"
    )
    assert city_parts[0]["text"] == (
        "give the crash type according to the outcome, and Catalonia's fatal shares by crash type "
        "include their crashes"
    )
