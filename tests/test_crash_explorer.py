"""The crash explorer's table (``explore_dgt_crashes.csv``) and the data file the page reads.

The table must reconcile exactly with DGT's published yearly totals, its road-user deaths must
add up to its deaths, it must hold no empty cell, and the JSON the page loads must decode back to
the table row for row. Its road types follow the documented grouping, and the moves between road
types it names (``dgt_audit_road_breaks.csv``) are found by a rule that a change in crashes does
not trigger.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from dgt_stats import crash_cells, derive, dgt_coding, features, labels, regions
from dgt_stats.paths import DGT_PROCESSED_CRASHES, PROJECT_ROOT, TABLES_DIR

TABLE = TABLES_DIR / f"{crash_cells.NAME}.csv"
BREAKS = TABLES_DIR / "dgt_audit_road_breaks.csv"
needs_table = pytest.mark.skipif(not TABLE.exists(), reason="run `python scripts/model.py` first")
needs_breaks = pytest.mark.skipif(
    not BREAKS.exists(), reason="run `python scripts/microdata.py analyse` first"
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
    assert (table.deaths_30d >= table.fatal_crashes).all()
    assert table.year.min() == 2016
    assert list(table.year.drop_duplicates()) == list(range(2016, table.year.max() + 1))
    assert set(table.community) == set(regions.COMMUNITIES)
    assert set(table.road_type) <= {*crash_cells.ROAD_TYPES.values(), crash_cells.NOT_RECORDED}
    assert set(table.crash_type) <= {*crash_cells.CRASH_TYPES, crash_cells.NOT_RECORDED}


@needs_table
def test_the_table_reconciles_with_the_published_yearly_totals(table: pd.DataFrame) -> None:
    published = pd.read_csv(TABLES_DIR / "risk_annual_panel.csv").set_index("year")
    yearly = table.groupby("year")[["injury_crashes", "deaths_30d"]].sum()
    assert set(yearly.index) <= set(published.index)
    for year, row in yearly.iterrows():
        assert row.injury_crashes == published.loc[year, "crashes"], year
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
    # Among them, the regions outside Catalonia, and the Catalan urban streets of the last move.
    assert {"Basque Country", "Madrid", "Murcia"} <= {community for community, _ in named}
    nones = [
        (payload["regions"][b["region"]], payload["roads"][road])
        for b in payload["breaks"]
        for road in b["none"]
    ]
    assert nones == [("Catalonia", "Urban streets")]


def _records(counts: dict[tuple[int, int, int, int], int]) -> pd.DataFrame:
    """Crash records with ``n`` rows for each (year, province, zone code, road code)."""
    keys = list(counts)
    repeats = np.array([counts[key] for key in keys])
    values = np.repeat(np.array(keys), repeats, axis=0)
    return pd.DataFrame(values, columns=["ANYO", "COD_PROVINCIA", "ZONA_AGRUPADA", "TIPO_VIA"])


def test_a_move_between_road_groups_is_flagged_and_a_change_in_crashes_is_not() -> None:
    counts = {
        # Madrid, interurban: 400 crashes move from conventional roads (6) to "other" (14) in
        # 2021 while the zone's total stays put. The 2020 fall in every group is no move.
        (2019, 28, 1, 6): 1_600, (2019, 28, 1, 14): 800,
        (2020, 28, 1, 6): 1_000, (2020, 28, 1, 14): 500,
        (2021, 28, 1, 6): 600, (2021, 28, 1, 14): 900,
        # Murcia, urban: a group that halves while the zone's total falls by as much.
        (2020, 30, 2, 9): 2_000, (2020, 30, 2, 14): 400,
        (2021, 30, 2, 9): 2_000, (2021, 30, 2, 14): 200,
        # Andalusia, interurban: codes 5 and 6 trade crashes, inside one group.
        (2020, 41, 1, 5): 1_000, (2020, 41, 1, 6): 1_000,
        (2021, 41, 1, 5): 100, (2021, 41, 1, 6): 1_900,
    }  # fmt: skip
    out = dgt_coding.road_group_breaks(_records(counts))
    assert list(out.columns) == [
        "community", "zone", "year", "road_group", "before", "after", "partner",
        "partner_before", "partner_after", "zone_before", "zone_after",
    ]  # fmt: skip
    assert out[["community", "zone", "year", "road_group", "partner"]].values.tolist() == [
        ["Madrid", "interurban", 2021, "conventional", "other"],
        ["Madrid", "interurban", 2021, "other", "conventional"],
    ]
    row = out.iloc[0]
    assert (row.before, row.after, row.zone_before, row.zone_after) == (1_000, 600, 1_500, 1_500)


def test_a_move_in_a_year_when_the_zone_changes_more_goes_unflagged() -> None:
    # The rule's limit, which the methodology states: 300 crashes coded "other" (14) in a year
    # when the zone's total falls by 1,000 are not flagged, though the other groups fall.
    counts = {
        (2019, 8, 1, 6): 3_000, (2019, 8, 1, 3): 1_000,
        (2020, 8, 1, 6): 2_200, (2020, 8, 1, 3): 500, (2020, 8, 1, 14): 300,
    }  # fmt: skip
    assert dgt_coding.road_group_breaks(_records(counts)).empty


@needs_breaks
@pytest.mark.skipif(not DGT_PROCESSED_CRASHES.exists(), reason="no processed DGT records")
def test_the_committed_moves_are_what_the_records_give() -> None:
    pd.testing.assert_frame_equal(
        dgt_coding.road_group_breaks(), pd.read_csv(BREAKS), check_dtype=False
    )


@needs_breaks
@pytest.mark.skipif(not DGT_PROCESSED_CRASHES.exists(), reason="no processed DGT records")
def test_the_catalan_jump_the_methodology_names_fails_only_the_zone_test() -> None:
    # The methodology names a move the rule misses: before the Catalan moves it flags, the year
    # in which the Catalan records code the most crashes 14 ("other"). In the zone that holds the
    # jump it passes the rule's size test and the zone's other groups move the other way, but the
    # zone's total changes by more than half the move, so the rule cannot flag it.
    frame = pd.read_parquet(
        DGT_PROCESSED_CRASHES, columns=["ANYO", "COD_PROVINCIA", "ZONA_AGRUPADA", "TIPO_VIA"]
    )
    catalan = frame[regions.community(frame.COD_PROVINCIA).astype(str) == "Catalonia"]
    counts = (
        pd.DataFrame(
            {
                "zone": pd.to_numeric(catalan.ZONA_AGRUPADA, errors="coerce").map(
                    derive.ZONE_BY_CODE
                ),
                "road_group": derive.road_group(catalan.TIPO_VIA),
                "year": pd.to_numeric(catalan.ANYO, errors="coerce").astype(int),
            }
        )
        .dropna()
        .groupby(["zone", "road_group", "year"])
        .size()
        .unstack("year", fill_value=0)
    )
    moves = pd.read_csv(BREAKS)
    flagged = set(moves[moves.community == "Catalonia"].year)
    coding = pd.read_csv(TABLES_DIR / "gen_coding_by_region.csv")
    code_14 = coding[coding.region == "Catalonia"].set_index("year").road_type_14_other
    year = int(code_14.loc[: min(flagged) - 1].idxmax())
    assert year not in flagged
    other = counts.xs("other", level="road_group")
    zone = (other[year] - other[year - 1]).idxmax()
    part = counts.loc[zone]
    change = part[year] - part[year - 1]
    size = int(change["other"])
    # Most of the year's jump in code 14 lies in that zone.
    assert size > 0.9 * (code_14.loc[year] - code_14.loc[year - 1])
    assert size >= max(
        dgt_coding.MIN_BREAK_CRASHES, dgt_coding.MIN_BREAK_SHARE * part.at["other", year - 1]
    )
    assert -int(change.drop("other").clip(upper=0).sum()) >= size / 2
    assert abs(int(part[year].sum() - part[year - 1].sum())) >= size / 2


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
    falls = [
        {"year": int(year), "fall": round(-(urban.loc[year] / urban.loc[year - 1] - 1) * 100)}
        for year in [fall["year"] for fall in changes["basque"]]
    ]
    assert changes["basque"] == falls and [fall["year"] for fall in falls] == [2025]
