"""The rules that read DGT's road owners and 2025 recodings, on made-up records and on the
processed table."""

import pandas as pd
import pytest

from dgt_stats import codes, dgt_coding, validate
from dgt_stats.paths import DGT_PROCESSED_CRASHES, TABLES_DIR

processed = pytest.mark.skipif(
    not DGT_PROCESSED_CRASHES.exists(),
    reason="run `python scripts/build_tables.py` first",
)


def _roads(province: int) -> pd.DataFrame:
    """Crashes on numbered and unnumbered roads, every owner code coded as on another body's road
    but the first, which is coded the State's."""
    names = ["AP-7", "N-II", "C-31", "B-23", "LL-11", "BV-5001", "GIP-6821", "No inventariada"]
    return pd.DataFrame(
        {
            "COD_PROVINCIA": [province] * len(names),
            "COD_MUNICIPIO": ["08101"] * len(names),
            "CARRETERA": names,
            "TITULARIDAD_VIA": [1] + [5] * (len(names) - 1),
        }
    )


def test_catalan_numbered_roads_are_on_the_measured_networks_whatever_their_owner_code() -> None:
    # In the Catalan provinces a numbered road of the State (Lleida's ring road included), the
    # Generalitat or a Diputació is on the networks whose kilometres are measured, coded as the
    # State's or as another body's; a road without a number keeps its owner code.
    frame = _roads(8)
    assert dgt_coding.numbered_network_road(frame).tolist() == [True] * 7 + [False]
    assert dgt_coding.on_measured_network(frame).tolist() == [True] * 7 + [False]


def test_outside_the_name_rules_regions_only_the_owner_code_puts_a_crash_on_the_networks() -> None:
    # Andalusia's A- roads are the region's: outside the provinces whose records a name rule reads,
    # a road's name says nothing of its owner.
    frame = _roads(41)
    assert not dgt_coding.numbered_network_road(frame).any()
    assert not dgt_coding.basque_numbered_road(frame).any()
    assert dgt_coding.on_measured_network(frame).tolist() == [True] + [False] * 7
    # In the Basque provinces the Basque rule reads its own names, the A-, AP-, N-, BI- and GI-
    # roads, whatever their owner code, and not the Catalan ones (C-, B-, LL-, BV-, GIP-).
    frame = _roads(20)
    assert not dgt_coding.numbered_network_road(frame).any()
    assert dgt_coding.basque_numbered_road(frame).tolist() == [True, True] + [False] * 6
    assert dgt_coding.on_measured_network(frame).tolist() == [True, True] + [False] * 6


def test_barcelonas_rondes_inside_the_city_keep_their_owner_code() -> None:
    # The city runs the rondes inside its bounds; outside them their sections are the State's.
    frame = pd.DataFrame(
        {
            "COD_PROVINCIA": [8, 8, 8, 8],
            "COD_MUNICIPIO": ["08019", "08019", "08194", "08019"],
            "CARRETERA": ["B-10", "B-20", "B-20", "C-31"],
            "TITULARIDAD_VIA": [4, 1, 5, 5],
        }
    )
    assert dgt_coding.city_rondes(frame).tolist() == [True, True, False, False]
    assert dgt_coding.on_measured_network(frame).tolist() == [False, True, True, True]


def _rondes(year: int, zones: list[int]) -> pd.DataFrame:
    """Named crashes on the rondes, two inside the city and three outside it."""
    return pd.DataFrame(
        {
            "ANYO": [year] * 5,
            "COD_MUNICIPIO": ["08019", "08019", "08194", "08073", "08101"],
            "CARRETERA": ["B-10", "B-20", "B-20", "B-10", "B-23"],
            "ZONA": zones,
        }
    )


def test_the_rondes_coded_as_urban_are_read_in_the_years_that_code_them_so() -> None:
    # A year whose records code most of the city's ronda crashes as urban crossings codes the
    # rondes as urban roads: there, a named crash on them coded as on an urban crossing or an urban
    # motorway, in the city or outside it, is read as interurban; another road is not.
    frame = _rondes(2025, [2, 2, 4, 2, 4])
    assert dgt_coding.rondes_urban_years(frame) == [2025]
    assert dgt_coding.rondes_coded_urban(frame).tolist() == [True, True, True, True, False]
    # In a year that codes the city's rondes as interurban roads, a stray urban code outside the
    # city stands as published.
    before = _rondes(2016, [1, 1, 4, 2, 1])
    assert dgt_coding.rondes_urban_years(before) == []
    assert not dgt_coding.rondes_coded_urban(before).any()
    both = pd.concat([before, frame], ignore_index=True)
    assert dgt_coding.rondes_coded_urban(both).tolist() == [False] * 5 + [
        True,
        True,
        True,
        True,
        False,
    ]


def test_placeholder_records_are_catalan_late_deaths_with_nothing_specified() -> None:
    frame = pd.DataFrame(
        {
            "COD_PROVINCIA": [8, 8, 8, 28, 17],
            "CONDICION_ILUMINACION": [999, 999, 1, 999, 999],
            "CONDICION_METEO": [999, 999, 999, 999, 999],
            "CONDICION_FIRME": [999, 999, 999, 999, 999],
            "TOTAL_MU24H": [0, 1, 0, 0, 0],
            "TOTAL_MU30DF": [1, 1, 1, 1, 0],
        }
    )
    # A death within the first day, a recorded lighting, a province outside Catalonia or no death
    # at all makes a record an ordinary one.
    assert dgt_coding.placeholder_records(frame).tolist() == [True, False, False, False, False]
    # The pattern alone is found in every province, so that the detectors can see one outside
    # Catalonia.
    assert dgt_coding.placeholder_pattern(frame).tolist() == [True, False, False, True, False]


@processed
def test_the_recodings_are_those_of_2025_alone() -> None:
    table = dgt_coding.recodings_by_year().set_index("year")
    latest, before = table.loc[2025], table.loc[:2024]
    # The Catalan owner codes: the State's code on roads named A-, AP- and N-, kept almost only for
    # crashes with a death or an admission in 2025; the C- roads' deaths coded as the
    # Generalitat's; and the crashes on numbered roads the road's name puts on the networks.
    # The placeholder records count as no crash (two of them name the AP-7 and the A-2).
    assert latest.catalan_state_road_coded_state == 124
    assert latest.catalan_state_road_crashes == 2_086
    assert latest.catalan_state_road_severe_coded_state == 120
    assert (before.catalan_state_road_coded_state > 0.75 * before.catalan_state_road_crashes).all()
    assert latest.catalan_c_road_deaths_regional == 15 and latest.catalan_c_road_deaths == 53
    assert (before.catalan_c_road_deaths_regional > 0.5 * before.catalan_c_road_deaths).all()
    assert latest.catalan_c_road_deaths_local_other == 38
    assert before.catalan_c_road_deaths_local_other.max() == 28
    assert (before.catalan_numbered_read_in > 0.6 * before.catalan_numbered_crashes).all()
    assert latest.catalan_numbered_read_in > 0.9 * latest.catalan_numbered_crashes
    # The rondes inside the city and outside it; inside it every crash coded as on an urban
    # crossing is coded as on an urban street, among the Catalan crossings so coded.
    assert latest.barcelona_rondes_urban_crossing == latest.catalan_crossing_street_rondes == 276
    assert before.catalan_crossing_street_rondes.sum() == 0
    assert before.barcelona_rondes_urban_crossing.sum() == 0
    assert latest.barcelona_rondes_last_month == 10
    assert latest.rondes_outside_urban == 96 and latest.rondes_outside_crashes == 206
    assert before.rondes_outside_urban.sum() == 2
    assert latest.rondes_read_interurban == 372 and before.rondes_read_interurban.sum() == 0
    # The Catalan crashes on urban crossings of numbered roads, against the rest of Spain.
    assert latest.catalan_named_urban_crossing == 485
    shares = table.catalan_named_urban_crossing / table.catalan_named_crashes
    assert (shares.loc[2020:2024] > 0.1).all() and shares.loc[2025] < 0.065
    assert before.loc[2017:2019].catalan_named_urban_crossing.sum() == 0
    rest = table.rest_named_urban_crossing / table.rest_named_crashes
    assert rest.loc[2020:2024].min() <= rest.loc[2025] <= rest.loc[2020:2024].max()
    assert latest.placeholder_records == latest.placeholder_deaths == 14
    # Ten of them are read as interurban, and the share of interurban deaths outside the
    # measured networks leaves their deaths out; seven name no road, the others the C-25, the
    # AP-7 and the A-2.
    assert latest.placeholder_deaths_interurban == 10
    assert latest.placeholder_deaths_interurban_unnamed == 7
    assert before.placeholder_deaths_interurban.sum() == 0
    assert latest.island_zero_mainland == 23_371
    assert before.island_zero_mainland.max() == 70
    assert latest.basque_urban_crashes == 1_629 and table.loc[2024, "basque_urban_crashes"] == 2_043
    # Every count of crashes leaves the placeholder records out but the records' total, which
    # DGT's published totals count; their deaths count.
    assert latest.crashes == 103_591 and latest.mainland_crashes == 97_169
    assert latest.urban_crashes == 67_612
    assert latest.barcelona_interurban_zone == 136 and latest.barcelona_read_interurban == 412
    assert table.loc[2024, "barcelona_interurban_zone"] == 719
    assert latest.island_zero_islands == 169 and latest.island_empty_islands == 531


@processed
def test_the_catalan_records_code_few_crashes_on_unnamed_roads_to_the_networks_owners() -> None:
    # The validation profile reads "No inventariada" on an interurban road coded to a municipality,
    # another body or no stated owner as a road name not applicable, in the Catalan records too,
    # whose owner code follows the outcome: on unnamed roads they code few crashes to the networks'
    # owners even among the fatal ones, against most fatal crashes on the numbered roads they name.
    table = dgt_coding.recodings_by_year().set_index("year")
    before = table.loc[:2024]
    assert before.catalan_unnamed_fatal.sum() == 96
    assert before.catalan_unnamed_fatal_on_networks.sum() == 14
    named_fatal = 1 - before.catalan_numbered_fatal_read_in / before.catalan_numbered_fatal
    assert 0.77 < named_fatal.min() and named_fatal.max() < 0.88
    named_other = 1 - (before.catalan_numbered_read_in - before.catalan_numbered_fatal_read_in) / (
        before.catalan_numbered_crashes - before.catalan_numbered_fatal
    )
    unnamed_other = before.catalan_unnamed_other_on_networks / before.catalan_unnamed_other
    assert 0.31 < named_other.min() and named_other.max() < 0.35
    assert 0.01 < unnamed_other.min() and unnamed_other.max() < 0.045
    latest = table.loc[2025]
    assert (latest.catalan_unnamed_fatal, latest.catalan_unnamed_fatal_on_networks) == (22, 6)
    named_latest = 1 - latest.catalan_numbered_fatal_read_in / latest.catalan_numbered_fatal
    assert round(100 * named_latest) == 52
    # The records the profile reads so, and those it reads as a numbered road unnamed.
    columns = ["ANYO", "COD_PROVINCIA", "ZONA_AGRUPADA", "CARRETERA", "TITULARIDAD_VIA", "TIPO_VIA"]
    frame = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=columns)
    states = validate._placeholder_states("CARRETERA", frame)
    unnamed = frame.CARRETERA.astype("string").str.strip().eq("No inventariada").fillna(False)
    interurban = frame.ZONA_AGRUPADA.eq(1)
    applicable = (unnamed & interurban & states.eq("not_applicable")).groupby(frame.ANYO).sum()
    assert (applicable.loc[2016], applicable.loc[2025]) == (1_040, 1_026)
    unrecorded = states.eq("not_specified").groupby(frame.ANYO).sum()
    assert unrecorded.loc[2016] == 944 and unrecorded.sum() == 1_965
    assert unrecorded.loc[2017:].min() == 90 and unrecorded.loc[2017:].max() == 137
    catalan = frame[unnamed & interurban & states.eq("not_applicable") & frame.ANYO.eq(2025)]
    catalan = catalan[catalan.COD_PROVINCIA.isin(dgt_coding.CATALAN_PROVINCES)]
    other = catalan[catalan.TITULARIDAD_VIA.eq(dgt_coding.OTHER_OWNER)]
    assert (len(catalan), len(other), int(other.TIPO_VIA.eq(6).sum())) == (765, 739, 725)


def test_the_rest_of_spain_is_every_place_outside_those_the_pages_name() -> None:
    # The pages define the rest of Spain's records by the places they leave out.
    assert dgt_coding.PLACES[-1][0] == dgt_coding.REST
    assert [name for name, _, _ in dgt_coding.PLACES[:-1]] == [
        "Barcelona city",
        "Catalonia outside Barcelona city",
        "Basque Country",
        "Madrid city",
        "Andalusia",
    ]
    assert dgt_coding.REST_LEAVES_OUT == (
        "the Catalan provinces, the Basque Country, Madrid city and Andalusia"
    )
    frame = pd.DataFrame(
        {
            "COD_PROVINCIA": [8, 8, 17, 48, 28, 28, 41, 46],
            "COD_MUNICIPIO": [
                "08019",
                "08101",
                "17079",
                "48020",
                "28079",
                "28005",
                "41091",
                "46250",
            ],
        }
    )
    assert dgt_coding.places(frame).tolist() == [
        "Barcelona city",
        "Catalonia outside Barcelona city",
        "Catalonia outside Barcelona city",
        "Basque Country",
        "Madrid city",
        dgt_coding.REST,
        "Andalusia",
        dgt_coding.REST,
    ]


def _recodings(urban: tuple[int, int], interurban: tuple[int, int]) -> pd.DataFrame:
    """Two years of the Basque counts of the recodings table, the capitals' crashes in towns
    falling as the region's do and the other towns' holding."""
    capitals = {key: (100, 100 - (urban[0] - urban[1])) for key in dgt_coding.BASQUE_CAPITALS}
    rows = {
        "year": [2024, 2025],
        "basque_urban_crashes": list(urban),
        "basque_interurban_crashes": list(interurban),
        "urban_crashes": [60_000, 61_000],
        **{f"basque_urban_{key}": list(pair) for key, pair in capitals.items()},
    }
    return pd.DataFrame(rows)


def test_a_basque_fall_in_crashes_in_towns_is_flagged_only_while_interurban_crashes_hold() -> None:
    # A fall by more than a sixth with steady interurban crashes is flagged, and says where it is.
    falls = dgt_coding.basque_town_falls(_recodings((2_000, 1_600), (2_000, 2_010)))
    assert [fall["year"] for fall in falls] == [2025] and falls[0]["fall"] == 20
    assert falls[0]["urban"] == (2_000, 1_600) and falls[0]["interurban"] == (2_000, 2_010)
    # A smaller fall, or one with the interurban crashes moving too, is not.
    assert dgt_coding.basque_town_falls(_recodings((2_000, 1_700), (2_000, 2_010))) == []
    assert dgt_coding.basque_town_falls(_recodings((2_000, 1_600), (2_000, 1_800))) == []


def _crossings(catalan: list[int], rest: list[int], first: int = 2016) -> pd.DataFrame:
    """Made-up yearly counts of crashes on numbered roads coded as on urban crossings, out of 1,000
    a year, in the Catalan records and the rest of Spain's."""
    return pd.DataFrame(
        {
            "year": range(first, first + len(catalan)),
            "catalan_named_crashes": 1_000,
            "catalan_named_urban_crossing": catalan,
            "rest_named_crashes": 1_000,
            "rest_named_urban_crossing": rest,
        }
    )


def test_the_urban_crossing_rule_reads_every_year_against_the_years_since_none() -> None:
    # Read against the years since the records last coded none, the rule needs three of them, and
    # flags a share below three quarters of their lowest while the rest of Spain's holds.
    shares = [100, 0, 0, 120, 140, 115, 106, 108, 60]
    rest = [21, 18, 15, 13, 20, 19, 19, 19, 19]
    falls = dgt_coding.urban_crossing_falls(_crossings(shares, rest)).set_index("year")
    assert falls.threshold.first_valid_index() == 2022
    assert list(falls.index[falls.flagged]) == [2024]
    assert falls.loc[2024, "threshold"] == pytest.approx(0.75 * 0.106)
    # A share below the lowest but above three quarters of it is not flagged (2022 here, 2023 in
    # the records).
    assert falls.loc[2022, "share"] < 0.115 and not falls.loc[2022, "flagged"]
    # A change that lasts is flagged in every year it lasts, against the same reference years; a
    # year back to the old share is not.
    lasting = dgt_coding.urban_crossing_falls(_crossings([*shares, 61], [*rest, 19]))
    assert list(lasting.year[lasting.flagged]) == [2024, 2025]
    back = dgt_coding.urban_crossing_falls(_crossings([*shares, 110], [*rest, 19]))
    assert list(back.year[back.flagged]) == [2024]
    # Nor is a fall while the rest of Spain's share leaves its range.
    moved = dgt_coding.urban_crossing_falls(_crossings(shares, [*rest[:-1], 30]))
    assert not moved.flagged.any()


@processed
def test_the_urban_crossing_rule_finds_2025_alone() -> None:
    falls = dgt_coding.urban_crossing_falls(dgt_coding.recodings_by_year()).set_index("year")
    assert list(falls.index[falls.flagged]) == [2025]
    assert falls.loc[2025, "reference"] == [2020, 2021, 2022, 2023, 2024]
    assert round(100 * falls.loc[2025, "threshold"], 1) == 8.0
    assert round(100 * falls.loc[2025, "share"], 1) == 6.1
    # 2023 falls below the lowest of 2020-2022 (11.5%) but stays above three quarters of it.
    assert round(100 * falls.loc[2023, "share"], 1) == 10.6
    assert round(100 * falls.loc[2023, "threshold"], 1) == 8.6 and not falls.loc[2023, "flagged"]
    assert int(falls.threshold.first_valid_index()) == 2023


@processed
def test_the_catalan_records_name_no_road_for_more_interurban_crashes_in_2025() -> None:
    table = dgt_coding.recodings_by_year().set_index("year")
    before, latest = table.loc[:2024], table.loc[2025]
    share = table.catalan_interurban_unnamed / table.catalan_interurban_crashes
    rest = table.rest_interurban_unnamed / table.rest_interurban_crashes
    assert (latest.catalan_interurban_unnamed, latest.catalan_interurban_crashes) == (783, 8_237)
    assert table.loc[2024, "catalan_interurban_unnamed"] == 548
    assert round(100 * share.loc[2025], 1) == 9.5
    assert (round(100 * share.loc[:2024].min(), 1), round(100 * share.loc[:2024].max(), 1)) == (
        4.2,
        7.7,
    )
    assert round(100 * rest.loc[2024], 1) == 1.4 and round(100 * rest.loc[2025], 1) == 1.2
    # On urban crossings too; in 2017-2019 the records name no road on any of them.
    assert (latest.catalan_crossing_unnamed, latest.catalan_crossing_crashes) == (234, 719)
    assert (
        table.loc[2024, "catalan_crossing_unnamed"],
        table.loc[2024, "catalan_crossing_crashes"],
    ) == (
        87,
        976,
    )
    none = table.loc[2017:2019]
    assert (none.catalan_crossing_unnamed == none.catalan_crossing_crashes).all()
    assert (none.catalan_named_urban_crossing == 0).all()
    # The rise is not the largest from one year to the next by far: 2020's and 2023's come close.
    rises = share.diff()
    assert round(100 * rises.loc[2025], 1) == 2.5
    assert sorted(rises.index[rises > 0.75 * rises.loc[2025]]) == [2020, 2023, 2025]
    # Every Catalan death the coverage share counts outside the networks in 2025 is on such a
    # road, as the coverage table counts it.
    assert latest.catalan_deaths_outside == latest.catalan_deaths_outside_unnamed == 16
    assert (
        before.catalan_deaths_outside_unnamed.min(),
        before.catalan_deaths_outside_unnamed.max(),
    ) == (
        4,
        15,
    )
    coverage = pd.read_csv(TABLES_DIR / "longrun_km_coverage.csv").set_index("year")
    covered = coverage.loc[2025]
    assert latest.catalan_deaths_outside <= covered.deaths_outside - covered.deaths_outside_rest
    total = covered.deaths_outside + covered.deaths_counted_network
    assert round(100 * (covered.deaths_outside - 16) / total, 1) == 6.1


def test_the_study_reads_the_grouped_zone_and_the_rondes_rule_as_one() -> None:
    frame = _rondes(2025, [2, 2, 4, 2, 4]).assign(ZONA_AGRUPADA=[2, 2, 2, 2, 2])
    other = pd.DataFrame(
        {
            "ANYO": [2025, 2025],
            "COD_MUNICIPIO": ["08101", "08101"],
            "CARRETERA": ["C-31", "No inventariada"],
            "ZONA": [1, 3],
            "ZONA_AGRUPADA": [1, 2],
        }
    )
    both = pd.concat([frame, other], ignore_index=True)
    assert dgt_coding.read_as_interurban(both).tolist() == [True] * 4 + [False, True, False]


def _detectors() -> pd.DataFrame:
    """A detector table of two provinces, a Catalan one (Barcelona) and another (Madrid), and two
    years, with nothing to find."""
    base = {
        "crashes": 100,
        "street_crashes": 50,
        "street_coded_other": 0,
        "street_read_as_street": 0,
        "street_owner_not_specified": 0,
        "state_road_crashes": 10,
        "state_road_coded_state": 9,
        "state_road_coded_off": 1,
        "state_road_on_networks": 10,
        "numbered_crashes": 40,
        "numbered_coded_off": 2,
        "numbered_deaths_outside": 0,
        "placeholder_records": 0,
        "placeholder_single": 0,
        "island_zero": 0,
        "island_empty": 100,
        "visibility_other": 0,
        "visibility_unknown": 60,
        "visibility_not_specified": 20,
        "visibility_other_unknown": False,
        "streets_coded_other": False,
        "state_roads_coded_other": False,
    }
    rows = [
        {
            "province": province,
            "province_name": name,
            "community": community,
            "year": year,
            "name_rule": province == 8,
            **base,
        }
        for province, name, community in ((8, "Barcelona", "Catalonia"), (28, "Madrid", "Madrid"))
        for year in (2024, 2025)
    ]
    return pd.DataFrame(rows)


def test_a_one_year_owner_recode_is_found_outside_the_name_rule_regions() -> None:
    table = pd.concat(
        [_detectors().assign(year=lambda t: t.year - offset) for offset in (0, 2, 4)],
        ignore_index=True,
    ).drop_duplicates(["province", "year"])
    table.loc[(table.province == 28) & (table.year == 2024), "numbered_coded_off"] = 30
    table.loc[(table.province == 28) & (table.year == 2024), "numbered_deaths_outside"] = 2
    # The Catalan province, whose records a name rule reads, is never listed.
    table.loc[(table.province == 8) & (table.year == 2024), "numbered_coded_off"] = 30
    recodes = dgt_coding.owner_recodes(table)
    assert recodes[["community", "year", "coded_off", "before_max", "after"]].values.tolist() == [
        ["Madrid", 2024, 30, 2, 2]
    ]
    assert recodes.deaths_outside.tolist() == [2]


@processed
@pytest.mark.skipif(
    not (TABLES_DIR / "dgt_audit_junction_coding.csv").exists(),
    reason="run `python scripts/microdata.py analyse` first",
)
def test_the_detectors_find_the_expected_province_years_of_every_change() -> None:
    columns = list(dict.fromkeys([*dgt_coding.DETECTOR_COLUMNS, *dgt_coding.RECODING_COLUMNS]))
    frame = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=columns)
    table = dgt_coding.detector_table(frame)
    # The records with placeholders count only in their own columns: the crashes and they add up
    # to DGT's records in every province-year, and the island counts are of the crashes.
    records = frame.groupby(["COD_PROVINCIA", "ANYO"]).size()
    totals = table.set_index(["province", "year"])
    assert (totals.crashes + totals.placeholder_records).tolist() == records.tolist()
    assert (table.island_zero + table.island_empty <= table.crashes).all()
    # A province-year is flagged where most of its crashes on roads named A-, AP- or N- are coded
    # off the measured networks, and the one road-owner rule puts every one of them back.
    off = table.state_road_coded_off / table.state_road_crashes
    flags = table.state_roads_coded_other.astype(bool)
    assert flags.equals((off > dgt_coding.STATE_ROADS_OFF_SHARE) & (table.state_road_crashes > 0))
    found = dgt_coding.state_roads_coded_other(table)
    assert (found.state_road_on_networks == found.state_road_crashes).all()
    pairs = sorted(zip(found.province_name, found.year, strict=True))
    catalan = ["Barcelona", "Girona", "Lleida", "Tarragona"]
    assert pairs == sorted(
        [(name, 2025) for name in catalan]
        + [("Gipuzkoa", year) for year in range(2021, 2026)]
        + [("Bizkaia", year) for year in range(2022, 2026)]
    )
    streets = table[table.streets_coded_other.astype(bool)]
    assert sorted(zip(streets.province_name, streets.year, strict=True)) == [
        (name, 2024) for name in catalan
    ]
    # The pedestrians struck counted among the vehicles, by the rule the model frame reads: under
    # half of those crashes with one vehicle, where every other province-year has over two thirds.
    counted = table[table.pedestrians_among_vehicles.astype(bool)]
    assert sorted(zip(counted.province_name, counted.year, strict=True)) == [
        (name, 2021) for name in catalan
    ]
    one = table.pedestrian_one_vehicle / table.pedestrian_crashes
    assert one[counted.index].max() < 0.02 and one.drop(index=counted.index).min() > 2 / 3
    assert counted.pedestrian_crashes.sum() == 2_306
    held = table[table.placeholder_records > 0]
    assert sorted(zip(held.province_name, held.year, held.placeholder_records, strict=True)) == [
        ("Barcelona", 2025, 11),
        ("Girona", 2025, 3),
    ]
    recodes = dgt_coding.owner_recodes(table)
    assert recodes[
        ["community", "year", "coded_off", "before_max", "deaths_outside"]
    ].values.tolist() == [
        ["Balearic Islands", 2019, 84, 7, 3],
        ["Canary Islands", 2019, 129, 18, 1],
        ["Navarre", 2019, 15, 2, 3],
    ]
    # The rises the rule reads: those above its factor are the ones it flags, and it leaves the
    # others, Murcia's of 2025 and Extremadura's of 2019 the largest, unflagged.
    rises = dgt_coding.owner_code_rises(table)
    flagged = rises[rises.ratio > dgt_coding.OWNER_RECODE_FACTOR]
    assert set(zip(flagged.community, flagged.year, strict=True)) == set(
        zip(recodes.community, recodes.year, strict=True)
    )
    unflagged = rises[rises.ratio <= dgt_coding.OWNER_RECODE_FACTOR].set_index(
        ["community", "year"]
    )
    assert unflagged.loc[
        ("Murcia", 2025), ["numbered_crashes", "coded_off", "before_max"]
    ].tolist() == [
        781,
        93,
        47,
    ]
    assert unflagged.loc[("Extremadura", 2019), ["coded_off", "before_max"]].tolist() == [23, 9]
    assert (rises.coded_off >= dgt_coding.OWNER_RECODE_MIN).all()
    assert (rises.coded_off > rises.before_max).all()
    junctions = pd.read_csv(TABLES_DIR / "dgt_audit_junction_coding.csv")
    recodings = dgt_coding.recodings_by_year(frame)
    checks = dgt_coding.detector_checks(table, junctions, recodings)
    assert len(checks) == 11 and all(checks.values())
    # The visibility code for other restrictions stands for "unknown" in the Catalan records of
    # 2021 and from 2023, on a third or more of their crashes and on few anywhere else.
    other = table[table.visibility_other_unknown.astype(bool)]
    assert sorted(zip(other.province_name, other.year, strict=True)) == [
        (name, year) for name in catalan for year in (2021, 2023, 2024, 2025)
    ]
    assert (other.visibility_other / other.crashes).between(0.32, 0.46).all()
    rest = table[~table.visibility_other_unknown.astype(bool)]
    assert (rest.visibility_other / rest.crashes).max() < 0.03 < codes.OTHER_CODE_SHARE
    # The owner "not specified" on a street is the Catalan records' of 2021 but for a few crashes.
    unowned = table.assign(catalan=table.community.eq("Catalonia")).pivot_table(
        index="year", columns="catalan", values="street_owner_not_specified", aggfunc="sum"
    )
    assert unowned[True][unowned[True] > 0].to_dict() == {2021: 13_279}
    assert unowned[False][unowned[False] > 0].to_dict() == {2021: 1, 2024: 28}
    # A record outside Catalonia with the same placeholders is counted in its province, as no
    # crash, and stops the build.
    madrid = frame.index[(frame.ANYO == 2025) & (frame.COD_PROVINCIA == 28)][0]
    mutated = frame.copy()
    mutated.loc[madrid, list(dgt_coding.PLACEHOLDER_FIELDS)] = 999
    mutated.loc[madrid, ["TOTAL_MU24H", "TOTAL_MU30DF", "TOTAL_VICTIMAS_30DF"]] = [0, 1, 1]
    mutated.loc[madrid, "TOTAL_VEHICULOS"] = 1
    found_madrid = dgt_coding.detector_table(mutated).set_index(["province", "year"])
    assert found_madrid.loc[(28, 2025), "placeholder_records"] == 1
    assert found_madrid.loc[(28, 2025), "crashes"] == totals.loc[(28, 2025), "crashes"] - 1
    failed = [
        claim
        for claim, holds in dgt_coding.detector_checks(
            found_madrid.reset_index(), junctions, dgt_coding.recodings_by_year(mutated)
        ).items()
        if not holds
    ]
    assert len(failed) == 1 and "placeholders" in failed[0]
    # A year of records that broke a pattern stops the build: the State's roads coded off in one
    # Catalan province alone, a placeholder record outside Catalonia, the island code 0 gone (a
    # re-issue that left the cells empty), or the rondes coded as interurban roads again.
    alone = table.copy()
    alone.loc[(alone.province == 8) & (alone.year == 2024), "state_roads_coded_other"] = True
    assert not all(dgt_coding.detector_checks(alone, junctions, recodings).values())
    outside = table.copy()
    outside.loc[outside.province == 28, ["placeholder_records", "placeholder_single"]] = 1
    assert not all(dgt_coding.detector_checks(outside, junctions, recodings).values())
    blank = recodings.assign(island_zero_mainland=0)
    assert not all(dgt_coding.detector_checks(table, junctions, blank).values())
    back = recodings.assign(rondes_read_interurban=0)
    assert not all(dgt_coding.detector_checks(table, junctions, back).values())
    # Or one Catalan province's visibility coded as in its other years.
    one = table.copy()
    one.loc[(one.province == 25) & (one.year == 2025), "visibility_other_unknown"] = False
    failed = [
        claim
        for claim, holds in dgt_coding.detector_checks(one, junctions, recodings).items()
        if not holds
    ]
    assert len(failed) == 1 and "visibility code" in failed[0]
    # Or a year in which another province's records count the pedestrians among the vehicles.
    more = table.copy()
    more.loc[(more.province == 28) & (more.year == 2021), "pedestrians_among_vehicles"] = True
    failed = [
        claim
        for claim, holds in dgt_coding.detector_checks(more, junctions, recodings).items()
        if not holds
    ]
    assert len(failed) == 1 and "pedestrians struck" in failed[0]
    # Or the Catalan records' crashes on urban crossings back at the year before's share.
    usual = recodings.copy()
    usual.loc[usual.year == 2025, "catalan_named_urban_crossing"] = 889
    failed = [
        claim
        for claim, holds in dgt_coding.detector_checks(table, junctions, usual).items()
        if not holds
    ]
    assert len(failed) == 1 and "urban crossings" in failed[0]


@processed
def test_barcelonas_records_swap_one_lighting_code_for_another_in_april_2017() -> None:
    """The city's crashes in the dark under artificial light go from the code for light on (4) to
    the code for light not on (5) in one month, and Spain's count of the second rises with them."""
    city = dgt_coding.city_coding(dgt_coding.read())
    assert dgt_coding.city_lighting_change(city) == (2017, 4)
    rows = city.set_index("year")
    assert rows.dark_lit.loc[2016:2018].tolist() == [2_438, 799, 11]
    assert rows.dark_not_lit.loc[2016:2018].tolist() == [7, 1_675, 2_420]
    outside = rows.spain_dark_not_lit - rows.dark_not_lit
    assert outside.loc[2016:2018].tolist() == [1_342, 1_317, 1_267]
    # The change is read only while one code replaces the other: records that went back to the
    # first code for a year, or for a fifth of the crashes, or changed twice, stop the build.
    for lit, not_lit in ((1_487, 5), (300, 1_192)):
        back = city.copy()
        back.loc[back.year == 2020, ["dark_lit", "dark_not_lit"]] = [lit, not_lit]
        with pytest.raises(ValueError, match="do not swap"):
            dgt_coding.city_lighting_change(back)
    twice = city.copy()
    twice.loc[twice.year == 2021, "dark_lit_months"] = 6
    with pytest.raises(ValueError, match="not in one year"):
        dgt_coding.city_lighting_change(twice)


@processed
def test_the_basque_fall_of_2025_is_in_the_three_capitals() -> None:
    falls = dgt_coding.basque_town_falls(dgt_coding.recodings_by_year())
    assert [fall["year"] for fall in falls] == [2025]
    fall = falls[0]
    assert fall["fall"] == 20 and fall["urban"] == (2_043, 1_629)
    assert fall["interurban"] == (2_111, 2_114)
    assert fall["capitals_total"] == (1_461, 1_026) and fall["rest"] == (582, 603)
    assert fall["spain_urban"] == (66_224, 67_612)


@processed
def test_the_barcelona_comparison_counts_the_records_as_published() -> None:
    # bcn_vs_dgt_month counts DGT's records of the city as published, as the coding audit tables
    # do: the one record of 2025 with placeholders for the crash's circumstances is among them,
    # and it is the only one with no victim within 24 hours, so the count of records with a
    # victim, which the comparison reads, leaves it out.
    from dgt_stats.microdata import crosssource

    columns = ["ANYO", "COD_MUNICIPIO", "TOTAL_VICTIMAS_24H", *dgt_coding.RECODING_COLUMNS]
    frame = pd.read_parquet(DGT_PROCESSED_CRASHES, columns=list(dict.fromkeys(columns)))
    city = frame.COD_MUNICIPIO.astype("string").str.strip().eq(dgt_coding.BARCELONA_CITY)
    city = city.fillna(False).to_numpy(dtype=bool)
    placeholders = dgt_coding.placeholder_records(frame).to_numpy(dtype=bool)
    months = crosssource.dgt_city_months([2025])
    records, with_victim = (
        int(months.dgt_crashes.sum()),
        int(months.dgt_crashes_with_victim_24h.sum()),
    )
    assert int((city & placeholders & frame.ANYO.eq(2025).to_numpy()).sum()) == 1
    assert records - with_victim == 1 == int((city & placeholders).sum())
    table = pd.read_csv(TABLES_DIR / "bcn_vs_dgt_month.csv")
    assert int(table.dgt_crashes.sum()) == records
    assert int(table.dgt_crashes_with_victim_24h.sum()) == with_victim
