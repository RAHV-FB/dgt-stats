"""The rules that read DGT's road owners and 2025 recodings, on made-up records and on the
processed table."""

import pandas as pd
import pytest

from dgt_stats import dgt_coding
from dgt_stats.paths import DGT_PROCESSED_CRASHES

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


@processed
def test_the_recodings_are_those_of_2025_alone() -> None:
    table = dgt_coding.recodings_by_year().set_index("year")
    latest, before = table.loc[2025], table.loc[:2024]
    # The Catalan owner codes: the State's code on roads named A-, AP- and N-, kept almost only for
    # crashes with a death or an admission in 2025; the C- roads' deaths coded as the
    # Generalitat's; and the crashes on numbered roads the road's name puts on the networks.
    assert latest.catalan_state_road_coded_state == 126
    assert latest.catalan_state_road_crashes == 2_088
    assert latest.catalan_state_road_severe_coded_state == 122
    assert (before.catalan_state_road_coded_state > 0.75 * before.catalan_state_road_crashes).all()
    assert latest.catalan_c_road_deaths_regional == 15 and latest.catalan_c_road_deaths == 53
    assert (before.catalan_c_road_deaths_regional > 0.5 * before.catalan_c_road_deaths).all()
    assert latest.catalan_c_road_deaths_local_other == 38
    assert before.catalan_c_road_deaths_local_other.max() == 28
    assert (before.catalan_numbered_read_in > 0.6 * before.catalan_numbered_crashes).all()
    assert latest.catalan_numbered_read_in > 0.9 * latest.catalan_numbered_crashes
    # The rondes inside the city and outside it.
    assert latest.barcelona_rondes_urban_crossing == 276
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
    assert latest.island_zero_mainland == 23_371
    assert before.island_zero_mainland.max() == 70
    assert latest.basque_urban_crashes == 1_629 and table.loc[2024, "basque_urban_crashes"] == 2_043
