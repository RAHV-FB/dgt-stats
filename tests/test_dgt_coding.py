"""The rules that read DGT's 2025 recodings, on made-up records and on the processed table."""

import pandas as pd
import pytest

from dgt_stats import dgt_coding
from dgt_stats.paths import DGT_PROCESSED_CRASHES

processed = pytest.mark.skipif(
    not DGT_PROCESSED_CRASHES.exists(),
    reason="run `python scripts/build_tables.py` first",
)


def _roads(province: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ANYO": [2024] * 4 + [2025] * 4,
            "COD_PROVINCIA": [province] * 8,
            "ZONA_AGRUPADA": [1] * 8,
            "CARRETERA": ["AP-7", "N-II", "C-31", "AP-7", "AP-7", "N-II", "C-31", "A-2"],
            "TITULARIDAD_VIA": [1, 1, 2, 5, 5, 5, 2, 1],
        }
    )


def test_state_roads_coded_as_another_owners_are_read_as_the_states() -> None:
    # 2024 codes two of its three State-road crashes the State's, so it stands as published; 2025
    # codes one of three, so its State-road crashes are read as on the State's roads.
    frame = _roads(8)
    read = dgt_coding.state_roads_coded_other(frame)
    assert read.tolist() == [False] * 4 + [True, True, False, True]
    assert dgt_coding.road_owner(frame).tolist() == [1, 1, 2, 5, 1, 1, 2, 1]


def test_outside_catalonia_a_roads_name_says_nothing_of_its_owner() -> None:
    # Andalusia's A- roads are the region's and the Basque N- roads the Diputaciones'.
    for province in (41, 20):
        frame = _roads(province)
        assert not dgt_coding.state_roads_coded_other(frame).any()
        assert dgt_coding.road_owner(frame).tolist() == frame.TITULARIDAD_VIA.tolist()


def test_the_rondes_coded_as_urban_crossings_are_found_by_city_road_and_zone() -> None:
    frame = pd.DataFrame(
        {
            "COD_MUNICIPIO": ["08019", "08019", "08019", "08015", "08019"],
            "CARRETERA": ["B-10", "B-20", "B-10", "B-10", "B-23"],
            "ZONA": [2, 2, 1, 2, 2],
        }
    )
    assert dgt_coding.rondes_coded_urban_crossing(frame).tolist() == [
        True,
        True,
        False,
        False,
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
    assert int(latest.state_road_read_as_state) > 2_000
    assert before.state_road_read_as_state.sum() == 0
    assert latest.catalan_state_road_coded_state < 0.1 * latest.catalan_state_road_crashes
    assert (before.catalan_state_road_coded_state > 0.75 * before.catalan_state_road_crashes).all()
    assert latest.barcelona_rondes_urban_crossing == 276
    assert before.barcelona_rondes_urban_crossing.sum() == 0
    assert latest.barcelona_rondes_last_month == 10
    assert latest.placeholder_records == latest.placeholder_deaths == 14
    assert latest.island_zero_mainland == 23_371
    assert before.island_zero_mainland.max() == 70
    assert latest.basque_urban_crashes == 1_629 and table.loc[2024, "basque_urban_crashes"] == 2_043
