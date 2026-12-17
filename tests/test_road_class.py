import pandas as pd
import pytest

from dgt_stats import dgt_coding, road_class
from dgt_stats.paths import DGT_PROCESSED_CRASHES, MICRODATA_YEARS, ROAD_TRAFFIC_PATH

processed = pytest.mark.skipif(
    not DGT_PROCESSED_CRASHES.exists(),
    reason="run `python scripts/build_tables.py` first",
)
traffic = pytest.mark.skipif(
    not (DGT_PROCESSED_CRASHES.exists() and ROAD_TRAFFIC_PATH.exists()),
    reason="the crash microdata and the Ministry's yearbook are needed",
)


def test_kind_of_road_follows_the_road_type_code() -> None:
    code = pd.Series([3, 1, 3, 5, 8, 2])
    kind = road_class.kind_of_road(code)
    assert kind.iloc[:4].tolist() == ["autovia", "autopista", "autovia", "conventional"]
    assert kind.iloc[4] is pd.NA
    assert kind.iloc[5] == "autopista"
    # The kilometres cover the State, regional and provincial networks only.
    assert road_class.KM_COVERAGE_OWNERS == (1, 2, 3)


def test_catalan_coverage_reads_a_numbered_road_from_its_name() -> None:
    roads = pd.DataFrame(
        [
            # Catalan crashes coded municipal (4) or other (5) on numbered roads count, Lleida's
            # ring road among them.
            (8, "08101", "C-17", 4, True),
            (17, "17079", "N-II", 5, True),
            (8, "08101", "BV-5001", 4, True),
            (43, "43148", "TP-2031", 5, True),
            (25, "25120", "C-1412A", 4, True),
            (25, "25120", "LL-11", 5, True),
            # Barcelona's rondes are the State's outside the city, and read by name there.
            (8, "08101", "B-10", 4, True),
            # Within the city they are municipal and keep the owner code, as do roads without a
            # number.
            (8, "08019", "B-10", 4, False),
            (8, "08019", "B-20", 1, True),
            (8, "08101", "No inventariada", 5, False),
            (8, "08101", "S/D", 2, True),
            # Elsewhere the owner code alone decides, whatever the road's name.
            (28, "28079", "M-30", 4, False),
            (46, "46250", "CV-35", 5, False),
            (3, "03014", "N-332", 1, True),
            (48, "48020", "BI-631", 3, True),
        ],
        columns=["COD_PROVINCIA", "COD_MUNICIPIO", "CARRETERA", "TITULARIDAD_VIA", "covered"],
    )
    covered = road_class.km_coverage(roads)
    assert covered.tolist() == roads.covered.tolist()
    # The road types read the one rule the coverage share reads, and keep no name rule of their
    # own.
    assert covered.equals(dgt_coding.on_measured_network(roads))
    assert not any(hasattr(road_class, name) for name in ("NUMBERED_ROAD", "CITY_RONDES"))


def test_numbered_names_anywhere_carry_a_number() -> None:
    numbered = pd.Series(
        ["N-634", "BI-637", "A-2128", "LU-P-1601", "RM-E22", "EX-A1", "CV103", "N-II", "n-iia "]
    )
    unnumbered = pd.Series(
        ["No inventariada", "S/D", "LE-SN", "CV-S/D", "CAMINO DE", "PISTA FORE", "C.S. XIV", None]
    )
    assert road_class.numbered_name(numbered).all()
    assert not road_class.numbered_name(unnumbered).any()


def test_other_road_types_are_dgts_codes_outside_the_two_classes() -> None:
    from dgt_stats import codes

    dgt = codes.labels_for("TIPO_VIA")
    classed = {
        *road_class.AUTOPISTA_CODES,
        *road_class.AUTOVIA_CODES,
        *road_class.CONVENTIONAL_CODES,
    }
    assert {int(code) for code in dgt} - classed == set(road_class.OTHER_ROAD_TYPES)
    # Each English name stands for DGT's own label; code 14 is DGT's "other".
    assert {dgt[str(code)]: name for code, name in road_class.OTHER_ROAD_TYPES.items()} == {
        "Vía de servicio": "service road",
        "Ramal de enlace": "slip road",
        "Calle": "street",
        "Camino vecinal": "local track",
        "Recinto delimitado": "enclosed area",
        "Vía ciclista": "cycle path",
        "Senda ciclable": "cycle track",
        "Otro": "other",
    }
    assert road_class.OTHER_ROAD_TYPES[road_class.OTHER_ROAD_TYPE] == "other"


@traffic
def test_risk_numerator_covers_the_owners_the_kilometres_cover() -> None:
    from dgt_stats import io_traffic

    risk = road_class.class_risk()
    km = io_traffic.read_road_traffic().set_index("year")
    assert set(risk.year) == set(km.index) & set(MICRODATA_YEARS)
    classes = risk[risk.road_class != road_class.OTHER_CLASS]
    for row in classes.itertuples():
        types = road_class.RISK_KM_TYPES[row.road_class]
        assert row.billion_vehicle_km == pytest.approx(
            sum(km.loc[row.year, t] for t in types) / 1e3
        )
        assert row.deaths_per_bn_km == pytest.approx(row.deaths / row.billion_vehicle_km)
    # One crash can kill several people, so the sum of squared deaths is at least the deaths.
    assert (risk.deaths_squared_sum >= risk.deaths).all()
    assert (classes.deaths_squared_sum > classes.deaths).all()
    # The measured networks' other kinds of road have a row of their own, without kilometres,
    # and few deaths beside the two classes.
    other = risk[risk.road_class == road_class.OTHER_CLASS].set_index("year")
    assert set(other.index) == set(classes.year)
    assert other.billion_vehicle_km.isna().all() and other.deaths_per_bn_km.isna().all()
    assert (other.deaths < 0.05 * classes.groupby("year").deaths.sum()).all()
    assert set(risk.columns) == {
        "year",
        "road_class",
        "road_class_label",
        "billion_vehicle_km",
        "deaths",
        "deaths_squared_sum",
        "injury_crashes",
        "deaths_per_bn_km",
        "injury_crashes_per_bn_km",
    }


@traffic
def test_other_roads_split_the_other_row_by_kind_of_road_and_community() -> None:
    from dgt_stats import regions

    risk = road_class.class_risk()
    other = risk[risk.road_class == road_class.OTHER_CLASS].set_index("year").sort_index()
    kinds = road_class.other_roads()
    by_year = kinds.groupby("year")[["deaths", "injury_crashes"]].sum().sort_index()
    assert by_year.index.tolist() == other.index.tolist()
    assert by_year.deaths.tolist() == other.deaths.tolist()
    assert by_year.injury_crashes.tolist() == other.injury_crashes.tolist()
    assert set(kinds.road_type) <= set(road_class.OTHER_ROAD_TYPES)
    assert (
        kinds.road_type_label.tolist() == kinds.road_type.map(road_class.OTHER_ROAD_TYPES).tolist()
    )
    assert set(kinds.community) <= set(regions.COMMUNITIES)
    assert (kinds.deaths_numbered_road <= kinds.deaths).all() and (kinds.injury_crashes > 0).all()
    # DGT's "other" is not kept for minor roads: most of its deaths are on numbered roads, most of
    # those in the Basque records.
    coded = kinds[kinds.road_type == road_class.OTHER_ROAD_TYPE]
    basque = coded[coded.community == "Basque Country"]
    assert coded.deaths_numbered_road.sum() > coded.deaths.sum() / 2
    assert basque.deaths_numbered_road.sum() > coded.deaths_numbered_road.sum() / 2


@traffic
def test_conventional_roads_carry_the_most_risk_per_kilometre() -> None:
    risk = road_class.class_risk().pivot(
        index="year", columns="road_class", values="deaths_per_bn_km"
    )
    assert ((risk.conventional / risk.motorway) > 2.5).all()


@processed
def test_owner_codes_inside_the_coverage_are_stable_across_the_recodings() -> None:
    # In the Catalan records codes 4 (municipal) and 5 (other) take turns: code 5 in 2021 and
    # 2023-2025, code 4 in the other years. The coverage does not move with them.
    frame = road_class.crashes()
    interurban = frame[frame.zone == "interurban"]
    covered = interurban[interurban.in_km_coverage].groupby("ANYO").size()
    normal = covered.drop(index=[2020, 2021])
    assert normal.max() / normal.min() < 1.15
    catalan = interurban[dgt_coding.catalan(interurban)]
    share = catalan.groupby("ANYO").in_km_coverage.mean()
    assert share.max() - share.min() < 0.05


@processed
def test_the_catalan_owner_code_depends_on_the_outcome_and_the_coverage_does_not() -> None:
    coding = road_class.owner_coding()
    assert set(coding.region) == set(road_class.REGIONS.values())
    owners = ["owner_measured", "owner_municipal", "owner_other", "owner_not_specified"]
    assert (coding[owners].sum(axis=1) == coding.crashes).all()
    pooled = coding.groupby(["region", "fatal"]).sum(numeric_only=True)
    coded_away = (pooled.owner_municipal + pooled.owner_other) / pooled.crashes
    covered = pooled.in_km_coverage / pooled.crashes
    catalonia, rest = road_class.REGIONS[True], road_class.REGIONS[False]
    # Coded municipal or other: most non-fatal Catalan crashes, a quarter of fatal ones; elsewhere
    # the same small share of both.
    assert coded_away.loc[(catalonia, False)] > 0.6 > 0.3 > coded_away.loc[(catalonia, True)]
    assert abs(coded_away.loc[(rest, False)] - coded_away.loc[(rest, True)]) < 0.01
    # Read from the road's name, the coverage of fatal and non-fatal Catalan crashes is close,
    # as the owner code makes it elsewhere.
    assert abs(covered.loc[(catalonia, False)] - covered.loc[(catalonia, True)]) < 0.05
    assert abs(covered.loc[(rest, False)] - covered.loc[(rest, True)]) < 0.01
    # The two codes take turns in the Catalan records. Pooled over the rest of Spain the code for
    # another body never reaches twice the municipal code, although the Basque records alternate
    # the two as well, on a few hundred crashes a year (code 4 in 2017-2020, code 5 in 2016 and
    # from 2021).
    yearly = coding.groupby(["region", "year"])[["owner_municipal", "owner_other"]].sum()
    turns = yearly.loc[catalonia].owner_other > yearly.loc[catalonia].owner_municipal
    assert [int(year) for year in turns[turns].index] == [2021, 2023, 2024, 2025]
    assert not (yearly.loc[rest].owner_other > 2 * yearly.loc[rest].owner_municipal).any()


@processed
def test_catalan_numbered_roads_stay_in_the_coverage_in_every_year() -> None:
    """The Catalan records code a road's owner by the outcome, and in 2025 code most State roads as
    another body's; read by name, every interurban crash on a numbered road there (the city's
    rondes aside) is covered in every year, where as published most non-fatal ones were not."""
    frame = road_class.crashes()
    numbered = dgt_coding.numbered_network_road(frame).to_numpy(dtype=bool)
    rows = frame[numbered & (frame.zone == "interurban").to_numpy(dtype=bool)]
    assert rows.in_km_coverage.all()
    published = pd.to_numeric(rows.TITULARIDAD_VIA, errors="coerce").isin(
        road_class.KM_COVERAGE_OWNERS
    )
    by_year = published.groupby(rows.ANYO).mean()
    assert by_year.loc[:2024].between(0.25, 0.5).all() and by_year.loc[2025] < 0.1


@processed
def test_the_rondes_coded_as_urban_in_2025_are_read_as_interurban() -> None:
    frame = road_class.crashes()
    rondes = dgt_coding.rondes_coded_urban(frame).to_numpy(dtype=bool)
    assert rondes.sum() == 372 and set(frame.ANYO[rondes]) == {2025}
    assert frame.interurban[rondes].all() and (frame.zone[rondes] == "urban").all()
    assert (frame.interurban == (frame.zone == "interurban") | rondes).all()
