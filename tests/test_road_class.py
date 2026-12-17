import pandas as pd
import pytest

from dgt_stats import road_class
from dgt_stats.paths import DGT_PROCESSED_CRASHES, ROAD_TRAFFIC_PATH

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
            # Catalan crashes coded municipal (4) or other (5) on numbered roads count.
            (8, "C-17", 4, True),
            (17, "N-II", 5, True),
            (8, "BV-5001", 4, True),
            (43, "TP-2031", 5, True),
            (25, "C-1412A", 4, True),
            # Barcelona's rondes and roads without a number keep the owner code.
            (8, "B-10", 4, False),
            (8, "B-20", 1, True),
            (8, "No inventariada", 5, False),
            (8, "S/D", 2, True),
            # Outside the Catalan and Basque provinces the owner code alone decides, whatever the
            # road's name.
            (28, "M-30", 4, False),
            (46, "CV-35", 5, False),
            (3, "N-332", 1, True),
            (31, "N-121-A", 5, False),
        ],
        columns=["COD_PROVINCIA", "CARRETERA", "TITULARIDAD_VIA", "covered"],
    )
    assert road_class.km_coverage(roads).tolist() == roads.covered.tolist()
    numbered = pd.Series(["C-31", "N-IIA", "GIP-4031", "LV-9132"])
    unnumbered = pd.Series(["B-10", "B-20Z", "CV-35", "No inventariada", "S/D"])
    assert road_class.numbered_road(numbered).all()
    assert not road_class.numbered_road(unnumbered).any()


def test_basque_coverage_reads_a_numbered_road_from_its_name() -> None:
    assert road_class.BASQUE_PROVINCES == (1, 20, 48)
    roads = pd.DataFrame(
        [
            # Basque crashes on numbered roads count whatever the owner code: the N- roads coded
            # to another body from 2021, the roads coded municipal in 2017-2020.
            (48, "N-634", 5, True),
            (20, "N-1", 5, True),
            (48, "A-8", 4, True),
            (20, "GI-636", 4, True),
            (1, "A-2124", 4, True),
            (48, "BI-631", 3, True),
            (1, "AP-68", 2, True),
            # Roads the records do not name keep the owner code.
            (48, "No inventariada", 5, False),
            (20, "NO INVENTARIADA", 3, True),
            # The same names outside the Basque provinces keep the owner code.
            (9, "AP-1", 4, False),
            (39, "N-634", 5, False),
        ],
        columns=["COD_PROVINCIA", "CARRETERA", "TITULARIDAD_VIA", "covered"],
    )
    assert road_class.km_coverage(roads).tolist() == roads.covered.tolist()
    numbered = pd.Series(["N-634", " a-8", "AP-68", "BI-3651", "GI-2632", "A-2625", "N-121-A"])
    unnumbered = pd.Series(["NO INVENTARIADA", "S/D", "C-17", "BU-556", "NA-1", "LR-123", None])
    assert road_class.basque_numbered_road(numbered).all()
    assert not road_class.basque_numbered_road(unnumbered).any()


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
    assert set(risk.year) == set(km.index) & set(range(2016, 2025))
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
    # In the Catalan records codes 4 (municipal) and 5 (other) take turns: code 5 in 2021, 2023
    # and 2024, code 4 in the other years. The coverage does not move with them.
    frame = road_class.crashes()
    interurban = frame[frame.zone == "interurban"]
    covered = interurban[interurban.in_km_coverage].groupby("ANYO").size()
    normal = covered.drop(index=[2020, 2021])
    assert normal.max() / normal.min() < 1.15
    catalan = interurban[road_class.catalan(interurban)]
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
    assert [int(year) for year in turns[turns].index] == [2021, 2023, 2024]
    assert not (yearly.loc[rest].owner_other > 2 * yearly.loc[rest].owner_municipal).any()


@processed
def test_no_numbered_basque_or_catalan_road_falls_outside_the_coverage() -> None:
    frame = road_class.crashes()
    interurban = frame[frame.zone == "interurban"]
    catalan = interurban[road_class.catalan(interurban)]
    assert catalan[road_class.numbered_road(catalan.CARRETERA)].in_km_coverage.all()
    basque = interurban[road_class.basque(interurban)]
    numbered = road_class.basque_numbered_road(basque.CARRETERA)
    # Most Basque interurban crashes are on numbered roads, and none of those falls outside.
    assert numbered.mean() > 0.9
    assert basque[numbered].in_km_coverage.all()
    # Read from the owner code alone, the share of Basque crashes covered falls when the N- roads
    # change code; read from the name as well, it stays put.
    owner = pd.to_numeric(basque.TITULARIDAD_VIA, errors="coerce")
    by_owner = owner.isin(road_class.KM_COVERAGE_OWNERS).groupby(basque.ANYO).mean()
    covered = basque.groupby("ANYO").in_km_coverage.mean()
    assert by_owner.max() - by_owner.min() > 0.1
    assert covered.max() - covered.min() < 0.02


@processed
def test_the_basque_owner_code_follows_the_year_and_the_coverage_does_not() -> None:
    coding = road_class.basque_owner_coding()
    assert list(dict.fromkeys(coding.road_group)) == list(road_class.BASQUE_ROAD_GROUPS)
    assert (
        coding.road_group_label.tolist()
        == coding.road_group.map(road_class.BASQUE_ROAD_GROUPS).tolist()
    )
    owners = [*road_class.OWNER_COLUMNS, "owner_not_specified"]
    assert (coding[owners].sum(axis=1) == coding.crashes).all()
    frame = road_class.crashes()
    basque = frame[(frame.zone == "interurban") & road_class.basque(frame)]
    by_year = coding.groupby("year")[["crashes", "deaths"]].sum()
    assert by_year.crashes.tolist() == basque.groupby("ANYO").size().tolist()
    assert by_year.deaths.tolist() == basque.groupby("ANYO").TOTAL_MU30DF.sum().tolist()
    # The N- roads: the provincial councils' code up to 2020, another body's from 2021.
    n_roads = coding[coding.road_group == "N"].set_index("year")
    before, after = n_roads.loc[:2020], n_roads.loc[2021:]
    assert (before.owner_provincial > 0.85 * before.crashes).all()
    assert (before.owner_other == 0).all()
    assert (after.owner_other > 0.99 * after.crashes).all()
    # The municipal code: about a tenth of the interurban crashes on numbered roads in 2017-2020,
    # almost none in the other years.
    numbered = (
        coding[coding.road_group != "unnumbered"]
        .groupby("year")[["crashes", "owner_municipal", "in_km_coverage"]]
        .sum()
    )
    municipal = numbered.owner_municipal / numbered.crashes
    assert municipal.loc[2017:2020].between(0.05, 0.15).all()
    assert (municipal.drop(index=range(2017, 2021)) < 0.01).all()
    # Every crash on a numbered road is covered; roads the records do not name keep the owner code.
    assert (numbered.in_km_coverage == numbered.crashes).all()
    unnumbered = coding[coding.road_group == "unnumbered"]
    measured = unnumbered[["owner_state", "owner_region", "owner_provincial"]].sum(axis=1)
    assert (unnumbered.in_km_coverage == measured).all()
    assert (coding.deaths_in_km_coverage <= coding.deaths).all()


@processed
def test_the_2016_alava_and_gipuzkoa_records_leave_most_roads_unnamed() -> None:
    # The third group is what the records say, not what the road is: in 2016 it holds crashes on
    # numbered roads the records leave unnamed.
    label = road_class.BASQUE_ROAD_GROUPS["unnumbered"]
    assert "do not name" in label and "without a number" not in label
    frame = road_class.crashes()
    basque = frame[(frame.zone == "interurban") & road_class.basque(frame)]
    province = pd.to_numeric(basque.COD_PROVINCIA, errors="coerce")
    name = basque.CARRETERA.astype("string").str.strip().str.upper()
    unnamed = ~road_class.basque_numbered_road(basque.CARRETERA)
    # In Álava and Gipuzkoa most crashes are on unnamed roads in 2016 and few in the other years:
    # no crash is on a GI- road that year, and in Álava none on an A- road but the A-1.
    for code in (1, 20):
        share = unnamed[province == code].groupby(basque.ANYO[province == code]).mean()
        assert share.loc[2016] > 0.5
        assert (share.drop(index=2016) < 0.1).all()
    gi_roads = name.str.startswith("GI-").fillna(False).groupby(basque.ANYO).sum()
    assert gi_roads.loc[2016] == 0 and (gi_roads.drop(index=2016) > 300).all()
    alava_2016 = name[(province == 1) & (basque.ANYO == 2016)]
    assert set(alava_2016[alava_2016.str.startswith("A-").fillna(False)]) == {"A-1"}
    # There the owner code alone decides, and it puts almost all of them on a provincial council's
    # road: the numbers docs/data_sources.md gives.
    those = basque[province.isin([1, 20]) & unnamed & (basque.ANYO == 2016)]
    owner = pd.to_numeric(those.TITULARIDAD_VIA, errors="coerce")
    assert (those.in_km_coverage == owner.isin(road_class.KM_COVERAGE_OWNERS)).all()
    assert len(those) == 871 and int(those.in_km_coverage.sum()) == 863
    assert int(owner.eq(3).sum()) == 863 and int(owner.eq(road_class.OTHER_OWNER).sum()) == 8
    assert int(those[~those.in_km_coverage].TOTAL_MU30DF.sum()) == 1
    two_provinces = basque[province.isin([1, 20])].groupby("ANYO").size()
    assert int(two_provinces.loc[2016]) == 1239
    assert int((unnamed & province.isin([1, 20]) & (basque.ANYO == 2017)).sum()) == 20
