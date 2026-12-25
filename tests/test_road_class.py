import numpy as np
import pandas as pd
import pytest

from dgt_stats import dgt_coding, dictionary, road_class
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
            # Outside the Catalan and Basque provinces the owner code alone decides, whatever the
            # road's name.
            (28, "28079", "M-30", 4, False),
            (46, "46250", "CV-35", 5, False),
            (3, "03014", "N-332", 1, True),
            (31, "31201", "N-121-A", 5, False),
        ],
        columns=["COD_PROVINCIA", "COD_MUNICIPIO", "CARRETERA", "TITULARIDAD_VIA", "covered"],
    )
    covered = road_class.km_coverage(roads)
    assert covered.tolist() == roads.covered.tolist()
    # The road types read the one rule the coverage share reads, and keep no name rule of their
    # own.
    assert covered.equals(dgt_coding.on_measured_network(roads))
    assert not any(hasattr(road_class, name) for name in ("NUMBERED_ROAD", "CITY_RONDES"))


def test_basque_coverage_reads_a_numbered_road_from_its_name() -> None:
    # The Basque rule sits beside the Catalan one in the seam both the road types and the coverage
    # share read.
    assert dgt_coding.BASQUE_PROVINCES == (1, 20, 48)
    assert dgt_coding.basque_numbered_road in dgt_coding.NAME_RULES
    roads = pd.DataFrame(
        [
            # Basque crashes on numbered roads count whatever the owner code: the N- roads coded
            # to another body from 2021, the roads coded municipal in 2017-2020.
            (48, "48020", "N-634", 5, True),
            (20, "20069", "N-1", 5, True),
            (48, "48020", "A-8", 4, True),
            (20, "20069", "GI-636", 4, True),
            (1, "01059", "A-2124", 4, True),
            (48, "48020", "BI-631", 3, True),
            (1, "01059", "AP-68", 2, True),
            # Roads the records do not name keep the owner code.
            (48, "48020", "No inventariada", 5, False),
            (20, "20069", "NO INVENTARIADA", 3, True),
            # The same names outside the Basque provinces keep the owner code.
            (9, "09059", "AP-1", 4, False),
            (39, "39075", "N-634", 5, False),
        ],
        columns=["COD_PROVINCIA", "COD_MUNICIPIO", "CARRETERA", "TITULARIDAD_VIA", "covered"],
    )
    assert road_class.km_coverage(roads).tolist() == roads.covered.tolist()
    numbered = ["N-634", " a-8", "AP-68", "BI-3651", "GI-2632", "A-2625", "N-121-A", "N-I"]
    unnumbered = ["NO INVENTARIADA", "S/D", "C-17", "BU-556", "NA-1", "LR-123", None]
    for names, expected in ((numbered, True), (unnumbered, False)):
        frame = pd.DataFrame({"COD_PROVINCIA": 48, "CARRETERA": pd.Series(names, dtype="string")})
        assert (dgt_coding.basque_numbered_road(frame) == expected).all()
    # The same numbered names outside the Basque provinces are not read by this rule.
    outside = pd.DataFrame({"COD_PROVINCIA": 39, "CARRETERA": pd.Series(numbered, dtype="string")})
    assert not dgt_coding.basque_numbered_road(outside).any()


def test_one_pattern_says_which_road_names_carry_a_number() -> None:
    """The counts of the coding audits and of the roads outside the two classes read the same one,
    so a page cannot print two numbers of "crashes on numbered roads" that differ in it."""
    assert road_class.NUMBERED_NAME is dgt_coding.NUMBERED_NAME
    names = pd.DataFrame({"CARRETERA": ["RM-D14", "EX-A1", "LU-P-1611", "CV103", "PAM-VILLAZ"]})
    assert list(dgt_coding._named(names, dgt_coding.NUMBERED_NAME)) == [True] * 4 + [False]
    assert list(road_class.numbered_name(names.CARRETERA)) == [True] * 4 + [False]


def test_numbered_names_anywhere_carry_a_number() -> None:
    numbered = pd.Series(
        ["N-634", "BI-637", "A-2128", "LU-P-1601", "RM-E22", "EX-A1", "CV103", "N-II", "n-iia "]
    )
    unnumbered = pd.Series(
        ["No inventariada", "S/D", "LE-SN", "CV-S/D", "CAMINO DE", "PISTA FORE", "C.S. XIV", "340"]
    )
    assert road_class.numbered_name(numbered).all()
    assert not road_class.numbered_name(unnumbered).any()
    assert not road_class.numbered_name(pd.Series([None], dtype=object)).any()
    # The table's own definition of the names says the same.
    entry = dictionary.TABLES["dgt_audit_detectors"].columns["numbered_crashes"]
    assert "number alone" not in entry and "second group of letters" in entry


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
    # The deaths where the same roads run through a town are counted beside the rate, not in it.
    with_crossings = classes.deaths + classes.deaths_urban_crossings
    assert np.allclose(
        classes.deaths_per_bn_km_with_crossings, with_crossings / classes.billion_vehicle_km
    )
    assert other.deaths_per_bn_km_with_crossings.isna().all()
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
        "deaths_urban_crossings",
        "deaths_per_bn_km_with_crossings",
    }


@traffic
def test_the_deaths_on_urban_crossings_are_counted_by_the_rule_of_the_networks() -> None:
    """The deaths left out of the rates because the Ministry does not say whether its kilometres
    include the stretches where its networks run through a town."""
    risk = road_class.class_risk().set_index(["year", "road_class"])
    years = sorted(set(risk.index.get_level_values("year")))
    crossings = road_class.crossing_crashes(years)
    assert set(crossings.ZONA.astype(int)) == {dgt_coding.URBAN_CROSSING_ZONE}
    assert not crossings.interurban.any() and crossings.in_km_coverage.all()
    # None of them is in a numerator, and every row of the table holds its own.
    assert crossings.index.intersection(road_class.measured_crashes(years).index).empty
    assert risk.deaths_urban_crossings.sum() == crossings.TOTAL_MU30DF.sum()
    # A few dozen a year, almost all on conventional roads; by the owner's code alone the Catalan
    # and Basque ones on numbered roads would be missed.
    conventional = risk.deaths_urban_crossings.xs("conventional", level="road_class")
    assert conventional.between(15, 50).all()
    assert risk.deaths_urban_crossings.xs("motorway", level="road_class").max() <= 2
    owners = pd.to_numeric(crossings.TITULARIDAD_VIA, errors="coerce")
    by_owner = crossings[owners.isin(road_class.KM_COVERAGE_OWNERS)]
    assert by_owner.TOTAL_MU30DF.sum() < crossings.TOTAL_MU30DF.sum()
    # The rest of the networks' crashes in towns on the two classes' kinds of road are on urban
    # motorways, and no column has their deaths: one to four a year, all on autovías.
    frame = road_class.crashes()
    rest = frame[
        frame.ANYO.isin(years)
        & frame.in_km_coverage
        & ~frame.interurban
        & frame.kind_of_road.isin(road_class.RISK_CLASS_OF)
        & ~frame.index.isin(crossings.index)
    ]
    assert set(rest.ZONA.astype(int)) == {dgt_coding.URBAN_MOTORWAY_ZONE}
    assert rest.groupby("ANYO").TOTAL_MU30DF.sum().reindex(years).between(1, 4).all()
    assert set(rest.kind_of_road[rest.TOTAL_MU30DF > 0]) == {"autovia"}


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


@traffic
def test_the_placeholder_records_count_their_deaths_and_no_crash() -> None:
    # The 14 Catalan records of 2025 with placeholders for the crash's circumstances count as
    # deaths and not as crashes: in the classes their deaths count, by the road they are coded to,
    # and they count as no injury crash. Three of them name a numbered road on the measured networks
    # (the AP-7, the A-2 and the C-25); the other eleven name none.
    frame = road_class.crashes()
    held = ~frame.crash
    assert int(held.sum()) == 14 and set(frame.ANYO[held]) == {2025}
    measured = road_class.measured_crashes([2025])
    assert sorted(measured.CARRETERA[~measured.crash]) == ["A-2", "AP-7", "C-25"]
    risk = road_class.class_risk()
    latest = risk[risk.year == 2025]
    assert latest.deaths.sum() == measured.TOTAL_MU30DF.sum()
    assert latest.injury_crashes.sum() == measured.crash.sum() == len(measured) - 3
    coding = road_class.owner_coding()
    catalan = coding[(coding.year == 2025) & (coding.region == "Catalonia")]
    interurban = frame[(frame.ANYO == 2025) & (frame.zone == "interurban")]
    assert catalan.crashes.sum() == int((dgt_coding.catalan(interurban) & interurban.crash).sum())


@processed
def test_no_numbered_basque_or_catalan_road_falls_outside_the_coverage() -> None:
    frame = road_class.crashes()
    interurban = frame[frame.zone == "interurban"]
    catalan = interurban[dgt_coding.catalan(interurban)]
    assert catalan[dgt_coding.numbered_network_road(catalan)].in_km_coverage.all()
    basque = interurban[dgt_coding.basque(interurban)]
    numbered = dgt_coding.basque_numbered_road(basque)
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
    basque = frame[(frame.zone == "interurban") & dgt_coding.basque(frame)]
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
    basque = frame[(frame.zone == "interurban") & dgt_coding.basque(frame)]
    province = pd.to_numeric(basque.COD_PROVINCIA, errors="coerce")
    name = basque.CARRETERA.astype("string").str.strip().str.upper()
    unnamed = ~dgt_coding.basque_numbered_road(basque)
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
    assert int(owner.eq(3).sum()) == 863 and int(owner.eq(dgt_coding.OTHER_OWNER).sum()) == 8
    assert int(those[~those.in_km_coverage].TOTAL_MU30DF.sum()) == 1
    two_provinces = basque[province.isin([1, 20])].groupby("ANYO").size()
    assert int(two_provinces.loc[2016]) == 1239
    assert int((unnamed & province.isin([1, 20]) & (basque.ANYO == 2017)).sum()) == 20
