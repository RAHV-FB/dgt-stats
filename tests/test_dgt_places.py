"""The rules that read what DGT's crash records hold of each place, on made-up records and on the
processed table: the towns whose crashes they cover, the people admitted to hospital by city and the
jumps in the codes of every field."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dgt_stats import codes, dgt_coding, dgt_places, regions, risk_trends
from dgt_stats.paths import DGT_PROCESSED_CRASHES, TABLES_DIR

processed = pytest.mark.skipif(
    not DGT_PROCESSED_CRASHES.exists(),
    reason="run `python scripts/build_tables.py` first",
)
TABLES = ("dgt_audit_town_coverage", "dgt_audit_town_admissions", "dgt_audit_code_jumps")


def _crashes(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Crash records from groups of like ones: ``n`` copies of each row, a year's crashes of a town
    spread evenly over its months where the row names no month. Every field that the row leaves out
    is recorded and holds nobody."""
    base = {
        "COD_PROVINCIA": 29,
        "COD_MUNICIPIO": "29067",
        "ZONA_AGRUPADA": 2,
        "CONDICION_ILUMINACION": 1,
        "CONDICION_METEO": 1,
        "CONDICION_FIRME": 1,
        "TOTAL_MU24H": 0,
        "TOTAL_MU30DF": 0,
        "TOTAL_HG24H": 0,
        "TOTAL_HG30DF": 0,
    }
    out = []
    for row in rows:
        n = int(row["n"])
        record = base | {key: value for key, value in row.items() if key != "n"}
        months = [record["MES"]] * n if "MES" in record else [i % 12 + 1 for i in range(n)]
        out.append(pd.DataFrame([record] * n).assign(MES=months))
    return pd.concat(out, ignore_index=True)


def _town(code: str, counts: dict[int, int], **fields: object) -> list[dict[str, object]]:
    place = {"COD_PROVINCIA": int(code[:2]), "COD_MUNICIPIO": code}
    return [{"ANYO": year, "n": n, **place, **fields} for year, n in counts.items() if n]


# ------------------------------------------------------------------------------ the towns covered


def test_a_town_the_records_hardly_cover_in_a_year_is_low_that_year() -> None:
    frame = _crashes(
        [
            # Málaga: a third of 900 is 300, so 240 is low and 330 is not.
            *_town("29067", {2017: 240, 2018: 900, 2019: 330}),
            # Marbella never has 150 crashes in a year nor 600 in all: it is not read.
            *_town("29069", {2017: 10, 2018: 140, 2019: 100}),
            # Seville has 600 in all but no year with 150 or more, so no year of it can be low.
            *_town("41091", {year: 100 for year in (2017, 2018)}),
            *_town("41091", {2019: 60}),
            # Small towns share a code: they count in the community's total and name no town.
            *_town("00000", {year: 500 for year in (2017, 2018, 2019)}, COD_PROVINCIA=29),
            # An interurban crash is not one in a town.
            *_town("29067", {2017: 700}, ZONA_AGRUPADA=1),
        ]
    )
    coverage = dgt_places.town_coverage(frame)
    assert coverage[["name", "year", "crashes", "low_year"]].values.tolist() == [
        ["Málaga", 2017, 240, True],
        ["Málaga", 2018, 900, False],
        ["Málaga", 2019, 330, False],
    ]
    assert coverage.community.eq("Andalusia").all()
    assert coverage.community_crashes.tolist() == [850, 1_640, 990]
    assert (coverage[dgt_places.MONTHS].sum(axis=1) == coverage.crashes).all()


def test_catalan_records_with_placeholders_are_no_crash_of_a_town() -> None:
    late = {"TOTAL_MU30DF": 1} | {field: 999 for field in dgt_coding.PLACEHOLDER_FIELDS}
    frame = _crashes(
        [
            *_town("08019", {2024: 300, 2025: 300}, TOTAL_HG24H=0),
            *_town("08019", {2025: 2}, **late),
            *_town("08019", {2025: 12}, TOTAL_HG24H=1, TOTAL_HG30DF=2),
        ]
    )
    coverage = dgt_places.town_coverage(frame).set_index("year")
    assert coverage.crashes.to_dict() == {2024: 300, 2025: 312}
    assert coverage.severe_crashes.to_dict() == {2024: 0, 2025: 12}
    assert coverage.admitted.to_dict() == {2024: 0, 2025: 24}
    admissions = dgt_places.town_admissions(
        pd.concat([frame, _crashes(_town("08019", {2024: 90}, TOTAL_HG30DF=1))])
    ).set_index("year")
    assert admissions.crashes.to_dict() == {2024: 390, 2025: 312}


def test_a_month_far_under_the_months_around_it_is_thin_outside_the_lockdown() -> None:
    months = [
        {"ANYO": year, "MES": month, "n": 9 if (year, month) in {(2019, 9), (2020, 4)} else 40}
        for year in (2019, 2020)
        for month in range(1, 13)
    ]
    # A month with eleven crashes, over a quarter of the forty of each month around it, is not thin.
    months[1]["n"] = 11
    # Too few crashes in all years to read the months of the second town, though one has none.
    town = _town("29069", {2019: 200, 2020: 200})
    small = [
        {**row, "MES": month, "n": 0 if (row["ANYO"], month) == (2019, 5) else 17}
        for row in town
        for month in range(1, 13)
    ]
    frame = _crashes([row for row in [*months, *small] if row["n"]])
    coverage = dgt_places.town_coverage(frame)
    assert set(coverage.name) == {"Málaga", "Marbella"}
    thin = dgt_places.thin_months(coverage)
    assert thin[["name", "year", "month", "crashes", "around"]].values.tolist() == [
        ["Málaga", 2019, 9, 9, 40.0]
    ]
    assert coverage.set_index(["name", "year"]).thin_months.to_dict() == {
        ("Málaga", 2019): 1,
        ("Málaga", 2020): 0,
        ("Marbella", 2019): 0,
        ("Marbella", 2020): 0,
    }


def test_a_regions_crashes_move_only_through_the_towns_that_enter_or_leave_a_low_year() -> None:
    frame = _crashes(
        [
            # Santander enters the records in 2019; the rest of its community has fewer crashes.
            *_town("39075", {2018: 20, 2019: 400, 2020: 380}),
            *_town("00000", {2018: 600, 2019: 500, 2020: 100}, COD_PROVINCIA=39),
            # Málaga doubles without having been low: a change the rule leaves alone.
            *_town("29067", {2018: 400, 2019: 800, 2020: 800}),
            # Vigo leaves a low year, but its community has twenty times its crashes.
            *_town("36057", {2018: 20, 2019: 160, 2020: 150}),
            *_town("00000", {2018: 3_000, 2019: 3_000, 2020: 3_000}, COD_PROVINCIA=36),
        ]
    )
    moves = dgt_places.region_moves(dgt_places.town_coverage(frame))
    assert moves.drop(columns="share").values.tolist() == [
        ["Cantabria", 2019, ["Santander"], 620, 900, 380]
    ]
    assert moves.share.tolist() == pytest.approx([380 / 620])


def test_a_fall_that_leaves_the_severe_crashes_out_is_named_a_fall_in_recording() -> None:
    capitals = ["Vitoria-Gasteiz", "Bilbao"]
    months = [
        {"ANYO": year, "MES": month, "n": 40}
        for year in (2023, 2024, 2025)
        for month in range(1, 13)
        if (year, month) != (2025, 7)
    ]
    place = {"COD_PROVINCIA": 1, "COD_MUNICIPIO": "01059"}
    rows = [{**row, **place} for row in months]
    # Bilbao's crashes fall as much, those with a hospital admission with them.
    rows += _town("48020", {2023: 480, 2024: 480, 2025: 300})
    for code, severe in (("01059", (30, 32)), ("48020", (30, 18))):
        rows += _town(code, dict(zip((2024, 2025), severe)), TOTAL_HG24H=1, MES=3)
    # The others in Vitoria-Gasteiz fall by a third, on top of the month without any.
    frame = _crashes(rows)
    drop = frame.index[
        frame.COD_MUNICIPIO.eq("01059") & frame.ANYO.eq(2025) & frame.TOTAL_HG24H.eq(0)
    ][::3]
    coverage = dgt_places.town_coverage(frame.drop(index=drop))
    blank, kept = dgt_places.fall_recording(coverage, capitals, 2025)
    assert blank.values.tolist() == [["Vitoria-Gasteiz", 7, 40, 40, 2023]]
    assert kept.values.tolist() == [["Vitoria-Gasteiz", 30, 32, 480, 293]]
    # The same in running text. Bilbao's crashes fall by more, 192 against 185.
    month, severe = dgt_places.recording_evidence(coverage, capitals, 2025)
    assert month == (
        "Vitoria-Gasteiz's records hold no crash in towns in July 2025, against 40 to 40 in the "
        "Julys of 2023–2024"
    )
    assert severe == (
        "in Vitoria-Gasteiz the crashes with a death or a hospital admission within 24 hours go "
        "from 30 to 32 while the others go from 480 to 293"
    )
    # Read beside a town whose crashes all fall, by less, the text says that its fall is the largest.
    smaller = _crashes(
        _town("39075", {2023: 480, 2024: 480, 2025: 330})
        + _town("39075", {2024: 30, 2025: 20}, TOTAL_HG24H=1)
    )
    beside = dgt_places.town_coverage(pd.concat([frame.drop(index=drop), smaller]))
    towns = ["Santander", "Vitoria-Gasteiz"]
    assert dgt_places.recording_evidence(beside, towns, 2025) == [
        month,
        severe.replace("in Vitoria-Gasteiz", "in Vitoria-Gasteiz, where the fall is largest,"),
    ]
    # In a year without either, the records say nothing more of it.
    blank, kept = dgt_places.fall_recording(coverage, capitals, 2024)
    assert blank.empty and kept.empty
    assert dgt_places.recording_evidence(coverage, capitals, 2024) == []


# ------------------------------------------------------------------------ people admitted to hospital


def test_a_step_in_the_people_admitted_is_a_fall_that_the_crashes_do_not_share() -> None:
    def city(code: str, crashes: tuple[int, int], admitted: tuple[int, int]) -> list[dict]:
        return [
            row
            for year, n, people in zip((2018, 2019), crashes, admitted)
            for row in (
                *_town(code, {year: people}, TOTAL_HG30DF=1),
                *_town(code, {year: n - people}),
            )
        ]

    frame = _crashes(
        [
            # Madrid: the crashes hold and the people admitted halve.
            *city("28079", (2_000, 1_980), (200, 100)),
            # Barcelona: both halve, so the people admitted per crash do not change.
            *city("08019", (2_000, 1_000), (200, 100)),
            # Sevilla: the people admitted per crash halve, and the crashes fall by 15%.
            *city("41091", (2_000, 1_700), (200, 85)),
            # Zaragoza: the crashes hold and the people admitted fall by a quarter.
            *city("50297", (2_000, 2_000), (200, 150)),
            # Bilbao: fewer than two thirds as many people, which so few let chance explain.
            *city("48020", (600, 600), (60, 39)),
            # Valencia: too few people admitted in the first year to compare.
            *city("46250", (600, 600), (40, 5)),
        ]
    )
    admissions = dgt_places.town_admissions(frame)
    assert sorted(admissions.name.unique()) == [
        "Barcelona",
        "Bilbao",
        "Madrid",
        "Sevilla",
        "Zaragoza",
    ]
    pairs = admissions[admissions.compared].set_index("name")
    assert pairs.year.eq(2019).all()
    assert pairs.ratio.round(3).to_dict() == {
        "Barcelona": 1.0,
        "Madrid": 0.505,
        "Sevilla": 0.5,
        "Bilbao": 0.65,
        "Zaragoza": 0.75,
    }
    # Bilbao's fall alone would pass a test of one pair at 5%, and there are five.
    assert 0.05 / 5 < pairs.loc["Bilbao", "p_value"] < 0.05
    assert pairs.loc["Sevilla", "p_value"] < 0.05 / 5
    assert admissions[admissions.step].name.tolist() == ["Madrid"]
    (step,) = dgt_places.admission_steps(admissions).itertuples()
    assert (step.crashes_before, step.crashes) == (2_000, 1_980)
    assert (step.admitted_before, step.admitted) == (200, 100)
    assert step.at_former_rate == pytest.approx(198)
    first = admissions.set_index(["name", "year"]).loc[("Madrid", 2018), dgt_places.MONTHS]
    assert step.last_months == first.iloc[-4:].sum()


def _admissions(steps: dict[tuple[str, int], tuple[int, int, int, int]]) -> pd.DataFrame:
    """A table of people admitted with the steps given: ``{(city, year): (crashes and people
    admitted the year before, the same that year)}``."""
    rows = []
    for (name, year), (crashes_before, admitted_before, crashes, admitted) in steps.items():
        for when, held, people, step in (
            (year - 1, crashes_before, admitted_before, False),
            (year, crashes, admitted, True),
        ):
            months = dict.fromkeys(dgt_places.MONTHS, people / 12)
            row = {"name": name, "year": when, "crashes": held, "admitted": people, "step": step}
            rows.append(row | months)
    return pd.DataFrame(rows)


def test_a_trends_step_is_the_largest_after_its_first_year() -> None:
    admissions = _admissions(
        {
            ("Madrid", 2019): (1_000, 200, 1_000, 100),
            ("Valencia", 2016): (1_000, 160, 1_000, 80),
            ("Bilbao", 2013): (1_000, 900, 1_000, 100),
            ("Sevilla", 2023): (1_000, 500, 1_000, 100),
        }
    )
    # Bilbao's comes with the trend's first year, so the trend holds one side of it alone, and
    # Seville's after its last.
    assert dgt_places.trend_step(admissions, 2013, 2019)["name"] == "Madrid"
    assert dgt_places.trend_step(admissions, 2013, 2018)["name"] == "Valencia"
    with pytest.raises(ValueError, match="no city's people admitted step down within 2020-2022"):
        dgt_places.trend_step(admissions, 2020, 2022)


def test_the_trend_without_its_step_keeps_the_citys_former_rate_in_its_last_year() -> None:
    admissions = _admissions({("Madrid", 2019): (1_000, 200, 1_100, 100)})
    # The city would have had 220 people admitted at its rate of 2018, 120 more than it records.
    level = pd.Series([round(1_000 * 0.98**n) for n in range(7)], index=range(2013, 2020))
    published = level.copy()
    published.loc[2019] -= 120
    with_step = risk_trends.fit_segment(published.index.to_numpy(), published.to_numpy(), None)
    without = dgt_places.trend_without_step(admissions, published, 2013, 2019)
    assert without.annual_change == pytest.approx(-0.02, abs=2e-4)
    assert with_step.annual_change < without.annual_change
    # A series on its trend has the least scatter the fit allows, that of chance alone.
    assert without.dispersion == 1 < with_step.dispersion
    # The years outside the trend change nothing, and the caller's counts are left as they were.
    longer = pd.concat([pd.Series({2012: 5_000.0}), published, pd.Series({2020: 1.0})])
    again = dgt_places.trend_without_step(admissions, longer, 2013, 2019)
    assert again.annual_change == pytest.approx(without.annual_change)
    assert published.loc[2019] == pytest.approx(level.loc[2019] - 120)
    # A step before the last year would need the rate of the years after it, which nothing shows.
    with pytest.raises(ValueError, match="in 2019, is not in the trend's last year"):
        dgt_places.trend_without_step(admissions, longer, 2013, 2020)


# ----------------------------------------------------------------------------- the codes of a field


def test_the_scan_finds_a_jump_in_any_field_place_and_year() -> None:
    assert set(dgt_places.SCANNED) == set(codes.CATEGORICAL_COLUMNS) - {"COD_PROVINCIA"}
    fields = {field: 1 for field in dgt_places.SCANNED}

    def place(code: str, year: int, n: int, **changed: object) -> dict[str, object]:
        province = {"COD_PROVINCIA": int(code[:2]), "COD_MUNICIPIO": code}
        return {"ANYO": year, "n": n, **province, **fields, **changed}

    flags = {field: 999 for field in codes.PRIORI_COLUMNS}
    frame = _crashes(
        [
            # Málaga's weather goes from recorded to an empty cell for 600 of 1,000 crashes.
            place("29067", 2019, 1_000),
            place("29067", 2020, 400),
            place("29067", 2020, 600, CONDICION_METEO=np.nan),
            # Madrid's right-of-way flags go to 999 together: one jump out and one in.
            place("28079", 2019, 800),
            place("28079", 2020, 800, **flags),
            # The rest of the two provinces, so large that neither province's shares jump.
            place("29069", 2019, 9_000),
            place("29069", 2020, 9_000),
            place("00000", 2019, 9_000, COD_PROVINCIA=28),
            place("00000", 2020, 9_000, COD_PROVINCIA=28),
            # A quarter of Sevilla's crashes, which is 250 in 2020 but 125 at the 500 of 2019.
            place("41091", 2019, 500),
            place("41091", 2020, 750),
            place("41091", 2020, 250, NUDO=2),
            # 190 of Zaragoza's crashes, 19 points.
            place("50297", 2019, 1_000),
            place("50297", 2020, 810),
            place("50297", 2020, 190, NUDO=2),
        ]
    )
    jumps = dgt_places.code_jumps(frame)
    columns = ["level", "name", "year", "field", "code", "with_code_before", "with_code", "moved"]
    assert jumps[columns].values.tolist() == [
        ["municipality", "Madrid", 2020, dgt_places.RIGHT_OF_WAY, "1", 800, 0, 800],
        ["municipality", "Madrid", 2020, dgt_places.RIGHT_OF_WAY, "999", 0, 800, 800],
        ["municipality", "Málaga", 2020, "CONDICION_METEO", dgt_places.EMPTY_CODE, 0, 600, 600],
        ["municipality", "Málaga", 2020, "CONDICION_METEO", "1", 1_000, 400, 600],
    ]
    assert jumps.share_before.tolist() == [1.0, 0.0, 0.0, 1.0]
    assert jumps.share.tolist() == [0.0, 1.0, 0.6, 0.4]


def test_a_town_without_a_name_stops_the_tables() -> None:
    with pytest.raises(ValueError, match=r"TOWN_NAMES: \['12345'\]"):
        dgt_places.town_names(pd.Series(["28079", "12345"]))


# --------------------------------------------------------------------------------- DGT's own records


@pytest.fixture(scope="module")
def coverage() -> pd.DataFrame:
    return dgt_places.town_coverage()


@processed
def test_the_towns_the_records_hardly_cover_in_a_year(coverage: pd.DataFrame) -> None:
    low = coverage[coverage.low_year]
    largest = coverage.groupby("municipality").crashes.max()
    assert int((largest >= dgt_places.COVERED_CRASHES).sum()) == 95
    assert (len(low), low.municipality.nunique()) == (96, 32)
    assert low[low.year.ne(2020)].municipality.nunique() == 31
    assert low.groupby("community").municipality.nunique().to_dict() == {
        "Andalusia": 9,
        "Basque Country": 1,
        "Canary Islands": 3,
        "Cantabria": 1,
        "Castile and León": 3,
        "Castile-La Mancha": 1,
        "Catalonia": 5,
        "Galicia": 1,
        "Madrid": 2,
        "Murcia": 1,
        "Valencian Community": 5,
    }
    assert dgt_places.widest_ranges(coverage, 3).values.tolist() == [
        ["Málaga", 2016, 49, 2025, 3_155],
        ["Las Palmas de Gran Canaria", 2017, 7, 2019, 808],
        ["Elche", 2021, 10, 2023, 790],
    ]
    thin = dgt_places.thin_months(coverage)
    assert len(thin) == 46 == int(coverage.thin_months.sum())
    assert thin.loc[thin.name.eq("Sevilla"), ["year", "month", "crashes"]].values.tolist() == [
        [2023, 9, 33],
        [2023, 10, 26],
    ]
    # The crashes in towns of each region are the records' own, whatever towns the table names.
    recodings = pd.read_csv(TABLES_DIR / "dgt_audit_recodings.csv").set_index("year")
    total = coverage.drop_duplicates(["community", "year"]).groupby("year").community_crashes.sum()
    assert set(coverage.community) == set(regions.COMMUNITIES)
    assert total.to_dict() == recodings.urban_crashes.to_dict()


@processed
def test_the_regions_whose_crashes_in_towns_move_with_the_towns_covered(
    coverage: pd.DataFrame,
) -> None:
    moves = dgt_places.region_moves(coverage)
    assert moves[["community", "year", "towns", "before", "after"]].values.tolist() == [
        ["Andalusia", 2018, ["Málaga", "Mijas"], 10_153, 11_286],
        ["Canary Islands", 2019, ["Las Palmas de Gran Canaria"], 1_521, 2_526],
        ["Cantabria", 2019, ["Santander"], 104, 302],
        ["Castile and León", 2020, ["Burgos"], 1_645, 1_055],
        ["Castile and León", 2021, ["Salamanca", "Burgos"], 1_055, 1_487],
        ["Galicia", 2019, ["Vigo"], 1_520, 1_744],
        ["Valencian Community", 2020, ["Elche", "Orihuela"], 4_491, 2_924],
        ["Valencian Community", 2022, ["Elche", "Gandia", "Alicante"], 4_257, 5_953],
    ]


@processed
def test_what_the_records_show_of_the_basque_capitals_fall_of_2025(coverage: pd.DataFrame) -> None:
    falls = dgt_coding.basque_town_falls(dgt_coding.recodings_by_year())
    (fall,) = falls
    blank, kept = dgt_places.fall_recording(coverage, list(fall["capitals"]), fall["year"])
    assert blank.values.tolist() == [["Donostia/San Sebastián", 7, 51, 92, 2016]]
    assert sorted(kept.values.tolist()) == [
        ["Donostia/San Sebastián", 38, 45, 467, 288],
        ["Vitoria-Gasteiz", 37, 40, 426, 239],
    ]
    # Bilbao's records show neither, and the text does not name it.
    evidence = dgt_places.recording_evidence(coverage, list(fall["capitals"]), fall["year"])
    assert len(evidence) == 2 and "Bilbao" in fall["capitals"]
    assert not any("Bilbao" in clause for clause in evidence)
    assert "where the fall is largest" in evidence[1]
    assert evidence[1].endswith("go from 75 to 85 while the others go from 893 to 527")


@processed
def test_what_madrid_citys_step_does_to_the_trend_of_the_people_admitted() -> None:
    admissions = dgt_places.town_admissions()
    panel = pd.read_csv(TABLES_DIR / "risk_annual_panel.csv").set_index("year")
    counts = panel.hospitalised_30d
    first, last = risk_trends.SCATTER_YEARS
    published = risk_trends.fit_segment(
        np.arange(first, last + 1), counts.loc[first:last].to_numpy(dtype=float), None
    )
    step = dgt_places.trend_step(admissions, first, last)
    assert (step["name"], step.year) == ("Madrid", 2019)
    assert (step.admitted, round(step.at_former_rate, 1)) == (560, 910.9)
    without = dgt_places.trend_without_step(admissions, counts, first, last)
    assert round(100 * published.annual_change, 2) == -2.12
    assert round(100 * without.annual_change, 2) == -1.72
    assert (round(published.dispersion, 2), round(without.dispersion, 2)) == (7.70, 5.67)
    assert published.df == without.df == 5


@processed
def test_the_cities_whose_people_admitted_step_down() -> None:
    admissions = dgt_places.town_admissions()
    assert (int(admissions.compared.sum()), admissions.municipality.nunique()) == (88, 17)
    steps = dgt_places.admission_steps(admissions)
    assert steps[["name", "year", "crashes_before", "crashes", "admitted_before", "admitted"]][
        :
    ].values.tolist() == [
        ["Madrid", 2019, 11_413, 11_288, 921, 560],
        ["Valencia", 2023, 2_427, 2_647, 316, 85],
        ["Valencia", 2018, 1_979, 2_069, 205, 106],
    ]
    assert steps[["last_months", "first_months"]].values.tolist() == [
        [319, 174],
        [124, 17],
        [63, 32],
    ]
    # Outside those three no city's people admitted per crash fall by a third with crashes that
    # hold, but for one whose fall chance among so many pairs explains.
    third = admissions[
        admissions.compared & (admissions.ratio < 1 - dgt_places.STEP_FALL) & ~admissions.step
    ]
    assert third[["name", "year"]].values.tolist() == [["L'Hospitalet de Llobregat", 2025]]


@processed
@pytest.mark.parametrize("name", TABLES)
def test_the_committed_tables_are_what_the_records_give(name: str) -> None:
    path = TABLES_DIR / f"{name}.csv"
    if not path.exists():
        pytest.skip("run `python scripts/microdata.py analyse` first")
    build = getattr(dgt_places, name.removeprefix("dgt_audit_"))
    text = {"municipality": str, "place": str, "code": str}
    committed = pd.read_csv(path, dtype={k: v for k, v in text.items()})
    pd.testing.assert_frame_equal(build(), committed, check_dtype=False, rtol=1e-5)


@processed
def test_the_scan_of_the_codes_finds_changes_the_study_names_elsewhere() -> None:
    jumps = dgt_places.code_jumps()
    outside = jumps[jumps.community.ne("Catalonia")]
    assert (len(jumps), len(outside)) == (1070, 458)
    found = set(zip(jumps.name, jumps.year, jumps.field))
    for change in (
        ("Madrid", 2019, "CONDICION_METEO"),  # the city's weather is recorded from then
        ("Lleida", 2021, "CONDICION_VIENTO"),  # every Catalan crash with strong wind
        ("Girona", 2023, "TITULARIDAD_VIA"),  # the Catalan streets' owner
        ("Barcelona", 2021, "VISIB_RESTRINGIDA_POR"),  # "other restrictions" for "unknown"
        ("Barcelona", 2024, "TIPO_VIA"),  # the city's streets as roads of another type
        ("Bilbao", 2021, "SENTIDO_1F"),  # the direction "unknown"
        ("Madrid", 2025, "ISLA"),  # the island code 0, which DGT's dictionary does not list
    ):
        assert change in found, change
    # No field moves between the days of the week, whose codes no body changes.
    assert "DIA_SEMANA" not in set(jumps.field)
    assert not set(codes.PRIORI_COLUMNS) & set(jumps.field)
