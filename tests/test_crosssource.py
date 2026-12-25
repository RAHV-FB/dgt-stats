"""Where the regional files meet DGT's records: totals at a shared level, never a matched record."""

import pandas as pd
import pytest

from dgt_stats.microdata import barcelona, catalonia, crosssource
from dgt_stats.paths import DGT_PROCESSED_CRASHES, TABLES_DIR

KEY = barcelona.KEY
DGT_COLUMNS = [
    "ANYO",
    "MES",
    "COD_MUNICIPIO",
    "TOTAL_VICTIMAS_24H",
    "TOTAL_HG24H",
    "TOTAL_HL24H",
    "TOTAL_MU24H",
    "TOTAL_MU30DF",
]


def _sources(monkeypatch: pytest.MonkeyPatch, tmp_path, dgt_rows, crashes, people) -> None:
    path = tmp_path / "dgt.parquet"
    frame = pd.DataFrame(dgt_rows, columns=DGT_COLUMNS)
    frame["COD_MUNICIPIO"] = frame.COD_MUNICIPIO.astype("string")
    frame.to_parquet(path)
    monkeypatch.setattr(crosssource, "DGT_PROCESSED_CRASHES", path)
    monkeypatch.setattr(barcelona, "read_crashes", lambda: crashes)
    monkeypatch.setattr(barcelona, "read_people", lambda: people)


def _crashes(months: list[int], year: int = 2025, **counts: list[int]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {KEY: [f"C{i}" for i in range(len(months))], "year": year, "month": months}
    )
    for column in ("n_victims", "n_deaths", "n_serious_injuries", "n_minor_injuries"):
        frame[column] = counts.get(column, [0] * len(months))
    return frame


def test_barcelona_meets_dgt_s_records_of_the_city_in_monthly_totals_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    city = "08019"
    dgt_rows = [
        (2025, 1, city, 2, 1, 1, 0, 0),
        (2025, 1, city, 1, 0, 0, 1, 1),
        # Another municipality of the province, and another year of the city: left out.
        (2025, 1, "08101", 3, 0, 3, 0, 0),
        (2024, 2, city, 1, 0, 1, 0, 0),
        # A record that counts only a death after the first day: a crash record, but without a
        # victim within 24 hours.
        (2025, 2, city, 0, 0, 0, 0, 1),
    ]
    crashes = _crashes(
        [1, 1, 2, 3],
        n_victims=[1, 2, 0, 1],
        n_serious_injuries=[0, 1, 0, 1],
        n_minor_injuries=[1, 1, 0, 0],
    )
    people = pd.DataFrame(
        {
            KEY: ["C0", "C0", "C1", "C1", "C2", "C3"],
            "victimisation": [
                barcelona.REFUSED_CARE,
                "uninjured",
                barcelona.REFUSED_CARE,
                "serious_hospital_over_24h",
                "uninjured",
                barcelona.DIED_AFTER_24H,
            ],
            "injury_severity": ["minor", "uninjured", "minor", "serious", "uninjured", "fatal"],
        }
    )
    _sources(monkeypatch, tmp_path, dgt_rows, crashes, people)
    out = crosssource.barcelona_vs_dgt()
    # One row per month of the force's year, whatever months either source lacks, and no column
    # that could identify a crash.
    assert out.columns.tolist() == crosssource.BCN_VS_DGT_COLUMNS
    assert out.month.tolist() == list(range(1, 13)) and set(out.year) == {2025}
    by_month = out.set_index("month")
    january, february, march = by_month.loc[1], by_month.loc[2], by_month.loc[3]
    assert january.dgt_crashes == 2 and january.dgt_crashes_with_victim_24h == 2
    assert january.dgt_victims_24h == 3 and january.dgt_deaths_24h == 1
    assert february.dgt_crashes == 1 and february.dgt_crashes_with_victim_24h == 0
    assert february.dgt_deaths_30d == 1 and february.dgt_victims_24h == 0
    # The force's side: crashes without a victim count among those it attended only; the people
    # who refused care, and the crashes whose every casualty refused it, are counted apart.
    assert (january.gu_crashes, january.gu_crashes_with_victim) == (2, 2)
    assert january.gu_refused_care == 2 and january.gu_crashes_refused_care_only == 1
    assert (february.gu_crashes, february.gu_crashes_with_victim) == (1, 0)
    assert march.gu_serious_injuries == 1 and march.gu_deaths_after_24h == 1
    assert by_month.drop(index=[1, 2, 3]).drop(columns="year").eq(0).all().all()


def test_a_year_without_dgt_records_of_the_city_stops_the_comparison(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    crashes = _crashes([1], year=2026, n_victims=[1], n_minor_injuries=[1])
    people = pd.DataFrame({KEY: ["C0"], "victimisation": ["minor_hospital_up_to_24h"]})
    people["injury_severity"] = "minor"
    _sources(monkeypatch, tmp_path, [(2025, 1, "08019", 1, 0, 1, 0, 0)], crashes, people)
    with pytest.raises(ValueError, match="no crash of Barcelona city"):
        crosssource.barcelona_vs_dgt()


def test_the_comparison_holds_the_force_s_own_counts() -> None:
    path = TABLES_DIR / "bcn_vs_dgt_month.csv"
    if not path.exists():
        pytest.skip("run `python scripts/microdata.py analyse` first (bcn_vs_dgt_month.csv)")
    table = pd.read_csv(path)
    checks = pd.read_csv(TABLES_DIR / "mq_bcn_count_semantics.csv").set_index("check").value
    assert table.columns.tolist() == crosssource.BCN_VS_DGT_COLUMNS
    assert len(table) == 12 * table.year.nunique()
    total = table.sum()
    assert total.gu_crashes == int(checks["crashes"])
    assert total.gu_crashes - total.gu_crashes_with_victim == int(
        checks["blank cells in Numero_victimes"]
    )
    assert total.gu_deaths_24h == int(checks["deaths in the crash table (Numero_morts)"])
    assert total.gu_serious_injuries == int(checks["serious injuries in the crash table"])
    assert total.gu_slight_injuries == int(
        checks["minor injuries in the crash table (Numero_lesionats_lleus)"]
    )
    assert total.gu_deaths_after_24h == int(checks["persons recorded as died after 24 h"])
    assert total.gu_victims == total.gu_deaths_24h + total.gu_serious_injuries + (
        total.gu_slight_injuries
    )
    # DGT's records of the city: every record an injury crash; one without a victim within 24
    # hours counts only a death after the first day.
    assert (table.dgt_crashes >= table.dgt_crashes_with_victim_24h).all()
    assert (table.dgt_deaths_30d >= table.dgt_deaths_24h).all()
    assert (
        table.dgt_victims_24h
        == table.dgt_deaths_24h + table.dgt_hospitalised_24h + table.dgt_not_hospitalised_24h
    ).all()


def _yearly(years: list[int], compared: list[tuple], reference: list[tuple]) -> pd.DataFrame:
    """DGT rows as ``road_type_by_year`` writes them, (crashes, fatal crashes) a year: the same
    counts on motorways and dual carriageways, against conventional roads."""
    rows = [
        (crosssource.DGT_SOURCE, year, label, *counts)
        for label, values in (
            ("motorway", compared),
            ("dual carriageway", compared),
            ("conventional road", reference),
        )
        for year, counts in zip(years, values, strict=True)
    ]
    return pd.DataFrame(rows, columns=["source", "year", "label", "crashes", "fatal_crashes"])


def test_the_road_type_ratios_follow_the_rule_of_the_pooled_speed_ratios() -> None:
    # The study widens a ratio pooled over years for the scatter between them by one rule. Given
    # the speed ratios' own yearly counts, this table's function must give their published ratios,
    # dispersions and intervals.
    names = ("speed_severity", "speed_severity_pooled")
    if not all((TABLES_DIR / f"{name}.csv").exists() for name in names):
        pytest.skip("run `python scripts/analyse.py tables` first")
    yearly, pooled = (pd.read_csv(TABLES_DIR / f"{name}.csv") for name in names)
    pooled = pooled[pooled.totals_source.eq("pooled")].set_index("road_type")
    assert len(pooled) == 4 and pooled.dispersion.gt(1).any()
    for road_type, expected in pooled.iterrows():
        first, last = (int(year) for year in expected.year.split("-"))
        rows = yearly[yearly.road_type.eq(road_type) & yearly.year.between(first, last)]
        speed = list(zip(rows.speed_crashes, rows.speed_deaths))
        other = list(zip(rows.other_crashes, rows.other_deaths))
        ratios = crosssource.road_type_ratios(_yearly(list(rows.year), speed, other))
        found = ratios[ratios.reference.eq("conventional road")].iloc[0]
        for column, theirs in (
            ("ratio", "rate_ratio"),
            *((name, name) for name in ("ratio_low", "ratio_high", "dispersion", "df")),
        ):
            assert found[column] == pytest.approx(expected[theirs], rel=1e-8), (road_type, column)
        # The p-value is that of the same test: below 0.05 exactly when the interval excludes 1.
        assert (found.p_value < 0.05) == (not found.ratio_low <= 1 <= found.ratio_high)


def test_a_road_type_missing_from_a_year_stops_the_ratios() -> None:
    table = _yearly([2016, 2017], [(100, 20), (90, 18)], [(600, 100), (650, 110)])
    assert crosssource.road_type_ratios(table).df.tolist() == [1, 1, 1, 1]
    table = table[~(table.label.eq("dual carriageway") & table.year.eq(2017))]
    with pytest.raises(ValueError, match="lack dual carriageway or conventional road"):
        crosssource.road_type_ratios(table)


def test_the_committed_road_type_ratios_come_from_the_yearly_counts() -> None:
    names = ("cat_road_type_by_year", "cat_dgt_road_type_ratios")
    if not all((TABLES_DIR / f"{name}.csv").exists() for name in names):
        pytest.skip("run `python scripts/microdata.py analyse` first")
    yearly, ratios = (pd.read_csv(TABLES_DIR / f"{name}.csv") for name in names)
    again = crosssource.road_type_ratios(yearly)
    assert ratios.columns.tolist() == again.columns.tolist() and len(ratios) == 4
    text = ["road_type", "reference", "years"]
    assert ratios[text].equals(again[text])
    numbers = ratios.columns.drop(text)
    assert ratios[numbers].to_numpy(float) == pytest.approx(
        again[numbers].to_numpy(float), rel=1e-5
    )
    # The crashes on DGT's other roads join the reference of the second row of each pair only.
    dgt = yearly[yearly.source.eq("DGT")].groupby("label")[["crashes", "fatal_crashes"]].sum()
    plain, wider = (rows for _, rows in ratios.groupby("reference", sort=False))
    assert set(plain.crashes_reference) == {dgt.crashes["conventional road"]}
    assert set(wider.crashes_reference) == {dgt.crashes[["conventional road", "other"]].sum()}


def test_the_committed_late_deaths_come_from_dgt_s_records() -> None:
    # The Catalan layer gives the years, those both sources hold. Reading it while it is missing
    # would build it under data/, so the test skips then.
    path = TABLES_DIR / "cat_dgt_late_deaths.csv"
    if not all(file.exists() for file in (path, DGT_PROCESSED_CRASHES, catalonia.PROCESSED)):
        pytest.skip("run `python scripts/microdata.py build` and `analyse` first")
    table, again = pd.read_csv(path), crosssource.late_deaths()
    assert table.columns.tolist() == again.columns.tolist()
    shares = [column for column in table if "share_" in column]
    assert len(shares) == 3
    assert table.drop(columns=shares).equals(again.drop(columns=shares))
    assert table[shares].to_numpy() == pytest.approx(again[shares].to_numpy(), rel=1e-5)
