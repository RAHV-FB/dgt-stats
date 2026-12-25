"""The EMEF ingestion, harmonisation, distance model and exposure estimator.

These read the raw files under ``data/raw/emef`` (committed), so they run everywhere. They guard
against the errors the exposure analysis is most exposed to: a year missing, a respondent counted
twice, a passenger counted as a driver, the wrong weight, an age group mislabelled, people without
trips left out of a denominator, and a distance outside its band.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from dgt_stats.emef import distance, exposure, ingest, publication
from dgt_stats.emef import variables as v
from dgt_stats.paths import MANIFEST, PROJECT_ROOT


@pytest.fixture(scope="module")
def people() -> pd.DataFrame:
    return ingest.persons()


@pytest.fixture(scope="module")
def trips() -> pd.DataFrame:
    return ingest.trips()


def test_every_check_passes() -> None:
    checks = ingest.validate()
    assert set(checks.year) == set(v.YEARS)
    failed = checks[~checks.passed]
    assert failed.empty, failed.to_string()


def test_no_estimate_is_made_when_a_check_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    # The readers every estimate goes through run the checks first and stop on a failed one.
    failing = pd.DataFrame(
        [{"year": 2024, "check": "sample size", "passed": False, "detail": "forced to fail"}]
    )
    monkeypatch.setattr(ingest, "validate", lambda: failing)
    ingest.checked.cache_clear()
    try:
        with pytest.raises(ValueError, match="EMEF checks failed"):
            ingest.trips()
    finally:
        monkeypatch.undo()
        ingest.checked.cache_clear()
    assert len(ingest.trips()) > 100_000


def _spanish(value: float, decimals: int = 0) -> str:
    """A number as the survey's documents print it: 19.819,6 or 4.644.923."""
    return f"{value:,.{decimals}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def test_typed_survey_figures_are_in_the_archived_documents() -> None:
    import pymupdf

    def page(path, number: int) -> str:
        with pymupdf.open(path) as document:
            return " ".join(document[number - 1].get_text().split())

    # The published results the microdata reproduce, each on the page of its year's executive
    # summary that its source names; every summary archived has its figures.
    summaries = {
        int(path.parent.name): path
        for path in ingest.RAW_EMEF_DIR.glob("*/emef_*_executive_summary.pdf")
    }
    assert set(summaries) == set(ingest.PUBLISHED) == {2024, 2025}
    for year, published in ingest.PUBLISHED.items():
        for name, value, source in published:
            number = int(re.search(r"p\. (\d+)", source).group(1))
            assert _spanish(value, 1) in page(summaries[year], number), (year, name, source)
    summary = summaries[2024]
    # The 2024 summary's distances that check the distance model (``emef/distance.py``): the mean
    # straight-line trip (p. 41) and the daily straight-line km per person by age (p. 52).
    mean_trip = _spanish(distance.REPORT_2024_STRAIGHT_LINE_KM, 1)
    assert f"és de {mean_trip} km" in page(summary, 41)
    daily = page(summary, 52)
    for age, value in distance.REPORT_2024_DAILY_STRAIGHT_KM.items():
        assert f"{_spanish(value, 1)} km" in daily, age
    # The universes of 2019-2024 and the 2024 sample.
    universes = page(summary, 10)
    for year in range(2019, 2025):
        assert _spanish(v.UNIVERSE[year][0]) in universes, year
    assert f"TOTAL SIMMB {_spanish(v.UNIVERSE[2024][1])}" in page(summary, 87)
    assert f"TOTAL {_spanish(v.UNIVERSE[2025][1])}" in page(summaries[2025], 78)
    # Every edition's universe and final sample, after its territorial scope and theoretical
    # sample, in Table 1 of the archived technical document of May 2026 (pages 3 and 4).
    document = ingest.RAW_EMEF_DIR / "docs" / "emef_technical_document_2025.pdf"
    table = page(document, 3) + " " + page(document, 4)
    assert set(v.UNIVERSE) == set(v.YEARS)
    scope = {}
    for year, (population, sample) in v.UNIVERSE.items():
        numbers = (re.escape(_spanish(population)), re.escape(_spanish(sample)))
        row = re.search(rf"{year} ([^0-9]*) {numbers[0]} [\d.]+ {numbers[1]}(?![\d.])", table)
        assert row, year
        scope[year] = row[1]
    # The area: that of the integrated fares (STI), then the province of Barcelona.
    assert [y for y in v.YEARS if scope[y].endswith("(Prov. Barcelona)")] == list(
        range(v.PROVINCE_FROM, v.YEARS[-1] + 1)
    )
    fares = {y: scope[y] for y in v.YEARS if y < v.PROVINCE_FROM}
    assert fares == {
        **dict.fromkeys((2014, 2015, 2016), "STI"),
        **dict.fromkeys((2017, 2018), "STI ampliat al Berguedà"),
    }
    # The 2014-2018 universes and final samples, Taula 4 of the methodology report.
    table = page(ingest.RAW_EMEF_DIR / "docs" / "emef_methodology_2003_2018.pdf", 17)
    for year in range(2014, 2019):
        population, sample = v.UNIVERSE[year]
        numbers = (re.escape(_spanish(population)), re.escape(_spanish(sample)))
        assert re.search(rf"{year} [^0-9]*{numbers[0]} [\d.]+ {numbers[1]} ", table), year


def test_the_manifest_and_the_documents_name_each_edition_s_area() -> None:
    described = pd.read_csv(MANIFEST).set_index("path").description
    for year in v.YEARS:
        text = described[f"emef/{year}/emef_{year}_trips.csv"]
        fares = "resident in the area of the integrated fare system (STI)" in text
        assert fares == (year < v.PROVINCE_FROM), year
        assert ("extended to the Berguedà" in text) == (year in (2017, 2018)), year
    area = (
        f"The editions of {v.YEARS[0]}-{v.PROVINCE_FROM - 1} cover the area of the ATM's integrated "
        "fare system (STI), extended to the Berguedà in 2017 and 2018; those since "
        f"{v.PROVINCE_FROM} cover the province of Barcelona, the ATM's planning area."
    )
    # And nowhere else is the later area given, as that of every edition.
    for name in ("data_sources.md", "DRIVER_AGE_EXPOSURE.md"):
        text = " ".join((PROJECT_ROOT / "docs" / name).read_text(encoding="utf-8").split())
        assert text.count(area) == text.count("planning area") == 1, name


def test_every_year_is_present_with_both_files(people: pd.DataFrame, trips: pd.DataFrame) -> None:
    assert sorted(people.year.unique()) == list(v.YEARS)
    assert sorted(trips.year.unique()) == list(v.YEARS)
    for year in v.YEARS:
        assert ingest.raw_path(year, "dictionary").exists()


def test_respondents_and_trips_are_unique(people: pd.DataFrame, trips: pd.DataFrame) -> None:
    assert not people.duplicated(["year", "person_id"]).any()
    assert not trips.duplicated(["year", "person_id", "trip_order"]).any()


def test_people_without_trips_are_kept(people: pd.DataFrame) -> None:
    for year, group in people.groupby("year"):
        assert (group.n_trips == 0).sum() > 500, year
        assert not group.loc[group.n_trips == 0, "drove_car"].any()


@pytest.mark.parametrize("year", sorted(ingest.PUBLISHED))
def test_published_figures_are_reproduced(year: int) -> None:
    # Every figure is printed to one decimal, so the microdata must give it to within 0.05.
    table = ingest.reproduce(year)
    assert (table.difference.abs() <= 0.05).all(), table.to_string()


def test_the_editions_are_the_raw_directories_and_the_estimates_pool_the_latest_three() -> None:
    kept = sorted(int(p.name) for p in ingest.RAW_EMEF_DIR.iterdir() if p.name.isdigit())
    assert list(v.YEARS) == kept and kept[-1] == 2025
    assert exposure.CONTEMPORARY_YEARS == tuple(kept[-3:]) == (2023, 2024, 2025)
    # Every edition has its layout, read from its own dictionary.
    for table in (
        v.UNIVERSE,
        v.AGE_COLUMN,
        v.SEX_COLUMN,
        v.EMPLOYMENT_COLUMN,
        v.EMPLOYMENT_LABELS_BY_YEAR,
        v.PROFESSIONAL_COLUMN,
        v.WORK_TRIPS_COLUMN,
        v.REPORTED_TRIPS_COLUMN,
    ):
        assert set(table) == set(v.YEARS)


def _dictionary_labels(year: int, unit: str, name: str) -> dict[int, str]:
    """The value labels of ``name`` in the ``unit`` sheet (DESP or IND) of a year's dictionary."""
    labels = pd.read_excel(
        ingest.raw_path(year, "dictionary"), sheet_name=f"Valors de variable_{unit}", header=0
    )
    labels["Variable"] = labels["Variable"].ffill()
    rows = labels[labels["Variable"].astype(str).str.strip() == name]
    return {int(float(k)): str(t).strip() for k, t in zip(rows.iloc[:, 1], rows.iloc[:, 2])}


def test_2025_codes_read_as_the_2025_dictionary_gives_them() -> None:
    # The car-driving frequency is renamed and keeps 2024's eight-point scale and no-answer code.
    frequency = _dictionary_labels(2025, "IND", "OG_02_4")
    assert frequency == _dictionary_labels(2024, "IND", "V08_4")
    assert set(frequency) == set(ingest.FREQUENCY_SCALES["eight_point"]) | {99}
    assert v.CAR_DRIVER_FREQUENCY[2025] == ("OG_02_4", "eight_point")
    # The means of transport keep 2024's codes, 1-25, 98 and 99, and the file uses no other.
    trips = ingest.read_raw(2025, "trips")
    for column in ("V03G", "V03H", "V03I"):
        modes = _dictionary_labels(2025, "DESP", column)
        assert modes == _dictionary_labels(2024, "DESP", column), column
        assert set(modes) == set(range(1, 26)) | {98, 99}, column
        assert set(ingest._code(trips[column]).dropna().astype(int)) <= set(modes), column
    # The seven distance bands, unchanged, and the distance itself in metres.
    bands = _dictionary_labels(2025, "DESP", "DISTANCIA_ORTO_REC_R1")
    assert bands == _dictionary_labels(2024, "DESP", "DISTANCIA_ORTO_REC_R1")
    assert set(bands) == set(v.DISTANCE_BANDS)
    # Employment in the respondent file takes a scheme of its own: the pre-retired apart, so home
    # duties, student and other move up one code; the reader follows the 2025 dictionary.
    employment = _dictionary_labels(2025, "IND", "V01A")
    assert employment[4].startswith("Pre-jubilat") and employment[6] == "Estudiant"
    assert set(employment) == set(v.EMPLOYMENT_LABELS_2025) | {v.EMPLOYMENT_MISSING[2025]}
    assert _dictionary_labels(2024, "IND", "V01A")[4] == "Tasques de la llar"


def test_the_car_licence_is_read_where_an_edition_asks_it(people: pd.DataFrame) -> None:
    # The car-licence question is asked in 2016 (V21A) and again in 2025 (S05B, 1 yes, 2 no);
    # V21 is another question in the editions between. The 2025 blanks, all aged 16-29, stay
    # missing.
    assert v.LICENCE_COLUMN == {2016: "V21A", 2025: "S05B"}
    assert _dictionary_labels(2025, "IND", "S05B") == {1: "Sí", 2: "No"}
    latest = people[people.year == 2025]
    counts = latest.car_licence.value_counts(dropna=False)
    assert (int(counts[True]), int(counts[False]), int(latest.car_licence.isna().sum())) == (
        7_618,
        2_188,
        303,
    )
    assert set(latest[latest.car_licence.isna()].age4) == {"16-29"}
    asked = set(v.LICENCE_COLUMN)
    assert people[~people.year.isin(asked)].car_licence.isna().all()


def test_2025_respondent_columns_match_the_trip_file() -> None:
    raw_people = ingest.read_raw(2025, "persons").set_index("ID")
    raw_trips = ingest.read_raw(2025, "trips").drop_duplicates("ID").set_index("ID")
    common = raw_trips.index
    assert (raw_people.loc[common, "S02_R3"] == raw_trips["S02_R3"]).all()
    assert (raw_people.loc[common, "COMARCA"] == raw_trips["COMARCA"]).all()
    # The respondent file's V01A, read by its own scheme, and the trip file's V01D1, read by
    # 2024's, agree respondent by respondent on the employed, the unemployed and students.
    people = raw_people.loc[common, "V01A"].astype(int).map(v.EMPLOYMENT_LABELS_2025)
    trip = raw_trips["V01D1"].astype(int).map(v.EMPLOYMENT_LABELS)
    for label in ("employed", "unemployed", "student"):
        assert ((people == label) == (trip == label)).all(), label
    assert (people == "employed").sum() > 5000


def test_the_2025_distance_is_read_in_kilometres_inside_its_band(trips: pd.DataFrame) -> None:
    year = trips[trips.year == v.STRAIGHT_LINE_FROM]
    # 428 trips have neither the distance nor its band, as the 2025 summary says it leaves out.
    assert int(year.straight_line_km.isna().sum()) == 428
    assert (year.straight_line_km.isna() == year.distance_band.isna()).all()
    assert trips[trips.year < v.STRAIGHT_LINE_FROM].straight_line_km.isna().all()
    banded = year.dropna(subset=["straight_line_km"])
    low = banded.distance_band.astype(int).map(lambda b: v.DISTANCE_BANDS[b][0])
    high = banded.distance_band.astype(int).map(lambda b: v.DISTANCE_BANDS[b][1])
    assert ((banded.straight_line_km >= low) & (banded.straight_line_km < high)).all()


def test_the_band_model_is_checked_against_the_distance_itself() -> None:
    table = exposure.band_validation()
    measures = ["measured_mean_km", "model_mean_km", "model_to_measured"]
    _assert_publishable(table, "sample_trips", measures)
    every = table[table.age4 == exposure.ALL_AGES].set_index("distance_band")
    # Each band's measured and modelled mean distances lie inside the band.
    for code, label in exposure.BAND_LABELS.items():
        low, high = v.DISTANCE_BANDS[code]
        row = every.loc[label]
        assert low <= row.measured_mean_km < high and low <= row.model_mean_km < high, label
    # The cells add up: every band's trips are all bands' trips, every age's all ages'.
    assert (
        every.loc[exposure.ALL_BANDS, "sample_trips"]
        == every.drop(index=exposure.ALL_BANDS).sample_trips.sum()
    )
    by_age = table[(table.distance_band == exposure.ALL_BANDS) & (table.age4 != exposure.ALL_AGES)]
    assert by_age.sample_trips.sum() == every.loc[exposure.ALL_BANDS, "sample_trips"]
    assert set(table.years) == {str(v.STRAIGHT_LINE_FROM)}


@pytest.mark.parametrize("year", v.YEARS)
def test_car_driver_is_code_12_in_every_dictionary(year: int) -> None:
    labels = pd.read_excel(
        ingest.raw_path(year, "dictionary"), sheet_name="Valors de variable_DESP", header=None
    ).iloc[1:]
    labels[0] = labels[0].ffill()
    modes = labels[labels[0].astype(str).str.strip() == "V03G"]
    label = {int(float(k)): str(t) for k, t in zip(modes[1], modes[2]) if str(k) != "nan"}
    assert label[v.MODE_CAR_DRIVER].lower().startswith("cotxe com a conductor")
    assert label[v.MODE_CAR_PASSENGER].lower().startswith("cotxe com a acompanyant")


def test_passengers_are_not_drivers(trips: pd.DataFrame) -> None:
    passenger_only = trips.car_passenger & ~trips.car_driver
    assert passenger_only.sum() > 10_000
    stages = trips.loc[passenger_only, ["mode1", "mode2", "mode3"]]
    assert not stages.eq(v.MODE_CAR_DRIVER).any(axis=None)


def test_age_groups_are_harmonised_without_splitting(people: pd.DataFrame) -> None:
    early = people[people.year < v.AGE4_FROM]
    late = people[people.year >= v.AGE4_FROM]
    assert set(early.age3) == {"16-29", "30-64", "65+"}
    assert early.age4.isna().all()
    assert set(late.age4) == {"16-29", "30-44", "45-64", "65+"}
    collapsed = late.age4.replace({"30-44": "30-64", "45-64": "30-64"})
    assert (collapsed == late.age3).all()
    # Nothing finer than 65 and over exists in any public file.
    assert not any("75" in str(label) for label in people.age_group.unique())


def test_2024_renamed_respondent_columns_match_the_trip_file() -> None:
    raw_people = ingest.read_raw(2024, "persons").set_index("ID")
    raw_trips = ingest.read_raw(2024, "trips").drop_duplicates("ID").set_index("ID")
    common = raw_trips.index
    assert (raw_people.loc[common, "S02"] == raw_trips["S02_R3"]).all()
    assert (raw_people.loc[common, "COMARCA"] == raw_trips["COMARCA"]).all()
    assert (raw_people.loc[common, "V01A"] == raw_trips["V01D1"]).all()


def test_weights_are_respondent_expansion_factors(people: pd.DataFrame) -> None:
    totals = people.groupby("year").weight.sum()
    for year, (population, _) in v.UNIVERSE.items():
        assert abs(totals[year] - population) < 1


def test_truncated_mean_stays_inside_its_band() -> None:
    rng = np.random.default_rng(1)
    mu = rng.normal(1.5, 1.5, 2000)
    sigma = rng.uniform(0.2, 1.5, 2000)
    for low, high in v.DISTANCE_BANDS.values():
        mean = distance.truncated_lognormal_mean(
            mu, sigma, np.full_like(mu, low), np.full_like(mu, high)
        )
        assert (mean >= low).all() and (mean <= high).all()


def _synthetic_trips(n: int = 400) -> tuple[np.ndarray, ...]:
    """Interval-censored trips drawn from the distance model, with both open edges: the first band
    starts at zero and the last has no upper edge."""
    rng = np.random.default_rng(7)
    x = np.column_stack([np.ones(n), rng.normal(size=n), rng.integers(0, 2, n)])
    log_duration = rng.normal(2.5, 0.5, n)
    log_km = x @ np.array([2.0, 1.5, -0.3]) + np.exp(-0.7 + 0.1 * log_duration) * rng.normal(size=n)
    edges = np.log([0.5, 2.0, 5.0, 10.0, 50.0, 100.0])
    band = np.searchsorted(edges, log_km)
    log_low = np.concatenate([[-np.inf], edges])[band]
    log_high = np.concatenate([edges, [np.inf]])[band]
    assert np.isinf(log_low).any() and np.isinf(log_high).any()
    return x, log_duration, log_low, log_high


def test_the_distance_likelihoods_derivatives_are_its_own() -> None:
    # The analytic gradient and Hessian must match central finite differences.
    data = _synthetic_trips()
    theta = np.array([1.8, 1.2, -0.1, -0.5, 0.05])
    step = 1e-6
    either_side = [
        (
            distance.negative_log_likelihood(theta + e, *data),
            distance.negative_log_likelihood(theta - e, *data),
        )
        for e in np.eye(len(theta)) * step
    ]
    slopes = [(up[0] - down[0]) / (2 * step) for up, down in either_side]
    curves = [(up[1] - down[1]) / (2 * step) for up, down in either_side]
    _, gradient = distance.negative_log_likelihood(theta, *data)
    np.testing.assert_allclose(gradient, slopes, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(distance.hessian(theta, *data), curves, rtol=1e-6, atol=1e-6)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_the_distance_fit_does_not_depend_on_the_order_of_its_sums() -> None:
    # Processors and thread counts add the trips up in different orders, and so does the same data
    # set in another order. L-BFGS-B alone stops at points up to 1e-9 apart on these trips, and
    # 7e-7 apart on the survey's. The infinite edges of the first and last bands raise no warning.
    data = _synthetic_trips(5000)
    fitted = distance._maximise(*data)
    for seed in range(3):
        order = np.random.default_rng(seed).permutation(len(data[0]))
        again = distance._maximise(*(part[order] for part in data))
        np.testing.assert_allclose(again, fitted, rtol=0, atol=1e-13)


def test_a_distance_fit_that_does_not_settle_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(distance, "NEWTON_STEP", -1.0)  # no step is that short
    with pytest.raises(RuntimeError, match="did not settle"):
        distance._maximise(*_synthetic_trips())


def test_the_distance_model_is_fitted_to_its_optimum(trips: pd.DataFrame) -> None:
    # At the optimum the likelihood's gradient vanishes, up to the rounding of a sum over the
    # trips (about 2e-11). L-BFGS-B alone left 0.005, and with finite-difference gradients and the
    # default tolerances it stopped further away still, at a point that depended on the processor.
    model = exposure.driving_model()
    measured = trips[trips.year >= v.DISTANCE_FROM]
    driving = measured[distance.mode_group(measured) == "driving"]
    driving = driving[driving.distance_band.notna()]
    _, gradient = distance.negative_log_likelihood(
        np.concatenate([model.beta, model.gamma]),
        *distance.likelihood_data(driving, model.columns),
    )
    assert len(driving) == model.n
    assert np.abs(gradient).max() < 1e-8


def _stages(*modes: tuple[int | None, ...], year: int = 2024) -> pd.DataFrame:
    rows = [dict(zip(("mode1", "mode2", "mode3"), (*mode, None, None))) for mode in modes]
    return pd.DataFrame(rows).assign(year=year).astype({"mode1": "Int64"})


def test_every_trip_has_a_means_of_transport_with_a_group() -> None:
    """Public transport first, then driving; a stage by another means (98) or an unrecorded one (99)
    gives the trip no group of the report's unless another stage does."""
    walk, cycle = (distance.MODE_GROUP_CODES[name][0] for name in ("walking", "cycling"))
    drive, ride = (distance.MODE_GROUP_CODES[name][0] for name in ("driving", "transit"))
    trips = _stages(
        (walk,), (walk, cycle), (cycle, drive), (drive, ride), (98,), (walk, 98), (98, drive), (99,)
    )
    assert list(distance.mode_group(trips)) == [
        "walking",
        "cycling",
        "driving",
        "transit",
        "other",
        "other",
        "driving",
        "unknown",
    ]


def test_a_means_of_transport_with_no_group_raises() -> None:
    """An unlisted code, or a trip with no stage, is not taken for a walk."""
    walk = distance.MODE_GROUP_CODES["walking"][0]
    with pytest.raises(ValueError, match=r"means of transport with no group: \[77\]"):
        distance.mode_group(_stages((walk,), (walk, 77)))
    # The other private vehicle of the editions from 2022 has a code that the edition of 2021 lacks.
    later = {code for group in distance.MODE_GROUP_CODES.values() for code in group}
    early = {code for group in distance.MODE_GROUP_CODES_TO_2021.values() for code in group}
    (added,) = later - early
    assert list(distance.mode_group(_stages((added,), year=2022))) == ["driving"]
    with pytest.raises(ValueError, match=rf"no group: \[{added}\]"):
        distance.mode_group(_stages((added,), year=2021))
    with pytest.raises(ValueError, match="trips with no means of transport"):
        distance.mode_group(_stages((walk,), (None,)))


def test_distance_model_reproduces_the_report_for_driving() -> None:
    table = distance.validate_against_report().set_index("measure")
    driving = table.loc["mean straight-line km per trip: driving"]
    assert abs(driving.relative_difference) < 0.02
    for age in ("16-29", "30-64", "65+"):
        assert abs(table.loc[f"daily road km per mobile person: {age}"].relative_difference) < 0.1


def test_distance_model_reproduces_every_benchmark_the_reports_give_for_motor_trips() -> None:
    table = distance.validate_against_report().set_index("measure")
    # The model is fitted for driving and public transport; walking and cycling are not used.
    used = table[~table.index.str.contains("walking|cycling")]
    assert len(used) == 11
    assert (used.relative_difference.abs() < 0.1).all(), used.to_string()
    assert (table.n > 100).all()


def test_rates_use_every_respondent_as_denominator() -> None:
    frame = pd.DataFrame(
        {
            "year": [2024] * 4,
            "stratum": ["a"] * 4,
            "age4": ["65+"] * 4,
            "weight": [1.0, 1.0, 1.0, 1.0],
            "drove": [True, False, False, False],
            "car_trips": [2.0, 0.0, 0.0, 0.0],
            "car_km": [40.0, 0.0, 0.0, 0.0],
            "car_minutes": [60.0, 0.0, 0.0, 0.0],
        }
    )
    row = exposure.estimates(frame, ["age4"], np.ones((4, 5))).iloc[0]
    assert row.share_driving == pytest.approx(0.25)
    assert row.km_per_resident == pytest.approx(10.0)
    assert row.km_per_driver == pytest.approx(40.0)
    assert row.km_per_trip == pytest.approx(20.0)


def test_pooled_years_count_each_year_once() -> None:
    frame = pd.DataFrame(
        {
            "year": [2022, 2022, 2023, 2023],
            "stratum": ["a", "a", "b", "b"],
            "age4": ["65+"] * 4,
            "weight": [100.0, 100.0, 100.0, 100.0],
            "drove": [True, False, True, True],
            "car_trips": [1.0, 0.0, 1.0, 1.0],
            "car_km": [10.0, 0.0, 10.0, 10.0],
            "car_minutes": [10.0, 0.0, 10.0, 10.0],
        }
    )
    row = exposure.estimates(frame, ["age4"], np.ones((4, 3)), pooled=True).iloc[0]
    # 200 residents in each year: the pooled population is 200, not 400.
    assert row.residents == pytest.approx(200.0)
    assert row.share_driving == pytest.approx(0.75)


def test_bounded_road_distance_stays_between_straight_line_and_ratio() -> None:
    straight = np.array([1.0, 20.0, 150.0, 150.0])
    duration = np.array([5.0, 20.0, 60.0, np.nan])
    road = exposure.bounded_road_km(straight, duration, 1.5, 100.0)
    assert (road >= straight).all() and (road <= 1.5 * straight).all()
    # 150 km in a straight line in an hour: bounded at 100 km/h, so the straight line itself.
    assert road[2] == pytest.approx(150.0)
    assert road[3] == pytest.approx(225.0)


def test_bounded_ratio_reproduces_the_report_mean() -> None:
    ratio = exposure.bounded_road_ratio(100.0)
    assert exposure.ROAD_RATIO < ratio < 1.6


def _assert_publishable(table: pd.DataFrame, count: str, measures: list[str]) -> None:
    small = table[count] < publication.MIN_SAMPLE_OBSERVATIONS
    assert (table.suppressed == small).all()
    assert table.loc[small, measures].isna().all().all()
    assert table.loc[~small, measures].notna().all().all()


def test_suppression_follows_the_survey_rule() -> None:
    frame = pd.DataFrame({"n": [19, 20, 400, 25, 30], "x": [0.1, 0.2, 0.3, 0.4, 0.5]})
    out = publication.suppress_small_cells(frame, "n", ["x"], flag=True)
    assert out.x.isna().tolist() == [True, False, False, False, False]
    assert out.suppressed.tolist() == [True, False, False, False, False]
    assert out.n.tolist() == frame.n.tolist()
    # A table with fewer than 60% of its cells publishable may not be published at all.
    with pytest.raises(ValueError):
        publication.suppress_small_cells(frame.assign(n=[5, 5, 400, 5, 30]), "n", ["x"])


def test_the_rule_is_the_one_every_dictionary_states() -> None:
    import openpyxl

    for year in v.YEARS:
        path = ingest.RAW_EMEF_DIR / str(year) / f"emef_{year}_dictionary.xlsx"
        sheet = openpyxl.load_workbook(path, read_only=True)["Sumari"]
        text = " ".join(str(c) for row in sheet.iter_rows(values_only=True) for c in row if c)
        assert "mínim de 20 observacions mostrals" in text, year
        assert "mínim del 60% de les cel·les" in text, year


def test_duration_only_distance_matches_the_band_on_short_trips() -> None:
    table = exposure.imputation_check().set_index("duration")
    # Under an hour, where nearly every trip has a closed band, the duration-only distances add
    # up to within 5% of the band-based ones; the pooled total within 10%.
    for duration in ("0-30 minutes", "30-60 minutes"):
        assert abs(table.loc[duration, "bounded_relative"] - 1) < 0.05
    assert abs(table.loc["all", "bounded_relative"] - 1) < 0.10
    assert (table.sample_trips > 0).all()
    measures = [c for c in table.columns if c not in ("sample_trips", "suppressed")]
    _assert_publishable(table.reset_index(), "sample_trips", measures)


def test_a_band_out_of_reach_in_the_duration_is_flagged() -> None:
    trips = pd.DataFrame(
        {
            "distance_band": pd.array([7, 7, 5, pd.NA], dtype="Int64"),
            "duration_min": [20.0, 90.0, 5.0, 20.0],
        }
    )
    flagged = exposure.band_unreachable(trips)
    # Over 100 km in 20 minutes is impossible; in 90 minutes it is not; 10 km in 5 minutes needs
    # 174 km/h by road; a trip without a band is never flagged.
    assert flagged.tolist() == [True, False, True, False]


def test_no_car_driver_trip_that_took_time_is_given_no_distance() -> None:
    # A trip whose zone at one end is not recorded once got a missing covariate, a missing
    # distribution and, through a fallback, 0 km.
    car = exposure.car_driver_trips()
    timed = car[car.duration_min.astype(float) > 0]
    assert (timed.km_straight > 0).all()
    unrecorded = timed[timed.origin_zone.isna() | timed.destination_zone.isna()]
    assert len(unrecorded) > 0 and (unrecorded.km_road > 0).all()
    # A distribution that cannot be computed is refused, not replaced.
    with pytest.raises(ValueError):
        distance.truncated_lognormal_mean(
            np.array([np.nan]), np.array([1.0]), np.array([0.0]), np.array([np.inf])
        )


def test_unbanded_trips_never_exceed_the_door_to_door_bound() -> None:
    car = exposure.car_driver_trips()
    unbanded = car[(car.km_source != "band and duration") & car.duration_min.notna()]
    duration = unbanded.duration_min.astype(float)
    reachable = duration / 60 * exposure.UNBANDED_MAX_SPEED
    assert (unbanded.km_road / unbanded.car_share <= reachable + 1e-6).all()
    # The kilometres held to the bound do not follow the 2021 report's road ratio. In the editions
    # the estimates use they are fewer than a tenth, so the documents say that the ratio sets the
    # level of nearly every kilometre taken from the survey.
    held = unbanded[unbanded.km_road / unbanded.car_share >= reachable - 1e-6].index
    recent = car[car.year.isin(exposure.CONTEMPORARY_YEARS)]
    km = recent.km_road * recent.weight
    assert 0.05 < km[km.index.isin(held)].sum() / km.sum() < 0.1


def test_every_trip_variant_keeps_the_central_rows() -> None:
    variants = exposure.trip_km_variants()
    names = exposure.trip_variant_names()
    assert len(names) >= 10 and "central" in variants
    # Leaving unbanded trips out never adds kilometres; counting multimodal legs in full never
    # removes them.
    assert (variants["unbanded trips left out"] <= variants.central + 1e-9).all()
    assert (variants["multimodal trips: car leg counted in full"] >= variants.central - 1e-9).all()


def test_professional_status_comes_from_the_respondent_file() -> None:
    people = ingest.persons()
    counts = people.groupby("year").mobility_professional.sum()
    # The respondent file's count for 2016, not the 626 the trip file's TIPOL gives.
    assert counts.loc[2016] == 122
    # Every edition counts the professionals' trips in the course of work, and nobody else has any.
    assert dict(counts) == {
        **{2014: 93, 2015: 102, 2016: 122, 2017: 110, 2018: 187, 2019: 172},
        **{2020: 121, 2021: 136, 2022: 197, 2023: 185, 2024: 184, 2025: 169},
    }
    trips = exposure.work_trips(people)
    professional = people.mobility_professional.to_numpy()
    assert (trips[professional] > 0).all() and (trips[~professional] == 0).all()


def test_the_professionals_work_trips_are_the_ones_the_summaries_print() -> None:
    # Page 23 of each summary gives the trips in the course of work it leaves out of its results.
    import pymupdf

    people = ingest.persons()
    weighted = (people.weight * exposure.work_trips(people)).groupby(people.year).sum()
    for year in ingest.PUBLISHED:
        path = ingest.RAW_EMEF_DIR / str(year) / f"emef_{year}_executive_summary.pdf"
        with pymupdf.open(path) as document:
            text = " ".join(document[22].get_text().split())
        assert f"{_spanish(weighted[year])} desplaçaments in labore" in text, year


def test_a_missing_number_of_work_trips_is_refused() -> None:
    people = pd.DataFrame({"work_trips": pd.array([0, 9, pd.NA], dtype="Float64")})
    assert exposure.work_trips(people.head(2)).tolist() == [0.0, 9.0]
    with pytest.raises(ValueError, match="number of work trips is missing"):
        exposure.work_trips(people)


def test_the_sensitivity_table_has_the_central_row_and_one_row_per_alternative() -> None:
    table = exposure.sensitivity()
    assert len(table) == 8 and table.variant.iloc[0] == "central"
    shares = table.filter(like="share_of_km_")
    assert np.allclose(shares.sum(axis=1), 1.0)
    # Every cell rests on the respondents who drove in its age group, 20 or more.
    counts = table.filter(like="respondents_driving_")
    assert counts.shape[1] == 4
    assert (counts >= publication.MIN_SAMPLE_OBSERVATIONS).all().all()


def test_the_employment_benchmark_keeps_its_sample_counts() -> None:
    table = exposure.employment_benchmark()
    survey = table[table.source.str.startswith("EMEF")]
    assert (survey.employed_respondents_65_plus <= survey.respondents_65_plus).all()
    small = survey.employed_respondents_65_plus < publication.MIN_SAMPLE_OBSERVATIONS
    assert survey.loc[small, "employed_65_plus"].isna().all()
    assert survey.loc[~small, "employed_65_plus"].notna().all()
    census = table[table.source.str.startswith("census")]
    assert census.employed_share.notna().all()


def test_the_census_count_of_older_employed_is_the_archived_releases() -> None:
    # The census count of employed people aged 65 and over in Catalonia, the benchmark of the
    # survey's employed share, is typed from Idescat's archived release; it must be the count the
    # release gives, with its men and women adding up to it.
    import html

    from dgt_stats.paths import RAW_DATA_DIR

    release = RAW_DATA_DIR / "idescat" / "idescat_census_2024_activity_release.html"
    text = " ".join(re.sub(r"<[^>]+>", " ", html.unescape(release.read_text("utf-8"))).split())
    found = re.search(
        r"There were ([\d,]+) employed persons aged 65 or over \(([\d,]+) men and ([\d,]+) women\)",
        text,
    )
    assert found, "the release no longer gives the count of employed people aged 65 or over"
    total, men, women = (int(value.replace(",", "")) for value in found.groups())
    assert f"{exposure.CENSUS_EMPLOYED_65_PLUS_CATALONIA:,}" == found.group(1)
    assert total == exposure.CENSUS_EMPLOYED_65_PLUS_CATALONIA == men + women
