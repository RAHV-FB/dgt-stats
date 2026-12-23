"""Crash involvement per kilometre by driver age: calendar, numerators, exposure, rates and ranges.

These guard the errors the per-kilometre comparison is most exposed to: counting a holiday as a
working day, a numerator and a denominator that cover different drivers, an age group whose
population is double counted, shares that do not add up, a 65-74/75+ split that changes the
measured 65-and-over total, a ratio that does not follow from its rates, and a range that does
not contain the estimate it surrounds. They need the DGT table layer
(``python scripts/ingest.py``); without it the module is skipped.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from dgt_stats import edm2018, io_exposure, io_tables
from dgt_stats.emef import exposure, publication
from dgt_stats.exposure_risk import barcelona, calendar, coverage, national, ranges
from dgt_stats.paths import STAGING_DATA_DIR

pytestmark = pytest.mark.skipif(
    not (STAGING_DATA_DIR / "dgt").exists(),
    reason="run `python scripts/ingest.py` first: the DGT table layer is missing",
)


# The tables that several tests read and none changes, each computed once.
@pytest.fixture(scope="module")
def older_split_table() -> pd.DataFrame:
    return national.older_split()


@pytest.fixture(scope="module")
def rates_table() -> pd.DataFrame:
    return national.rates()


@pytest.fixture(scope="module")
def severity_table() -> pd.DataFrame:
    return national.severity_and_licences()


@pytest.fixture(scope="module")
def city_rates_table() -> pd.DataFrame:
    return barcelona.rates()


@pytest.fixture(scope="module")
def alternatives_table() -> pd.DataFrame:
    return ranges.alternatives()


@pytest.fixture(scope="module")
def ranges_table(rates_table, older_split_table, alternatives_table) -> pd.DataFrame:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ranges, "alternatives", lambda: alternatives_table)
        return ranges.ranges(rates_table, older_split_table, national.sex_per_km())


def test_barcelona_2025_calendar() -> None:
    assert calendar.days_in_year(2025) == {
        "working day": 248,
        "Saturday": 50,
        "Sunday or holiday": 67,
    }
    days = pd.Series(pd.to_datetime(["2025-09-24", "2025-06-09", "2025-09-17", "2025-11-01"]))
    assert calendar.day_type(days).tolist() == [
        "Sunday or holiday",
        "Sunday or holiday",
        "working day",
        "Sunday or holiday",
    ]
    assert all(day.year == 2025 for day in calendar.HOLIDAYS_BARCELONA_2025)
    assert dt.date(2025, 10, 12) not in calendar.HOLIDAYS_BARCELONA_2025  # a Sunday in 2025


def test_a_day_the_calendar_cannot_place_is_not_a_working_day() -> None:
    # Christmas Day of a year without a holiday list, and a crash without a date.
    for days, message in (
        (["2025-12-25", "2024-12-25"], r"no public holidays are listed for \[2024\]"),
        (["2025-12-25", None], "1 missing dates have no type of day"),
    ):
        with pytest.raises(ValueError, match=message):
            calendar.day_type(pd.Series(pd.to_datetime(days)))
    with pytest.raises(ValueError, match="no public holidays are listed"):
        calendar.days_in_year(2024)


def test_single_age_population_has_no_overlapping_aggregates() -> None:
    people = national.single_age_population()
    assert not people.duplicated(["age", "sex"]).any()
    assert 48.5e6 < people.population.sum() < 49.5e6
    groups = national.population_by_group().set_index(["sex", "group"]).population
    for sex in national.SEXES:
        assert groups[(sex, "65+")] == pytest.approx(groups[(sex, "65-74")] + groups[(sex, "75+")])


def test_a_date_with_ages_ine_leaves_blank_is_refused() -> None:
    # INE gives the single ages from 100 only after 1 January 2012; before, a sum over the ages
    # would leave out everyone aged 100 and over.
    with pytest.raises(ValueError, match="ages without a count at 1 July 2011"):
        national.single_age_population(2011)
    assert national.single_age_population(2018).population.sum() == 46_715_383
    assert national.single_age_population(2025).population.sum() == 49_358_208


def test_numerator_covers_every_private_car_driver_once() -> None:
    counts = national.drivers_involved().set_index("group")
    table = io_tables.read_table("tables_drivers_involved")
    cars = table[(table.year == national.YEAR) & table.vehicle_type.isin(national.PRIVATE_CARS)]
    # The drivers left out of every rate have rows of their own: 51 aged 15-17, one of them killed,
    # and 3 under 15 in 2025, and those of unrecorded age.
    covered = counts.loc[[*national.GROUPS, *national.LEFT_OUT_BANDS], "involved"].sum()
    assert covered == cars.value.sum()
    assert counts.loc[national.UNDER_18, ["involved", "killed"]].tolist() == [51 + 3, 1]
    assert (
        counts.loc["65+", "involved"]
        == counts.loc["65-74", "involved"] + counts.loc["75+", "involved"]
    )


def test_shares_add_up_and_rates_follow_from_them(rates_table) -> None:
    shares = national.shares()
    by_method = shares.groupby("method").share_of_km.sum()
    assert np.allclose(by_method, 1.0)
    # Only shares: the central average and the Madrid survey's straight-line distances are not
    # road kilometres, and DGT's kilometres are in the rates.
    assert [c for c in shares.columns if "km_per" in c] == []
    for _, method in rates_table.groupby("method"):
        method = method.set_index("group")
        assert method.loc[national.REFERENCE, "involved_ratio"] == pytest.approx(1.0)
        assert np.allclose(method.involved_per_bn_km * method.billion_km, method.involved)
        reference = method.loc[national.REFERENCE]
        expected = (method.involved / reference.involved) / (
            method.share_of_km / reference.share_of_km
        )
        assert np.allclose(method.involved_ratio, expected)
        assert (method.involved_ratio_low <= method.involved_ratio + 1e-9).all()
        assert (method.involved_ratio_high >= method.involved_ratio - 1e-9).all()


def test_older_split_keeps_the_measured_65_plus_kilometres(older_split_table, rates_table) -> None:
    split = older_split_table
    assert set(split.profile) == {national.CENTRAL_METHOD, national.BARCELONA_METHOD}
    rates = rates_table.set_index(["method", "group"])
    for profile, table in split.groupby("profile"):
        assert set(table.assumption) == set(national.SPLITS)
        over_65 = rates.loc[(profile, "65+")]
        for _, part in table.groupby("assumption"):
            assert part.billion_km.sum() == pytest.approx(over_65.billion_km)
            assert part.share_of_65_plus_km.sum() == pytest.approx(1.0)


def test_the_central_profile_averages_the_barcelona_and_madrid_shares() -> None:
    # Each age group's share of the kilometres is the mean of its shares under the two surveys,
    # the Barcelona survey's 65+ kilometres first put on Spain's older population.
    def shares(profile: dict) -> pd.Series:
        km, _ = national.national_km(profile)
        return km / km.sum()

    central = shares(national.average_profile())
    mean = (shares(national.emef_profile()) + shares(national.edm_profile())) / 2
    assert central.sum() == pytest.approx(1.0)
    assert np.allclose(central, mean, atol=0.001)


def test_barcelona_numerator_and_denominators(city_rates_table) -> None:
    from dgt_stats.microdata import barcelona as city_records

    drivers = barcelona.involved_drivers()
    assert set(drivers.day_type) <= set(calendar.DAY_TYPES)
    cars = drivers[drivers.vehicle == "car"]
    # Ride-hailing cars (trip motive "Taxi" on an ordinary car) count as taxis, as nationally.
    assert not cars[barcelona.MOTIVE].eq(barcelona.TAXI).any()
    # Each variant of the count leaves one group out of the central count, alone, and adds nobody.
    central_cars = barcelona.numerator(barcelona.NUMERATORS[0])
    for name, flag in zip(barcelona.NUMERATORS[1:], ("on_duty", "refused_care_only"), strict=True):
        variant = barcelona.numerator(name)
        assert set(variant.index) == set(central_cars.index[~central_cars[flag]]), name
        assert len(variant) < len(central_cars), name
    # A crash is flagged only if it has casualties and every one of them refused care.
    people = city_records.read_people()
    key = city_records.KEY
    flagged = set(drivers.loc[drivers.refused_care_only, key])
    hurt = people[
        people[key].isin(flagged)
        & ~people.victimisation.isin(["uninjured", "not_recorded", "natural_death"])
    ]
    assert set(hurt[key]) == flagged
    assert (hurt.victimisation == barcelona.REFUSED_CARE).all()
    # The first and last denominators count a crossing trip not at all and in full.
    frame = barcelona.city_person_day()
    assert np.array_equal(frame[barcelona.DENOMINATORS[0]], frame.internal_km)
    assert np.allclose(frame[barcelona.DENOMINATORS[-1]], frame.internal_km + frame.crossing_km)
    rates = city_rates_table
    assert list(rates.numerator.unique()) == list(barcelona.NUMERATORS)
    assert list(rates.denominator.unique()) == list(barcelona.DENOMINATORS)
    assert set(barcelona.VERSIONS) | set(barcelona.MORE_VERSIONS) == set(barcelona.DENOMINATORS)
    central = rates[rates.numerator == barcelona.NUMERATORS[0]]
    # The kilometres and the respondents behind them rise from each version to the next, with the
    # most a crossing trip counts for inside the city: nothing, 3 km, the mean length of a trip
    # inside it, 10 km, the whole trip (empty).
    for column in ("billion_km", "respondents_with_km"):
        table = central.pivot(index="age4", columns="denominator", values=column)
        table = table[list(barcelona.DENOMINATORS)]
        assert (table.diff(axis=1).iloc[:, 1:] >= 0).all().all(), column
    km = central.pivot(index="age4", columns="denominator", values="billion_km")
    km = km[list(barcelona.DENOMINATORS)]
    assert (km.diff(axis=1).iloc[:, 1:] > 0).all().all()
    caps = central.drop_duplicates("denominator").set_index("denominator").crossing_cap_km
    caps = caps[list(barcelona.DENOMINATORS)]
    assert caps.iloc[0] == 0 and np.isnan(caps.iloc[-1])
    assert caps.iloc[:-1].is_monotonic_increasing and caps.iloc[:-1].is_unique
    assert caps[barcelona.DENOMINATORS[2]] == pytest.approx(rates.attrs["internal_trip_mean_km"])
    # The survey's publication rule holds in every cell.
    assert (rates.respondents_with_km >= 20).all()
    reference = rates[rates.age4 == barcelona.REFERENCE]
    assert np.allclose(reference.ratio_to_45_64, 1.0)
    # The share of the drivers counted whose trip motive was not recorded, by age.
    motive = central_cars[barcelona.MOTIVE].fillna("").str.strip()
    expected = motive.isin(barcelona.MOTIVE_NOT_RECORDED).groupby(central_cars.age4).mean()
    shares = central.drop_duplicates("age4").set_index("age4").motive_not_recorded_share
    for age, share in shares.items():
        assert share == pytest.approx(expected[age])
        assert 0 < share < 1


def test_the_barcelona_denominators_rest_on_twenty_respondents() -> None:
    # The survey's rule for the city's working-day kilometres: each age group's smallest
    # denominator (trips inside the city only) rests on 20 or more respondents who drove there.
    frame = barcelona.city_person_day()
    drove_inside = frame[frame.internal_km > 0].groupby("age4").size()
    groups = [label for _, _, label in barcelona.AGE_GROUPS]
    assert (drove_inside.reindex(groups, fill_value=0) >= publication.MIN_SAMPLE_OBSERVATIONS).all()


def test_licence_calibration_scales_by_prevalence_only() -> None:
    profile = national.emef_profile()
    calibrated = national.licence_calibrated(profile)
    spain = national.licence_prevalence().set_index(["sex", "group"]).prevalence
    province = national.licence_prevalence("08").set_index(["sex", "group"]).prevalence
    for key, (point, _) in profile.items():
        assert calibrated[key][0] == pytest.approx(point * spain[key] / province[key])
    # The Madrid profile per licence holder: its cells at 65-74 and 75 and over take the 65+
    # factor, so its split at 75 is unchanged.
    madrid = national.edm_profile()
    on_holders = national.licence_calibrated(madrid, national.MADRID_PROVINCE)
    province = national.licence_prevalence("28").set_index(["sex", "group"]).prevalence
    for (sex, group), (point, _) in madrid.items():
        key = (sex, "65+" if group in national.OLDER else group)
        assert on_holders[(sex, group)][0] == pytest.approx(point * spain[key] / province[key])
    for sex in national.SEXES:
        assert on_holders[(sex, "75+")][0] / on_holders[(sex, "65-74")][0] == pytest.approx(
            madrid[(sex, "75+")][0] / madrid[(sex, "65-74")][0]
        )


def test_the_surveys_provinces_are_among_spains_lowest_in_young_licence_holding(
    rates_table,
) -> None:
    table = national.young_licence_prevalence().set_index("place")
    assert len(table) == 53  # Spain and its 52 provinces
    # With the census and residents of 2025, the two surveys' provinces are the lowest, Araba/Álava
    # just above them.
    assert table.loc["08", "rank"] == 1 and table.loc["28", "rank"] == 2
    assert table.loc["01", "rank"] == 3
    assert table.loc["28", "ratio_18_29_to_45_64"] < table.loc["Spain", "ratio_18_29_to_45_64"]
    # Licence holding at 18-29 is over the residents aged 18-29, not 15-29: no one under 18
    # holds a car licence. Two-fifths of the provinces' group aged 15-19 stand for those aged 18
    # and 19; for Spain that is within 0.1% of its single years of age.
    people = national.single_age_population()
    exact = float(people[people.age.between(18, 29)].population.sum())
    assert national.residents_18_29() == pytest.approx(exact, rel=1e-3)
    holders = national.licence_prevalence().groupby("group").b_licence_holders.sum()
    assert table.loc["Spain", "prevalence_18_29"] == pytest.approx(
        holders["16-29"] / national.residents_18_29()
    )
    assert table.loc["Spain", "ratio_18_29_to_45_64"] == pytest.approx(0.680, abs=0.001)
    assert table.loc["08", "ratio_18_29_to_45_64"] == pytest.approx(0.602, abs=0.001)
    assert table.loc["28", "ratio_18_29_to_45_64"] == pytest.approx(0.604, abs=0.001)
    # Only relative to 45-64: on licence holding at 18-29 alone, another province is lower.
    assert table.prevalence_18_29.drop(index="Spain").idxmin() not in ("08", "28")
    # Carried per licence holder, the two surveys give drivers aged 18-29 more of the kilometres,
    # so a lower ratio than the central estimate.
    young = rates_table[rates_table.group == "16-29"].set_index("method").involved_ratio
    assert young[national.AVERAGE_LICENCE_METHOD] < young[national.CENTRAL_METHOD]
    assert young[national.MADRID_LICENCE_METHOD] < young[national.MADRID_METHOD]


def test_an_emef_profile_cell_below_twenty_drivers_is_refused(monkeypatch) -> None:
    # The survey's rule: no estimate on fewer than 20 sample observations. Every cell of every
    # published profile has more; a stricter threshold makes the profile refuse.
    national.emef_profile("Barcelona city")
    monkeypatch.setattr(publication, "MIN_SAMPLE_OBSERVATIONS", 10_000)
    with pytest.raises(ValueError, match="respondents who drove"):
        national.emef_profile("Barcelona city")


def test_fled_drivers_add_up_to_table_4_4() -> None:
    fled = national.fled_drivers().set_index("band")
    # DGT table 4.4, 2025, interurban and urban: 4,537 drivers of unrecorded age, 1,610 of them
    # fled; 449 of the 169,506 of recorded age.
    assert fled.loc["unknown", ["involved", "fled"]].tolist() == [4537, 1610]
    recorded = fled.drop(index="unknown")
    assert recorded.involved.sum() == 169_506 and recorded.fled.sum() == 449
    assert recorded.share_of_recorded_fled.sum() == pytest.approx(1.0)
    assert pd.isna(fled.loc["unknown", "share_of_recorded_fled"])


def test_spanish_calendar_and_non_working_shares() -> None:
    # 2024: 262 weekdays less the fourteen public holidays the law allows, two of which (6 January
    # and 12 October) fell on a Saturday and took no weekday; 366 days.
    assert dt.date(2024, 1, 6).weekday() == dt.date(2024, 10, 12).weekday() == 5
    assert national.working_days(2024) == (250, 116)
    # 2023: only 1 January fell on a weekend, a Sunday, which moves to the Monday.
    assert national.working_days(2023) == (260 - 14, 365 - 246)
    # 2025, the year of the rates: 261 weekdays less the fourteen, two of which (1 November and 6
    # December) fell on a Saturday and took no weekday.
    assert dt.date(2025, 11, 1).weekday() == dt.date(2025, 12, 6).weekday() == 5
    assert national.working_days(2025) == (249, 116)
    assert national.NON_WORKING_RATIOS == (0.6, 1.0)


def test_coverage_components_add_up_to_dgt_total() -> None:
    parts = coverage.components().set_index("component")
    # A mix share on fewer than 20 respondents is left empty, its count kept: the professionals'
    # work driving at 65 and over rests on a handful.
    for share, sample in (
        ("mix_share_18_29", "mix_sample_18_29"),
        ("mix_share_65_plus", "mix_sample_65_plus"),
    ):
        mixed = parts[parts[sample].notna()]
        small = mixed[sample] < publication.MIN_SAMPLE_OBSERVATIONS
        assert mixed.loc[small, share].isna().all() and mixed.loc[~small, share].notna().all()
    assert parts.loc["professionals' work driving", "mix_sample_65_plus"] < 20
    total = national.dgt_car_km()
    additive = parts[parts.additive]
    for setting in ("least_explained", "most_explained"):
        assert additive[f"bn_km_{setting}"].sum() * 1e9 == pytest.approx(total)
        assert additive[f"share_{setting}"].sum() == pytest.approx(1.0)
    # The working days are Method A's km per working day times the working days of the year.
    km, _ = national.national_km(national.emef_profile())
    working, _ = national.working_days()
    assert parts.loc["working days", "bn_km_least_explained"] * 1e9 == pytest.approx(
        km.sum() * working
    )
    # The setting that explains least leaves the largest remainder, and each measured part is
    # larger at the setting that explains most (the months outside the fieldwork may be negative).
    remainder = parts.loc["remainder (not explained)"]
    assert remainder.bn_km_least_explained > remainder.bn_km_most_explained
    for name in ("professionals' work driving", "regional level", "non-working days"):
        assert (
            0 < parts.loc[name, "bn_km_least_explained"] < parts.loc[name, "bn_km_most_explained"]
        )
    # Company cars and hire cars overlap the parts and are not added.
    assert not parts.loc[["cars registered to companies", "car hire without driver"]].additive.any()
    low, high = coverage.regional_factors()
    assert 1 < low < high
    # The months of the year's fieldwork carry about as much fuel and toll traffic as its mean
    # day: every measure lies within 3% of 1. In 2025 all three lie below 1, so the months outside
    # the fieldwork take kilometres away at both settings.
    low, high = coverage.seasonal_factors()
    assert 0.97 < low < high < 1.03
    months = parts.loc["months outside the fieldwork"]
    assert (months.bn_km_least_explained < 0) == (low < 1)
    assert (months.bn_km_most_explained < 0) == (high < 1)


def test_scenario_weights_match_the_components() -> None:
    weights = coverage.scenario_weights()
    parts = coverage.components().set_index("component")
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["remainder"] == pytest.approx(
        parts.loc["remainder (not explained)", "share_least_explained"]
    )
    # Covered, professional and non-working parts carry the regional level and the season.
    measured = parts.loc[
        [
            "working days",
            "professionals' work driving",
            "regional level",
            "non-working days",
            "months outside the fieldwork",
        ],
        "share_least_explained",
    ].sum()
    assert weights["covered"] + weights["professional"] + weights["non_working"] == pytest.approx(
        measured
    )


def test_madrid_survey_reading() -> None:
    people = edm2018.person_day()
    # No car-driver day is longer than the distance limit allows trip by trip.
    trips = pd.read_csv(edm2018.EDM_DIR / "edm2018_viajes_conductor.csv")
    longest = trips.groupby(["ID_HOGAR", "ID_IND"]).size().max()
    assert people.car_km.max() <= longest * edm2018.DISTANCE_LIMIT_KM
    assert len(people) == 74_945
    assert (people.weight > 0).all()
    assert people.EDAD_FIN.min() >= 16
    split = edm2018.older_split().set_index("sex")
    for column in ("share_of_residents_75_plus", "share_of_km_75_plus"):
        assert ((split[column] > 0) & (split[column] < 1)).all()
    assert (split.ratio_low <= split.ratio_75_plus_to_65_74).all()
    # The replicates behind the joint interval centre on the point estimates.
    replicates = edm2018.older_ratio_replicates()
    for sex in ("male", "female"):
        for measure in ("per_resident", "per_licence_holder"):
            point, reps = replicates[sex][measure]
            assert len(reps) == edm2018.N_REPLICATES
            assert abs(np.median(reps) / point - 1) < 0.1, (sex, measure)
        assert replicates[sex]["per_resident"][0] == pytest.approx(
            split.loc[sex, "ratio_75_plus_to_65_74"]
        )
    # Per registered licence holder, Madrid's men aged 75 and over drive less than those aged
    # 65-74 even at the top of the interval; its women's interval includes 1.
    like = edm2018.like_for_like_per_holder(national.older_prevalence_ratio("28")).set_index("sex")
    assert like.loc["male", "ratio_high"] < 1
    assert like.loc["female", "ratio_low"] < 1 < like.loc["female", "ratio_high"]


def test_older_split_joint_interval(older_split_table) -> None:
    split = older_split_table.set_index(["profile", "assumption", "group"]).sort_index()
    barcelona = split.loc[(national.BARCELONA_METHOD, national.REFERENCE_SPLIT)]
    central = split.loc[(national.CENTRAL_METHOD, national.REFERENCE_SPLIT)]
    # On the crashes, residents and kilometres of 2025 and the EMEF 2023-2025 (2.104 and 0.943,
    # and 2.480 and 1.110 for the average, with the EMEF 2022-2024).
    assert barcelona.loc["75+", "ratio_to_45_64"] == pytest.approx(2.253, abs=0.001)
    assert barcelona.loc["65-74", "ratio_to_45_64"] == pytest.approx(1.009, abs=0.001)
    # The Madrid profile has fewer kilometres at 65 and over, so the average raises both.
    assert central.loc["75+", "ratio_to_45_64"] == pytest.approx(2.575, abs=0.001)
    assert central.loc["65-74", "ratio_to_45_64"] == pytest.approx(1.152, abs=0.001)
    for _, row in split.iterrows():
        assert row.ratio_low <= row.ratio_to_45_64 <= row.ratio_high
        # The Monte Carlo error of each end is real but small against the interval's width.
        assert 0 < row.mc_se_low < 0.05 * (row.ratio_high - row.ratio_low)
        assert 0 < row.mc_se_high < 0.06 * (row.ratio_high - row.ratio_low)
    for reference in (barcelona, central):
        assert reference.loc["75+", "ratio_low"] > 1
        # Another set of replicates would not bring the interval down to the 45-64 rate.
        assert reference.loc["75+", "ratio_low"] - 3 * reference.loc["75+", "mc_se_low"] > 1


def test_interval_monte_carlo_error_respects_crossed_replicates() -> None:
    # Draws that share row and column effects, as the crossed EMEF x EDM cells do. The standard
    # error of a percentile is measured directly over independent sets of draws, and the
    # pigeonhole estimate from one set must match it; a batch estimate over blocks that share
    # rows and columns came out several times too small.
    rng = np.random.default_rng(1)

    def crossed(n: int = 60) -> np.ndarray:
        return rng.normal(0, 1.0, (n, 1)) + rng.normal(0, 0.7, (1, n)) + rng.normal(0, 0.3, (n, n))

    direct = np.std([np.percentile(crossed(), [2.5, 97.5]) for _ in range(300)], axis=0, ddof=1)
    estimated = np.mean(
        [
            [national._interval(d, 100)[k] for k in ("mc_se_low", "mc_se_high")]
            for d in (crossed() for _ in range(20))
        ],
        axis=0,
    )
    assert np.all(estimated / direct > 0.7) and np.all(estimated / direct < 1.5)
    # A fixed split: the rows carry the profile and the columns only the count draws.
    profile_only = rng.normal(0, 1.0, (60, 1)) + rng.normal(0, 0.3, (60, 60))
    assert national._interval(profile_only, 100)["mc_se_low"] > 0
    # Paired draws are one-dimensional.
    paired = national._interval(rng.normal(0, 1.0, 300), 100)
    assert 0.05 < paired["mc_se_low"] < 0.4


def test_madrid_profile_is_standardised_to_spain() -> None:
    # The Madrid profile's 65+ cell is its exact-age km per resident at 65-74 and 75 and over,
    # weighted by Spain's residents of those ages, replicate by replicate, not Madrid's own 65+
    # mean (Madrid's 65+ residents are younger than Spain's).
    profile = national.edm_profile()
    spain = national.population_by_group().set_index(["sex", "group"]).population
    frame = edm2018.person_day()
    for sex in national.SEXES:
        young, old = spain[(sex, "65-74")], spain[(sex, "75+")]
        for index in (0, 1):
            expected = (
                profile[(sex, "65-74")][index] * young + profile[(sex, "75+")][index] * old
            ) / (young + old)
            assert np.allclose(profile[(sex, "65+")][index], expected)
        older = frame[(frame.sex == sex) & (frame.EDAD_FIN >= 65)]
        madrid_mean = float(np.average(older.car_km, weights=older.weight))
        assert profile[(sex, "65+")][0] < madrid_mean
    # Under the Madrid split the 65+ km come apart into the survey's own exact-age cells times
    # Spain's residents; an EMEF profile is still taken apart with the province's population.
    km = national._split_older_by_sex(profile, national._older_ratios()[national.REFERENCE_SPLIT])
    for sex in national.SEXES:
        for group in national.OLDER:
            assert km[(sex, group)] == pytest.approx(profile[(sex, group)][0] * spain[(sex, group)])
    emef = national.emef_profile()
    assert national._older_mean_population(emef).equals(
        national.barcelona_older_population().set_index(["sex", "group"]).population
    )


def test_licence_split_counts_licence_holders_one_way() -> None:
    # Madrid's km per DGT licence holder carried to Spain's DGT licence holders: the survey's
    # ratio per resident times Spain's licence gradient over the province of Madrid's.
    ratios = national._older_ratios()
    survey = edm2018.older_ratio_replicates()
    spain = national.older_prevalence_ratio()
    madrid = national.older_prevalence_ratio(national.MADRID_PROVINCE)
    like = edm2018.like_for_like_per_holder(madrid).set_index("sex")
    replicates = national._split_replicates(national.LICENCE_SPLIT)
    for sex in national.SEXES:
        transfer = spain[sex] / madrid[sex]
        assert ratios[national.LICENCE_SPLIT][sex] == pytest.approx(
            survey[sex]["per_resident"][0] * transfer
        )
        assert np.allclose(replicates[sex], survey[sex]["per_resident"][1] * transfer)
        # Per DGT licence holder the split is Madrid's own ratio.
        assert ratios[national.LICENCE_SPLIT][sex] / spain[sex] == pytest.approx(
            like.loc[sex, "ratio_per_dgt_holder"]
        )
    # The table the drivers page reads the ratios from, with the drivers they rest on: men's fall
    # is clear, women's interval includes 1.
    holder = national.older_per_licence_holder().set_index("sex")
    people = edm2018.person_day()
    for sex in national.SEXES:
        assert holder.loc[sex, "ratio_per_dgt_holder"] == pytest.approx(
            like.loc[sex, "ratio_per_dgt_holder"]
        )
        older = people[(people.sex == sex) & people.drove.astype(bool) & (people.EDAD_FIN >= 75)]
        assert holder.loc[sex, "drivers_75_plus"] == len(older)
    assert holder.loc["female", "drivers_75_plus"] == 103
    assert holder.loc["male", "ratio_high"] < 1
    assert holder.loc["female", "ratio_low"] < 1 < holder.loc["female", "ratio_high"]
    # Women given men's fall: per licence holder, both sexes take Madrid men's ratio.
    men_pattern = national._split_replicates(national.MEN_PATTERN_SPLIT)
    per_holder = {sex: ratios[national.MEN_PATTERN_SPLIT][sex] / spain[sex] for sex in spain}
    assert per_holder["female"] == pytest.approx(per_holder["male"])
    assert per_holder["male"] == pytest.approx(like.loc["male", "ratio_per_dgt_holder"])
    assert np.allclose(men_pattern["female"] / spain["female"], men_pattern["male"] / spain["male"])


def test_licence_holding_moved_from_2018_to_the_year_of_the_rates() -> None:
    # Car-licence holders in 2018: every class combination with a car class in the census tables.
    holders = io_exposure.car_licence_holders_from_tables(2018).set_index(["sex", "band"])
    assert holders.loc[("male", "75+"), "n_car_licence_holders"] == 914_045
    assert holders.loc[("female", "75+"), "n_car_licence_holders"] == 185_493
    with pytest.raises(ValueError):
        io_exposure.car_licence_holders_from_tables(2021)  # permit groups, not combinations
    # Holding at 75 and over grew faster than at 65-74, women's much faster.
    change = national.older_licence_change()
    assert national.YEAR == 2025
    assert change["male"] == pytest.approx(1.139, abs=0.001)
    assert change["female"] == pytest.approx(1.401, abs=0.001)
    ratios = national._older_ratios()
    replicates = national._split_replicates(national.COHORT_SPLIT)
    survey = edm2018.older_ratio_replicates()
    for sex in national.SEXES:
        assert ratios[national.COHORT_SPLIT][sex] == pytest.approx(
            ratios[national.REFERENCE_SPLIT][sex] * change[sex]
        )
        assert np.allclose(replicates[sex], survey[sex]["per_resident"][1] * change[sex])


def test_rate_intervals_cross_count_draws_with_the_replicates(
    rates_table, city_rates_table, severity_table
) -> None:
    central = rates_table[rates_table.method == national.CENTRAL_METHOD].set_index("group")
    others = central.drop(index=national.REFERENCE)
    for measure in ("involved", "killed"):
        for column in (f"{measure}_ratio", f"{measure}_per_bn_km"):
            for end in ("low", "high"):
                assert (central[f"{column}_mc_se_{end}"] >= 0).all()
        # Several count draws per replicate: the death ratios' ends move by a few hundredths at
        # most, against up to 0.07 with one draw per replicate.
        assert others[f"{measure}_ratio_mc_se_high"].max() < 0.035
        assert (others[f"{measure}_ratio_low"] <= others[f"{measure}_ratio"]).all()
        assert (others[f"{measure}_ratio"] <= others[f"{measure}_ratio_high"]).all()
    rng = np.random.default_rng(1)
    assert national._count_draws(rng, 10, 7).shape == (7, national.COUNT_DRAWS)
    sex = national.sex_per_km()
    assert {"mc_se_low", "mc_se_high"} <= set(sex.columns)
    assert (sex.ratio_low <= sex.ratio_men_to_women).all()
    assert (city_rates_table.mc_se_low >= 0).all() and (city_rates_table.mc_se_high >= 0).all()
    assert severity_table.killed_per_1000_involved_mc_se_high.max() < 0.05


# ----------------------------------------------------------------------------- age mixes and ranges


def test_structure_shares_keep_the_working_day_mix_unless_told_otherwise() -> None:
    km, _ = national.national_km(national.average_profile())
    base = km / km.sum()
    same = coverage.structure_shares(base)
    assert np.allclose(same, base)
    # A weekend mix shifts shares towards the groups that drive more at weekends, and every mix
    # gives shares that add up to one.
    for non_working in coverage.NON_WORKING_MIXES:
        for remainder in coverage.REMAINDER_MIXES:
            shares = coverage.structure_shares(base, non_working, remainder)
            assert shares.sum() == pytest.approx(1.0)
            assert (shares > 0).all()
    weights = national.movilia_weekend_weights()
    weekend = coverage.structure_shares(base, national.MOVILIA_WEEKEND)
    expected = weights.reindex(base.index) * base
    mixed = coverage.scenario_weights()
    manual = (mixed["covered"] + mixed["professional"] + mixed["remainder"]) * base + mixed[
        "non_working"
    ] * expected / expected.sum()
    assert np.allclose(weekend, manual)
    # The array form (replicates along the second axis) agrees with the Series form.
    array = coverage.structure_shares(
        np.tile(base.to_numpy()[:, None], 3), national.MOVILIA_WEEKEND
    )
    assert np.allclose(array[:, 0], weekend)


def test_ranges_surround_the_published_estimate(
    ranges_table, rates_table, older_split_table
) -> None:
    table = ranges_table
    involved = table[table.measure == "involved per km"].set_index("group")
    assert set(involved.index) == {"16-29", "30-44", "45-64", "65+", "65-74", "75+", "men to women"}
    assert (involved.range_min <= involved.ratio + 1e-9).all()
    assert (involved.ratio <= involved.range_max + 1e-9).all()
    assert (involved.ratio_low <= involved.ratio).all()
    assert (involved.ratio <= involved.ratio_high).all()
    # The central rows are the published ones.
    central = rates_table[rates_table.method == national.CENTRAL_METHOD].set_index("group")
    for group in national.GROUPS:
        assert involved.loc[group, "ratio"] == central.loc[group, "involved_ratio"]
    split = older_split_table[
        (older_split_table.profile == national.CENTRAL_METHOD)
        & (older_split_table.assumption == national.REFERENCE_SPLIT)
    ].set_index("group")
    for group in national.OLDER:
        assert involved.loc[group, "ratio"] == split.loc[group, "ratio_to_45_64"]
    assert involved.loc["45-64", ["range_min", "range_max"]].tolist() == [1.0, 1.0]
    # The reference group, the youngest and the oldest: the direction the pages state.
    assert involved.loc["16-29", "range_min"] > 1.2
    assert involved.loc["75+", "range_min"] < 1.2 < involved.loc["75+", "range_max"]
    killed = table[table.measure == "killed per km"].set_index("group")
    assert {"16-29", "30-44", "45-64", "65+", "men to women"} == set(killed.index)


def test_a_range_end_carries_the_sampling_error_of_the_profile_it_comes_from(
    ranges_table, rates_table
) -> None:
    # One rule for every age group and every profile. The profile an alternative rests on is read
    # from its label: the profile it starts with, or the central average, which every alternative
    # naming no other keeps; each profile has its own rates, with their sampling intervals.
    assert set(ranges.PROFILE_METHODS.values()) <= set(rates_table.method)
    for profile in ranges.PROFILE_METHODS:
        label = f"{profile}; split at 75: equal km per licence holder"
        assert ranges.profile_of(label) == profile
        assert ranges.PROFILE_TEXT[profile]
    for area in exposure.AREAS:
        assert ranges.PROFILE_METHODS[ranges.part_alone(area)] == national.part_method(area)
    for label in (
        "central",
        "weekends and holidays: MOVILIA weekend trips; remainder: MOVILIA weekend trips",
        "split at 75: equal km per licence holder",
        "trip distances: unbanded trips left out",
        "unrecorded ages all in 18-29",
    ):
        assert ranges.profile_of(label) == ranges.CENTRAL_PROFILE, label
    with pytest.raises(ValueError, match="men-against-women"):
        ranges.profile_of(ranges.OTHER_PROFILES)
    # The end nearest 1, scaled by its profile's own relative 95% interval of involvement (at 65
    # and over for the older groups). At 75 and over the lowest alternative, from one part of the
    # province alone, would reach below 1; at 30-44 the lowest is the whole Madrid survey carried
    # per licence holder, whose own interval reaches 1 too; at 18-29 the lowest, from another
    # part alone, stays above 1.
    involved = ranges_table[ranges_table.measure == "involved per km"].set_index("group")
    oldest = ranges.end_reach(involved.loc["75+"], rates_table)
    own = rates_table[
        (rates_table.method == ranges.PROFILE_METHODS[oldest["profile"]])
        & (rates_table.group == "65+")
    ].iloc[0]
    assert oldest["profile"] in {ranges.part_alone(area) for area in exposure.AREAS}
    assert oldest["end"] == involved.loc["75+", "range_min"]
    assert oldest["reach"] == pytest.approx(
        oldest["end"] * own.involved_ratio_low / own.involved_ratio
    )
    assert oldest["crosses"] and oldest["reach"] < 1 < oldest["end"]
    middle = ranges.end_reach(involved.loc["30-44"], rates_table)
    own = rates_table[
        (rates_table.method == national.MADRID_LICENCE_METHOD) & (rates_table.group == "30-44")
    ].iloc[0]
    assert middle["profile"] == ranges.MADRID_LICENCE_PROFILE
    assert middle["end"] == pytest.approx(own.involved_ratio)
    assert middle["reach"] == pytest.approx(own.involved_ratio_low)
    assert middle["crosses"] and middle["reach"] < 1 < middle["end"]
    young = ranges.end_reach(involved.loc["16-29"], rates_table)
    assert not young["crosses"] and young["reach"] > 1
    # A range that includes 1 has no such end.
    assert ranges.end_reach(involved.loc["65-74"], rates_table) is None
    assert ranges.end_reach(involved.loc["65+"], rates_table) is None
    # Deaths per km follow the same rule, read with the profile's own interval of deaths per km,
    # much wider than its interval of involvement: at 65 and over the direction holds; at 18-29
    # every alternative lies above 1, but the lowest, from one part of the province alone, is
    # taken below 1 by it, though the same profile's interval of involvement would not take it
    # there. Every end read as holding stands clear of 1 by more than three Monte Carlo errors of
    # the scaled end, and so does the one at 18-29 on its other side.
    killed = ranges_table[ranges_table.measure == "killed per km"].set_index("group")
    assert ranges.end_reach(killed.loc["30-44"], rates_table) is None
    older = ranges.end_reach(killed.loc["65+"], rates_table)
    for end in (older, young):
        assert not end["crosses"] and end["reach"] - 1 > 3 * end["reach_mc_se"]
    deaths = ranges.end_reach(killed.loc["16-29"], rates_table)
    assert deaths["profile"] in {ranges.part_alone(area) for area in exposure.AREAS}
    own = rates_table[
        (rates_table.method == ranges.PROFILE_METHODS[deaths["profile"]])
        & (rates_table.group == "16-29")
    ].iloc[0]
    assert deaths["end"] == killed.loc["16-29", "range_min"] > 1
    assert deaths["reach"] == pytest.approx(deaths["end"] * own.killed_ratio_low / own.killed_ratio)
    assert deaths["reach_mc_se"] == pytest.approx(
        deaths["end"] * own.killed_ratio_mc_se_low / own.killed_ratio
    )
    assert deaths["crosses"] and 1 - deaths["reach"] > 3 * deaths["reach_mc_se"]
    assert deaths["end"] * own.involved_ratio_low / own.involved_ratio > 1
    # The pages name each profile in prose, and say why the direction is only suggested.
    assert ranges.lowest_text([("30–44", middle["profile"])]) == (
        "the lowest comes from the Madrid survey carried per licence holder, whose own sampling "
        "error, left out of the range, takes it to 1"
    )
    assert ranges.lowest_text(
        [("30–44", middle["profile"]), ("75 and over", oldest["profile"])]
    ) == (
        "at each age the lowest comes from a profile whose own sampling error, left out of the "
        "range, takes it to 1 (the Madrid survey carried per licence holder at 30–44; one part "
        "of the Barcelona area alone at 75 and over)"
    )


def test_the_end_of_men_against_women_carries_its_profile_s_own_sampling_error() -> None:
    # The ranges of men against women are the spread of the regional profiles alone, so the end
    # nearest 1 is one profile's own ratio, and its reach that profile's own interval of the same
    # measure, group and kind of ratio.
    table = national.sex_per_km_by_age()
    rows = table.set_index(["profile", "measure", "group"])
    for kind, (ratio, interval, error, span) in ranges.SEX_RATIO_COLUMNS.items():
        end = ranges.sex_end_reach(table, "killed per km", national.ADULT, kind)
        own = rows.loc[(ranges.PROFILE_METHODS[end["profile"]], "killed per km", national.ADULT)]
        central = rows.loc[(national.CENTRAL_METHOD, "killed per km", national.ADULT)]
        # Men are killed more often per km under every profile, and the profile with the lowest
        # ratio, Barcelona city alone, has its own interval above 1, clear of its Monte Carlo
        # error, crude and at equal age.
        assert end["profile"] == ranges.part_alone(next(iter(exposure.AREAS))), kind
        assert end["end"] == central[f"{span}_low"] == own[ratio] > 1, kind
        assert end["reach"] == own[f"{interval}_low"], kind
        assert end["reach_mc_se"] == own[f"{error}_low"], kind
        assert not end["crosses"] and end["reach"] - 1 > 3 * end["reach_mc_se"], kind
        # Involvement per km has a range on both sides of 1: no end nearest it.
        assert ranges.sex_end_reach(table, "involved per km", national.ADULT, kind) is None, kind
    # By age, the lowest profile's own interval takes some of the ends to 1.
    crossing = {
        group: ranges.sex_end_reach(table, "killed per km", group)["crosses"]
        for group in ("16-29", "30-44", "45-64")
    }
    assert crossing == {"16-29": True, "30-44": False, "45-64": True}
    assert ranges.sex_end_reach(table, "killed per km", "65+") is None
    # A range below 1 is read at its other end.
    below = table.copy()
    columns = ["ratio_men_to_women", "ratio_low", "ratio_high", "range_low", "range_high"]
    below[columns] = 1 / table[columns].to_numpy()
    below[["ratio_low", "ratio_high"]] = below[["ratio_high", "ratio_low"]].to_numpy()
    below[["range_low", "range_high"]] = below[["range_high", "range_low"]].to_numpy()
    end = ranges.sex_end_reach(below, "killed per km", "16-29")
    assert end["end"] < 1 < end["reach"] and end["crosses"]
    assert end["profile"] == ranges.part_alone(next(iter(exposure.AREAS)))
    # A range that is not the spread of the profiles is refused.
    broken = table.copy()
    broken.loc[broken.profile == national.CENTRAL_METHOD, "range_low"] += 0.01
    with pytest.raises(ValueError, match="not its profiles'"):
        ranges.sex_end_reach(broken, "killed per km", national.ADULT)


def test_the_grid_of_alternatives_contains_the_central_combination_once(
    alternatives_table,
) -> None:
    grid = alternatives_table
    assert (grid.label == "central").sum() == 2  # involved and killed
    assert set(grid.how) == {"combination", "distance treatment", "unrecorded age"}
    # Five splits, three weekend mixes and four remainder mixes for each of ten profiles.
    combos = grid[(grid.how == "combination") & (grid.measure == "involved per km")]
    assert len(combos) == 10 * len(national.SPLITS) * 3 * 4
    # Each treatment of trip distances once, around the central estimate.
    distance = grid[(grid.how == "distance treatment") & (grid.measure == "involved per km")]
    assert len(distance) == len(exposure.trip_variant_names())
    # Assigning all unrecorded ages to a group raises that group's ratio and leaves the others'.
    unrecorded = grid[(grid.how == "unrecorded age") & (grid.measure == "involved per km")]
    assert len(unrecorded) == len(national.GROUPS)
    young = unrecorded[unrecorded.label.str.endswith("18-29")].iloc[0]
    centre = grid[(grid.label == "central") & (grid.measure == "involved per km")].iloc[0]
    assert young["16-29"] > centre["16-29"]
    assert young["65+"] == pytest.approx(centre["65+"])
    older = unrecorded[unrecorded.label.str.endswith("65+")].iloc[0]
    assert older["65+"] > centre["65+"] and older["75+"] > centre["75+"]


def test_men_and_women_per_km_by_age_and_profile() -> None:
    table = national.sex_per_km_by_age()
    adult = national.sex_per_km()
    central = table[table.profile == national.CENTRAL_METHOD].set_index(["measure", "group"])
    # The 18-and-over rows of the central profile are the published comparison.
    for row in adult.itertuples():
        shown = central.loc[(row.measure, national.ADULT)]
        assert shown.ratio_men_to_women == row.ratio_men_to_women
        assert (shown.range_low, shown.range_high) == (row.range_low, row.range_high)
        assert shown.ratio_age_adjusted == row.ratio_age_adjusted
    # Every interval brackets its ratio, and each central range is the spread of the other
    # profiles, which cover the regional alternatives only.
    assert (table.ratio_low <= table.ratio_men_to_women).all()
    assert (table.ratio_men_to_women <= table.ratio_high).all()
    others = table[table.profile != national.CENTRAL_METHOD]
    assert set(others.profile) == set(national.sex_profiles()) - {national.CENTRAL_METHOD}
    spread = others.groupby(["measure", "group"]).ratio_men_to_women.agg(["min", "max"])
    assert np.allclose(central.range_low, spread["min"].reindex(central.index))
    assert np.allclose(central.range_high, spread["max"].reindex(central.index))
    assert others.range_low.isna().all()
    # The ratio at equal age lies between the age groups' ratios, inside its own interval.
    for measure in ("involved per km", "killed per km"):
        groups = central.loc[measure].drop(index=national.ADULT)
        row = central.loc[(measure, national.ADULT)]
        assert groups.ratio_men_to_women.min() < row.ratio_age_adjusted
        assert row.ratio_age_adjusted < groups.ratio_men_to_women.max()
        assert row.age_adjusted_low < row.ratio_age_adjusted < row.age_adjusted_high
        # The groups' counts add up to the 18-and-over counts.
        assert groups.men.sum() == row.men and groups.women.sum() == row.women
        # The ratio at equal age has a range of its own, over the same other profiles.
        adjusted = others[(others.measure == measure) & (others.group == national.ADULT)]
        assert row.age_adjusted_range_low == adjusted.ratio_age_adjusted.min()
        assert row.age_adjusted_range_high == adjusted.ratio_age_adjusted.max()
    assert table[table.group != national.ADULT].age_adjusted_range_low.isna().all()
    assert others.age_adjusted_range_low.isna().all()


def test_madrid_per_licence_holder_scales_by_prevalence_only() -> None:
    spain = national.licence_prevalence().set_index(["sex", "group"]).prevalence
    madrid = national.licence_prevalence(national.MADRID_PROVINCE).set_index(["sex", "group"])
    base = national.edm_profile()
    calibrated = national.licence_calibrated(base, national.MADRID_PROVINCE)
    assert set(calibrated) == set(base)
    for (sex, group), (point, replicates) in calibrated.items():
        key = (sex, group if group in national.GROUPS else "65+")
        factor = spain[key] / madrid.prevalence[key]
        assert point == pytest.approx(base[(sex, group)][0] * factor)
        assert np.allclose(replicates, base[(sex, group)][1] * factor)


def test_deaths_once_involved_between_drivers_of_the_same_sex(severity_table) -> None:
    table = severity_table.set_index("group")
    counts = national._sex_counts()
    for group in ("65-74", "75+"):
        row = table.loc[group]
        within = [
            (counts.loc[(sex, group), "killed"] / counts.loc[(sex, group), "involved"])
            / (counts.loc[(sex, "45-64"), "killed"] / counts.loc[(sex, "45-64"), "involved"])
            for sex in national.SEXES
        ]
        assert min(within) < row.killed_ratio_same_sex < max(within)
        assert row.killed_ratio_same_sex_low < row.killed_ratio_same_sex
        assert row.killed_ratio_same_sex < row.killed_ratio_same_sex_high
        men = counts.loc[("male", group), "involved"]
        assert row.men_share_of_involved == pytest.approx(
            men / (men + counts.loc[("female", group), "involved"])
        )
    assert table.loc["45-64", "killed_ratio_same_sex"] == 1
    # Drivers of unrecorded sex are the only ones the counts by sex leave out.
    totals = national.drivers_involved().set_index("group")
    for group in national.GROUPS:
        by_sex = sum(counts.loc[(sex, group), "involved"] for sex in national.SEXES)
        assert 0.99 * totals.loc[group, "involved"] <= by_sex <= totals.loc[group, "involved"]


def test_the_fieldwork_dates_are_those_of_the_year_of_the_rates() -> None:
    import pymupdf

    # The seasonal part of the coverage weighs the months by the days of the EMEF fieldwork of the
    # year of the rates, re-calls included, as the year's executive summary states (page 78).
    year = national.YEAR
    assert set(coverage.FIELDWORK) == {year} == {max(exposure.CONTEMPORARY_YEARS)}
    summary = exposure.ingest.RAW_EMEF_DIR / str(year) / f"emef_{year}_executive_summary.pdf"
    with pymupdf.open(summary) as document:
        sheet = " ".join(document[77].get_text().split()).replace("’", "'")
    months = {4: "abril", 6: "juny", 9: "setembre", 11: "novembre"}

    def day(date: dt.date) -> str:
        name = months[date.month]
        return f"{date.day} {'d' + chr(39) if name[0] in 'aeiou' else 'de '}{name}"

    for start, end in coverage.FIELDWORK[year]:
        assert start.year == end.year == year
        assert f"del {day(start)}" in sheet, start
        assert f"fins el dia {day(end)}" in sheet or f"fins el dia  {day(end)}" in sheet, end
    weights = coverage._fieldwork_day_weights(year)
    assert weights.sum() == sum((end - start).days + 1 for start, end in coverage.FIELDWORK[year])
    with pytest.raises(ValueError, match="fieldwork"):
        coverage._fieldwork_day_weights(year - 1)


def test_the_barcelona_comparison_on_the_latest_survey_edition_alone(city_rates_table) -> None:
    latest = barcelona.latest_survey_rates()
    pooled = city_rates_table
    year = max(exposure.CONTEMPORARY_YEARS)
    assert set(latest.survey_year) == {year} and set(latest.numerator) == {barcelona.NUMERATORS[0]}
    assert list(latest.denominator.unique()) == list(barcelona.DENOMINATORS)
    # The same crashes, the kilometres of one edition.
    central = pooled[pooled.numerator == barcelona.NUMERATORS[0]]
    assert (latest.drivers_involved.to_numpy() == central.drivers_involved.to_numpy()).all()
    frame = barcelona.city_person_day((year,))
    assert set(frame.year) == {year}
    # Under the survey's rule a rate on fewer than 20 respondents with kilometres is left empty,
    # its count kept: at 18-29, the inside-city version alone; every ratio it enters goes with it.
    small = latest.respondents_with_km < publication.MIN_SAMPLE_OBSERVATIONS
    assert small.sum() == 1
    row = latest[small].iloc[0]
    # The survey's group 16-29, which the written table names by its drivers, 18-29.
    assert (row.age4, row.denominator) == ("16-29", barcelona.DENOMINATORS[0])
    assert latest[small][["rate_per_bn_km", "ratio_to_45_64", "ratio_low"]].isna().all().all()
    assert (latest.suppressed == small).all()
    assert latest[~small][["rate_per_bn_km", "ratio_to_45_64"]].notna().all().all()
    reference = latest[latest.age4 == barcelona.REFERENCE]
    assert np.allclose(reference.ratio_to_45_64, 1.0)
    # The pooled rates rest on 20 or more everywhere, and refuse a smaller sample.
    with pytest.raises(ValueError, match="fewer than"):
        barcelona.rates(years=(year,))


def test_no_published_emef_cell_rests_on_fewer_than_twenty_observations() -> None:
    from dgt_stats.paths import TABLES_DIR

    minimum = publication.MIN_SAMPLE_OBSERVATIONS

    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(TABLES_DIR / f"{name}.csv")

    # Tables whose cells carry their own sample count: below the minimum, every estimate is empty.
    for name, count, estimates in (
        ("emef_exposure_contemporary", "respondents_driving", ["km_per_resident", "car_km"]),
        ("emef_exposure_contemporary", "respondents", ["residents", "share_driving"]),
        ("emef_band_validation", "sample_trips", ["measured_mean_km", "model_mean_km"]),
        ("risk_barcelona_latest_survey", "respondents_with_km", ["rate_per_bn_km"]),
    ):
        table = read(name)
        small = table[count] < minimum
        assert table.loc[small, estimates].isna().all().all(), name
        assert table.loc[~small, estimates].notna().all().all(), name
    assert (read("risk_barcelona_rates").respondents_with_km >= minimum).all()
    sensitivity = read("emef_sensitivity")
    for column in sensitivity.filter(like="respondents_driving_").columns:
        age = column.removeprefix("respondents_driving_")
        small = sensitivity[column] < minimum
        assert sensitivity.loc[small, f"km_per_resident_{age}"].isna().all(), age
    benchmark = read("emef_employment_benchmark").dropna(subset=["respondents_65_plus"])
    assert (benchmark.respondents_65_plus >= minimum).all()
    coverage_table = read("risk_coverage")
    for share, sample in (
        ("mix_share_18_29", "mix_sample_18_29"),
        ("mix_share_65_plus", "mix_sample_65_plus"),
    ):
        rows = coverage_table.dropna(subset=[sample])
        assert rows.loc[rows[sample] < minimum, share].isna().all(), share
    # The profiles carried to Spain, whose shares feed every per-km table and the driver risk
    # comparison: every cell of every EMEF profile rests on the minimum of respondents who drove.
    frame, _ = national.emef_respondents()
    drivers = frame[frame.drove]
    cells = [drivers.groupby(["sex", "age4"]).size()]
    for zones in exposure.AREAS.values():
        cells.append(drivers[drivers.zone_code.isin(zones)].groupby(["sex", "age4"]).size())
    for counts in cells:
        assert len(counts) == len(national.SEXES) * len(national.GROUPS)
        assert int(counts.min()) >= minimum
