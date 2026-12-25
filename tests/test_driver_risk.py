import math

import numpy as np
import pandas as pd
import pytest

from dgt_stats import agebands, driver_risk, io_exposure, io_tables

pytestmark = pytest.mark.skipif(
    not (
        io_exposure.staging_path("conductores_por_edad").exists()
        and io_tables.staging_path("tables_driver_victims").exists()
    ),
    reason="run `python scripts/ingest.py tables exposure` first",
)


def test_exposure_bands_nest_both_sources() -> None:
    for key, (low, high) in agebands.DGT_BANDS.items():
        band = agebands.band_for(low, high, agebands.EXPOSURE_BANDS)
        assert band in agebands.EXPOSURE_BANDS, key
    for label in ("18-20", "21-24", "70-74", "75+"):
        parsed = agebands.parse_age_label(driver_risk_label(label))
        assert agebands.band_for(*parsed, agebands.EXPOSURE_BANDS) in agebands.EXPOSURE_BANDS


def driver_risk_label(band: str) -> str:
    from dgt_stats.io_exposure import _owner_label

    return _owner_label(band)


def test_sex_rates_leave_out_unlicensed_modes_and_add_up() -> None:
    rates = driver_risk.sex_age_rates().set_index(["scope", "band", "sex"])
    for scope in driver_risk.VEHICLE_SCOPES:
        for sex in driver_risk.SEX_LABELS:
            bands = rates.loc[(scope, list(driver_risk.SEX_BANDS), sex)]
            adult = rates.loc[(scope, driver_risk.ADULT_BAND, sex)]
            for column in ("drivers_involved", "driver_deaths", "licence_holder_years"):
                assert bands[column].sum() == adult[column]
    # Cars are a subset of motor vehicles, and cyclists are in neither.
    assert (
        rates.xs("car", level="scope").drivers_involved
        <= rates.xs("motor", level="scope").drivers_involved
    ).all()
    assert not driver_risk._in_scope(pd.Series(["Bicicleta", "VMP", "BICICLETA"]), "motor").any()
    motor = pd.Series(["Motocicleta", "Turismo sin remolque", "Otro vehículo"])
    assert driver_risk._in_scope(motor, "motor").all()
    assert driver_risk._in_scope(motor, "car").tolist() == [False, True, False]


def test_every_vehicle_type_of_the_driver_tables_is_motor_or_not() -> None:
    # The scope of "all motor-vehicle drivers" is a list of types, so a type DGT adds, or prints in
    # another spelling, is placed by someone before its drivers count, or do not, in either scope.
    assert not driver_risk.MOTOR_TYPES & driver_risk.NOT_MOTOR
    printed = {
        str(name).casefold()
        for table in ("tables_driver_victims", "tables_drivers_involved")
        for name in io_tables.read_table(table).vehicle_type.unique()
    }
    assert printed <= driver_risk.MOTOR_TYPES | driver_risk.NOT_MOTOR
    assert {name.casefold() for name in driver_risk.PRIVATE_CAR_TYPES} <= driver_risk.MOTOR_TYPES
    new = pd.Series(["Turismo sin remolque", "Dron de pasajeros"])
    for scope in driver_risk.VEHICLE_SCOPES:
        with pytest.raises(ValueError, match=r"neither motor nor not: \['dron de pasajeros'\]"):
            driver_risk._in_scope(new, scope)


def test_sex_ratios_separate_crashing_from_dying() -> None:
    ratios = driver_risk.sex_ratios().set_index(["scope", "band", "measure"])
    involved = ratios.loc[("car", "18+", "involved_per_1000_licences")]
    fatality = ratios.loc[("car", "18+", "deaths_per_1000_involved")]
    deaths = ratios.loc[("car", "18+", "deaths_per_million_licences")]
    # Deaths per licence holder are involvement per licence holder times fatality once involved.
    assert deaths.ratio == pytest.approx(involved.ratio * fatality.ratio, rel=1e-9)
    assert fatality.low > 1 and involved.low > 1


def test_involvement_per_licence_holder_carries_the_spread_of_its_years() -> None:
    ratios = driver_risk.sex_ratios()
    yearly = ["ratio_lowest_year", "ratio_highest_year", "dispersion", "homogeneity_p"]
    at_equal_age = [
        "age_adjusted_lowest_year",
        "age_adjusted_highest_year",
        "age_adjusted_dispersion",
        "age_adjusted_homogeneity_p",
    ]
    measured = ratios.measure == driver_risk.YEARLY_MEASURE
    adult = ratios.band == driver_risk.ADULT_BAND
    for column in (*yearly, "df"):
        assert (ratios[column].notna() == measured).all(), column
    for column in at_equal_age:
        assert (ratios[column].notna() == (measured & adult)).all(), column
    assert set(ratios.df.dropna()) == {len(driver_risk.SEX_POOL_YEARS) - 1}
    # The lowest and the highest are those of the single years' own ratios, which carry no spread.
    keys = ["scope", "band", "measure"]
    single = [driver_risk.sex_ratios((year,)) for year in driver_risk.SEX_POOL_YEARS]
    assert all(table[[*yearly, *at_equal_age, "df"]].isna().all(axis=None) for table in single)
    years = pd.concat([table.set_index(keys) for table in single], axis=1, keys=range(len(single)))
    pooled = ratios.set_index(keys)[measured.to_numpy()]
    for of, lowest, highest in (
        ("ratio", *yearly[:2]),
        ("ratio_age_adjusted", *at_equal_age[:2]),
    ):
        own = years.xs(of, axis=1, level=1).loc[pooled.index]
        assert np.allclose(own.min(axis=1), pooled[lowest], equal_nan=True)
        assert np.allclose(own.max(axis=1), pooled[highest], equal_nan=True)
    # Cars at 18 and over: 1.414, 1.422 and 1.473 in the three years, far more apart than chance in
    # the counts, and 1.464, 1.466 and 1.510 at equal age.
    car = pooled.loc[("car", driver_risk.ADULT_BAND, driver_risk.YEARLY_MEASURE)]
    assert car[yearly[:3]].tolist() == pytest.approx([1.414, 1.473, 10.78], abs=5e-3)
    assert car[at_equal_age[:3]].tolist() == pytest.approx([1.464, 1.510, 6.59], abs=5e-3)
    assert car.homogeneity_p < 1e-4 and car.age_adjusted_homogeneity_p < 0.01
    # The interval widened for that scatter: the standard error of the counts times the square
    # root of the dispersion, with Student's t on two degrees of freedom (4.303).
    t = 4.302652729911275
    for ratio, high, dispersion, shown in (
        (car.ratio, car.high, car.dispersion, (1.36, 1.52)),
        (car.ratio_age_adjusted, car.age_adjusted_high, car.age_adjusted_dispersion, (1.42, 1.55)),
    ):
        reach = t * math.sqrt(dispersion) * math.log(high / ratio) / 1.959963984540054
        ends = driver_risk.widened_interval(ratio, high, dispersion, car.df)
        assert ends == pytest.approx((ratio * math.exp(-reach), ratio * math.exp(reach)), rel=1e-6)
        assert tuple(round(end, 2) for end in ends) == shown
        # Years that scatter less than chance would have them do not narrow the interval.
        assert driver_risk.widened_interval(ratio, high, 0.2, 2) == pytest.approx(
            driver_risk.widened_interval(ratio, high, 1.0, 2)
        )
    # None of the three yearly ratios lies inside the interval of the pooled counts alone.
    assert car.ratio_lowest_year < car.low and car.ratio_highest_year > car.high


# NUM_PERMISOS_B of each census text file read for car-licence holders (those after the census
# tables, ``io_exposure.CENSUS_B_TABLE_YEARS``), summed over provinces at 75 and over.
TEXT_FILE_HOLDERS_75_PLUS = {2024: 1_569_029, 2025: 1_650_574}


def test_every_census_text_file_read_for_car_licences_is_pinned() -> None:
    from dgt_stats.paths import CENSUS_YEARS

    text_years = {y for y in CENSUS_YEARS if y > max(io_exposure.CENSUS_B_TABLE_YEARS)}
    assert set(TEXT_FILE_HOLDERS_75_PLUS) == text_years


@pytest.mark.parametrize("year", sorted(TEXT_FILE_HOLDERS_75_PLUS))
def test_b_permit_holders_are_a_subset_of_the_census(year: int) -> None:
    permits = io_exposure.b_permit_holders_by_age(year)
    wide = permits.pivot(index="band", columns="sex", values="n_b_permit_holders").fillna(0)
    assert (wide.male + wide.female == wide.total).all()
    assert wide.loc["15-17", "total"] == 0  # no B permit below 18
    census = io_exposure.read_exposure("conductores_por_edad")
    census = census[(census.year == year) & (census.sex == "total")]
    census = census.set_index("band").n_drivers
    holders = wide.total.reindex(census.index)
    assert (holders <= census).all()
    older = permits[(permits.sex == "total") & (permits.band == "75+")]
    assert older.n_b_permit_holders.sum() == TEXT_FILE_HOLDERS_75_PLUS[year]
    with pytest.raises(ValueError):
        io_exposure.b_permit_holders_by_age(2014)


def test_car_drivers_are_counted_against_car_licence_holders() -> None:
    years = driver_risk.SEX_POOL_YEARS
    car = driver_risk.driver_counts_by_sex(years, "car").set_index(["sex", "band"])
    motor = driver_risk.driver_counts_by_sex(years, "motor").set_index(["sex", "band"])
    holders = pd.concat([io_exposure.b_permit_holders_by_age(year) for year in years])
    census = io_exposure.read_exposure("conductores_por_edad")
    census = census[census.year.isin(years)]

    def adults(frame: pd.DataFrame, sex: str, column: str) -> float:
        bands = frame[frame.sex == sex].band.map(driver_risk._exposure_band_key)
        return float(frame[frame.sex == sex][bands.isin(driver_risk.SEX_BANDS)][column].sum())

    for sex in driver_risk.SEX_LABELS:
        car_years = car.loc[(sex, driver_risk.ADULT_BAND), "licence_holder_years"]
        motor_years = motor.loc[(sex, driver_risk.ADULT_BAND), "licence_holder_years"]
        assert car_years == adults(holders, sex, "n_b_permit_holders")
        assert motor_years == adults(census, sex, "n_drivers")
    # Fewer people hold a car licence than a licence of any class, in every band.
    assert (car.licence_holder_years <= motor.licence_holder_years).all()
    rates = driver_risk.sex_age_rates().drop_duplicates("scope").set_index("scope")
    assert rates.licence_holders.to_dict() == driver_risk.LICENCE_HOLDERS


def test_b_permit_holders_come_from_the_tables_to_2023() -> None:
    tables = io_exposure.b_permit_holders_by_age(2022)
    wide = tables.pivot(index="band", columns="sex", values="n_b_permit_holders").fillna(0)
    assert (wide.male + wide.female == wide.total).all()
    assert wide.loc["15-17", "total"] == 0
    census = io_exposure.read_exposure("conductores_por_edad")
    census = census[census.year == 2022].set_index(["sex", "band"]).n_drivers
    for (sex, band), holders in tables.set_index(["sex", "band"]).n_b_permit_holders.items():
        assert holders <= census[(sex, band)], (sex, band)

    # In 2023, the last year read from the tables, they and the text file count the same holders
    # of a car licence aged 18 and over.
    def adults(frame: pd.DataFrame) -> int:
        part = frame[(frame.sex == "total") & ~frame.band.isin(["15-17", agebands.UNKNOWN])]
        return int(part.n_b_permit_holders.sum())

    assert adults(io_exposure.b_permit_holders_by_age(2023)) == adults(
        io_exposure.read_b_permit_text(2023)
    )
    # By province, only the text files.
    assert io_exposure.b_permit_holders_by_age(2023, "08").equals(
        io_exposure.read_b_permit_text(2023, "08")
    )
    with pytest.raises(ValueError):
        io_exposure.read_b_permit_tables(2020)


def test_ratios_at_equal_age_compare_men_and_women_within_bands() -> None:
    ratios = driver_risk.sex_ratios().set_index(["scope", "band", "measure"])
    for scope in driver_risk.VEHICLE_SCOPES:
        for measure in driver_risk.SEX_MEASURES:
            adult = ratios.loc[(scope, driver_risk.ADULT_BAND, measure)]
            bands = ratios.loc[(scope, list(driver_risk.SEX_BANDS), measure)]
            assert bands.ratio.min() < adult.ratio_age_adjusted < bands.ratio.max()
            assert adult.age_adjusted_low < adult.ratio_age_adjusted < adult.age_adjusted_high
            assert bands.ratio_age_adjusted.isna().all()
    car = ratios.xs("car", level="scope").measure_label.str.contains("car-licence holders")
    assert car.xs("involved_per_1000_licences", level="measure").all()


def test_the_licence_class_comparison_uses_the_same_drivers() -> None:
    table = driver_risk.sex_licence_class().set_index(["denominator", "band", "measure"])
    car = table.xs(driver_risk.CAR_LICENCE, level="denominator")
    every = table.xs(driver_risk.ANY_LICENCE, level="denominator")
    assert (car.count_men == every.count_men).all() and (car.count_women == every.count_women).all()
    assert (car.holder_years_men <= every.holder_years_men).all()
    # The car-licence rows are the published ratios.
    published = driver_risk.sex_ratios().set_index(["scope", "band", "measure"]).xs("car")
    for (band, measure), row in car.iterrows():
        assert row.ratio == pytest.approx(published.loc[(band, measure), "ratio"], rel=1e-12)
