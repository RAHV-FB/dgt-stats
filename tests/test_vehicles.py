import numpy as np
import pytest

from dgt_stats import io_exposure, io_tables, rates, risk_trends, vehicles
from dgt_stats.paths import DGT_PROCESSED_CRASHES

pytestmark = pytest.mark.skipif(
    not (
        io_tables.staging_path("tables_units_by_type").exists()
        and io_exposure.staging_path("km_medios_2022").exists()
        and DGT_PROCESSED_CRASHES.exists()
    ),
    reason="run `python scripts/ingest.py all` and `python scripts/build_tables.py` first",
)


def test_vehicle_km_sums_the_age_bands_and_shares_add_up() -> None:
    by_age = vehicles.km_by_age()
    assert len(by_age) == 35 and set(by_age.age_band) == set(vehicles.AGE_BANDS.values())

    km = vehicles.vehicle_km()
    # The age-band shares use the same group kilometres as the group table, not their own total.
    group_km = km.set_index("group").vehicle_km
    assert np.allclose(
        by_age.km_share_within_group, (by_age.vehicle_km / by_age.group.map(group_km)).round(4)
    )
    assert list(km.group) == [*vehicles.KM_GROUPS, "total"]
    total = km[km.group == "total"].iloc[0]
    assert total.n_vehicles == by_age.n_vehicles.sum() == 32_522_330
    assert total.vehicle_km == pytest.approx(by_age.vehicle_km.sum())
    # Shares of the published fleet total, not of a total the table builds from its own rows.
    assert km[km.group != "total"].n_vehicles.sum() == 32_522_330
    assert km[km.group == "car"].fleet_share.iloc[0] == pytest.approx(
        23_173_813 / 32_522_330, abs=5e-5
    )
    heavy = km[km.group == "heavy_truck"].iloc[0]
    assert heavy.km_per_vehicle > 4 * km[km.group == "car"].iloc[0].km_per_vehicle

    merged = vehicles.vehicle_km(by_rate_group=True)
    assert list(merged.group) == [*vehicles.RATE_GROUPS, "total"]
    vans = merged[merged.group == vehicles.MERGED_GROUP].iloc[0]
    assert vans.n_vehicles == km[km.group.isin(["van", "light_truck"])].n_vehicles.sum()


def test_a_unit_type_without_a_group_stops_the_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    # Grouping would leave out the crashes of a type the groups do not name, and its occupants.
    tables = {
        name: io_tables.read_table(name)
        for name in ("tables_units_by_type", "tables_victims_by_mode")
    }
    for name, table in tables.items():
        renamed = table.unit_type.mask(table.unit_type == "Furgoneta", "Furgoneta eléctrica")
        changed = {**tables, name: table.assign(unit_type=renamed)}
        monkeypatch.setattr(io_tables, "read_table", changed.__getitem__)
        with pytest.raises(ValueError, match=r"unit types without a group: \['Furgoneta eléctrica"):
            vehicles._counts(vehicles.KM_YEAR)


def test_quadricycles_are_in_the_crash_counts_of_no_rate() -> None:
    # The methodology page says so beside DGT's grouping in the kilometres, whose reports count
    # light quadricycles with mopeds and heavy ones with motorcycles (Annex 1 of each).
    units = io_tables.read_table("tables_units_by_type")
    listed = units[units.unit_type == "Cuadriciclo"]
    assert vehicles.KM_YEAR in set(listed.year)
    groups = {
        name for name, spec in vehicles.VEHICLE_GROUPS.items() if "Cuadriciclo" in spec["units"]
    }
    assert groups == {"other"} and not groups & set(vehicles.RATE_GROUPS)


def test_rates_recompute_from_their_columns_and_intervals_hold() -> None:
    long = vehicles.rates_2022()
    assert set(long.measure) == set(vehicles.MEASURES)
    assert set(long.group) == set(vehicles.RATE_GROUPS)
    assert len(long) == len(vehicles.RATE_GROUPS) * len(vehicles.MEASURES)
    # Vehicle-km exist for all roads only, so the table has all-roads rows only.
    assert "zone" not in long.columns
    roads = long
    km_columns = ["vehicle_km", "per_billion_km", "per_billion_km_low", "per_billion_km_high"]
    assert roads[km_columns].notna().all(axis=None)
    assert set(roads.denominator) == {vehicles.DENOMINATOR}
    per_km = roads["count"] / roads.vehicle_km * vehicles.BILLION
    assert np.allclose(per_km, roads.per_billion_km)
    per_vehicle = long["count"] / long.n_vehicles * vehicles.PER_VEHICLES
    assert np.allclose(per_vehicle, long.per_100k_vehicles)
    assert (roads.per_billion_km_low <= roads.per_billion_km).all()
    assert (roads.per_billion_km <= roads.per_billion_km_high).all()
    assert (long.per_100k_vehicles_low <= long.per_100k_vehicles).all()
    assert (long.per_100k_vehicles <= long.per_100k_vehicles_high).all()
    # Pinned to the published inputs: TABLA 2.3 2022 car rows and the km table car strata.
    car = long[long.group == "car"].set_index("measure")
    car_km = 1.040664e11 + 6.569315e10 + 4.612673e10 + 5.686434e10 + 3.019795e10
    assert car.loc["fatal_involvement", "count"] == 1_290 + 2 + 7
    assert car.loc["fatal_involvement", "per_billion_km"] == pytest.approx(
        1_299 / car_km * vehicles.BILLION, rel=1e-4
    )
    assert car.loc["occupant_deaths", "count"] == 681  # equals TOT_TUR_MU30DF in the microdata


def test_the_records_give_how_many_occupants_each_crash_killed() -> None:
    # In every year and group they count the yearbook tables' deaths, or the table is refused.
    for year in io_tables.VEHICLE_TABLE_YEARS:
        by_crash = vehicles._deaths_per_crash(year)
        assert list(by_crash.index) == list(vehicles.RATE_GROUPS)
        assert (by_crash.dispersion >= 1).all()
        assert (by_crash.dispersion == 1).equals(by_crash.most_killed_in_one_crash <= 1)
    # 2022: 13 bus occupants killed in six crashes (7, 2, 1, 1, 1 and 1), 681 car occupants in 602.
    by_crash = vehicles._deaths_per_crash(vehicles.KM_YEAR)
    assert by_crash.loc["bus"].tolist() == [6, 7, (7**2 + 2**2 + 4) / 13]
    assert by_crash.loc["car", "crashes_with_occupant_killed"] == 602
    assert by_crash.dispersion.round(2).to_dict() == {
        "motorcycle": 1.06,
        "moped": 1.0,
        "car": 1.30,
        "van_light_truck": 1.18,
        "heavy_truck": 1.0,
        "bus": 4.38,
    }


def test_records_that_count_other_deaths_than_the_yearbook_stop_the_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    killed = vehicles._occupants_killed()
    bus = killed.bus.where(killed.year != vehicles.KM_YEAR, 0)
    monkeypatch.setattr(vehicles, "_occupants_killed", lambda: killed.assign(bus=bus))
    with pytest.raises(ValueError, match="2022, Buses: the crash records count 0 occupants killed"):
        vehicles._deaths_per_crash.__wrapped__(vehicles.KM_YEAR)


def test_only_occupant_deaths_are_widened_for_several_deaths_in_one_crash() -> None:
    long = vehicles.rates_2022()
    killed = long.measure == "occupant_deaths"
    by_crash = ["crashes_with_occupant_killed", "most_killed_in_one_crash", "dispersion"]
    assert long.loc[killed, by_crash].notna().all(axis=None)
    assert long.loc[~killed, by_crash].isna().all(axis=None)
    # Every interval is the exact one of the count; a group's occupant deaths count as the
    # independent events they amount to, their number over the dispersion.
    for row in long.fillna({"dispersion": 1.0}).itertuples():
        count, factor = long.loc[row.Index, "count"], row.dispersion
        ends = np.array(rates.poisson_interval(count / factor)) * factor
        per_km = np.array([row.per_billion_km_low, row.per_billion_km_high]) / row.per_billion_km
        assert np.allclose(per_km, ends / count)
        per_vehicle = np.array([row.per_100k_vehicles_low, row.per_100k_vehicles_high])
        assert np.allclose(per_vehicle / row.per_100k_vehicles, ends / count)
    # Buses: 4.8 per billion km (1.0-14.2); as thirteen independent deaths, 2.6-8.3.
    bus = long[killed & (long.group == "bus")].iloc[0]
    assert bus.per_billion_km == pytest.approx(4.848, abs=5e-4)
    assert bus.per_billion_km_low == pytest.approx(0.987, abs=5e-4)
    assert bus.per_billion_km_high == pytest.approx(14.250, abs=5e-4)


def test_summary_matches_the_yearbook_and_the_long_table() -> None:
    summary = vehicles.summary_2022().set_index("group")
    assert summary.loc["heavy_truck", "fatal_involvement"] == 83 + 2 + 57 + 142
    assert summary.loc["bus", "occupant_deaths"] == 13
    assert summary.loc["car", "injury_involvement"] == 98_475 + 131 + 1_634
    assert summary.loc["car", "occupant_deaths"] == 681
    assert summary.loc["car", "occupant_deaths_per_fatal_involvement"] == pytest.approx(681 / 1299)
    assert summary.loc["heavy_truck", "occupant_deaths_per_fatal_involvement"] < 0.25
    assert summary.loc["motorcycle", "occupant_deaths_per_fatal_involvement"] > 0.9
    assert sorted(summary.rank_fatal_per_bn_km) == list(range(1, len(summary) + 1))
    long = vehicles.rates_2022()
    row = long[(long.group == "bus") & (long.measure == "fatal_involvement")]
    # Rates are kept unrounded, so a printed value is rounded once: vans and light trucks were
    # involved in 278 fatal crashes over 62.54 bn km, 4.445 per bn km, which prints as 4.4.
    assert summary.loc["bus", "fatal_involvement_per_bn_km"] == pytest.approx(
        float(row.per_billion_km.iloc[0]), rel=1e-12
    )
    vans = summary.loc[vehicles.MERGED_GROUP]
    assert f"{vans.fatal_involvement_per_bn_km:.1f}" == "4.4"


def test_ratios_by_year_hold_the_2022_kilometres_and_pool_the_years() -> None:
    table = vehicles.ratios_by_year()
    years = [str(year) for year in io_tables.VEHICLE_TABLE_YEARS]
    span = f"{years[0]}-{years[-1]}"
    assert list(dict.fromkeys(table.period)) == [*years, span]
    assert set(table.group) == set(vehicles.RATE_GROUPS) - {"car"}
    assert set(table.measure) == set(vehicles.MEASURES)
    assert (table.pooled == (table.period == span)).all()
    assert set(table.denominator) == {vehicles.DENOMINATOR}
    rows = table.set_index(["group", "measure", "period"])
    # In 2022 the ratios are those of the rates table.
    summary = vehicles.summary_2022().set_index("group")
    for group in ("heavy_truck", "motorcycle", "moped"):
        for measure in vehicles.MEASURES:
            row = rows.loc[(group, measure, "2022")]
            assert row.ratio_per_bn_km == pytest.approx(
                summary.loc[group, f"{measure}_per_bn_km"]
                / summary.loc["car", f"{measure}_per_bn_km"]
            )
            assert row.ratio_per_100k_vehicles == pytest.approx(
                summary.loc[group, f"{measure}_per_100k_vehicles"]
                / summary.loc["car", f"{measure}_per_100k_vehicles"]
            )
    # Pinned to TABLA 2.3: heavy trucks (four unit types) and cars (three) in fatal crashes.
    trucks = rows.loc["heavy_truck"].loc["fatal_involvement"]
    assert list(trucks.loc[years, "count"]) == [202, 241, 284, 263, 246, 241]
    assert list(trucks.loc[years, "car_count"]) == [1_067, 1_221, 1_299, 1_481, 1_447, 1_382]
    # The pooled row sums the years; with the kilometres fixed, its ratio is the summed counts'
    # ratio times the same kilometre ratio as every year's.
    for (group, measure), block in table.groupby(["group", "measure"]):
        years_only = block[~block.pooled]
        pooled = block[block.pooled].iloc[0]
        assert pooled["count"] == years_only["count"].sum()
        assert pooled.car_count == years_only.car_count.sum()
        km_ratio = years_only.ratio_per_bn_km / (years_only["count"] / years_only.car_count)
        assert np.allclose(km_ratio, km_ratio.iloc[0])
        assert pooled.ratio_per_bn_km == pytest.approx(
            pooled["count"] / pooled.car_count * km_ratio.iloc[0]
        )
        # Every interval holds its ratio; the pooled one is the Poisson interval widened by the
        # square root of the dispersion, floored at 1, with Student's t on the dispersion's five
        # degrees of freedom (the six years less one), since it rests on those years alone.
        for column in ("ratio_per_bn_km", "ratio_per_100k_vehicles"):
            assert (block[f"{column}_low"] < block[column]).all()
            assert (block[column] < block[f"{column}_high"]).all()
        assert pooled.dispersion >= 1
        assert pooled.df == len(years) - 1 == 5 and years_only.df.isna().all()
        assert years_only.homogeneity_p.isna().all()
        # A year's interval is the Poisson one, widened for occupant deaths alone: the variance of
        # the ratio's logarithm takes each count's own factor for several deaths in one crash.
        poisson = 1 / years_only["count"] + 1 / years_only.car_count
        variance = poisson.copy()
        if measure == "occupant_deaths":
            by_crash = [vehicles._deaths_per_crash(int(y)).dispersion for y in years_only.period]
            variance = np.array([f[group] for f in by_crash]) / years_only["count"]
            variance += np.array([f["car"] for f in by_crash]) / years_only.car_count
            assert np.allclose(years_only.dispersion, variance / poisson)
        else:
            assert years_only.dispersion.isna().all()
        half = risk_trends.NORMAL_QUANTILE * np.sqrt(variance)
        for column in ("ratio_per_bn_km", "ratio_per_100k_vehicles"):
            assert np.allclose(np.log(years_only[f"{column}_high"] / years_only[column]), half)
            assert np.allclose(np.log(years_only[column] / years_only[f"{column}_low"]), half)
        se = np.sqrt(pooled.dispersion * (1 / pooled["count"] + 1 / pooled.car_count))
        for column in ("ratio_per_bn_km", "ratio_per_100k_vehicles"):
            for bound in (
                pooled[f"{column}_high"] / pooled[column],
                pooled[column] / pooled[f"{column}_low"],
            ):
                assert np.log(bound) == pytest.approx(risk_trends.t_quantile(5) * se, rel=1e-5)
    # The dispersion is the Pearson chi-square of the type's and the cars' counts by year over
    # its degrees of freedom: 9.82 on 5 for heavy trucks in fatal crashes.
    pooled_trucks = trucks.loc[span]
    assert pooled_trucks.dispersion == pytest.approx(9.822 / 5, rel=1e-3)
    assert 0.05 < pooled_trucks.homogeneity_p < 0.1
    # With t on 5 degrees of freedom the pooled interval per km over 2020-2025 is 1.933-2.371
    # (1.980-2.314 with the normal quantile).
    assert pooled_trucks.ratio_per_bn_km_low == pytest.approx(1.933, abs=5e-4)
    assert pooled_trucks.ratio_per_bn_km_high == pytest.approx(2.371, abs=5e-4)
    # Bus occupants killed in 2022, seven of the thirteen in one crash: 2.16 times cars' rate,
    # 0.69-6.75; as independent deaths, 1.25-3.73. Over the six years, 1.04 (0.57-1.89).
    buses = rows.loc["bus"].loc["occupant_deaths"]
    columns = ["ratio_per_bn_km", "ratio_per_bn_km_low", "ratio_per_bn_km_high"]
    assert buses.loc["2022", columns].tolist() == pytest.approx([2.157, 0.689, 6.754], abs=5e-4)
    assert buses.loc[span, columns].tolist() == pytest.approx([1.037, 0.568, 1.893], abs=5e-4)
    # 2022 is the heavy trucks' highest year against cars; the pooled ratio is lower.
    assert trucks.loc[years, "ratio_per_bn_km"].idxmax() == "2022"
    assert pooled_trucks.ratio_per_bn_km < trucks.loc["2022", "ratio_per_bn_km"]


@pytest.mark.skipif(
    not io_exposure.staging_path("km_vehiculos_km").exists(),
    reason="run `python scripts/ingest.py exposure` first",
)
def test_each_years_own_kilometres_come_from_table_5_by_rate_group() -> None:
    km = vehicles.km_by_exercise()
    # Table 5 of the latest release gives every exercise, summed into the rate groups: tractor
    # units with heavy trucks, vans with light trucks.
    assert set(km.release) == {2025}
    assert sorted(km.year.unique()) == sorted(risk_trends.KM_METHODS) == [2022, 2023, 2024, 2025]
    assert set(km.group) == set(vehicles.RATE_GROUPS)
    by_year = km.set_index(["year", "group"]).vehicle_km
    # Pinned to table 5 (tens of millions of km): 2023's own row, and 2022's heavy trucks with the
    # tractor units, 686.8 + 1,965.3.
    assert by_year[(2023, "motorcycle")] == pytest.approx(1_026.440890809926e7)
    assert by_year[(2023, "car")] == pytest.approx(30_537.0864273944e7)
    assert by_year[(2022, "heavy_truck")] == pytest.approx((686.8 + 1_965.3) * 1e7)
    totals = km.groupby("year").vehicle_km.sum() / 1e9
    assert totals[2023] == pytest.approx(409.717, abs=5e-4)
    # The total of 2022 is the 2022 release's; its trucks are split a little differently.
    main = vehicles.vehicle_km(by_rate_group=True).set_index("group").vehicle_km
    assert totals[2022] * 1e9 == pytest.approx(main["total"], abs=4e6)
    assert by_year[(2022, "heavy_truck")] > main["heavy_truck"]


@pytest.mark.skipif(
    not io_exposure.staging_path("km_vehiculos_km").exists(),
    reason="run `python scripts/ingest.py exposure` first",
)
def test_ratios_by_exercise_set_each_year_against_its_own_kilometres() -> None:
    table = vehicles.ratios_by_exercise()
    years = [2022, 2023, 2024, 2025]
    assert sorted(table.year.unique()) == years
    assert set(table.group) == set(vehicles.RATE_GROUPS) - {"car"}
    assert set(table.measure) == set(vehicles.MEASURES)
    assert len(table) == len(years) * (len(vehicles.RATE_GROUPS) - 1) * len(vehicles.MEASURES)
    # Each year carries its exercise's method; only 2022 and 2023 share the approach of 2022.
    methods = table.drop_duplicates("year").set_index("year")
    assert (methods.method == methods.index.map(risk_trends.KM_METHODS)).all()
    assert methods.same_approach_as_base.tolist() == [True, True, False, False]
    # The ratio is each year's counts over its own kilometres, the cars' likewise.
    ratio = (table["count"] / table.vehicle_km) / (table.car_count / table.car_vehicle_km)
    assert np.allclose(ratio, table.ratio_per_bn_km)
    assert (table.ratio_per_bn_km_low < table.ratio_per_bn_km).all()
    assert (table.ratio_per_bn_km < table.ratio_per_bn_km_high).all()
    # The counts are the yearbook tables', as in the ratios on the 2022 kilometres.
    by_year = vehicles.ratios_by_year().astype({"period": str})
    fixed = by_year[~by_year.pooled].assign(year=lambda d: d.period.astype(int))
    merged = table.merge(
        fixed[["year", "group", "measure", "count", "car_count"]],
        on=["year", "group", "measure"],
        suffixes=("", "_fixed"),
    )
    assert len(merged) == len(table)
    assert (merged["count"] == merged.count_fixed).all()
    assert (merged.car_count == merged.car_count_fixed).all()
    # So are the intervals, which rest on the counts alone: as wide, on the log scale.
    widths = fixed.assign(width=fixed.ratio_per_bn_km_high / fixed.ratio_per_bn_km_low)
    widths = table.merge(widths[["year", "group", "measure", "width"]])
    assert len(widths) == len(table)
    assert np.allclose(widths.ratio_per_bn_km_high / widths.ratio_per_bn_km_low, widths.width)
    # Every row names the release whose table 5 gives its kilometres.
    assert set(table.release) == {2025}
    # Only 2023 is set against 2022: the ratio of the two ratios. Its log-normal interval from
    # the four counts is widened, as the pooled ratios' are, by the ratio's year-to-year scatter on
    # the 2022 kilometres (the dispersion of the pooled row by year), with Student's t on its five
    # degrees of freedom, so a change is read against an ordinary year's variation.
    compared = table[table.change_from_base.notna()]
    assert set(compared.year) == {2023}
    assert table.dispersion.notna().equals(table.change_from_base.notna())
    pooled = by_year[by_year.pooled].set_index(["group", "measure"])
    for row in compared.itertuples():
        assert row.dispersion == pooled.loc[(row.group, row.measure), "dispersion"]
        assert row.df == pooled.loc[(row.group, row.measure), "df"] == 5
    rows = table.set_index(["group", "measure", "year"]).sort_index()
    # Motorcycles in fatal crashes: 9.76 against 10.15, a change of -4% (-21% to +17%); their
    # ratio scatters no more than chance from year to year, so the dispersion is the floor of 1.
    bike = rows.loc[("motorcycle", "fatal_involvement")]
    assert bike.loc[2022, "ratio_per_bn_km"] == pytest.approx(10.147, abs=5e-4)
    assert bike.loc[2023, "ratio_per_bn_km"] == pytest.approx(9.763, abs=5e-4)
    change = bike.loc[2023]
    assert change.change_from_base == pytest.approx(
        change.ratio_per_bn_km / bike.loc[2022, "ratio_per_bn_km"]
    )
    assert change.dispersion == 1
    half = risk_trends.t_quantile(5) * np.sqrt(1 / 486 + 1 / 1_481 + 1 / 432 + 1 / 1_299)
    assert np.log(change.change_from_base_high / change.change_from_base) == pytest.approx(half)
    assert np.log(change.change_from_base / change.change_from_base_low) == pytest.approx(half)
    assert change.change_from_base_low == pytest.approx(0.7908, abs=5e-4)
    assert change.change_from_base_high == pytest.approx(1.1705, abs=5e-4)
    # Heavy trucks: 1.98 against 2.50, -21%. The Poisson interval alone, -34% to -5%, would leave
    # out no change, but their ratio scatters about twice as much as chance from year to year
    # (dispersion 9.822 / 5), and widened by it the interval, -43% to +11%, does not.
    trucks = rows.loc[("heavy_truck", "fatal_involvement")]
    change = trucks.loc[2023]
    assert change.change_from_base == pytest.approx(0.7945, abs=5e-5)
    assert change.dispersion == pytest.approx(9.822 / 5, rel=1e-3)
    counts = (263, 1_481, trucks.loc[2022, "count"], trucks.loc[2022, "car_count"])
    poisson = risk_trends.NORMAL_QUANTILE * np.sqrt(sum(1 / c for c in counts))
    assert change.change_from_base * np.exp(poisson) < 1
    half = risk_trends.t_quantile(5) * np.sqrt(change.dispersion * sum(1 / c for c in counts))
    assert np.log(change.change_from_base_high / change.change_from_base) == pytest.approx(half)
    assert change.change_from_base_low == pytest.approx(0.5670, abs=5e-4)
    assert change.change_from_base_high == pytest.approx(1.1133, abs=5e-4)
    assert change.change_from_base_low < 1 < change.change_from_base_high
    # In the exercises made by another method motorcycles have more kilometres per car kilometre,
    # so their ratios are lower; they are not set against 2022.
    for year in (2024, 2025):
        assert bike.loc[year, "ratio_per_bn_km"] < bike.loc[2022, "ratio_per_bn_km"]
        assert np.isnan(bike.loc[year, "change_from_base"])
    # 2022 on table 5 gives the rates table's ratios to the precision the page prints.
    summary = vehicles.summary_2022().set_index("group")
    for (group, measure), block in table[table.year == 2022].groupby(["group", "measure"]):
        main = (
            summary.loc[group, f"{measure}_per_bn_km"] / summary.loc["car", f"{measure}_per_bn_km"]
        )
        assert f"{block.ratio_per_bn_km.iloc[0]:.1f}" == f"{main:.1f}"
