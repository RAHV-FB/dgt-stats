"""Vehicle types compared per vehicle on the road and per kilometre driven.

The page gives the three results: the ranking of vehicle types depends on the denominator; the
motorcycle's excess per kilometre is one of frequency and the heavy truck's one of severity; and
most of the people killed in heavy-truck crashes were outside the truck. Beside its main ratios to
cars, for the year of DGT's first kilometre release, it gives the same ratios over every year of
the yearbook tables, on the same kilometres, so a reader can see how far that year stands for the
others; and the ratios of every year DGT estimated the kilometres for, on that year's own
kilometres, each marked by the method of DGT's estimation exercise, so a reader can see which years
share a method. ``technical_notes`` gives the methodology page the fleet and kilometres behind the
rates and how the crash counts and the kilometres are matched. Many sentences are checked against
the tables (``_facts``) before either is written.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from dgt_stats.io_exposure import KM_SERIES_CATEGORIES, KM_TABLE_5_UNIT
from dgt_stats.rates import rate_ratio
from dgt_stats.risk_trends import (
    KM_LATER_EXERCISES,
    KM_REPORT_2023_URL,
    NORMAL_QUANTILE,
    t_quantile,
)
from dgt_stats.site.components import (
    _change,
    _fmt_int,
    _fmt_pct,
    _join,
    downloads,
    esc,
    figure,
    figure_ref,
    limitation,
    read_table,
    render_page,
    summary,
    table,
)
from dgt_stats.validate import KM_TABLE_5_DECIMALS
from dgt_stats.vehicles import (
    MERGED_GROUP,
    MORENO_GONZALEZ_LABEAGA_2027_CITATION,
    MORENO_GONZALEZ_LABEAGA_2027_URL,
    RATE_GROUPS,
    REFERENCE_GROUP,
)
from dgt_stats.vehicles import label as group_label

# The section of the methodology page that holds this page's technical notes.
NOTES_ANCHOR = "vehicle-kilometres"


def _x(value: float) -> str:
    """A ratio to cars, to one decimal: the rates rest on one year of modelled kilometres.

    Every ratio on the page uses this one precision.
    """
    return f"{value:.1f} times"


# A non-breaking space keeps a weight class on one line ("3,500 kg") when a label wraps.
NBSP = " "


def _label(text: object) -> str:
    """A vehicle type's label, with its weight class kept on one line."""
    return str(text).replace(" kg", NBSP + "kg")


def _ends(row: pd.Series) -> str:
    """The two ends of the 95% interval of a ratio to cars per kilometre, to the precision of
    ``_x``."""
    return f"{row.ratio_per_bn_km_low:.1f}–{row.ratio_per_bn_km_high:.1f}"


def _interval(row: pd.Series) -> str:
    """The 95% interval of a ratio to cars per kilometre, named."""
    return f"95% interval {_ends(row)}"


def _or(items: list[str]) -> str:
    """'a', 'a or b', 'a, b or c'."""
    return items[0] if len(items) < 2 else ", ".join(items[:-1]) + " or " + items[-1]


def _ranked(rates: pd.DataFrame, count: int, sentence: bool = True) -> str:
    """The first ``count`` vehicle types of a ranking in words, to open a sentence or not:
    'Buses and trucks over 3,500 kg'."""
    names = [_label(str(label).lower()) for label in rates.label[:count]]
    text = ", ".join(names[:-1]) + (", then " if count > 2 else " and ") + names[-1]
    return text[:1].upper() + text[1:] if sentence else text


def _with_interval(row: pd.Series) -> str:
    """A ratio to cars per kilometre with its 95% interval in brackets, for a table cell."""
    return f"{row.ratio_per_bn_km:.1f} ({_ends(row)})"


def _change_interval(row: pd.Series) -> str:
    """The 95% interval of a year's ratio against the base year's, as signed changes."""
    return (
        f"95% interval {_change(row.change_from_base_low, 0)} to "
        f"{_change(row.change_from_base_high, 0)}"
    )


def _fuel_price_study() -> str:
    """The citation of the study of fuel prices and crashes by vehicle type, as context."""
    return (
        f'<a href="{MORENO_GONZALEZ_LABEAGA_2027_URL}">'
        f"{esc(MORENO_GONZALEZ_LABEAGA_2027_CITATION)}</a>"
    )


# The notes call a vehicle old from this age on: the kilometre table's two oldest bands.
OLD_AGE = 15
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def _facts() -> SimpleNamespace:
    """Every figure the page and its technical notes quote, read from the tables, with the checks
    that the sentences built on them still hold."""
    rates = read_table("q6_summary_2022").set_index("group")
    year = int(read_table("q6_rates_2022").year.iloc[0])
    car, truck, bike = rates.loc["car"], rates.loc["heavy_truck"], rates.loc["motorcycle"]
    # DGT's yearly kilometre exercises, each marked by whether it followed the approach of the one
    # before; the later release sets them side by side.
    exercises = read_table("risk_km_crosscheck").set_index("year")
    km_years = [int(y) for y in exercises.index]
    comparable = exercises.comparable_with_year_before.astype(bool)
    same_approach = [int(y) for y in exercises.index[comparable]]
    new_method = [y for y in km_years if y > year and y not in same_approach]
    # The rates with their 95% intervals, all roads.
    intervals = read_table("q6_rates_2022")
    intervals = intervals.set_index(["measure", "group"])

    def bounds(measure: str, group: str) -> tuple[float, float]:
        row = intervals.loc[(measure, group)]
        return float(row.per_billion_km_low), float(row.per_billion_km_high)

    fatal_per_km = rates.fatal_involvement_per_bn_km.sort_values(ascending=False)
    leader, second, third = fatal_per_km.index[:3]

    per_vehicle = float(
        truck.fatal_involvement_per_100k_vehicles / car.fatal_involvement_per_100k_vehicles
    )
    per_km = float(truck.fatal_involvement_per_bn_km / car.fatal_involvement_per_bn_km)
    bike_per_vehicle = float(
        bike.fatal_involvement_per_100k_vehicles / car.fatal_involvement_per_100k_vehicles
    )
    bike_per_km = float(bike.fatal_involvement_per_bn_km / car.fatal_involvement_per_bn_km)
    truck_distance = float(truck.km_per_vehicle / car.km_per_vehicle)
    bike_crashes = float(bike.injury_involvement_per_bn_km / car.injury_involvement_per_bn_km)
    truck_crashes = float(truck.injury_involvement_per_bn_km / car.injury_involvement_per_bn_km)
    bike_fatal_share = bike_per_km / bike_crashes
    truck_fatal_share = per_km / truck_crashes
    truck_occupants = float(truck.occupant_deaths_per_fatal_involvement)
    bike_occupants = float(bike.occupant_deaths_per_fatal_involvement)
    car_occupants = float(car.occupant_deaths_per_fatal_involvement)
    # The types in the figure's two rankings, from the highest rate down.
    ranked_per_vehicle = rates.sort_values("fatal_involvement_per_100k_vehicles", ascending=False)
    top_per_vehicle = set(ranked_per_vehicle.index[:2])
    truck_class = str(truck.label).removeprefix("Trucks ")
    order = rates.sort_values("fatal_involvement_per_bn_km", ascending=False)
    next_two = rates.loc[["moped", "bus"], "fatal_involvement"]
    # The second type's rate per kilometre against the third's, with its log-normal interval:
    # whether the two can be put in order is a test of their ratio, not of overlapping intervals.
    second_row = intervals.loc[("fatal_involvement", second)]
    third_row = intervals.loc[("fatal_involvement", third)]
    next_ratio, next_low, next_high = rate_ratio(
        float(second_row["count"]),
        float(second_row.vehicle_km),
        float(third_row["count"]),
        float(third_row.vehicle_km),
    )

    # Each type's ratio to cars in every year of the yearbook tables and pooled over them, with
    # the fleet and kilometres of the year compared here held for every year.
    by_year = read_table("q6_ratios_by_year").astype({"period": str})
    span = str(by_year.loc[by_year.pooled, "period"].iloc[0])
    first_year, last_year = (int(part) for part in span.split("-"))

    def ratios(group: str, measure: str) -> pd.DataFrame:
        rows = by_year[(by_year.group == group) & (by_year.measure == measure)]
        return rows.set_index("period")

    truck_fatal = ratios("heavy_truck", "fatal_involvement")
    truck_years = truck_fatal.loc[~truck_fatal.pooled, "ratio_per_bn_km"]
    truck_years_per_vehicle = truck_fatal.loc[~truck_fatal.pooled, "ratio_per_100k_vehicles"]
    n_years = len(truck_years)
    # The intervals over all the years: Poisson, widened by the dispersion, with Student's t on
    # the dispersion's degrees of freedom, since it is estimated from those few years.
    pooled_rows = by_year[by_year.pooled]
    pooled_df = int(pooled_rows.df.iloc[0])
    pooled_half = t_quantile(pooled_df) * np.sqrt(
        pooled_rows.dispersion * (1 / pooled_rows["count"] + 1 / pooled_rows.car_count)
    )
    truck_this_year, truck_pooled = truck_fatal.loc[str(year)], truck_fatal.loc[span]
    # The share of injury-crash involvements that were fatal, against a car's: the kilometres
    # cancel, so it rests on the crash counts alone.
    truck_fatal_shares = (
        truck_fatal.ratio_per_bn_km / ratios("heavy_truck", "injury_involvement").ratio_per_bn_km
    )
    occupants = ratios("heavy_truck", "occupant_deaths")
    occupants_this_year, occupants_pooled = occupants.loc[str(year)], occupants.loc[span]
    # How each type's occupants killed in the year compared here fell into crashes, and the
    # intervals of single years: Poisson for involvement; for occupant deaths, widened by the
    # dispersion that crashes killing several give.
    killed = intervals.loc["occupant_deaths"]
    bus_killed, bus_pooled = killed.loc["bus"], ratios("bus", "occupant_deaths").loc[span]
    yearly = by_year[~by_year.pooled]
    of_deaths = yearly.measure == "occupant_deaths"
    yearly_half = NORMAL_QUANTILE * np.sqrt(
        yearly.dispersion.where(of_deaths, 1.0) * (1 / yearly["count"] + 1 / yearly.car_count)
    )
    bike_fatal = ratios("motorcycle", "fatal_involvement")
    bike_years = bike_fatal.loc[~bike_fatal.pooled, "ratio_per_bn_km"]
    bike_this_year = bike_fatal.loc[str(year)]
    # The share of each type's fleet, and of its kilometres, in vehicles 15 or more years old.
    by_age = read_table("q6_km_by_age_2022")
    old = by_age.age_band.str.extract(r"^(\d+)", expand=False).astype(int) >= OLD_AGE
    old_fleet = (
        by_age.n_vehicles.where(old, 0).groupby(by_age.group).sum()
        / by_age.groupby("group").n_vehicles.sum()
    )
    old_km = (
        by_age.vehicle_km.where(old, 0).groupby(by_age.group).sum()
        / by_age.groupby("group").vehicle_km.sum()
    )
    # Each year's crashes against the kilometres DGT estimated for that year, marked by the method
    # of each estimation exercise; only a year estimated by the approach of the year compared here
    # is set against it.
    by_exercise = read_table("q6_ratios_by_exercise")
    own_fatal = by_exercise[by_exercise.measure == "fatal_involvement"]

    def own_km(group: str) -> pd.DataFrame:
        return own_fatal[own_fatal.group == group].set_index("year")

    bike_own, truck_own = own_km("motorcycle"), own_km("heavy_truck")
    exercise_years = [int(y) for y in bike_own.index]
    # The lowest and the highest of every year's ratio in whole numbers, for the section's heading.
    bike_own_ends = [
        round(float(end))
        for end in (bike_own.ratio_per_bn_km.min(), bike_own.ratio_per_bn_km.max())
    ]
    # The release whose table 5 gives every exercise's kilometres.
    releases = {int(r) for r in by_exercise.release.unique()}
    release = min(releases)
    same_years = [int(y) for y in bike_own.index[bike_own.same_approach_as_base.astype(bool)]]
    other_years = [y for y in exercise_years if y not in same_years]
    later = [y for y in same_years if y != year]
    # A later year set against the year compared here: the change's interval is the Poisson one
    # from the four counts widened by the ratio's year-to-year scatter on the kilometres of the
    # year compared here, the dispersion of the pooled rows by year, with Student's t on its
    # degrees of freedom; so a change is read against an ordinary year's variation.
    compared_rows = by_exercise[by_exercise.change_from_base.notna()]
    base_rows = by_exercise[by_exercise.year == year].set_index(["group", "measure"])
    scatter = pooled_rows.set_index(["group", "measure"])

    def change_half(row: pd.Series) -> float:
        key = (row.group, row.measure)
        counts = (row["count"], row.car_count, *base_rows.loc[key, ["count", "car_count"]])
        dispersion, df = float(scatter.loc[key, "dispersion"]), int(scatter.loc[key, "df"])
        return float(t_quantile(df) * np.sqrt(dispersion * sum(1 / float(c) for c in counts)))

    changes_widened = len(compared_rows) > 0 and all(
        np.isclose(
            float(row.dispersion), float(scatter.loc[(row.group, row.measure), "dispersion"])
        )
        and int(row.df) == int(scatter.loc[(row.group, row.measure), "df"])
        and np.isclose(np.log(row.change_from_base_high / row.change_from_base), change_half(row))
        and np.isclose(np.log(row.change_from_base / row.change_from_base_low), change_half(row))
        for _, row in compared_rows.iterrows()
    )
    # Motorcycles' kilometres per car kilometre in each exercise, against the year compared here,
    # and their ratio to cars in the exercises made by another method, on those exercises' own
    # kilometres and on the year compared here's.
    bike_km_share = bike_own.vehicle_km / bike_own.car_vehicle_km
    bike_km_shift = bike_km_share / bike_km_share[year] - 1
    bike_other_own = [float(bike_own.loc[y, "ratio_per_bn_km"]) for y in other_years]
    bike_other_fixed = [float(bike_years[str(y)]) for y in other_years]
    # Table 5's row for the year compared here against the kilometres of the main rates: the same
    # total and the same kilometres for every group but the trucks, of which table 5 counts a little
    # more among the heavy ones (to its rounding, a million km a category).
    main_km = read_table("q6_vehicle_km_2022").set_index("group").vehicle_km
    first_rows = by_exercise[by_exercise.year == year]
    first_km = first_rows.drop_duplicates("group").set_index("group").vehicle_km
    first_km[REFERENCE_GROUP] = float(first_rows.car_vehicle_km.iloc[0])
    half_unit = 0.5 * 10.0**-KM_TABLE_5_DECIMALS * KM_TABLE_5_UNIT
    same_km = [
        g for g in RATE_GROUPS if g in first_km.index and g not in ("heavy_truck", MERGED_GROUP)
    ]
    first_km_agrees = (
        abs(float(first_km.sum()) - float(main_km["total"]))
        <= half_unit * len(KM_SERIES_CATEGORIES)
        and all(abs(float(first_km[g]) - float(main_km[g])) <= half_unit for g in same_km)
        and float(first_km["heavy_truck"]) > float(main_km["heavy_truck"])
        and float(first_km[MERGED_GROUP]) < float(main_km[["van", "light_truck"]].sum())
    )
    # Its ratios are the main rates' to the precision the page prints.
    main_ratio = {
        (group, measure): float(rates.loc[group, f"{measure}_per_bn_km"])
        / float(car[f"{measure}_per_bn_km"])
        for group in rates.index
        for measure in ("injury_involvement", "fatal_involvement", "occupant_deaths")
    }
    first_ratios_agree = all(
        f"{row.ratio_per_bn_km:.1f}" == f"{main_ratio[(row.group, row.measure)]:.1f}"
        for row in first_rows.itertuples()
    )

    # Each sentence of the page and its notes describes one of these directions; stop if the
    # tables no longer show it.
    checks = {
        "the heavy-truck label names its weight class": truck_class != str(truck.label)
        and truck_class.startswith("over "),
        "heavy trucks exceed cars both ways, by less per kilometre": per_vehicle > per_km > 1,
        "the table by year repeats the rates table in the year compared here": bool(
            np.isclose(truck_this_year.ratio_per_bn_km, per_km)
            and np.isclose(truck_this_year.ratio_per_100k_vehicles, per_vehicle)
            and np.isclose(truck_fatal_shares[str(year)], truck_fatal_share)
            and np.isclose(bike_years[str(year)], bike_per_km)
            and np.isclose(
                occupants_this_year.ratio_per_bn_km,
                truck.occupant_deaths_per_bn_km / car.occupant_deaths_per_bn_km,
            )
        ),
        "the year compared here gave heavy trucks their highest ratios to cars of the years in "
        "the tables, per vehicle and per kilometre": all(
            bool((ratio_by_year.drop(str(year)) < ratio_by_year[str(year)]).all())
            for ratio_by_year in (truck_years, truck_years_per_vehicle)
        ),
        "pooled over the years, heavy trucks still exceed cars both ways, by less per kilometre, "
        "clearly": float(truck_pooled.ratio_per_100k_vehicles) > float(truck_pooled.ratio_per_bn_km)
        and float(truck_pooled.ratio_per_bn_km_low) > 1,
        "heavy trucks' ratios to cars are higher in the year compared here than pooled over the "
        "years, per vehicle and per kilometre": per_vehicle
        > float(truck_pooled.ratio_per_100k_vehicles)
        and per_km > float(truck_pooled.ratio_per_bn_km),
        "the intervals over the years are the Poisson ones widened by the dispersion, floored at "
        "1, with Student's t on its degrees of freedom, the years less one": bool(
            (pooled_rows.df == n_years - 1).all()
            and (pooled_rows.dispersion >= 1).all()
            and all(
                np.allclose(np.log(pooled_rows[f"{ratio}_high"] / pooled_rows[ratio]), pooled_half)
                and np.allclose(
                    np.log(pooled_rows[ratio] / pooled_rows[f"{ratio}_low"]), pooled_half
                )
                for ratio in ("ratio_per_bn_km", "ratio_per_100k_vehicles")
            )
        ),
        "a year's intervals of involvement take each vehicle as independent, and those of "
        "occupant deaths are widened for the crashes that killed several": bool(
            (yearly.dispersion.notna() == of_deaths).all()
            and yearly.dispersion[of_deaths].min() >= 1
            and yearly.dispersion[of_deaths].max() > 1
            and all(
                np.allclose(np.log(yearly[f"{ratio}_high"] / yearly[ratio]), yearly_half)
                and np.allclose(np.log(yearly[ratio] / yearly[f"{ratio}_low"]), yearly_half)
                for ratio in ("ratio_per_bn_km", "ratio_per_100k_vehicles")
            )
        ),
        "more than half the bus occupants killed in the year compared here died in one crash, as "
        "in no other type": list(
            killed.index[killed.most_killed_in_one_crash > killed["count"] / 2]
        )
        == ["bus"]
        and killed.dispersion.idxmax() == "bus",
        "the rates of occupants killed, and the buses' ratio to cars over the years, are per "
        "kilometre driven by the vehicles, the fleet times its mean": bool(
            np.allclose(killed.vehicle_km / (rates.n_vehicles * rates.km_per_vehicle), 1, atol=1e-3)
            and np.allclose(killed.per_billion_km, 1e9 * killed["count"] / killed.vehicle_km)
            and np.isclose(
                bus_pooled.ratio_per_bn_km,
                (bus_pooled["count"] / killed.vehicle_km["bus"])
                / (bus_pooled.car_count / killed.vehicle_km["car"]),
            )
        ),
        "the ratio of the rates of occupants killed over the years cannot put buses and cars in "
        "order": float(bus_pooled.ratio_per_bn_km_low) < 1 < float(bus_pooled.ratio_per_bn_km_high),
        # docs/FINDINGS.md calls it the highest of the years; the page gives it beside the ratio
        # over the years.
        "the heavy truck's fatal share against a car's is highest in the year compared here and "
        "still a severity excess over the years": truck_fatal_shares.drop(span).idxmax()
        == str(year)
        and truck_fatal_share > float(truck_fatal_shares[span]) > 2,
        "motorcycles are in fatal crashes far more often per kilometre than cars in every year": (
            float(bike_years.min()) > 5
        ),
        "mopeds have the oldest fleet and the largest share of kilometres in old vehicles, and "
        "most mopeds are old": old_fleet.idxmax() == "moped"
        and old_km.idxmax() == "moped"
        and float(old_fleet["moped"]) > 0.5,
        "a heavy truck is driven further than a car": truck_distance > 1,
        "a motorcycle is driven less than a car, and its ratio rises per kilometre": (
            float(bike.km_per_vehicle) < float(car.km_per_vehicle)
            and 1 < bike_per_vehicle < bike_per_km
        ),
        "buses and heavy trucks lead per vehicle, and each ranks lower per kilometre": (
            top_per_vehicle == {"bus", "heavy_truck"}
            and all(
                list(order.index).index(g) > list(ranked_per_vehicle.index).index(g)
                for g in top_per_vehicle
            )
        ),
        "motorcycles lead per kilometre, clear of every other type's interval": leader
        == "motorcycle"
        and bounds("fatal_involvement", "motorcycle")[0]
        > max(bounds("fatal_involvement", g)[1] for g in fatal_per_km.index[1:]),
        "mopeds and buses come next per kilometre, and the ratio of their rates cannot put them "
        "in order": {second, third} == {"moped", "bus"} and next_low < 1 < next_high,
        "the next two per kilometre rest on few vehicles in fatal crashes": bool(
            (next_two < 100).all()
        ),
        "the motorcycle's excess is mostly frequency": bike_crashes > bike_fatal_share > 1,
        "the heavy truck's excess is severity, by a wide margin": truck_crashes < 1
        and truck_fatal_share > 2,
        "most deaths in heavy-truck fatal crashes are outside the truck": truck_occupants < 0.5,
        # Overlapping intervals are no test: the ratio of the two rates is.
        "heavy trucks' own occupants killed per km: below cars' over the years, too few in one "
        "year to tell from cars', and far below the involvement ratio either way": float(
            occupants_pooled.ratio_per_bn_km_high
        )
        < 1
        and float(occupants_this_year.ratio_per_bn_km_low)
        < 1
        < float(occupants_this_year.ratio_per_bn_km_high)
        and float(occupants_this_year.ratio_per_bn_km_high)
        < float(truck_this_year.ratio_per_bn_km_low)
        and float(occupants_pooled.ratio_per_bn_km_high) < float(truck_pooled.ratio_per_bn_km_low),
        "the table on each year's own kilometres has DGT's exercises, marked as the crosscheck "
        "marks them: the year compared here, the one later year made by its approach, and the "
        "years made by another method": exercise_years == km_years
        and same_years == [year, *same_approach]
        and later == same_approach
        and other_years == new_method,
        "table 5's row for the year compared here has its release's kilometres but for the "
        "trucks, of which it counts a little more among the heavy ones, and its ratios to the "
        "precision printed": first_km_agrees and first_ratios_agree,
        "every year's kilometres are read from the table 5 of one release": len(releases) == 1,
        "a later year's change on the year compared here is read against the ratio's ordinary "
        "variation from year to year: the interval from the four counts widened by the "
        "dispersion of the ratio over the years on the year compared here's kilometres, with "
        "Student's t on its degrees of freedom": changes_widened
        and sorted({int(y) for y in compared_rows.year}) == later,
        "on the later year made by the same approach, motorcycles' ratio to cars cannot be told "
        "from the year compared here's": all(
            float(bike_own.loc[y, "change_from_base_low"])
            < 1
            < float(bike_own.loc[y, "change_from_base_high"])
            for y in later
        ),
        # The comparison of heavy trucks starts from their highest year on the year compared
        # here's kilometres (the guard on the table by year above), and the crash counts alone
        # give it a lower ratio on those kilometres too.
        "nor can heavy trucks', which were at their highest in the year compared here and whose "
        "later year's crashes alone give a lower ratio on its kilometres": all(
            float(truck_own.loc[y, "change_from_base_low"])
            < 1
            < float(truck_own.loc[y, "change_from_base_high"])
            and float(truck_years[str(y)]) < float(truck_years[str(year)])
            for y in later
        )
        and truck_years.idxmax() == str(year),
        "the exercises made by another method give motorcycles more kilometres per car "
        "kilometre than the year compared here's, and lower ratios to cars than the same crashes "
        "on the kilometres of the year compared here": bool((bike_km_shift[other_years] > 0).all())
        and all(own < fixed for own, fixed in zip(bike_other_own, bike_other_fixed)),
        # docs/FINDINGS.md gives these ratios as a limit on the size of the motorcycles' lead.
        "on the kilometres of the exercises made by another method, motorcycles' ratio to cars is "
        "lower than in the year compared here, and still far above one": max(bike_other_own)
        < bike_per_km
        and float(bike_own.loc[other_years, "ratio_per_bn_km_low"].min()) > 5,
        "the lowest and the highest of motorcycles' ratios to cars on each year's own kilometres "
        "are two different whole numbers": bike_own_ends[0] < bike_own_ends[1],
        "the latest exercise changed the models' variables of every vehicle type but cars": (
            str(bike_own.loc[other_years[-1], "method"]).find("every category but cars") > 0
        ),
        "DGT's first kilometre exercise is the year compared here; of the later ones, the first "
        "followed the same approach and each one after it used another method": km_years[0] == year
        and same_approach == [km_years[1]]
        and new_method == km_years[2:]
        and len(new_method) >= 1,
        "each exercise after the change of method is described from its own report": all(
            y in KM_LATER_EXERCISES for y in new_method[1:]
        ),
    }
    failed = [claim for claim, holds in checks.items() if not holds]
    if failed:
        raise ValueError(f"vehicles page: the tables no longer support: {failed}")
    return SimpleNamespace(**locals())


def page_vehicles(captions: dict[str, str]) -> str:
    f = _facts()
    year, truck, car = f.year, f.truck, f.car

    pooled = f.truck_pooled
    body = summary(
        f"Per kilometre in {year}, motorcycles were in fatal crashes {_x(f.bike_per_km)} as often "
        f"as cars ({_interval(f.bike_this_year)}), mostly because they are in more crashes. Heavy "
        f"trucks ({_label(f.truck_class)}) had {_x(f.per_km)} a car's rate "
        f"({_ends(f.truck_this_year)}): they are in fewer crashes, but more of them are fatal, and "
        "most of those killed were outside the truck. Per vehicle, buses and heavy trucks had the "
        f"highest rates, a truck's {_x(f.per_vehicle)} a car's, partly because it is driven "
        f"{_x(f.truck_distance)} as far. The trucks' ratios were their highest of "
        f"{f.first_year}–{f.last_year}."
    )

    body += '<h2 id="ranking">The ranking depends on the denominator</h2>'
    body += (
        "<p>Per vehicle on the road, buses and heavy trucks had the highest rates of "
        f"involvement in fatal crashes in {year} (Figure {figure_ref('v1_per_vehicle_vs_per_km')}"
        f"). Over {f.first_year}–{f.last_year} heavy trucks' ratios to cars were lower than in "
        f"{year}: with each year's crashes set against the {year} fleet and kilometres, the "
        f"{WORDS[f.n_years]} years together give {_x(pooled.ratio_per_100k_vehicles)} per vehicle "
        f"and {_x(pooled.ratio_per_bn_km)} per kilometre ({_interval(pooled)}).</p>"
        "<p>Per kilometre, motorcycles had the highest rate, and its 95% interval is clear of "
        f"every other type's. A motorcycle is driven {_fmt_int(f.bike.km_per_vehicle)} km a year "
        f"against a car's {_fmt_int(car.km_per_vehicle)}, so its rate rises from "
        f"{_x(f.bike_per_vehicle)} a car's per vehicle to {_x(f.bike_per_km)} per kilometre. "
        f"Against the same kilometres, the crashes of each year from {f.first_year} to "
        f"{f.last_year} give it {f.bike_years.min():.1f} to {f.bike_years.max():.1f} times a car's "
        "rate.</p>"
        "<p>A study of Spain's provinces found higher fuel prices going with fewer car crashes "
        "and more motorcycle crashes, consistent with, though not proof of, a shift of travel "
        f"between the two ({_fuel_price_study()}), so a change in motorcycles' ratio to cars from "
        "one year to the next can reflect the mix of travel as well as risk.</p>"
        "<p>Mopeds and buses have the next highest estimates, but these "
        f"rest on few vehicles in fatal crashes ({_fmt_int(f.next_two['moped'])} and "
        f"{_fmt_int(f.next_two['bus'])}): the rate for {str(f.order.label[f.second]).lower()} is "
        f"{f.next_ratio:.1f} times that for {str(f.order.label[f.third]).lower()} (95% interval "
        f"{f.next_low:.1f}–{f.next_high:.1f}), so their order is not established.</p>"
    )
    body += figure(
        "v1_per_vehicle_vs_per_km",
        f"Slope chart of {WORDS[len(f.order)]} vehicle types ranked by involvement in fatal "
        f"crashes in {year}, per 100,000 vehicles on the left and per billion kilometres on the "
        f"right. {_ranked(f.ranked_per_vehicle, 2)} rank first and second per vehicle but lower "
        "per kilometre, where the order from the top is "
        f"{_ranked(f.order, len(f.order), sentence=False)}.",
        captions,
    )

    order = f.order
    body += (
        '<h2 id="frequency-severity">Per kilometre, motorcycles crash more often than cars; heavy '
        "trucks' crashes are more often fatal</h2>"
        "<p>Involvement in fatal crashes per kilometre is the product of two parts: involvement "
        "in injury crashes per kilometre, and the share of those crashes that were fatal (the "
        "table below).</p>"
    )
    body += table(
        pd.DataFrame(
            {
                "Vehicle type": [_label(label) for label in order.label],
                "In injury crashes per billion km": order.injury_involvement_per_bn_km,
                "Share that were fatal": order.fatal_involvement / order.injury_involvement,
            }
        ),
        "Involvement in injury crashes per kilometre and the share of those crashes that were "
        f"fatal, by vehicle type, Spain, {year}.",
        {
            "In injury crashes per billion km": "int",
            "Share that were fatal": "pct",
        },
    )
    body += (
        f"<p>Motorcycles were in {_x(f.bike_crashes)} as many injury crashes per kilometre as "
        f"cars, and the share of those crashes that were fatal was {_x(f.bike_fatal_share)} a "
        "car's: most of their excess is in how often they crash. Heavy trucks were in fewer "
        f"injury crashes per kilometre than cars ({_x(f.truck_crashes)} a car's rate), but the "
        f"share that were fatal was {_x(f.truck_fatal_share)} a car's in {year} and "
        f"{_x(f.truck_fatal_shares[f.span])} over {f.first_year}–{f.last_year}: their excess is "
        "in how often a crash is fatal. These ratios describe each vehicle as it is used, with "
        "the roads, drivers and journeys that go with it.</p>"
    )

    body += '<h2 id="who-dies">Most deaths in heavy-truck crashes were outside the truck</h2>'
    body += (
        "<p>Involvement counts the crash, whoever died in it. Counting only each vehicle's own "
        "occupants (the table below), the deaths per vehicle in a fatal crash average "
        f"{f.truck_occupants:.2f} for a heavy truck, {f.car_occupants:.2f} for a car and "
        f"{f.bike_occupants:.2f} for a motorcycle. A figure of {f.truck_occupants:.2f} means "
        f"that for at least {_fmt_pct(1 - f.truck_occupants, 0)} of the heavy trucks in fatal "
        "crashes, nobody in the truck died: everyone killed was in another vehicle or on "
        "foot.</p>"
    )
    body += table(
        pd.DataFrame(
            {
                "Vehicle type": [_label(label) for label in order.label],
                "Killed per billion km": order.occupant_deaths_per_bn_km,
                "Killed per vehicle in a fatal crash": order.occupant_deaths_per_fatal_involvement,
            }
        ),
        f"Deaths of each vehicle's own occupants, by vehicle type, Spain, {year}.",
        {
            "Killed per billion km": "dec",
            "Killed per vehicle in a fatal crash": "dec2",
        },
    )
    occupants, occupants_this_year = f.occupants_pooled, f.occupants_this_year
    bus = f.bus_killed
    body += (
        "<p>The kilometres are those driven by the vehicles, however many people they carried, so "
        "these rates are not an occupant's risk per kilometre travelled. The buses' rate rests on "
        f"{_fmt_int(bus['count'])} deaths in {WORDS[int(bus.crashes_with_occupant_killed)]} "
        f"crashes, {WORDS[int(bus.most_killed_in_one_crash)]} of them in one, so its 95% interval "
        f"runs from {bus.per_billion_km_low:.1f} to {bus.per_billion_km_high:.1f}. Over "
        f"{f.first_year}–{f.last_year} it was {_x(f.bus_pooled.ratio_per_bn_km)} a car's "
        f"({_interval(f.bus_pooled)}), so their order is not established.</p>"
        "<p>Counted by the deaths of their own occupants, heavy trucks had a lower rate per "
        f"kilometre than cars: {_x(occupants.ratio_per_bn_km)} a car's over "
        f"{f.first_year}–{f.last_year} ({_interval(occupants)}). In {year} alone the two rates "
        f"were {float(truck.occupant_deaths_per_bn_km):.1f} and "
        f"{float(car.occupant_deaths_per_bn_km):.1f} per billion km, a ratio of "
        f"{occupants_this_year.ratio_per_bn_km:.1f} ({_interval(occupants_this_year)}): one "
        "year's deaths are too few to tell them apart. Counted by involvement in fatal crashes, "
        f"a heavy truck's rate was {_x(f.per_km)} a car's in {year} and "
        f"{_x(pooled.ratio_per_bn_km)} over {f.first_year}–{f.last_year}. A measure built from "
        "occupant deaths alone would miss most of the deaths in crashes involving heavy "
        "trucks.</p>"
        "<p>Explore the deaths of each road-user group, from motorcyclists to the occupants of "
        "heavy vehicles, by year, region, road type and crash type in the "
        '<a href="crash-explorer.html">crash statistics explorer</a>.</p>'
    )

    # Each year on the kilometres DGT estimated for it, the exercises marked by their method.
    compared = f.later[0]
    bike_then, truck_then = f.bike_own.loc[compared], f.truck_own.loc[compared]
    truck_counts = f.truck_years[str(compared)] / f.truck_years[str(year)]
    others = f.other_years
    low, high = f.bike_own_ends
    body += (
        f"<h2 id=\"own-kilometres\">On each year's own kilometres, motorcycles' rate was {low} to "
        f"{high} times a car's</h2>"
        "<p>DGT, Spain's traffic authority, has estimated the kilometres of "
        f"{_join([str(y) for y in f.exercise_years[1:]])} in exercises of their own, and table 5 "
        f"of its {f.release} release gives every exercise's vehicle-kilometres by vehicle type. "
        "The table below sets each year's crashes against the kilometres estimated for that year. "
        f"Only the {compared} exercise followed the approach of the {year} one "
        '(<a href="sources.html#kilometre-estimates">kilometre estimates</a>), so '
        f"{compared} is the only year set against {year}.</p>"
        f"<p>Neither ratio's change from {year} to {compared} can be told apart from its "
        f"ordinary variation from year to year. On the {compared} kilometres, motorcycles were in "
        f"fatal crashes {_x(bike_then.ratio_per_bn_km)} as often as cars ({_interval(bike_then)}), "
        f"a change of {_change(bike_then.change_from_base, 0)} ({_change_interval(bike_then)}). "
        f"Heavy trucks' ratio was {truck_then.ratio_per_bn_km:.1f} ({_interval(truck_then)}), a "
        f"change of {_change(truck_then.change_from_base, 0)} ({_change_interval(truck_then)}); "
        f"it starts from their highest year, and the {compared} crashes alone, on the {year} "
        f"kilometres, give {_change(truck_counts, 0)}. The intervals of the two changes allow for "
        f"each ratio's variation over {f.first_year}–{f.last_year} on the {year} kilometres.</p>"
    )
    body += table(
        pd.DataFrame(
            {
                "Year": f.exercise_years,
                "How DGT estimated the kilometres": [
                    str(method)[:1].upper() + str(method)[1:] for method in f.bike_own.method
                ],
                "Motorcycles": [_with_interval(row) for _, row in f.bike_own.iterrows()],
                _label(truck.label): [_with_interval(row) for _, row in f.truck_own.iterrows()],
            }
        ),
        "Ratio to cars of involvement in fatal crashes per kilometre, with each year's crashes "
        "set against the kilometres DGT estimated for that year, Spain, "
        f"{f.exercise_years[0]}–{f.exercise_years[-1]}. Ratios to cars with their 95% intervals. "
        f"The {_join([str(y) for y in f.same_years])} exercises followed one approach, the "
        f"{_join([str(y) for y in f.later])} one with its models refitted and some variables "
        f"changed; the {_join([str(y) for y in others])} exercises used another method"
        + "".join(f", the {y} one with {KM_LATER_EXERCISES[y][0]}" for y in others[1:])
        + ".",
        {"Year": "year"},
        data=("q6_ratios_by_exercise", "ratios to cars on each year's kilometres"),
    )
    body += (
        f"<p>The {_join([str(y) for y in others])} exercises give motorcycles "
        f"{_join([_fmt_pct(f.bike_km_shift[y], 0) for y in others])} more kilometres per car "
        f"kilometre than the {year} exercise does, so on those kilometres motorcycles' ratio to "
        f"cars is {_join([f'{value:.1f}' for value in f.bike_other_own])}, against "
        f"{_join([f'{value:.1f}' for value in f.bike_other_fixed])} for the same crashes on the "
        f"{year} kilometres. The difference mixes any change in travel with DGT's change of "
        f"method, so these ratios are not compared with {year}'s or with each other.</p>"
    )
    body += limitation(
        "The kilometres are DGT's modelled estimates for its circulating fleet, those for "
        f"{year} except in the table of each year on its own kilometres. They are valid for "
        "aggregates, not for individual vehicles, and cover all roads, so rates per kilometre "
        "cannot be split between urban and interurban roads. The fleet counts every vehicle with "
        "a record such as an inspection, insurance or a change of owner in the previous ten "
        "years, so it can include vehicles no longer driven. The figures for "
        f"{f.first_year}–{f.last_year} keep the {year} fleet and kilometres for every year, so "
        "they assume that each type's share of travel did not change.",
        "The crash counts include foreign-registered vehicles, and the kilometres include Spanish "
        "vehicles' driving abroad: the two partly offset, the direction of the net effect is "
        "unknown, and both bear most on heavy trucks and buses. The 95% intervals cover only the "
        "variation of the crash counts and take the modelled kilometres as exact. A year's "
        "intervals of involvement treat each vehicle as independent, although several vehicles of "
        "one type can be in the same crash; those of occupant deaths allow for several deaths in "
        f'one crash (<a href="data.html#{NOTES_ANCHOR}">how counts and kilometres are '
        "matched</a>).",
    )
    body += downloads(
        [
            ("q6_summary_2022", "rates by vehicle type"),
            ("q6_rates_2022", "rates with 95% intervals"),
            ("q6_ratios_by_year", "ratios to cars by year"),
            ("q6_ratios_by_exercise", "ratios to cars on each year's kilometres"),
            ("risk_km_crosscheck", "DGT's yearly kilometre estimates, by method"),
            ("q6_vehicle_km_2022", "fleet and kilometres"),
            ("q6_km_by_age_2022", "fleet and kilometres by vehicle age"),
        ],
        method=("data.html#rates", "rates and denominators"),
    )
    return render_page(
        "vehicles",
        "Vehicle type, distance driven and crash severity",
        f"{WORDS[len(f.order)].capitalize()} vehicle types compared by their involvement in "
        f"fatal crashes in Spain in {year}, "
        "per vehicle on the road and per kilometre driven, and by who dies in those crashes.",
        body,
    )


def technical_notes(captions: dict[str, str]) -> str:
    """The fleet and kilometres behind the vehicles page's rates, and how the crash counts and
    the kilometres are matched: one section of the methodology page."""
    del captions
    f = _facts()
    year = f.year
    return (
        f'<h2 id="{NOTES_ANCHOR}">Vehicle types: fleet, kilometres and crash counts</h2>'
        '<p>The rates on the <a href="vehicles.html">vehicles page</a> divide DGT\'s counts of '
        f"vehicles involved in injury and fatal crashes in {year} by the circulating fleet, DGT's "
        "count of every vehicle with an inspection, insurance, change of owner, re-registration "
        "or fine on record in the previous ten years, "
        "and by the kilometres they were driven. DGT models the kilometres from odometer readings "
        "taken at roadworthiness inspections, annualised and attached to the "
        f"{year} fleet; they are valid for aggregates, not individual vehicles, and cover all "
        "roads.</p>"
        "<p>Vans and trucks up to 3,500 kg form one group because the crash records and the "
        "vehicle register divide them differently. DGT counts light quadricycles with mopeds and "
        "heavy ones with motorcycles in the kilometres (the list of vehicles by type in its "
        f'{year} report and in its <a href="{KM_REPORT_2023_URL}">{f.same_approach[0]} report</a>, '
        "Annex 1, p. 21); its crash tables list quadricycles apart, so the crash counts of these "
        "rates leave them out.</p>"
        "<p>DGT has since estimated the kilometres for "
        f"{_join([str(y) for y in f.same_approach])}, by the same approach with the models "
        "refitted and some variables changed, and for "
        f"{_join([str(y) for y in f.new_method])}, by a different method that DGT says changed "
        "some values"
        + "".join(
            f"; its {y} exercise followed that method but fitted its models to the inspections of "
            f"{y}, with {KM_LATER_EXERCISES[y][0]}"
            for y in f.new_method[1:]
        )
        + ' (<a href="sources.html#kilometre-estimates">kilometre estimates</a>). Table 5 of '
        f"its {f.release} release gives the vehicle-kilometres of all "
        f"{WORDS[len(f.exercise_years)]} exercises by vehicle type, in tens of millions; its "
        f"tractor units count here among heavy trucks, as in the {year} release, and its vans "
        f"together with its trucks up to 3,500{NBSP}kg. The vehicles page's rates use the "
        "kilometres for "
        f"{year}. Its table of each year on its own kilometres "
        '(<a href="tables/q6_ratios_by_exercise.csv">ratios to cars on each year\'s '
        "kilometres</a>) sets every year's crashes against table 5's kilometres for the same "
        f"year, and sets a year against {year} only if DGT estimated it by the {year} approach, "
        f"which leaves {_join([str(y) for y in f.later])}: a change from {year} to "
        f"{_or([str(y) for y in f.new_method])} could not be told apart from the change "
        "of method, nor a change between those years from the change in the models of the "
        "types set against cars. The change is the ratio of the two years' ratios. Its "
        "log-normal interval from the four counts is widened, as the intervals over all the "
        "years below are, by the square root of the ratio's dispersion over "
        f"{f.first_year}–{f.last_year} on the {year} kilometres, with Student's t on its "
        "degrees of freedom, so that the change is read against an ordinary year's variation. "
        "Table 5's "
        f"{year} row has the {year} release's kilometres for "
        f"{_join([group_label(g).lower() for g in f.same_km])} and in total "
        '(<a href="#checks">checks on the data</a>), and counts a little '
        "more of the trucks' kilometres among the heavy ones, which leaves the "
        f"{year} ratios unchanged to the precision the page prints. The crash counts include "
        "foreign-registered vehicles while the kilometres are those of Spanish-registered vehicles, a "
        "mismatch that runs both ways, since those kilometres include their driving abroad. Its "
        "size cannot be measured from these sources and the direction of its net effect is "
        "unknown; it bears most on heavy trucks and buses.</p>"
        "<p>The circulating fleet can include vehicles that are no longer driven, and the moped "
        "rate per kilometre is the most exposed to that: "
        f"{_fmt_pct(f.old_fleet['moped'], 0)} of the mopeds in it were {OLD_AGE} or more years "
        "old, more than of any other type, and they account for "
        f"{_fmt_pct(f.old_km['moped'], 0)} of the moped kilometres "
        '(<a href="tables/q6_km_by_age_2022.csv">fleet and kilometres by age</a>). Kilometres '
        "attributed to mopeds that no longer run would make the moped rate too low.</p>"
        f"<p>To show how far {year} stands for other years, the vehicles page also sets the "
        f"crash counts of each year from {f.first_year} to {f.last_year} against the same {year} "
        'fleet and kilometres (<a href="tables/q6_ratios_by_year.csv">ratios to cars by '
        "year</a>): it compares crash counts across years, not DGT's kilometre estimates. A "
        "ratio then changes from year to year only through the crash counts, on the assumption "
        f"that each type's share of the fleet and of the kilometres stayed as in {year}. The "
        "intervals of the ratios over all the years together are widened by the square root of "
        "the counts' year-to-year scatter beyond Poisson chance (the Pearson dispersion, floored "
        f"at 1). That scatter is estimated from the {WORDS[f.n_years]} years alone, on "
        f"{WORDS[f.pooled_df]} degrees of freedom, so these intervals use Student's t on those "
        "degrees of freedom rather than the normal quantile. Every interval covers only the "
        "variation of the crash counts and takes DGT's kilometres as exact. A year's interval of "
        "involvement treats each vehicle as independent, although several vehicles of one type "
        "can be in the same crash, which makes the true uncertainty larger. A year's interval of "
        "occupant deaths allows for several deaths in one crash, as DGT's crash records count "
        "them: the variance is that of a Poisson count times the sum of the squared deaths per "
        "crash over the deaths, "
        f"{f.killed.dispersion['bus']:.1f} for buses in {year} and at most "
        f"{f.killed.dispersion.drop('bus').max():.1f} for the other types. The ratios over all "
        "the years need no such factor: their scatter between years already includes it.</p>"
    )
