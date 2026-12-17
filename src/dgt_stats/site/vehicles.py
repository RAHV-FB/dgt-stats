"""Vehicle types compared per vehicle on the road and per kilometre driven.

The page gives the three results: the ranking of vehicle types depends on the denominator; the
motorcycle's excess per kilometre is one of frequency and the heavy truck's one of severity; and
most of the people killed in heavy-truck crashes were outside the truck. Beside its main 2022
ratios to cars it gives the same ratios over every year of the yearbook tables, on the same
kilometres, so a reader can see how far 2022 stands for the other years. ``technical_notes``
gives the methodology page the fleet and kilometres behind the rates and how the crash counts and
the kilometres are matched. Many sentences are checked against the tables (``_facts``) before
either is written.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from dgt_stats.rates import rate_ratio
from dgt_stats.risk_trends import t_quantile
from dgt_stats.site.components import (
    _fmt_int,
    _fmt_pct,
    _join,
    downloads,
    figure,
    limitation,
    read_table,
    render_page,
    summary,
    table,
)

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


def _interval(row: pd.Series) -> str:
    """The 95% interval of a ratio to cars per kilometre, to the precision of ``_x``."""
    return f"95% interval {row.ratio_per_bn_km_low:.1f}–{row.ratio_per_bn_km_high:.1f}"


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
    top_per_vehicle = set(rates.fatal_involvement_per_100k_vehicles.nlargest(2).index)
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
    bike_fatal = ratios("motorcycle", "fatal_involvement")
    bike_years = bike_fatal.loc[~bike_fatal.pooled, "ratio_per_bn_km"]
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
        "the tables": truck_years.idxmax() == str(year)
        and bool((truck_years.drop(str(year)) < truck_years[str(year)]).all()),
        "pooled over the years, heavy trucks still exceed cars both ways, by less per kilometre, "
        "clearly": float(truck_pooled.ratio_per_100k_vehicles) > float(truck_pooled.ratio_per_bn_km)
        and float(truck_pooled.ratio_per_bn_km_low) > 1,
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
        "the heavy truck's fatal share against a car's is highest in the year compared here and "
        "still a severity excess over the years": truck_fatal_shares.drop(span).idxmax()
        == str(year)
        and float(truck_fatal_shares[span]) > 2,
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
        "buses and heavy trucks lead per vehicle": top_per_vehicle == {"bus", "heavy_truck"},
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
        "DGT's first kilometre exercise is the year compared here; of the later ones, the first "
        "followed the same approach and each one after it used another method": km_years[0] == year
        and same_approach == [km_years[1]]
        and new_method == km_years[2:]
        and len(new_method) >= 1,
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
        f"In {year} a heavy truck ({_label(f.truck_class)}) was involved in a fatal crash "
        f"{_x(f.per_vehicle)} as often as a car per vehicle on the road, but {_x(f.per_km)} per "
        f"kilometre ({_interval(f.truck_this_year)}), as it is driven {_x(f.truck_distance)} as "
        f"far. These were the highest ratios of {f.first_year}–{f.last_year}: with each year's "
        f"crashes set against the {year} fleet and kilometres, the {WORDS[f.n_years]} years "
        f"together give {_x(pooled.ratio_per_100k_vehicles)} per vehicle and "
        f"{_x(pooled.ratio_per_bn_km)} per kilometre ({_interval(pooled)}). Per kilometre, "
        f"motorcycles had the highest rate, {_x(f.bike_per_km)} a car's, mostly because they are "
        "in more crashes; heavy trucks are in fewer, but more of them are fatal, and most of "
        "those killed were outside the truck."
    )

    body += '<h2 id="ranking">The ranking depends on the denominator</h2>'
    body += (
        "<p>Per vehicle on the road, buses and heavy trucks have the highest rates of "
        "involvement in fatal crashes. Per kilometre, motorcycles do: a motorcycle is driven "
        f"{_fmt_int(f.bike.km_per_vehicle)} km a year against a car's "
        f"{_fmt_int(car.km_per_vehicle)}, so its rate rises from {_x(f.bike_per_vehicle)} a "
        f"car's per vehicle to {_x(f.bike_per_km)} per kilometre, and its 95% interval is clear "
        "of every other type's. Against the same kilometres, the crashes of each year from "
        f"{f.first_year} to {f.last_year} give it {f.bike_years.min():.1f} to "
        f"{f.bike_years.max():.1f} times a car's rate. Mopeds and buses come next, but "
        f"their rates rest on few vehicles in fatal crashes ({_fmt_int(f.next_two['moped'])} and "
        f"{_fmt_int(f.next_two['bus'])}): the rate for {str(f.order.label[f.second]).lower()} is "
        f"{f.next_ratio:.1f} times that for {str(f.order.label[f.third]).lower()} (95% interval "
        f"{f.next_low:.1f}–{f.next_high:.1f}), so their order is not established.</p>"
    )
    body += figure(
        "v1_per_vehicle_vs_per_km",
        f"Slope chart of six vehicle types ranked by involvement in fatal crashes in {year}, "
        "per 100,000 vehicles on the left and per billion kilometres on the right. Buses and "
        "heavy trucks rank first and second per vehicle but fall per kilometre, where "
        "motorcycles rise to the top, followed by mopeds and buses.",
        captions,
    )

    order = f.order
    body += '<h2 id="frequency-severity">Frequency for motorcycles, severity for heavy trucks</h2>'
    body += (
        "<p>Involvement in fatal crashes per kilometre is the product of two parts: involvement "
        "in injury crashes per kilometre, and the share of those crashes that were fatal.</p>"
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
        f"<p>Motorcycles are involved in {_x(f.bike_crashes)} as many injury crashes per "
        "kilometre as cars, and the share of those crashes that are fatal is "
        f"{_x(f.bike_fatal_share)} a car's: their excess is mostly one of frequency. Heavy trucks "
        f"are in fewer injury crashes per kilometre than cars ({_x(f.truck_crashes)} a car's "
        f"rate), but the share that are fatal is {_x(f.truck_fatal_share)} a car's, the highest "
        f"of {f.first_year}–{f.last_year} ({_x(f.truck_fatal_shares[f.span])} over the "
        f"{WORDS[f.n_years]} years): their excess is one of severity. Both profiles describe "
        "each vehicle as it is used, with the roads, "
        "drivers and journeys that go with it.</p>"
    )

    body += '<h2 id="who-dies">Most deaths in heavy-truck crashes were outside the truck</h2>'
    body += (
        "<p>Involvement counts the crash, whoever died in it. Counting only each vehicle's own "
        "occupants, the deaths per vehicle in a fatal crash average "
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
    body += (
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
    body += limitation(
        f"The kilometres are DGT's modelled estimates for {year} for its circulating fleet, which "
        "counts every vehicle with a record such as an inspection, insurance or a change of "
        "owner in the previous ten years and so can include vehicles no longer driven. They are "
        "valid for aggregates rather than for individual vehicles and cover all roads, so rates "
        "per kilometre cannot be split between urban and interurban roads. The crash counts "
        "include foreign-registered vehicles, and the kilometres include Spanish vehicles' "
        "driving abroad: the two partly offset, the direction of the net effect is unknown, and "
        f"both bear most on heavy trucks and buses. The figures for {f.first_year}–{f.last_year} "
        f"keep the {year} fleet and kilometres for every year, so they assume that each type's "
        "share of travel did not change. The 95% intervals cover chance in the crash counts "
        "only: they treat each vehicle as independent, although several vehicles of one type "
        "can be in the same crash, and take the modelled kilometres as exact "
        f'(<a href="data.html#{NOTES_ANCHOR}">how counts and kilometres are matched</a>).'
    )
    body += downloads(
        [
            ("q6_summary_2022", "rates by vehicle type"),
            ("q6_rates_2022", "rates with 95% intervals"),
            ("q6_ratios_by_year", "ratios to cars by year"),
            ("q6_vehicle_km_2022", "fleet and kilometres"),
            ("q6_km_by_age_2022", "fleet and kilometres by vehicle age"),
        ],
        method=("data.html#rates", "rates and denominators"),
    )
    return render_page(
        "vehicles",
        "Vehicle type, distance driven and crash severity",
        f"Six vehicle types compared by their involvement in fatal crashes in Spain in {year}, "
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
        "roads. Vans and trucks up to 3,500 kg form one group because the crash records and the "
        "vehicle register divide them differently; quadricycles count with mopeds and "
        "motorcycles in the kilometres but among other vehicles in the crash tables.</p>"
        "<p>DGT has since estimated the kilometres for "
        f"{_join([str(y) for y in f.same_approach])}, by the same approach, and for "
        f"{_join([str(y) for y in f.new_method])}, by a different method that DGT says changed "
        "some values"
        + (f", extended in {_join([str(y) for y in f.new_method[1:]])}" if f.new_method[1:] else "")
        + ' (<a href="sources.html#kilometre-estimates">kilometre estimates</a>). The '
        f"vehicles page uses the kilometres for {year} only and does not compare rates built on "
        f"different years' kilometre estimates: a change from {year} to {f.new_method[-1]} could "
        "not be told apart from the change of method. The crash counts include "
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
        "degrees of freedom rather than the normal quantile. Every interval covers chance in the "
        "crash counts only: it treats each vehicle "
        "as independent, although several vehicles of one type can be in the same crash, which "
        "makes the true uncertainty larger, and it takes DGT's kilometres as exact.</p>"
    )
