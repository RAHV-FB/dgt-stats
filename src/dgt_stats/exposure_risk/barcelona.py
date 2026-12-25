"""A working-day comparison in Barcelona city: crashes of 2025, driving of the latest EMEF
editions.

It is separate evidence about a different population from the national estimate (the streets of
one city, casualties who refused medical care counted as injured, traffic from outside the survey
area in the crashes only), so it cannot confirm or bound the national ratios.

**Numerator.** Car drivers (``Turisme`` and ``Tot terreny``) involved in a crash recorded by the
Guàrdia Urbana in Barcelona in 2025 with at least one casualty (any injury, including people who
refused medical care), on a working day (:mod:`calendar`), by exact age. Taxis are left out, and
so are drivers of ordinary cars whose trip motive is recorded as ``Taxi`` (ride-hailing cars), as
in the national design. The person table lists every driver of a crash, uninjured drivers
included, in the 2024 and 2025 files only (earlier years list casualties only), and
:func:`involved_drivers` checks both that and that a driver row exists for nearly every vehicle.
The police record the age of 94% of the drivers on working days; the rest are almost all drivers
with no age, sex or injury recorded, probably drivers who were never identified.

The numerator also holds drivers the denominator does not count: drivers living outside the
province, traffic passing through the city without stopping, and people who drive for a living
(emergency services, deliveries), whose trips in the course of work the survey does not describe,
so that their kilometres are not in it. These lean to working ages, so the older drivers' ratio is
biased downwards by an unknown amount. Two variants each leave one more group out of the central
count (they are not combined):

* ``on-duty drivers also left out``: drivers whose trip motive is recorded as on duty
  (:data:`ON_DUTY_MOTIVES`). The police leave the motive unrecorded for about half of the drivers
  (``motive_not_recorded_share``), so the variant misses any on-duty drivers among them. The
  survey does record residents' trips on work errands, the commonest on-duty motive, so the
  variant may also leave out drivers whose kilometres are counted.
* ``crashes whose only casualties refused care also left out, on-duty drivers kept``: DGT's
  definition counts a slight injury only if the health services attended them, while Barcelona
  counts people who refused care as slightly injured.

**Denominator.** Car-driver kilometres driven inside Barcelona on a working day by residents of
the survey area, from the EMEF editions pooled for every estimate of current driving
(``exposure.CONTEMPORARY_YEARS``, the three latest), times the 248 working days of 2025. The
latest edition alone, the crashes' own year, is a sensitivity (:func:`latest_survey_rates`). A
trip with both ends in Barcelona is inside the city in full. A trip with one end in
the city is inside it only in part, and the public files give neither coordinates nor the
municipality at the other end, so that part cannot be measured. Each denominator takes the part of
such a crossing trip inside the city to be the trip's road length up to ``crossing_cap_km`` km,
and counts the car's share of that part (:data:`CROSSING_CAPS`):

* ``internal trips only``: nothing (the largest rates);
* ``crossing trips at most 3 km inside the city``;
* ``crossing trips at an internal trip's length``: up to the mean road length of a trip inside the
  city;
* ``crossing trips at most 10 km inside the city``;
* ``crossing trips in full``: the whole trip (the smallest rates).

The first and the last are extremes, since every crossing trip lies partly, and never wholly,
inside the city: they bound the survey area's residents' kilometres inside the city. The
kilometres rise from each denominator to the next, but the ratios between ages do not follow:
drivers aged 45-64 make more of their city driving on crossing trips, and the crossing trips of
drivers aged 65 and over are longer, so counting none of each crossing trip gives the older
drivers the lowest ratio, and on the editions pooled neither extreme gives the highest (on the
latest edition alone, counting the crossing trips in full does). No denominator bounds the
kilometres of all drivers in the city, because every one of them omits the traffic named above.
Only the ratio of each age group's rate to that of drivers aged 45-64 is read.

**Uncertainty.** Each interval combines the sampling error of the denominator (the EMEF
bootstrap replicates) with Poisson error in the count (several gamma draws per replicate, crossed
with the replicates), and each end carries its Monte Carlo standard error. The replicates resample
respondents as if independent, although the survey samples them in clusters, so the intervals are
probably too narrow; ``respondents_with_km`` gives the number of respondents whose kilometres each
rate rests on, and every one must reach the survey's publication minimum. Drivers whose age was
not recorded are left out of the rates; the ratios then assume their ages follow the recorded mix.
``rate_allocated_per_bn_km`` spreads them across ages in proportion to those recorded.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from dgt_stats.emef import exposure, publication
from dgt_stats.exposure_risk import calendar
from dgt_stats.microdata import barcelona

CAR_TYPES = ("Turisme", "Tot terreny")
TAXI = "Taxi"
MOTIVE = "Descripcio_Motiu_desplacament_conductor"
# A motive left blank or recorded as not known.
MOTIVE_NOT_RECORDED = ("", "Es desconeix")
# Trip motives of drivers at work in an ordinary car: left out in a sensitivity variant. "Taxi" on
# an ordinary car (ride-hailing) is always left out.
ON_DUTY_MOTIVES = (
    "Bombers, policia, ambulància",
    "En missió",
    "En pràctiques d'autoescola",
    "Transport professional de mercaderies",
    "Bus de línia regular",
)
# Slightly injured people who refused medical care: casualties in Barcelona's records that DGT's
# definition leaves out.
REFUSED_CARE = "minor_refused_care"
MIN_UNINJURED_SHARE = 0.25
NUMERATORS = (
    "taxis and ride-hailing cars left out",
    "on-duty drivers also left out",
    "crashes whose only casualties refused care also left out, on-duty drivers kept",
)
YEAR = 2025
AGE_GROUPS: tuple[tuple[int, int, str], ...] = (
    (16, 29, "16-29"),
    (30, 44, "30-44"),
    (45, 64, "45-64"),
    (65, 200, "65+"),
)
REFERENCE = "45-64"
BILLION = 1e9
SEED = 20261008
BARCELONA_ZONE = 1
DENOMINATORS = (
    "internal trips only",
    "crossing trips at most 3 km inside the city",
    "crossing trips at an internal trip's length",
    "crossing trips at most 10 km inside the city",
    "crossing trips in full",
)
# The most road km of a crossing trip each denominator puts inside the city: None is the mean road
# length of a trip inside the city, inf the whole trip.
CROSSING_CAPS: dict[str, float | None] = dict(
    zip(DENOMINATORS, (0.0, 3.0, None, 10.0, np.inf), strict=True)
)
# The two extremes and the middle: the three versions of the kilometres the methodology page
# tabulates. The two more versions put a shorter and a longer part inside the city than the middle.
VERSIONS = (DENOMINATORS[0], DENOMINATORS[2], DENOMINATORS[4])
MORE_VERSIONS = (DENOMINATORS[1], DENOMINATORS[3])


def _group(age: pd.Series, groups: tuple[tuple[int, int, str], ...]) -> pd.Series:
    out = pd.Series(pd.NA, index=age.index, dtype="string")
    for low, high, label in groups:
        out[(age >= low) & (age <= high)] = label
    return out


@cache
def involved_drivers() -> pd.DataFrame:
    """Car and taxi drivers in Barcelona crashes of 2025 with at least one casualty."""
    people = barcelona.read_people()
    crashes = barcelona.read_crashes()
    injury = crashes.loc[crashes.n_victims > 0, barcelona.KEY]
    every_driver = people[people.person_role == "driver"]
    # Every driver is listed, injured or not, only if many drivers in crashes with a casualty are
    # uninjured (a file of casualties alone would have almost none) and nearly every vehicle of
    # those crashes has a driver row.
    in_injury = every_driver[every_driver[barcelona.KEY].isin(injury)]
    uninjured = float((in_injury.victimisation == "uninjured").mean())
    if uninjured < MIN_UNINJURED_SHARE:
        raise ValueError(f"Barcelona person file: {uninjured:.0%} uninjured drivers, not every one")
    per_crash = in_injury.groupby(barcelona.KEY).size()
    vehicles = crashes[crashes.n_victims > 0].set_index(barcelona.KEY)
    vehicles = vehicles.Numero_vehicles_implicats.astype(float)
    complete = float((per_crash.reindex(vehicles.index).fillna(0) == vehicles).mean())
    if complete < 0.95:
        raise ValueError(f"Barcelona person file: a driver row for every vehicle in {complete:.1%}")
    drivers = every_driver[
        every_driver.Desc_Tipus_vehicle_implicat.isin((*CAR_TYPES, TAXI))
        & every_driver[barcelona.KEY].isin(injury)
    ].copy()
    ride_hailing = drivers[MOTIVE].eq(TAXI)
    drivers["vehicle"] = np.where(
        (drivers.Desc_Tipus_vehicle_implicat == TAXI) | ride_hailing, "taxi", "car"
    )
    drivers["on_duty"] = drivers[MOTIVE].isin(ON_DUTY_MOTIVES)
    drivers["motive_recorded"] = ~drivers[MOTIVE].fillna("").str.strip().isin(MOTIVE_NOT_RECORDED)
    # A crash whose every casualty refused medical care is not an injury crash under DGT's
    # definition.
    casualties = people[
        people[barcelona.KEY].isin(injury)
        & ~people.victimisation.isin(["uninjured", "not_recorded", "natural_death"])
    ]
    refused_only = casualties.groupby(barcelona.KEY).victimisation.agg(
        lambda v: bool((v == REFUSED_CARE).all())
    )
    drivers["refused_care_only"] = (
        drivers[barcelona.KEY].map(refused_only).fillna(False).astype(bool)
    )
    drivers["day_type"] = calendar.day_type(drivers.date)
    drivers["age4"] = _group(drivers.age, AGE_GROUPS)
    out = drivers.reset_index(drop=True)
    out.attrs["drivers_per_vehicle_complete"] = complete
    return out


def numerator(name: str = NUMERATORS[0]) -> pd.DataFrame:
    """The working-day car drivers counted under one of :data:`NUMERATORS`."""
    if name not in NUMERATORS:
        raise ValueError(f"unknown numerator {name!r}")
    drivers = involved_drivers()
    cars = drivers[(drivers.vehicle == "car") & (drivers.day_type == calendar.WORKING_DAY)]
    if name == NUMERATORS[1]:
        cars = cars[~cars.on_duty]
    if name == NUMERATORS[2]:
        cars = cars[~cars.refused_care_only]
    return cars


@cache
def city_person_day(years: tuple[int, ...] = exposure.CONTEMPORARY_YEARS) -> pd.DataFrame:
    """One row per EMEF respondent of ``years``: car-driver km on trips inside Barcelona
    (``internal_km``), on trips with one end in the city (``crossing_km``), and inside the city
    under each of :data:`DENOMINATORS` (a column named after it)."""
    trips = exposure.car_driver_trips()
    trips = trips[trips.year.isin(years)]
    origin = trips.origin_zone.eq(BARCELONA_ZONE).fillna(False)
    destination = trips.destination_zone.eq(BARCELONA_ZONE).fillna(False)
    internal = trips[origin & destination]
    crossing = trips[origin ^ destination]
    internal_mean = float(
        np.average(internal.km_road / internal.car_share, weights=internal.weight)
    )
    keys = ["year", "person_id"]
    columns = [
        internal.groupby(keys).km_road.sum().rename("internal_km"),
        crossing.groupby(keys).km_road.sum().rename("crossing_km"),
    ]
    caps = crossing_caps(internal_mean)
    for name, cap in caps.items():
        capped = np.minimum(crossing.km_road / crossing.car_share, cap) * crossing.car_share
        columns.append(crossing.assign(capped=capped).groupby(keys).capped.sum().rename(name))
    sums = pd.concat(columns, axis=1)
    people = exposure.person_day()
    people = people[people.year.isin(years)].reset_index(drop=True)
    out = people.merge(sums, on=keys, how="left")
    for column in sums.columns:
        out[column] = out[column].fillna(0.0)
    for name in DENOMINATORS:
        out[name] = out.internal_km + out[name]
    out.attrs["internal_trip_mean_km"] = internal_mean
    out.attrs["crossing_caps"] = caps
    return out


def crossing_caps(internal_mean: float) -> dict[str, float]:
    """:data:`CROSSING_CAPS` with the mean road length of a trip inside the city filled in; the
    caps must rise from each denominator to the next."""
    caps = {
        name: internal_mean if cap is None else float(cap) for name, cap in CROSSING_CAPS.items()
    }
    if not np.all(np.diff(list(caps.values())) > 0):
        raise ValueError(f"Barcelona denominators: the caps do not rise in order: {caps}")
    return caps


def _denominator_columns(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    return {name: frame[name].to_numpy() for name in DENOMINATORS}


def rates(
    years: tuple[int, ...] = exposure.CONTEMPORARY_YEARS,
    numerators: tuple[str, ...] = NUMERATORS,
    strict: bool = True,
) -> pd.DataFrame:
    """Car drivers involved per billion working-day km inside Barcelona, by age group, under each
    denominator and numerator, with each group's ratio to drivers aged 45-64, on the kilometres of
    the EMEF ``years``. The intervals cross the survey's replicates with
    :data:`national.COUNT_DRAWS` gamma draws of the counts each, and each ratio end carries its
    Monte Carlo standard error (:func:`national._interval`).

    ``crossing_cap_km`` is the most road km a crossing trip counts for inside the city (empty: the
    whole trip), ``respondents_with_km`` the survey respondents with kilometres in the age group
    under that denominator, and ``motive_not_recorded_share`` the share of the drivers counted
    whose trip motive the police did not record. Under the survey's rule every rate needs 20
    respondents with kilometres: ``strict`` raises if one has fewer, otherwise the caller must
    leave it empty (:func:`latest_survey_rates`)."""
    from dgt_stats.exposure_risk import national

    frame = city_person_day(years)
    n_years = frame.year.nunique()
    factors = exposure.replicate_factors(frame)
    weight = frame.weight.to_numpy() / n_years
    working_days = calendar.days_in_year(YEAR)[calendar.WORKING_DAY]
    labels = [label for _, _, label in AGE_GROUPS]
    n_rep = factors.shape[1]
    caps = frame.attrs["crossing_caps"]
    rows = []
    for name in numerators:
        cars = numerator(name)
        known = cars.age4.value_counts()
        unknown_share = float(cars.age.isna().mean())
        motive_unknown = (~cars.motive_recorded).groupby(cars.age4).mean()
        rng = np.random.default_rng(SEED)
        count_draws = {
            label: national._count_draws(rng, known.get(label, 0), n_rep) for label in labels
        }
        for denominator, km in _denominator_columns(frame).items():
            cap = caps[denominator]
            point, replicate = {}, {}
            block = []
            for label in labels:
                mask = (frame.age4 == label).to_numpy()
                w = weight[mask] * km[mask]
                yearly_km = working_days * float(w.sum())
                yearly_rep = working_days * (w @ factors[mask])
                n = float(known.get(label, 0))
                point[label] = n / yearly_km * BILLION
                replicate[label] = count_draws[label] / yearly_rep[:, None] * BILLION
                block.append(
                    {
                        "numerator": name,
                        "denominator": denominator,
                        "crossing_cap_km": cap if np.isfinite(cap) else np.nan,
                        "age4": label,
                        "respondents_with_km": int((km[mask] > 0).sum()),
                        "drivers_involved": int(n),
                        "drivers_age_not_recorded": int(cars.age.isna().sum()),
                        "drivers_allocated": n / (1 - unknown_share),
                        "billion_km": yearly_km / BILLION,
                        "rate_per_bn_km": point[label],
                        "rate_low": float(np.percentile(replicate[label], 2.5)),
                        "rate_high": float(np.percentile(replicate[label], 97.5)),
                        "rate_allocated_per_bn_km": point[label] / (1 - unknown_share),
                        "motive_not_recorded_share": float(motive_unknown.get(label, np.nan)),
                    }
                )
            for row in block:
                label = row["age4"]
                ratio = national._interval(replicate[label] / replicate[REFERENCE])
                row["ratio_to_45_64"] = point[label] / point[REFERENCE]
                row["ratio_low"] = ratio["low"]
                row["ratio_high"] = ratio["high"]
                row["mc_se_low"] = ratio["mc_se_low"]
                row["mc_se_high"] = ratio["mc_se_high"]
            rows += block
    out = pd.DataFrame(rows)
    # The EMEF's publication rule: an estimate needs 20 sample observations behind it.
    few = out[out.respondents_with_km < publication.MIN_SAMPLE_OBSERVATIONS]
    if strict and len(few):
        raise ValueError(
            "Barcelona rates: kilometres resting on fewer than "
            f"{publication.MIN_SAMPLE_OBSERVATIONS} respondents in "
            f"{few[['denominator', 'age4']].drop_duplicates().to_dict('records')}"
        )
    out.attrs["internal_trip_mean_km"] = frame.attrs["internal_trip_mean_km"]
    return out


def latest_survey_rates() -> pd.DataFrame:
    """The central count of drivers against the kilometres of the latest EMEF edition alone, the
    crashes' own year when the survey reaches it: a sensitivity of :func:`rates`, which pools the
    three latest. One edition has about a third of the respondents, so under the survey's rule a
    rate whose kilometres rest on fewer than 20 respondents is left empty, with its count kept,
    and so is every ratio it enters (``suppressed`` marks the rows)."""
    latest = max(exposure.CONTEMPORARY_YEARS)
    out = rates(years=(latest,), numerators=NUMERATORS[:1], strict=False)
    out.insert(0, "survey_year", latest)
    rate_columns = ["billion_km", "rate_per_bn_km", "rate_low", "rate_high"]
    rate_columns.append("rate_allocated_per_bn_km")
    ratio_columns = ["ratio_to_45_64", "ratio_low", "ratio_high", "mc_se_low", "mc_se_high"]
    out = publication.suppress_small_cells(
        out, "respondents_with_km", rate_columns + ratio_columns, flag=True
    )
    # A ratio needs the reference group's kilometres too.
    reference = out[out.age4 == REFERENCE].set_index("denominator").suppressed
    without = out.denominator.map(reference).astype(bool).to_numpy()
    out.loc[without, ratio_columns] = float("nan")
    out["suppressed"] = out.suppressed | without
    return out
