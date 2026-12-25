"""Car driving on a working day, by age, sex, area and year, from the EMEF.

**What is counted.** A *car-driver trip* is a trip with at least one stage as a car driver (code 12
in every year), whoever else travelled; car passenger, motorcycle, van and lorry stages are kept
apart. A respondent *drove* on the reference day if they made at least one such trip. The day is
the working day before the interview (Monday to Friday, not a public holiday); a respondent who
drove that day is not necessarily a regular driver, and one who did not may be one.

**Kilometres.** From 2021, each car-driver trip's straight-line distance is the mean of the
fitted distance model within the trip's band (:mod:`distance`, the driving model, fitted on the
banded trips of every edition from 2021), times 1.45, the ratio of the mean road distance to the
mean straight-line distance that the EMEF 2021 distance report gives for driving trips
(:mod:`distance` says where the report is and why it is not archived). The distance itself, which
the files give from 2025, is not used, so that every edition is estimated alike;
:func:`band_validation` sets the model's distances against it. A trip that combines car driving
with walking only is counted in full; a trip that combines it with public transport or another
vehicle counts for half its distance in the central estimate (the car leg is not recorded), and
for nothing or all of it in two of the alternatives (:data:`TRIP_VARIANTS`). Before 2021 the
files have no distance band, so the distance is the same model's mean given the trip's duration,
flows and the respondent's age without the band: *modelled*, not measured, and labelled so.

**Trips without a band.** From 2021, about 1% of car-driver trips have no band; most go to or
from places outside the survey area and many are long (in 2021-2025, 183 of the 703 lasted three
hours or more, against 30 of the 58,633 banded trips). The model has almost no banded trips that
long to learn from, so its mean for them is an extrapolation. The central treatment takes the
model's mean but no more than the distance the duration allows at ``UNBANDED_MAX_SPEED``
(80 km/h) door to door, a long-distance average that allows for stops and slower roads at either
end. The
alternatives in :data:`TRIP_VARIANTS` (60 and 100 km/h, durations capped at four hours, no bound,
the trips left out, the multimodal car leg counted as nothing or in full), fixed band midpoints
(:data:`MIDPOINTS`) and a road distance bounded by speed (:func:`trip_km_variants`) are each tried,
one at a time, in the ranges of the per-kilometre ratios (:mod:`dgt_stats.exposure_risk.ranges`),
and three of them are reported in :func:`sensitivity`, because a few long trips weigh heavily: in
2023-2025 the 61 car-driver trips without a band made by respondents aged 65 and over carried
about a fifth of that group's car-driver kilometres. A banded
trip whose band cannot be reached in its duration (the band's lower edge, by road, at more than
``BAND_SPEED_LIMIT`` door to door) is a recording error and is treated as unbanded.

:func:`imputation_check` applies the duration-only treatments to trips that do have a band and
counts how often each falls outside the band's edges, by duration class, using the closed bands
only (under 100 km), so that the check does not compare the model with its own extrapolation of
the open band.

**Weights and intervals.** Totals are weighted by ``PESAIX`` (the respondent weight, constant over
a respondent's trips) and every rate is a ratio of weighted totals over all respondents of the
group, those who made no trip included. Intervals come from a rescaling bootstrap of respondents
within strata of year and comarca of residence (Rao and Wu): in each stratum of ``n`` respondents,
``n - 1`` are drawn with replacement and their weights rescaled by ``n / (n - 1)``. The public
files carry no sampling units, although the survey's technical sheet describes stratified
multi-stage sampling from the population register with weights calibrated to the census, so
clustering above the respondent and the calibration of the weights are not reflected and the
intervals are probably too narrow.

**Publication.** Every table applies the survey's own rule (:mod:`publication`): an estimate
resting on fewer than 20 sample observations is left empty, with its sample count kept. The
observations are respondents, respondents who drove, or, in :func:`band_validation` and
:func:`imputation_check`, trips. The profiles carried to Spain
(:func:`dgt_stats.exposure_risk.national.emef_profile`) raise instead, since a profile with an
empty cell gives no share of the kilometres at all. The Barcelona working-day rates
(``risk_barcelona_rates``) carry the number of respondents with kilometres behind each of them,
and :func:`dgt_stats.exposure_risk.barcelona.rates` raises if one rests on fewer than 20; the
rates on the latest edition alone (``risk_barcelona_latest_survey``) leave such a rate empty, with
its count kept.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from dgt_stats.emef import distance, ingest, publication
from dgt_stats.emef import variables as v

ROAD_RATIO = distance.ROAD_RATIO["driving"]
UNBANDED_MAX_SPEED = 80.0  # km/h door to door, for trips whose distance band is unknown
BAND_SPEED_LIMIT = 150.0  # km/h door to door: a band its trip could not have reached
MULTIMODAL_SHARE = 0.5
N_REPLICATES = 300
SEED = 20261008
# The editions pooled for every estimate of current driving: the three latest kept.
CONTEMPORARY_YEARS: tuple[int, ...] = v.YEARS[-3:]
WALK = v.MODE_WALK


@cache
def driving_model() -> distance.IntervalModel:
    """The straight-line distance model of driving trips, fitted on the banded trips of every
    edition from 2021."""
    trips = ingest.trips()
    measured = trips[trips.year >= v.DISTANCE_FROM]
    return distance.fit(measured[distance.mode_group(measured) == "driving"])


def car_driver_trips(
    multimodal_share: float = MULTIMODAL_SHARE,
    unbanded: str = "bounded",
    road_ratio: float = ROAD_RATIO,
    max_speed: float = UNBANDED_MAX_SPEED,
    max_minutes: float | None = None,
) -> pd.DataFrame:
    """Every car-driver trip with its expected straight-line and road kilometres.

    ``unbanded`` sets the treatment of trips without a usable distance band (every trip before
    2021, 1.2% of car-driver trips from 2021, and banded trips whose band their duration could
    not reach):

    * ``bounded`` (central): the duration model's mean, but no more than the distance the
      duration allows at ``max_speed`` km/h door to door; ``max_minutes`` also caps the duration
      first (a variant: longer reports are taken to include stops);
    * ``truncated``: the mean of the duration model's distribution truncated at that distance,
      which also removes the possible long distances of every shorter trip;
    * ``uncapped``: the duration model's mean;
    * ``excluded``: nothing, as the EMEF 2021 distance report did.

    Banded trips are never bounded: their band-based means reproduce the report's mean distance of
    driving trips, and a bound lowers it.
    """
    trips = ingest.trips()
    car = trips[trips.car_driver].copy()
    model = driving_model()
    banded = car.distance_band.notna().to_numpy()
    inconsistent = banded & band_unreachable(car, road_ratio)
    measured = banded & ~inconsistent
    km = np.zeros(len(car))
    km[measured] = model.expected_km(car[measured], use_band=True)
    km[~measured] = unbanded_km(car[~measured], unbanded, road_ratio, max_speed, max_minutes)
    stages = car[["mode1", "mode2", "mode3"]]
    other = stages.where(~stages.isin([v.MODE_CAR_DRIVER, WALK]))
    with_other_vehicle = other.notna().any(axis=1).to_numpy()
    share = np.where(with_other_vehicle, multimodal_share, 1.0)
    car["km_straight"] = km
    car["km_source"] = np.select(
        [measured, inconsistent],
        ["band and duration", "duration only (band out of reach in the duration)"],
        "duration only (no band)",
    )
    car["car_share"] = share
    car["km_road"] = km * share * road_ratio
    car["minutes"] = car.duration_min.astype(float) * share
    car["with_other_vehicle"] = with_other_vehicle
    return car


def band_unreachable(trips: pd.DataFrame, road_ratio: float = ROAD_RATIO) -> np.ndarray:
    """Banded trips whose band's lower edge, by road, needs more than ``BAND_SPEED_LIMIT`` door
    to door in the trip's duration: the band or the duration is wrong."""
    low = np.array(
        [
            v.DISTANCE_BANDS[int(b)][0] if pd.notna(b) else np.nan
            for b in trips.distance_band.astype("Int64")
        ],
        dtype=float,
    )
    duration = trips.duration_min.astype(float).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = low * road_ratio / (duration / 60)
    return np.nan_to_num(speed, nan=0.0, posinf=np.inf) > BAND_SPEED_LIMIT


def unbanded_km(
    trips: pd.DataFrame,
    treatment: str,
    road_ratio: float = ROAD_RATIO,
    max_speed: float = UNBANDED_MAX_SPEED,
    max_minutes: float | None = None,
) -> np.ndarray:
    """Expected straight-line km of trips from duration alone (see :func:`car_driver_trips`)."""
    model = driving_model()
    if treatment == "excluded":
        return np.zeros(len(trips))
    if max_minutes is not None:
        trips = trips.assign(duration_min=trips.duration_min.astype(float).clip(upper=max_minutes))
    if treatment == "truncated":
        return model.expected_km(
            trips, use_band=False, max_speed_kmh=max_speed, road_ratio=road_ratio
        )
    mean = model.expected_km(trips, use_band=False)
    if treatment == "uncapped":
        return mean
    if treatment != "bounded":
        raise ValueError(f"unbanded: {treatment!r}")
    duration = trips.duration_min.astype(float).to_numpy()
    reachable = np.where(np.isnan(duration), np.inf, duration / 60 * max_speed / road_ratio)
    return np.minimum(mean, reachable)


UNBANDED_TREATMENTS = ("bounded", "truncated", "uncapped")
DURATION_CLASSES: tuple[tuple[float, float], ...] = (
    (0, 30),
    (30, 60),
    (60, 120),
    (120, 180),
    (180, np.inf),
)


def imputation_check() -> pd.DataFrame:
    """The duration-only treatments applied to the trips from 2021 that have a closed band (under
    100 km), against what the band says.

    For each duration class: the banded trips behind it, the share of trips whose duration-only
    distance falls outside their band's edges, and the weighted duration-only kilometres relative
    to the band-based kilometres. The open band over 100 km is left out: its distances are the
    model's own extrapolation, so comparing with them would be circular. A class with fewer than
    20 sample trips is suppressed (:mod:`publication`)."""
    car = car_driver_trips()
    banded = car.km_source == "band and duration"
    closed = car.distance_band.astype("Int64").isin([c for c in v.DISTANCE_BANDS if c != 7])
    car = car[banded & closed.fillna(False).to_numpy()].copy()
    low = car.distance_band.astype(int).map(lambda b: v.DISTANCE_BANDS[b][0]).to_numpy()
    high = car.distance_band.astype(int).map(lambda b: v.DISTANCE_BANDS[b][1]).to_numpy()
    for treatment in UNBANDED_TREATMENTS:
        car[treatment] = unbanded_km(car, treatment)
    duration = car.duration_min.astype(float).to_numpy()
    rows = []
    for lower, upper in (*DURATION_CLASSES, (0, np.inf)):
        mask = (duration >= lower) & (duration < upper)
        part = car[mask]
        if part.empty:
            continue
        label = (
            "all"
            if (lower, upper) == (0, np.inf)
            else (
                f"{lower:.0f} minutes or more"
                if np.isinf(upper)
                else f"{lower:.0f}-{upper:.0f} minutes"
            )
        )
        banded_km = float((part.weight * part.km_straight).sum())
        row = {"duration": label, "sample_trips": int(mask.sum())}
        row["band_based_mean_km"] = banded_km / float(part.weight.sum())
        for treatment in UNBANDED_TREATMENTS:
            values = part[treatment].to_numpy()
            outside = (values < low[mask]) | (values >= high[mask])
            row[f"{treatment}_outside_band"] = float(outside.mean())
            row[f"{treatment}_relative"] = float((part.weight * values).sum()) / banded_km
        rows.append(row)
    out = pd.DataFrame(rows)
    measures = [c for c in out.columns if c not in ("duration", "sample_trips")]
    return publication.suppress_small_cells(out, "sample_trips", measures, flag=True)


BAND_LABELS: dict[int, str] = {
    1: "under 0.5 km",
    2: "0.5-2 km",
    3: "2-5 km",
    4: "5-10 km",
    5: "10-50 km",
    6: "50-100 km",
    7: "over 100 km",
}
ALL_BANDS, ALL_AGES = "all bands", "16+"


def band_validation() -> pd.DataFrame:
    """The distance model's straight-line kilometres against the straight-line distance itself.

    From 2025 the trip files give each trip's straight-line (great-circle) distance in metres
    beside its band (``variables.STRAIGHT_LINE_FROM``); it is not a distance by road. The model
    never reads it, so it checks the model against a measure the model was not fitted to: for the
    car-driver trips of those years whose band the model uses (:func:`car_driver_trips`, the
    central treatment, before the road ratio), each row gives the sample trips, the weighted mean
    of the distance itself and of the model's distance within the band given the trip's duration
    and context, and their ratio, by band and age group, and over all bands and all ages. A row on
    fewer than 20 sample trips is left empty, with its count kept (:mod:`publication`)."""
    car = car_driver_trips()
    car = car[(car.year >= v.STRAIGHT_LINE_FROM) & (car.km_source == "band and duration")]
    if car.straight_line_km.isna().any():
        raise ValueError("band validation: a banded trip has no straight-line distance")
    years = sorted(int(y) for y in car.year.unique())
    car = car.assign(band=car.distance_band.astype(int).map(BAND_LABELS))
    every = pd.Series(True, index=car.index)
    rows = []
    for band in (*BAND_LABELS.values(), ALL_BANDS):
        in_band = every if band == ALL_BANDS else car.band.eq(band)
        for age in (*v.AGE4_LABELS.values(), ALL_AGES):
            part = car[in_band & (every if age == ALL_AGES else car.age4.eq(age))]
            weight = part.weight.to_numpy()
            measured = float(np.average(part.straight_line_km, weights=weight))
            model = float(np.average(part.km_straight, weights=weight))
            rows.append(
                {
                    "years": f"{years[0]}-{years[-1]}" if len(years) > 1 else str(years[0]),
                    "distance_band": band,
                    "age4": age,
                    "sample_trips": len(part),
                    "measured_mean_km": measured,
                    "model_mean_km": model,
                    "model_to_measured": model / measured,
                }
            )
    out = pd.DataFrame(rows)
    measures = ["measured_mean_km", "model_mean_km", "model_to_measured"]
    return publication.suppress_small_cells(out, "sample_trips", measures, flag=True)


@cache
def person_day() -> pd.DataFrame:
    """One row per respondent: the reference day's car driving (zeros for those who did not)."""
    people = ingest.persons()
    car = car_driver_trips()
    keys = ["year", "person_id"]
    totals = car.groupby(keys).agg(
        car_trips=("km_road", "size"),
        car_km=("km_road", "sum"),
        car_minutes=("minutes", "sum"),
        car_km_lower=("km_road", lambda s: s[car.loc[s.index, "car_share"] == 1].sum()),
        car_km_upper=("km_road", lambda s: (s / car.loc[s.index, "car_share"]).sum()),
    )
    out = people.merge(totals, on=keys, how="left", validate="one_to_one")
    for column in ("car_trips", "car_km", "car_minutes", "car_km_lower", "car_km_upper"):
        out[column] = out[column].fillna(0.0)
    out["drove"] = out.car_trips > 0
    out["stratum"] = out.year.astype(str) + "|" + out.comarca.astype(str)
    return out


def replicate_factors(frame: pd.DataFrame, n_replicates: int = N_REPLICATES) -> np.ndarray:
    """Rao-Wu rescaling bootstrap factors, one column per replicate, aligned with ``frame``."""
    rng = np.random.default_rng(SEED)
    factors = np.zeros((len(frame), n_replicates), dtype=np.float32)
    positions = frame.groupby("stratum").indices
    for _, index in sorted(positions.items()):
        n = len(index)
        if n < 2:
            factors[index] = 1.0
            continue
        draws = rng.integers(0, n, size=(n - 1, n_replicates))
        counts = np.zeros((n, n_replicates), dtype=np.float32)
        for b in range(n_replicates):
            counts[:, b] = np.bincount(draws[:, b], minlength=n)
        factors[index] = counts * n / (n - 1)
    return factors


RATES: dict[str, tuple[str, str]] = {
    # name: (numerator column, denominator column); "residents" is a column of ones, "drove" the
    # respondents who drove.
    "share_driving": ("drove", "residents"),
    "car_trips_per_resident": ("car_trips", "residents"),
    "car_trips_per_driver": ("car_trips", "drove"),
    "km_per_resident": ("car_km", "residents"),
    "km_per_driver": ("car_km", "drove"),
    "km_per_trip": ("car_km", "car_trips"),
    "minutes_per_resident": ("car_minutes", "residents"),
}
TOTALS = ("residents", "drove", "car_trips", "car_km")


def estimates(
    frame: pd.DataFrame,
    by: list[str],
    factors: np.ndarray | None = None,
    pooled: bool = False,
) -> pd.DataFrame:
    """Weighted totals and rates by group, with 95% bootstrap intervals.

    With ``pooled``, every weight is divided by the number of years (each year's weights already
    sum to that year's population), so a pooled rate is the mean working day of those years, each
    year counting in proportion to its population; totals are then per average year.
    """
    if factors is None:
        factors = replicate_factors(frame)
    data = frame.assign(residents=1.0, drove=frame.drove.astype(float))
    weight = data.weight.to_numpy()
    if pooled:
        n_years = data.year.nunique()
        weight = weight / n_years
    rows = []
    for key, group in data.groupby(by, observed=True, sort=True):
        index = data.index.get_indexer(group.index)
        w = weight[index]
        f = factors[index]
        values = {}
        for column in TOTALS + ("car_minutes",):
            x = group[column].to_numpy(dtype=float)
            values[column] = (float(w @ x), (w * x) @ f)
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row["respondents"] = len(group)
        row["respondents_driving"] = int(group.drove.sum())
        for column in TOTALS:
            row[column] = values[column][0]
        for name, (numerator, denominator) in RATES.items():
            point = values[numerator][0] / values[denominator][0]
            replicates = values[numerator][1] / values[denominator][1]
            low, high = np.nanpercentile(replicates, [2.5, 97.5])
            row[name] = point
            row[f"{name}_low"] = float(low)
            row[f"{name}_high"] = float(high)
        rows.append(row)
    return pd.DataFrame(rows)


# Estimates that rest only on the respondents of a group; the others rest on those who drove.
RESPONDENT_ESTIMATES = ("residents", "share_driving")


def publishable_estimates(table: pd.DataFrame) -> pd.DataFrame:
    """A table of :func:`estimates` under the survey's publication rule (:mod:`publication`): a
    group's resident total and share driving need 20 respondents, and everything computed from its
    trips or kilometres needs 20 respondents who drove."""
    measures = [
        c
        for c in table.columns
        if c in TOTALS or c.removesuffix("_low").removesuffix("_high") in RATES
    ]
    on_respondents = [
        c for c in measures if c.removesuffix("_low").removesuffix("_high") in RESPONDENT_ESTIMATES
    ]
    on_drivers = [c for c in measures if c not in on_respondents]
    table = publication.suppress_small_cells(table, "respondents", on_respondents)
    return publication.suppress_small_cells(table, "respondents_driving", on_drivers)


# --------------------------------------------------------------------------- results

AREAS: dict[str, tuple[int, ...]] = {
    "Barcelona city": (1,),
    "rest of the metropolitan area (AMB)": (2, 3),
    "rest of the metropolitan region (RMB)": (4,),
    "rest of the province": (5,),
}


def _with_all_sexes(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([frame, frame.assign(sex="all")], ignore_index=True)


def contemporary(years: tuple[int, ...] = CONTEMPORARY_YEARS) -> pd.DataFrame:
    """The mean working day of ``years`` by four age groups and sex, survey area."""
    frame = person_day()
    frame = frame[frame.year.isin(years)].reset_index(drop=True)
    factors = replicate_factors(frame)
    both = _with_all_sexes(frame)
    factors = np.vstack([factors, factors])
    by_age = estimates(both, ["sex", "age4"], factors, pooled=True)
    every = estimates(both.assign(age4="16+"), ["sex", "age4"], factors, pooled=True)
    out = pd.concat([by_age, every], ignore_index=True)
    out.insert(0, "years", f"{min(years)}-{max(years)}")
    return publishable_estimates(out)


def km_shares(frame: pd.DataFrame, column: str = "car_km", by: str = "age4") -> pd.Series:
    """Share of the group's car-driver kilometres by age, years weighted equally."""
    totals = frame.assign(wkm=frame.weight * frame[column]).groupby(["year", by]).wkm.sum()
    yearly = totals / totals.groupby(level="year").transform("sum")
    return yearly.groupby(level=by).mean()


def per_resident(frame: pd.DataFrame, column: str = "car_km", by: str = "age4") -> pd.Series:
    totals = (
        frame.assign(wkm=frame.weight * frame[column])
        .groupby(["year", by])
        .agg(km=("wkm", "sum"), residents=("weight", "sum"))
    )
    return (totals.km / totals.residents).groupby(level=by).mean()


BOUNDED_SPEEDS: tuple[float, ...] = (80.0, 100.0)


def bounded_road_km(
    km_straight: np.ndarray, duration_min: np.ndarray, ratio: float, max_speed_kmh: float
) -> np.ndarray:
    """Road distance as ``ratio`` times the straight line, but no more than the trip's duration
    allows at ``max_speed_kmh`` door to door, and never less than the straight line."""
    reachable = np.where(np.isnan(duration_min), np.inf, duration_min / 60 * max_speed_kmh)
    return np.maximum(km_straight, np.minimum(ratio * km_straight, reachable))


@cache
def bounded_road_ratio(max_speed_kmh: float) -> float:
    """The road ratio that, with road distance bounded by ``max_speed_kmh``, reproduces the
    report's mean road distance of a 2021 driving trip (8.9 km x 1.45 = 12.9 km).

    A single ratio of means overstates the road distance of long trips, which run on motorways:
    applied to trips over 100 km in a straight line it implies a median door-to-door speed above
    130 km/h. Bounding the speed and recalibrating the ratio keeps the report's mean and moves
    kilometres from long trips to short ones."""
    from scipy import optimize

    trips = ingest.trips()
    year = trips[(trips.year == 2021) & trips.distance_band.notna()]
    year = year[distance.mode_group(year) == "driving"]
    km = driving_model().expected_km(year)
    duration = year.duration_min.astype(float).to_numpy()
    weight = year.weight.to_numpy()
    target = distance.REPORT_STRAIGHT_LINE_KM["driving"] * ROAD_RATIO

    def gap(ratio: float) -> float:
        road = bounded_road_km(km, duration, ratio, max_speed_kmh)
        return float(np.average(road, weights=weight)) - target

    return float(optimize.brentq(gap, 1.0, 3.0))


# Alternatives to the central distance treatment. Each is a defensible choice where the data do
# not decide; every one is tried in the ranges of the per-km ratios (``exposure_risk.ranges``), and
# three are reported in :func:`sensitivity`.
TRIP_VARIANTS: dict[str, dict[str, object]] = {
    "unbanded trips bounded at 100 km/h": {"max_speed": 100.0},
    "unbanded trips bounded at 60 km/h": {"max_speed": 60.0},
    "unbanded trips' durations capped at 4 hours": {"max_minutes": 240.0},
    "unbanded trips at the model's mean, unbounded": {"unbanded": "uncapped"},
    "unbanded trips left out": {"unbanded": "excluded"},
    "multimodal trips: car leg counted as nothing": {"multimodal_share": 0.0},
    "multimodal trips: car leg counted in full": {"multimodal_share": 1.0},
}
MIDPOINTS: dict[str, dict[int, float]] = {
    "geometric": {1: 0.25, 2: 1.0, 3: 3.16, 4: 7.07, 5: 22.4, 6: 70.7, 7: 141.0},
    "arithmetic": {1: 0.25, 2: 1.25, 3: 3.5, 4: 7.5, 5: 30.0, 6: 75.0, 7: 150.0},
}
# Mobility professionals' trips in the course of work are counted but not described. If a share of
# them were car-driver trips of the group's mean car-driver length, these are the extra
# kilometres; professionals travel to work as car drivers in about 45% of cases and in a van or
# lorry in about a fifth (2023-2025, weighted).
PROFESSIONAL_CAR_SHARES: tuple[float, ...] = (0.25, 0.5)
# Employed residents aged 65 and over: the census of 1 January 2024 counts 67,143 in Catalonia
# (Idescat; data/raw/idescat/idescat_census_2024_activity_release.html).
CENSUS_EMPLOYED_65_PLUS_CATALONIA = 67_143
CATALAN_PROVINCES = ("08", "17", "25", "43")


@cache
def trip_km_variants() -> pd.DataFrame:
    """Road km of every car-driver trip under the central treatment and each alternative: the
    :data:`TRIP_VARIANTS`, the :data:`MIDPOINTS` within bands (with unbanded trips as in the
    central treatment, or left out) and a road distance bounded at each of
    :data:`BOUNDED_SPEEDS` with its ratio recalibrated (:func:`bounded_road_ratio`)."""
    base = car_driver_trips()
    keep = ["year", "person_id", "age4", "weight", "km_source", "car_share", "duration_min"]
    out = base[keep].copy()
    out["central"] = base.km_road.to_numpy()
    for name, kwargs in TRIP_VARIANTS.items():
        out[name] = car_driver_trips(**kwargs).km_road.to_numpy()
    measured = (base.km_source == "band and duration").to_numpy()
    band = base.distance_band.astype("Int64")
    share = base.car_share.to_numpy()
    for label, points in MIDPOINTS.items():
        fixed = band.map(points).astype(float).to_numpy() * ROAD_RATIO * share
        out[f"{label} midpoints within bands"] = np.where(measured, fixed, base.km_road)
        out[f"{label} midpoints, unbanded trips left out"] = np.where(measured, fixed, 0.0)
    current = base.km_straight.to_numpy()
    duration = base.duration_min.astype(float).to_numpy()
    for speed in BOUNDED_SPEEDS:
        km = bounded_road_km(current, duration, bounded_road_ratio(speed), speed) * share
        out[f"road distance bounded at {speed:.0f} km/h, ratio recalibrated"] = np.where(
            measured, km, base.km_road
        )
    return out


def trip_variant_names() -> list[str]:
    meta = {"year", "person_id", "age4", "weight", "km_source", "car_share", "duration_min"}
    return [c for c in trip_km_variants().columns if c not in meta and c != "central"]


def work_trips(people: pd.DataFrame) -> np.ndarray:
    """Each respondent's trips in the course of work on the reference day: 0 for everyone but the
    mobility professionals, whose count the survey records. A missing count is refused, not read as
    no trips."""
    if people.work_trips.isna().any():
        raise ValueError("EMEF: a respondent's number of work trips is missing")
    return people.work_trips.to_numpy(dtype=float)


def professional_km(fraction: float, years: tuple[int, ...] = CONTEMPORARY_YEARS) -> pd.Series:
    """Extra working-day car km per respondent if ``fraction`` of each mobility professional's
    work trips were car-driver trips of the mean length of their age group's car-driver trips."""
    people = person_day()
    trips = trip_km_variants()
    trips = trips[trips.year.isin(years)]
    mean_trip = trips.groupby("age4").apply(
        lambda g: float(np.average(g.central, weights=g.weight)), include_groups=False
    )
    km = fraction * work_trips(people) * people.age4.map(mean_trip).to_numpy()
    return pd.Series(km, index=people.index)


def employment_benchmark() -> pd.DataFrame:
    """The EMEF's weighted share of residents aged 65 and over who are employed, by year, beside
    the census share for Catalonia (1 January 2024). Under the survey's rule (:mod:`publication`)
    the weighted count of employed residents needs 20 employed respondents, and the residents and
    the share need 20 respondents; both counts are kept."""
    from dgt_stats import io_population

    people = person_day()
    old = people[people.age4 == "65+"]
    rows = []
    for year, group in old.groupby("year"):
        employed = group.employment == "employed"
        rows.append(
            {
                "year": int(year),
                "source": "EMEF, survey area",
                "respondents_65_plus": len(group),
                "employed_respondents_65_plus": int(employed.sum()),
                "employed_65_plus": float(group.weight[employed].sum()),
                "residents_65_plus": float(group.weight.sum()),
            }
        )
    residents = 0.0
    for province in CATALAN_PROVINCES:
        table = io_population.population(2024, "1 January", "total", province)
        residents += float(table[table.age_low >= 65].population.sum())
    rows.append(
        {
            "year": 2024,
            "source": "census, Catalonia, 1 January 2024",
            "employed_65_plus": float(CENSUS_EMPLOYED_65_PLUS_CATALONIA),
            "residents_65_plus": residents,
        }
    )
    out = pd.DataFrame(rows)
    out["employed_share"] = out.employed_65_plus / out.residents_65_plus
    out = publication.suppress_small_cells(
        out, "employed_respondents_65_plus", ["employed_65_plus"]
    )
    return publication.suppress_small_cells(
        out, "respondents_65_plus", ["residents_65_plus", "employed_share"]
    )


def employment_reweighted(frame: pd.DataFrame) -> pd.Series:
    """Weights with the employed share of residents aged 65 and over set, year by year, to the
    census share for Catalonia; other ages and each year's 65+ total unchanged."""
    benchmark = employment_benchmark()
    target = float(benchmark[benchmark.source.str.startswith("census")].employed_share.iloc[0])
    weight = frame.weight.astype(float).copy()
    for year in frame.year.unique():
        old = (frame.year == year) & (frame.age4 == "65+")
        employed = old & (frame.employment == "employed")
        current = float(weight[employed].sum() / weight[old].sum())
        weight[employed] *= target / current
        weight[old & ~employed] *= (1 - target) / (1 - current)
    return weight


def sensitivity() -> pd.DataFrame:
    """Kilometres per resident and each age group's share of car-driver kilometres under the
    central treatment and seven alternatives, one row each, by age group: one survey year, the
    metropolitan region only, three treatments of trip distances, professionals' work driving
    and the older sample's employment set to the census. Rates here are means of yearly rates, so
    the central row differs slightly from :func:`contemporary`, which divides pooled totals. Each
    age group's estimates rest on its respondents who drove, whose count is kept; under the
    survey's rule (:mod:`publication`) they are left empty below 20."""
    base = person_day()
    mask = base.year.isin(CONTEMPORARY_YEARS)
    totals = trip_km_variants().groupby(["year", "person_id"])[trip_variant_names()].sum()
    with_variants = base.merge(totals, on=["year", "person_id"], how="left").fillna(
        {name: 0.0 for name in trip_variant_names()}
    )
    first, latest = min(CONTEMPORARY_YEARS), max(CONTEMPORARY_YEARS)
    frames = {
        ("central", f"{first}-{latest}, unbanded bounded at 80 km/h, multimodal half"): (
            base[mask],
            "car_km",
        ),
        ("years", f"{latest} only"): (base[base.year == latest], "car_km"),
        ("area", "RMB only"): (base[mask & base.rmb], "car_km"),
        ("distance", "unbanded trips left out"): (
            with_variants[mask.to_numpy()],
            "unbanded trips left out",
        ),
        ("distance", "unbanded trips bounded at 100 km/h"): (
            with_variants[mask.to_numpy()],
            "unbanded trips bounded at 100 km/h",
        ),
        ("distance", "arithmetic midpoints within bands"): (
            with_variants[mask.to_numpy()],
            "arithmetic midpoints within bands",
        ),
        ("professionals' work driving", "50% of work trips by car"): (
            base.assign(alt_km=base.car_km + professional_km(0.5))[mask],
            "alt_km",
        ),
    }
    older = base[mask].copy()
    older["weight"] = employment_reweighted(older)
    frames[("older sample", "65+ employed share set to the census")] = (older, "car_km")
    rows = []
    for (variant, choice), (frame, column) in frames.items():
        shares, rates = km_shares(frame, column), per_resident(frame, column)
        drivers = frame.groupby("age4").drove.sum()
        row = {"variant": variant, "choice": choice}
        for age in shares.index:
            row[f"km_per_resident_{age}"] = float(rates[age])
        for age in shares.index:
            row[f"share_of_km_{age}"] = float(shares[age])
        for age in shares.index:
            row[f"respondents_driving_{age}"] = int(drivers[age])
        rows.append(row)
    out = pd.DataFrame(rows)
    for age in shares.index:
        out = publication.suppress_small_cells(
            out, f"respondents_driving_{age}", [f"km_per_resident_{age}", f"share_of_km_{age}"]
        )
    return out


WEEKEND_MODES = ("V14A_1", "V14A_2", "V14A_3", "V14B_1", "V14B_2", "V14B_3")


def weekend_away_2023() -> pd.DataFrame:
    """EMEF 2023: share of residents who spent at least one of the last four weekends away from
    their municipality, and share who did so driving a car on the way out or back, by age."""
    ingest.checked()
    raw = ingest.read_raw(2023, "persons")
    people = ingest.persons_year(2023)
    weekends = pd.to_numeric(raw.V11.replace({"": np.nan, "99": np.nan}))
    drove = raw[list(WEEKEND_MODES)].eq(str(v.MODE_CAR_DRIVER)).any(axis=1)
    frame = people.assign(
        away=(weekends > 0).to_numpy(),
        away_driving=((weekends > 0) & drove).to_numpy(),
        weekends_away=weekends.to_numpy(),
        answered=weekends.notna().to_numpy(),
    )
    frame = frame[frame.answered]
    rows = []
    for age, group in pd.concat([frame, frame.assign(age4="16+")]).groupby("age4"):
        w = group.weight
        rows.append(
            {
                "age4": age,
                "respondents": len(group),
                "share_away": float((w * group.away).sum() / w.sum()),
                "share_away_driving": float((w * group.away_driving).sum() / w.sum()),
                "weekends_away_per_resident": float((w * group.weekends_away).sum() / w.sum()),
            }
        )
    measures = ["share_away", "share_away_driving", "weekends_away_per_resident"]
    return publication.suppress_small_cells(pd.DataFrame(rows), "respondents", measures)
