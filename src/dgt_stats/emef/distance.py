"""Road kilometres from the banded straight-line distance of EMEF trips.

From 2021 the public trip files give the straight-line (orthodromic) origin-destination distance
in seven bands: under 0.5 km, 0.5–2, 2–5, 5–10, 10–50, 50–100 and over 100 km. Two steps turn a
band into road kilometres.

**Where in its band a trip lies.** A fixed midpoint would put every 10–50 km trip at 30 km. The
trip's duration says more: a 15-minute trip in that band is near 10 km, a 50-minute one much
further. The straight-line distance is modelled as log-normal given the trip's duration and
context,

    log d = x'b + e,   e ~ N(0, s^2),   log s = g0 + g1 log(duration),

and fitted by maximum likelihood with each trip contributing the probability of its observed band
(interval censoring), so the model never contradicts a band. A trip's expected distance is then
the mean of the fitted distribution truncated to its band, which uses the band and the duration
together. No trip records a distance beyond 100 km, so the mean of the open band over 100 km is a
parametric extrapolation: it follows from the log-quadratic duration term, not from observed
distances, and :mod:`exposure` treats a banded trip whose band its duration could not reach as
unbanded. ``x`` holds the log duration and its square, whether
the trip stays in one municipality, whether it leaves the survey area, whether it starts or ends in
Barcelona city, the respondent's age group and the year (trips before 2021, which have no band,
are given the 2021 level, and before 2019, when the files give only the age group 30-64, such a
trip takes the 30-44 and 45-64 effects in proportion to the two groups' shares of the 2019
respondents aged 30-64). One model is fitted per mode group (walking, cycling, public transport,
driving), because speed differs by mode.

**From straight line to road.** The EMEF 2021 distance report (:data:`REPORT_2021_TITLE`, Taula 1,
p. 10) computed, for every trip with coordinates, both the straight-line distance and the road
distance from Google's Distance Matrix API: driving trips averaged 8.9 km in a straight line and
12.9 km by road, a ratio of 1.45 (walking 1.32, cycling 1.41, public transport 1.50 with the walk
to the stop included, all trips 1.44). The report is not archived in this repository because its
reuse rights are unresolved, so its figures are an exception to rule 1 of
``docs/DATA_CONTRACT.md``, the only one: its producer, date, address and SHA-256 are typed below
with the page of every figure, so that a reader can check them.

The driving ratio is a ratio of 2021 means, applied to the expected straight-line distance of
every edition. It sets the level of nearly every kilometre taken from the survey, and so the share
of DGT's kilometres that the survey's working days account for
(:mod:`dgt_stats.exposure_risk.coverage`) and the rates per kilometre inside Barcelona
(:mod:`dgt_stats.exposure_risk.barcelona`). Because a common factor multiplies every age group's
kilometres alike, it hardly changes the ratio of one age group's rate to another's (not exactly,
because trips without a band are bounded by a door-to-door speed whatever the ratio). The ratio
for any one trip is unknown, so two alternatives bound long trips' road distance by a speed and
recalibrate the ratio to the same 12.9 km mean
(:func:`dgt_stats.emef.exposure.trip_km_variants`).

The report's other figures set nothing. :func:`validate_against_report` compares the model with
them (mean straight-line distances by mode, daily road distance per mobile person by age) and with
the distances of the EMEF 2024 executive summary, which is archived (``data/raw/emef/2024``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

from dgt_stats.emef import variables as v

# The EMEF 2021 distance report, "Estudi exploratori a partir de l'Enquesta de Mobilitat en Dia
# Feiner 2021 (EMEF 2021)", by the institute that is now the Institut Metròpoli, under its agreement
# with the ATM (p. 8). It is not in data/raw because its reuse rights are unresolved: the file at
# this address, 56 pages, was read on 22 December 2026 and has this checksum. The survey's page,
# https://www.omc.cat/ca/w/enquesta-emef, links to it.
REPORT_2021_TITLE = (
    "Anàlisi de les distàncies i velocitats en la mobilitat a l'àmbit Sistema Integrat de "
    "Mobilitat Metropolitana de Barcelona (SIMMB)"
)
REPORT_2021_PRODUCER = "Institut d'Estudis Regionals i Metropolitans de Barcelona"
REPORT_2021_DATE = "October 2022"
REPORT_2021_URL = (
    "https://www.omc.cat/documents/662112/1025112/Informe_Dist%C3%A0ncies_EMEF21_octubre22.pdf/"
    "970a54c7-f15c-4c87-ae10-7716b3802bb0"
)
REPORT_2021_SHA256 = "e07a445f50ba8c71fb9e871c00ae1bb12ff0c186b29c4bc45cfd5d8c77de738c"

# Taula 1, p. 10: road (Google) over straight-line distance by main mode, as the report states
# them. The table's mean distances are rounded to 0.1 km, so their ratio departs from the stated
# one where the means are short (walking: 1.4 / 1.0 = 1.40 against 1.32). Driving is the ratio of
# its two means, 12.9 / 8.9 = 1.449, which the report rounds to 1.45: it reproduces the report's
# mean road distance of a driving trip (12.9 km) from its mean straight-line one, which
# :func:`dgt_stats.emef.exposure.bounded_road_ratio` targets.
ROAD_RATIO: dict[str, float] = {
    "walking": 1.32,
    "cycling": 1.41,
    "driving": 12.9 / 8.9,
    "transit": 1.50,
}
# The same table's mean straight-line distance (km) by mode group, and the overall mean.
REPORT_STRAIGHT_LINE_KM: dict[str, float] = {
    "walking": 1.0,
    "cycling": 3.2,
    "driving": 8.9,
    "transit": 6.9,
    "all": 4.7,
}
# Its daily road distance per mobile person (km, Google distance), by the survey's three age
# groups and overall: Gràfic 2 (p. 18), the text of p. 19 and the last row of Taula 5 (p. 26).
REPORT_DAILY_ROAD_KM: dict[str, float] = {"16-29": 29.2, "30-64": 29.7, "65+": 14.7, "all": 26.5}
# The EMEF 2024 executive summary (data/raw/emef/2024/emef_2024_executive_summary.pdf, sections
# 1.7 (p. 41) and 3.2 (p. 52)): mean straight-line distance of a trip, all modes, and daily
# straight-line km per person by the survey's three age groups.
REPORT_2024_STRAIGHT_LINE_KM = 4.7
REPORT_2024_DAILY_STRAIGHT_KM: dict[str, float] = {"16-29": 22.5, "30-64": 22.0, "65+": 12.3}

# The 2021 report's mode groups (Taula 1, note): "Driving" is car, motorcycle, moped, lorry, van,
# other private vehicles, works bus, school bus, coach and taxi; "Transit" is bus, metro, tram,
# FGC, Rodalies, regional rail and other public transport; "Cycling" is bicycle and other
# non-motorised means. From the 2022 dictionaries (23 other bus, 24 other public transport, 25
# other private vehicle); in 2020 and 2021, 23 is other public transport and 24 another private
# vehicle, with no code 25 (:data:`MODE_GROUP_CODES_TO_2021`).
MODE_GROUP_CODES: dict[str, tuple[int, ...]] = {
    "walking": (1,),
    "cycling": (17, 18, 19),
    "transit": (5, 6, 7, 8, 9, 10, 23, 24),
    "driving": (2, 3, 4, 11, 12, 13, 14, 15, 16, 20, 21, 22, 25),
}
MODE_GROUP_CODES_TO_2021: dict[str, tuple[int, ...]] = MODE_GROUP_CODES | {
    "transit": (5, 6, 7, 8, 9, 10, 23),
    "driving": (2, 3, 4, 11, 12, 13, 14, 15, 16, 20, 21, 22, 24),
}
# The dictionaries' "Altres mitjans", a means of transport none of the report's groups holds. No
# trip from 2021 gives it.
OTHER_MODE = 98


def mode_group(trips: pd.DataFrame) -> pd.Series:
    """The report's main-mode group for trips from 2021: public transport first, then driving.

    The survey's main mode gives public transport priority over private vehicles and motorised
    over non-motorised means; the same order is applied across the three recorded stages. A trip
    with a stage by an unrecorded or another means (:data:`OTHER_MODE`), neither of which has a
    group, is "unknown" or "other" unless another stage was driven or by public transport. A stage
    code outside the year's groups raises, and so does a trip with no stage: no trip is taken for
    a walk because nothing else fits.
    """
    stages = trips[["mode1", "mode2", "mode3"]]
    early = (trips.year <= 2021).to_numpy()
    for codes, rows in ((MODE_GROUP_CODES_TO_2021, early), (MODE_GROUP_CODES, ~early)):
        listed = {code for group in codes.values() for code in group}
        given = stages[rows].stack().dropna().unique()
        stray = sorted(int(code) for code in set(given) - listed - {OTHER_MODE, v.MISSING_MODE})
        if stray:
            raise ValueError(f"EMEF means of transport with no group: {stray}")
    if stages.isna().all(axis=1).any():
        raise ValueError("EMEF trips with no means of transport")
    has = {
        name: pd.Series(
            np.where(
                early,
                stages.isin(MODE_GROUP_CODES_TO_2021[name]).any(axis=1),
                stages.isin(codes).any(axis=1),
            ),
            index=trips.index,
        )
        for name, codes in MODE_GROUP_CODES.items()
    }
    out = pd.Series(pd.NA, index=trips.index, dtype="object")
    out[has["walking"]] = "walking"
    out[has["cycling"]] = "cycling"
    out[stages.isin([OTHER_MODE]).any(axis=1)] = "other"
    out[stages.isin([v.MISSING_MODE]).any(axis=1)] = "unknown"
    out[has["driving"]] = "driving"
    out[has["transit"]] = "transit"
    return out.astype("string")


@dataclass(frozen=True)
class IntervalModel:
    """A fitted interval-censored log-normal model of straight-line distance."""

    columns: tuple[str, ...]
    beta: np.ndarray
    gamma: np.ndarray
    n: int
    log_likelihood: float

    def location_scale(self, trips: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x = design(trips, self.columns)
        log_duration = _log_duration(trips)
        return x @ self.beta, np.exp(self.gamma[0] + self.gamma[1] * log_duration)

    def expected_km(
        self,
        trips: pd.DataFrame,
        use_band: bool = True,
        max_speed_kmh: float | None = None,
        road_ratio: float = 1.0,
    ) -> np.ndarray:
        """Mean straight-line distance (km) of each trip, within its band when it has one.

        With ``max_speed_kmh``, a trip's straight-line distance is also bounded above by the
        distance its duration allows at that door-to-door road speed (``duration x speed /
        road_ratio``); where the bound falls below the band's lower edge, the lower edge is used.
        """
        mu, sigma = self.location_scale(trips)
        if not (np.isfinite(mu).all() and np.isfinite(sigma).all()):
            raise ValueError("distance model: a trip's covariates give no finite distribution")
        if use_band:
            low, high = _band_limits(trips.distance_band)
        else:
            low = np.zeros(len(trips))
            high = np.full(len(trips), np.inf)
        if max_speed_kmh is not None:
            duration = trips.duration_min.astype(float).to_numpy()
            reachable = np.where(
                np.isnan(duration), np.inf, duration / 60 * max_speed_kmh / road_ratio
            )
            high = np.minimum(high, reachable)
        known = ~np.isnan(low)
        out = np.exp(mu + sigma**2 / 2)
        inside = known & (high > low)
        out[inside] = truncated_lognormal_mean(mu[inside], sigma[inside], low[inside], high[inside])
        squeezed = known & (high <= low)
        out[squeezed] = low[squeezed]
        return out


def _log_duration(trips: pd.DataFrame) -> np.ndarray:
    # A duration of 0 is treated as one minute; a missing one as the median duration of the trips
    # passed with it (in :mod:`exposure`, the banded or the unbanded car-driver trips).
    duration = trips.duration_min.astype(float).to_numpy()
    duration = np.where(np.isnan(duration), np.nanmedian(duration), duration)
    return np.log(np.clip(duration, 1.0, 600.0))


def _band_limits(bands: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    low = np.full(len(bands), np.nan)
    high = np.full(len(bands), np.nan)
    codes = bands.astype("Int64").to_numpy(dtype=float, na_value=np.nan)
    for code, (a, b) in v.DISTANCE_BANDS.items():
        mask = codes == code
        low[mask], high[mask] = a, b
    return low, high


def design(trips: pd.DataFrame, columns: tuple[str, ...] | None = None) -> np.ndarray:
    """The covariates ``x``: duration, flow type, Barcelona ends, age group, year.

    A flag that cannot be read, because the municipality or a zone at one end is not recorded
    (zone code 9), is 0: the trip is taken to stay within the survey area and to touch Barcelona
    city only at an end that says so. Left missing, it made the trip's expected distance missing,
    which a fallback turned into 0 km (three car-driver trips of 2024)."""
    log_duration = _log_duration(trips)

    def either_end(zone: int) -> np.ndarray:
        ends = (trips.origin_zone == zone) | (trips.destination_zone == zone)
        return ends.fillna(False).astype(float).to_numpy()

    frame = pd.DataFrame(
        {
            "intercept": 1.0,
            "log_duration": log_duration,
            "log_duration_sq": log_duration**2,
            "same_municipality": trips.same_municipality.fillna(False).astype(float).to_numpy(),
            "leaves_survey_area": either_end(6),
            "barcelona_end": either_end(1),
        },
        index=trips.index,
    )
    for group in ("30-44", "45-64", "65+"):
        frame[f"age_{group}"] = (trips.age_group == group).astype(float).to_numpy()
    middle = (trips.age_group == "30-64").to_numpy()
    if middle.any():
        share = share_30_44()
        frame.loc[middle, "age_30-44"] = share
        frame.loc[middle, "age_45-64"] = 1 - share
    for year in range(v.DISTANCE_FROM + 1, max(v.YEARS) + 1):
        frame[f"year_{year}"] = (trips.year == year).astype(float).to_numpy()
    if columns is not None:
        frame = frame.reindex(columns=list(columns), fill_value=0.0)
    return frame.to_numpy(dtype=float)


@cache
def share_30_44() -> float:
    """Weighted share of 30-44 among the respondents aged 30-64 in 2019, the first year that
    separates them."""
    from dgt_stats.emef import ingest

    people = ingest.persons()
    people = people[(people.year == v.AGE4_FROM) & people.age4.isin(["30-44", "45-64"])]
    return float(people.weight[people.age4 == "30-44"].sum() / people.weight.sum())


def design_columns(trips: pd.DataFrame) -> tuple[str, ...]:
    base = ("intercept", "log_duration", "log_duration_sq", "same_municipality")
    extra = ["leaves_survey_area", "barcelona_end"]
    extra += [f"age_{g}" for g in ("30-44", "45-64", "65+")]
    extra += [f"year_{y}" for y in range(v.DISTANCE_FROM + 1, max(v.YEARS) + 1)]
    return base + tuple(extra)


def truncated_lognormal_mean(
    mu: np.ndarray, sigma: np.ndarray, low: np.ndarray, high: np.ndarray
) -> np.ndarray:
    """E[d | low <= d < high] for log d ~ N(mu, sigma^2); ``high`` may be infinite.

    Raises if a location or scale is not finite: the trip's covariates could not be read, and no
    fallback can stand for its distance."""
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all()):
        raise ValueError("truncated log-normal mean: a location or scale is not finite")
    log_low = np.where(low > 0, np.log(np.maximum(low, 1e-12)), -np.inf)
    log_high = np.where(np.isinf(high), np.inf, np.log(np.maximum(high, 1e-12)))
    a = (log_low - mu) / sigma
    b = (log_high - mu) / sigma
    # Work in log space: both numerator and denominator are differences of normal tails.
    numerator = _log_diff_cdf(a - sigma, b - sigma)
    denominator = _log_diff_cdf(a, b)
    mean = np.exp(mu + sigma**2 / 2 + numerator - denominator)
    # Guard against numerical failure far in a tail: fall back to the band's geometric middle, or
    # for an open band to 1.25 times its lower edge; with no edge at all, the untruncated mean.
    fallback = np.where(
        np.isinf(high),
        np.where(low > 0, low * 1.25, np.exp(mu + sigma**2 / 2)),
        np.sqrt(np.maximum(low, 0.05) * high),
    )
    bad = ~np.isfinite(mean) | (mean < low) | (mean > high)
    return np.where(bad, fallback, mean)


def _log_diff_cdf(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """log(Phi(b) - Phi(a)) computed stably on whichever side of zero the interval lies."""
    upper = a > 0
    out = np.empty_like(a, dtype=float)
    # Right of zero, use survival functions: Phi(b) - Phi(a) = S(a) - S(b).
    sa, sb = stats.norm.logsf(a[upper]), stats.norm.logsf(b[upper])
    out[upper] = sa + np.log1p(-np.exp(np.minimum(sb - sa, 0.0)))
    ca, cb = stats.norm.logcdf(a[~upper]), stats.norm.logcdf(b[~upper])
    out[~upper] = cb + np.log1p(-np.exp(np.minimum(ca - cb, 0.0)))
    return out


_HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)

# How far the fit is pushed. L-BFGS-B, given the likelihood's own gradient, stops when an iteration
# lowers the negative log-likelihood by less than ``FIT_FTOL`` of its value. The likelihood is flat
# near its optimum, so the point where that happens still depends on the processor's arithmetic:
# with OpenBLAS's and numpy's AVX-512 kernels and with their AVX2 ones, the driving model's
# coefficients there differed by up to 7e-7. Newton steps with the likelihood's own Hessian then
# take them to the optimum, until a step moves none of them by more than ``NEWTON_STEP``. After
# them the two sets of kernels give coefficients that agree to 2e-15, and every table that
# scripts/emef.py and scripts/exposure_risk.py write is the same file.
FIT_FTOL = 1e-15
FIT_GTOL = 1e-6
NEWTON_STEP = 1e-10
NEWTON_STEPS = 10


def negative_log_likelihood(
    theta: np.ndarray,
    x: np.ndarray,
    log_duration: np.ndarray,
    log_low: np.ndarray,
    log_high: np.ndarray,
) -> tuple[float, np.ndarray]:
    """The interval-censored log-normal model's negative log-likelihood and its gradient.

    ``theta`` holds the location coefficients (one per column of ``x``) and then the two scale
    coefficients (log sigma = g0 + g1 log duration). Each trip contributes
    -log(Phi(b) - Phi(a)) with a = (log low - mu) / sigma and b = (log high - mu) / sigma, whose
    derivatives are -(phi(a) - phi(b)) / (sigma P) in mu and -(a phi(a) - b phi(b)) / P in
    log sigma, with P = Phi(b) - Phi(a) and an infinite edge contributing nothing."""
    a, b, density_a, density_b, sigma, log_p = _edges(theta, x, log_duration, log_low, log_high)
    d_mu = (density_a - density_b) / sigma
    d_log_sigma = a * density_a - b * density_b
    gradient = -np.concatenate([x.T @ d_mu, [d_log_sigma.sum(), d_log_sigma @ log_duration]])
    return -float(np.sum(log_p)), gradient


def _edges(
    theta: np.ndarray,
    x: np.ndarray,
    log_duration: np.ndarray,
    log_low: np.ndarray,
    log_high: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """What the likelihood's derivatives are made of, for each trip: the standardised edges a and
    b, phi(a) / P and phi(b) / P, sigma and log P. An infinite edge has a density of 0, and is
    given as 0 so that its products with the density are 0 too."""
    k = x.shape[1]
    beta, gamma = theta[:k], theta[k:]
    mu = x @ beta
    sigma = np.exp(gamma[0] + gamma[1] * log_duration)
    a = (log_low - mu) / sigma
    b = (log_high - mu) / sigma
    log_p = _log_diff_cdf(a, b)
    # phi(z) / P in log space; an infinite edge gives exp(-inf) = 0.
    density_a = np.exp(-0.5 * a * a - _HALF_LOG_2PI - log_p)
    density_b = np.exp(-0.5 * b * b - _HALF_LOG_2PI - log_p)
    a = np.where(np.isfinite(a), a, 0.0)
    b = np.where(np.isfinite(b), b, 0.0)
    return a, b, density_a, density_b, sigma, log_p


def hessian(
    theta: np.ndarray,
    x: np.ndarray,
    log_duration: np.ndarray,
    log_low: np.ndarray,
    log_high: np.ndarray,
) -> np.ndarray:
    """The second derivatives of :func:`negative_log_likelihood`.

    With r(z) = phi(z) / P, D = r(a) - r(b) and E = a r(a) - b r(b), so that the first derivatives
    of log P are D / sigma in mu and E in log sigma, the second are (E - D^2) / sigma^2 in mu,
    a^3 r(a) - b^3 r(b) - E^2 - E in log sigma, and (a^2 r(a) - b^2 r(b) - D E - D) / sigma in
    both."""
    a, b, density_a, density_b, sigma, _ = _edges(theta, x, log_duration, log_low, log_high)
    d = density_a - density_b
    e = a * density_a - b * density_b
    mu_mu = (e - d * d) / sigma**2
    mu_scale = (a**2 * density_a - b**2 * density_b - d * e - d) / sigma
    scale_scale = a**3 * density_a - b**3 * density_b - e * e - e
    z = np.column_stack([np.ones_like(log_duration), log_duration])
    location = x.T @ (mu_mu[:, None] * x)
    cross = x.T @ (mu_scale[:, None] * z)
    scale = z.T @ (scale_scale[:, None] * z)
    return -np.block([[location, cross], [cross.T, scale]])


def likelihood_data(trips: pd.DataFrame, columns: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    """What :func:`negative_log_likelihood` takes after ``theta``, for trips with a known band."""
    low, high = _band_limits(trips.distance_band)
    log_low = np.where(low > 0, np.log(np.maximum(low, 1e-12)), -np.inf)
    log_high = np.where(np.isinf(high), np.inf, np.log(high))
    return design(trips, columns), _log_duration(trips), log_low, log_high


def _maximise(
    x: np.ndarray, log_duration: np.ndarray, log_low: np.ndarray, log_high: np.ndarray
) -> np.ndarray:
    """The coefficients at which the likelihood is largest: L-BFGS-B from least squares on the log
    band midpoints, then Newton steps. Raises if either does not settle."""
    middle = np.where(
        np.isinf(log_high),
        log_low + 0.25,
        (np.where(np.isinf(log_low), np.log(0.25), log_low) + log_high) / 2,
    )
    start_beta = np.linalg.lstsq(x, middle, rcond=None)[0]
    data = (x, log_duration, log_low, log_high)
    result = optimize.minimize(
        negative_log_likelihood,
        np.concatenate([start_beta, [np.log(0.5), 0.0]]),
        args=data,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 20000, "maxfun": 40000, "ftol": FIT_FTOL, "gtol": FIT_GTOL},
    )
    if not result.success:
        raise RuntimeError(f"distance model did not converge: {result.message}")
    theta = result.x
    for _ in range(NEWTON_STEPS):
        _, gradient = negative_log_likelihood(theta, *data)
        # The Cholesky factorisation stops the fit if the Hessian is not positive definite.
        step = linalg.cho_solve(linalg.cho_factor(hessian(theta, *data)), gradient)
        theta = theta - step
        if np.abs(step).max() <= NEWTON_STEP:
            return theta
    raise RuntimeError(f"distance model did not settle in {NEWTON_STEPS} Newton steps")


def fit(trips: pd.DataFrame, columns: tuple[str, ...] | None = None) -> IntervalModel:
    """Maximum-likelihood fit on trips with a known band (unweighted: a model of the trip)."""
    trips = trips[trips.distance_band.notna()]
    columns = tuple(columns or design_columns(trips))
    data = likelihood_data(trips, columns)
    theta = _maximise(*data)
    return IntervalModel(
        columns=columns,
        beta=theta[: len(columns)],
        gamma=theta[len(columns) :],
        n=len(trips),
        log_likelihood=-negative_log_likelihood(theta, *data)[0],
    )


def validate_against_report() -> pd.DataFrame:
    """The model's means beside the published ones. For 2021, the EMEF 2021 distance report's:
    mean straight-line distance of a trip by mode group, and daily road distance per mobile person
    by age group. For 2024, the archived executive summary's: mean straight-line distance of a
    trip, and daily straight-line distance per mobile person by age group."""
    from dgt_stats.emef import ingest

    trips = ingest.trips()
    measured = trips[trips.year >= v.DISTANCE_FROM].copy()
    measured["group"] = mode_group(measured)
    year = measured[(measured.year == 2021) & measured.distance_band.notna()].copy()
    year["km_straight"] = np.nan
    for group in ROAD_RATIO:
        model = fit(measured[measured.group == group])
        part = year[year.group == group]
        year.loc[part.index, "km_straight"] = model.expected_km(part)
    year = year[year.km_straight.notna()]
    year["km_road"] = year.km_straight * year.group.map(ROAD_RATIO)
    rows = []
    for group in (*ROAD_RATIO, "all"):
        part = year if group == "all" else year[year.group == group]
        rows.append(
            {
                "measure": f"mean straight-line km per trip: {group}",
                "report": REPORT_STRAIGHT_LINE_KM[group],
                "model": float(np.average(part.km_straight, weights=part.weight)),
                "trips": len(part),
            }
        )
    daily = year.groupby("person_id").agg(
        km=("km_road", "sum"), weight=("weight", "first"), age=("age3", "first")
    )
    for age in ("16-29", "30-64", "65+", "all"):
        part = daily if age == "all" else daily[daily.age == age]
        rows.append(
            {
                "measure": f"daily road km per mobile person: {age}",
                "report": REPORT_DAILY_ROAD_KM[age],
                "model": float(np.average(part.km, weights=part.weight)),
                "trips": int(len(part)),
            }
        )
    out = pd.DataFrame(rows)
    # The 2024 summary report's benchmarks, from the same per-mode models.
    year = measured[(measured.year == 2024) & measured.distance_band.notna()].copy()
    year["km_straight"] = np.nan
    for group in ROAD_RATIO:
        model = fit(measured[measured.group == group])
        part = year[year.group == group]
        year.loc[part.index, "km_straight"] = model.expected_km(part)
    year = year[year.km_straight.notna()]
    rows = [
        {
            "measure": "2024 report: mean straight-line km per trip, all modes",
            "report": REPORT_2024_STRAIGHT_LINE_KM,
            "model": float(np.average(year.km_straight, weights=year.weight)),
            "trips": len(year),
        }
    ]
    daily = year.groupby("person_id").agg(
        km=("km_straight", "sum"), weight=("weight", "first"), age=("age3", "first")
    )
    for age, value in REPORT_2024_DAILY_STRAIGHT_KM.items():
        part = daily[daily.age == age]
        rows.append(
            {
                "measure": f"2024 report: daily straight-line km per mobile person: {age}",
                "report": value,
                "model": float(np.average(part.km, weights=part.weight)),
                "trips": int(len(part)),
            }
        )
    out = pd.concat([out, pd.DataFrame(rows)], ignore_index=True)
    out["relative_difference"] = out.model / out.report - 1
    return out.rename(columns={"trips": "n"})
