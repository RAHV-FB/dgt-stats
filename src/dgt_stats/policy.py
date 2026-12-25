"""Policy case study (question Q8): interrupted time series on monthly road deaths.

The points-based licence of 1 July 2006 is a segmented Poisson regression on the yearbook's
monthly death series (from 1993), with quasi-Poisson standard errors. How the earlier trend would
have continued is not known, so the estimate is made under six forms of pre-trend, each fitted to
the months before the change alone, and weighted by how well each fits them (QAIC). The estimate
is read as a coincidence unless the pre-trends, the placebo distribution and the sensitivity fits
all agree.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dgt_stats import io_tables


@dataclass(frozen=True)
class Intervention:
    """One policy change and the windows its fits use.

    ``date`` is the first month treated as post-intervention. ``pre_start`` opens the fitting
    window, ``post_end`` closes the clean post-period, ``long_post_end`` the extended one used in
    the sensitivity fit, and ``second_break`` marks a confounding change inside that extended
    window.
    """

    key: str
    label: str
    date: pd.Timestamp
    pre_start: pd.Timestamp
    post_end: pd.Timestamp
    long_post_end: pd.Timestamp | None = None
    second_break: pd.Timestamp | None = None

    @property
    def post_months(self) -> int:
        return _months_between(self.date, self.post_end) + 1


def _months_between(start: pd.Timestamp, end: pd.Timestamp) -> int:
    return (end.year - start.year) * 12 + (end.month - start.month)


def _months_since(period: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    """Months from ``origin`` to each month of ``period`` (negative before it), as floats."""
    months = (period.dt.year - origin.year) * 12 + (period.dt.month - origin.month)
    return months.to_numpy(dtype=float)


INTERVENTIONS: dict[str, Intervention] = {
    "points_licence": Intervention(
        key="points_licence",
        label="Points-based licence, 1 July 2006",
        date=pd.Timestamp("2006-07-01"),
        pre_start=pd.Timestamp("2000-01-01"),
        post_end=pd.Timestamp("2007-11-01"),
        long_post_end=pd.Timestamp("2009-12-01"),
        second_break=pd.Timestamp("2007-12-01"),
    ),
}


# --------------------------------------------------------------------------- data


def _period(year: pd.Series, month: pd.Series) -> pd.Series:
    return pd.to_datetime(
        pd.DataFrame({"year": year.astype(int), "month": month.astype(int), "day": 1})
    )


def monthly_series(metric: str = "deaths_30d", zone: str = "all") -> pd.DataFrame:
    """One row per month from January 1993, from the yearbook series: ``period``, ``deaths``."""
    monthly = io_tables.read_table("series_monthly")
    rows = monthly[(monthly.metric == metric) & (monthly.zone == zone)]
    out = pd.DataFrame(
        {"period": _period(rows.year, rows.month), "deaths": rows.value.astype(float)}
    ).sort_values("period")
    out = out.reset_index(drop=True)
    expected = pd.date_range(out.period.min(), out.period.max(), freq="MS")
    if len(out) != len(expected) or not out.period.eq(expected).all():
        raise ValueError(f"monthly series {metric}/{zone} has gaps or duplicates")
    if out.deaths.isna().any():
        raise ValueError(f"monthly series {metric}/{zone} has missing months")
    out["metric"] = metric
    out["zone"] = zone
    return out


def window(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Rows with ``period`` between ``start`` and ``end`` inclusive."""
    return frame[(frame.period >= start) & (frame.period <= end)].reset_index(drop=True)


def _pre_period(
    series: pd.DataFrame, start: pd.Timestamp, break_date: pd.Timestamp
) -> pd.DataFrame:
    """The months from ``start`` up to, not including, ``break_date``."""
    pre = window(series, start, break_date)
    return pre[pre.period < break_date].reset_index(drop=True)


# --------------------------------------------------------------------------- fitting

SEGMENTED_TERMS = {"post": "level change", "post_t": "slope change (per month)"}
# The two-sided 95 % normal quantile of every interval in the case study. The technical notes say
# how much wider Student's t would make the intervals of its fits.
Z95 = 1.959963984540054
# The method paper the technical notes cite on autocorrelated errors, as it is cited and its DOI
# link; it supplies no number. Linden simulated interrupted time series with a comparison group and
# autocorrelated errors, in which least-squares fits with Newey–West standard errors rejected too
# often and covered too little. The notes also cite Cho, Kim and Hazlett, whose Gaussian-process
# intervals widen where extrapolation makes plausible fits diverge, with interrupted time series
# among their examples; that citation is defined once, in ``risk_trends``
# (``CHO_KIM_HAZLETT_2026_CITATION``), where the long-run notes read it too. Both are read from
# the papers' abstracts.
LINDEN_2026_CITATION = "Linden, 2026"
LINDEN_2026_URL = "https://doi.org/10.1080/00949655.2026.2697351"
# The reform of the Penal Code that marks the second break, by its text in the Boletín Oficial del
# Estado, which the page links. In force from 2 December 2007, it made it a crime to drive more than
# 60 km/h above the limit on urban roads, or 80 km/h on interurban ones, and to drive with more than
# 1.2 g of alcohol per litre of blood whatever its effect. To drive under the influence was a crime
# already (article 379, in the wording of Organic Law 15/2003).
PENAL_REFORM_CITATION = "Organic Law 15/2007"
PENAL_REFORM_URL = "https://www.boe.es/buscar/doc.php?id=BOE-A-2007-20636"


@dataclass
class ItsFit:
    """A fitted interrupted series: the estimates the page needs and the series behind them."""

    key: str
    variant: str
    family: str
    n: int
    break_date: pd.Timestamp
    coefficients: pd.DataFrame  # term, estimate, se, low, high
    level_change: float
    level_low: float
    level_high: float
    slope_change: float  # annualised, NaN when the model has no slope term
    slope_low: float
    slope_high: float
    dispersion: float
    series: pd.DataFrame  # period (, group), deaths, fitted, counterfactual, post
    # The model-based covariance of the coefficients, for combinations of the level and slope
    # terms.
    cov: pd.DataFrame | None = None


def _month_dummies(period: pd.Series) -> pd.DataFrame:
    months = period.dt.month
    return pd.DataFrame(
        {f"m{m}": (months == m).astype(float).to_numpy() for m in range(2, 13)}, index=period.index
    )


def _trend_basis(t: np.ndarray, trend: str, offsets: tuple[float, ...]) -> dict[str, np.ndarray]:
    """The columns of a pre-trend in months ``t``, with its knots at months ``offsets``.

    ``linear`` is one straight line. ``quadratic`` adds a squared term. ``piecewise`` adds one
    hinge per knot, ``max(0, t - t_knot)``, so the trend is continuous and changes slope at each
    knot. ``shift`` adds one step per knot, a one-off change of level. ``shift_bend`` adds a step
    and a hinge at its one knot: a change of level and of slope in the same month, the form the
    segmented model gives the intervention itself.
    """
    columns: dict[str, np.ndarray] = {"t": t}
    if trend in ("linear", "quadratic"):
        if offsets:
            raise ValueError(f"a {trend} trend has no knots")
        if trend == "quadratic":
            columns["t2"] = (t / 12.0) ** 2
    elif trend in ("piecewise", "shift"):
        if not offsets:
            raise ValueError(f"a {trend} trend needs at least one knot")
        for index, offset in enumerate(offsets, start=1):
            if trend == "piecewise":
                columns[f"t_hinge{index}"] = np.clip(t - offset, 0.0, None)
            else:
                columns[f"t_shift{index}"] = (t >= offset).astype(float)
    elif trend == "shift_bend":
        if len(offsets) != 1:
            raise ValueError("a shift_bend trend has exactly one knot")
        columns["t_shift1"] = (t >= offsets[0]).astype(float)
        columns["t_hinge1"] = np.clip(t - offsets[0], 0.0, None)
    else:
        raise ValueError(f"unknown trend {trend!r}")
    return columns


def _segmented_design(
    frame: pd.DataFrame,
    break_date: pd.Timestamp,
    slope: bool,
    second_break: pd.Timestamp | None,
    trend: str = "linear",
    knots: tuple[pd.Timestamp, ...] = (),
) -> pd.DataFrame:
    """The segmented model's columns: a constant, the pre-trend (``_trend_basis``, in months from
    the window's first month), the step and slope change at the break, an optional second step
    and the month-of-year terms. The knots of a flexible pre-trend are chosen on the
    pre-intervention months alone (``pretrend_table``), never on the post-intervention fit."""
    period = frame.period
    origin = period.iloc[0]
    offsets = tuple(float(_months_between(origin, knot)) for knot in knots)
    columns: dict[str, np.ndarray] = {"const": np.ones(len(frame))}
    columns.update(_trend_basis(_months_since(period, origin), trend, offsets))
    post = (period >= break_date).to_numpy(dtype=float)
    columns["post"] = post
    if slope:
        columns["post_t"] = post * _months_since(period, break_date)
    if second_break is not None:
        columns["post2"] = (period >= second_break).to_numpy(dtype=float)
    months = period.dt.month.to_numpy()
    columns.update({f"m{m}": (months == m).astype(float) for m in range(2, 13)})
    return pd.DataFrame(columns, index=frame.index)


def _fit(
    y: pd.Series, design: pd.DataFrame, family: str
) -> tuple[pd.DataFrame, float, np.ndarray, pd.DataFrame]:
    """Fit a Poisson or negative-binomial regression with model-based errors.

    Poisson errors are quasi-Poisson: the model's variances are scaled by the Pearson dispersion,
    floored at 1 as in the long-run trends, so its standard errors are scaled by the square root
    of the dispersion. The residuals of these fits show no autocorrelation
    (``residual_diagnostics``), so no correction for it is made; a Newey–West correction with many
    lags is biased towards intervals that are too narrow in a series this short. The negative
    binomial carries the extra variation in its variance.

    Returns the coefficients with their 95 % intervals, the Pearson dispersion, the fitted means
    and the covariance of the coefficients.
    """
    import statsmodels.api as sm  # imported here: the site build never needs statsmodels

    values = y.to_numpy(dtype=float)
    matrix = design.to_numpy(dtype=float)
    if family == "poisson":
        model = sm.GLM(values, matrix, family=sm.families.Poisson())
        result = model.fit(scale="X2")
        if result.scale < 1.0:
            result = model.fit(scale=1.0)
        mu = np.asarray(result.fittedvalues)
        variance = mu
    elif family == "negative_binomial":
        # NB2 with the dispersion set by moments from the Poisson fit: alpha solves
        # Pearson chi2 / df = 1 + alpha * mean(mu). Deterministic, and never fails to converge.
        poisson = sm.GLM(values, matrix, family=sm.families.Poisson()).fit()
        mu_p = np.asarray(poisson.fittedvalues)
        df = len(values) - matrix.shape[1]
        excess = float(np.sum((values - mu_p) ** 2 / mu_p) / df) - 1.0
        alpha = max(excess / float(np.mean(mu_p)), 1e-6)
        family_nb = sm.families.NegativeBinomial(alpha=alpha)
        result = sm.GLM(values, matrix, family=family_nb).fit()
        mu = np.asarray(result.fittedvalues)
        variance = mu + alpha * mu**2
    else:
        raise ValueError(f"unknown family {family!r}")
    terms = list(design.columns)
    conf = np.asarray(result.conf_int())
    coefficients = pd.DataFrame(
        {
            "term": terms,
            "estimate": np.asarray(result.params),
            "se": np.asarray(result.bse),
            "low": conf[:, 0],
            "high": conf[:, 1],
        }
    )
    df_resid = len(values) - matrix.shape[1]
    dispersion = float(np.sum((values - mu) ** 2 / variance) / df_resid)
    cov_params = pd.DataFrame(np.asarray(result.cov_params()), index=terms, columns=terms)
    return coefficients, dispersion, mu, cov_params


def _change(
    coefficients: pd.DataFrame, term: str, scale: float = 1.0
) -> tuple[float, float, float]:
    row = coefficients[coefficients.term == term]
    if row.empty:
        return (np.nan, np.nan, np.nan)
    row = row.iloc[0]
    return tuple(float(np.expm1(scale * v)) for v in (row.estimate, row.low, row.high))


def segmented_fit(
    series: pd.DataFrame,
    intervention: Intervention,
    *,
    variant: str = "main",
    break_date: pd.Timestamp | None = None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    family: str = "poisson",
    slope: bool = True,
    second_break: pd.Timestamp | None = None,
    trend: str = "linear",
    knots: tuple[pd.Timestamp, ...] = (),
) -> ItsFit:
    """Segmented regression of monthly deaths with a level (and slope) change at ``break_date``.

    No traffic series enters the model: none measures kilometres on all roads.
    """
    break_date = break_date or intervention.date
    frame = window(series, start or intervention.pre_start, end or intervention.post_end)
    if frame.empty or (frame.period >= break_date).sum() == 0:
        raise ValueError("segmented_fit: the window has no post-intervention months")
    design = _segmented_design(frame, break_date, slope, second_break, trend, knots)
    coefficients, dispersion, mu, cov = _fit(frame.deaths, design, family)
    # The counterfactual drops the intervention terms: the pre-trend and the months alone.
    kept = ~design.columns.isin(("post", "post_t", "post2"))
    eta = design.to_numpy(dtype=float)[:, kept] @ coefficients.estimate.to_numpy()[kept]
    out = frame[["period", "deaths"]].copy()
    out["fitted"] = mu
    out["counterfactual"] = np.exp(eta)
    out["post"] = (frame.period >= break_date).to_numpy()
    level = _change(coefficients, "post")
    slope_change = _change(coefficients, "post_t", scale=12.0)
    return ItsFit(
        intervention.key,
        variant,
        family,
        len(frame),
        break_date,
        coefficients,
        *level,
        *slope_change,
        dispersion,
        out,
        cov,
    )


# The changes read from the level and slope terms, as weights on (post, post_t) on the log scale:
# the step in the month of the break, the slope change a year, the change averaged over the
# post-period and the change in its last month.
CHANGE_TERMS = ("step", "slope", "mean", "end")


def _change_weights(months: int) -> dict[str, dict[str, float]]:
    return {
        "step": {"post": 1.0},
        "slope": {"post_t": 12.0},
        "mean": {"post": 1.0, "post_t": (months - 1) / 2.0},
        "end": {"post": 1.0, "post_t": float(months - 1)},
    }


def log_changes(fit: ItsFit, months: int) -> dict[str, tuple[float, float]]:
    """Each of ``CHANGE_TERMS`` on the log scale, with its standard error from the fit's
    covariance. A fit without a slope term has no slope change, and its mean and end changes
    are its step."""
    if fit.cov is None:
        raise ValueError("log_changes needs a fit that carries its covariance")
    position = {term: index for index, term in enumerate(fit.cov.index)}
    params = fit.coefficients.set_index("term").estimate.reindex(fit.cov.index).to_numpy()
    cov = fit.cov.to_numpy()
    out: dict[str, tuple[float, float]] = {}
    for name, weights in _change_weights(months).items():
        terms = [position[term] for term in weights if term in position]
        if not terms:
            out[name] = (np.nan, np.nan)
            continue
        w = np.array([weights[term] for term in weights if term in position])
        estimate = float(w @ params[terms])
        se = float(np.sqrt(w @ cov[np.ix_(terms, terms)] @ w))
        out[name] = (estimate, se)
    return out


def _interval(estimate: float, se: float) -> tuple[float, float, float]:
    """A log-scale estimate and its 95 % interval as proportional changes."""
    return tuple(float(np.expm1(v)) for v in (estimate, estimate - Z95 * se, estimate + Z95 * se))


def _crossing(step: float, slope_annual: float) -> float:
    """The month from the break in which a step on the log scale is worn away by an annual slope
    change, NaN when the slope does not bring it back."""
    monthly = slope_annual / 12.0
    crossing = -step / monthly if np.isfinite(monthly) and monthly != 0 else np.nan
    return crossing if np.isfinite(crossing) and crossing > 0 else np.nan


def post_period_change(fit: ItsFit, months: int) -> dict[str, float]:
    """The level and slope terms read together over the first ``months`` months from the break.

    The step (``post``) is the change in the first month only. With a slope change after the
    break, the change in month ``k`` (0 for the month of the break) is ``post + k * post_t`` on
    the log scale, so a positive slope change wears the step away. ``mean_*`` is that change
    averaged over months 0 to ``months - 1`` (equal to the change in the middle month),
    ``end_*`` the change in the last of those months, each with a 95 % interval from the fit's
    covariance, as proportional changes. ``months_to_zero`` is the month (from the break) in which
    the fitted change reaches zero, NaN when the slope does not bring it back or the model has no
    slope term.
    """
    changes = log_changes(fit, months)
    mean, end = _interval(*changes["mean"]), _interval(*changes["end"])
    return {
        "mean_change": mean[0],
        "mean_low": mean[1],
        "mean_high": mean[2],
        "end_change": end[0],
        "end_low": end[1],
        "end_high": end[2],
        "months_to_zero": _crossing(changes["step"][0], changes["slope"][0]),
    }


def weighted_changes(fits: list[ItsFit], weights: np.ndarray, months: int) -> dict[str, float]:
    """The step, slope change and post-period changes of ``fits`` averaged with ``weights``.

    Each change is averaged on the log scale. Its standard error is Burnham and Anderson's
    unconditional one, ``sqrt(sum w (se² + (θ - θ̄)²))``, which adds the spread between the fits
    to their own variances, so the interval allows for not knowing which fit is right. Returns
    proportional changes with 95 % intervals, keyed as the columns of ``q8_points_sensitivity``.
    """
    weights = np.asarray(weights, dtype=float)
    if len(fits) != len(weights) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("weighted_changes needs one weight per fit, summing to 1")
    per_fit = [log_changes(fit, months) for fit in fits]
    out: dict[str, float] = {}
    averaged: dict[str, float] = {}
    for name in CHANGE_TERMS:
        estimates = np.array([changes[name][0] for changes in per_fit])
        ses = np.array([changes[name][1] for changes in per_fit])
        if np.isnan(estimates).all():
            averaged[name] = np.nan
            values = (np.nan, np.nan, np.nan)
        else:
            theta = float(weights @ estimates)
            se = float(np.sqrt(weights @ (ses**2 + (estimates - theta) ** 2)))
            averaged[name] = theta
            values = _interval(theta, se)
        out[name] = values
    return {
        "level_change": out["step"][0],
        "level_low": out["step"][1],
        "level_high": out["step"][2],
        "slope_change_annual": out["slope"][0],
        "slope_low": out["slope"][1],
        "slope_high": out["slope"][2],
        "mean_change": out["mean"][0],
        "mean_low": out["mean"][1],
        "mean_high": out["mean"][2],
        "end_change": out["end"][0],
        "end_low": out["end"][1],
        "end_high": out["end"][2],
        "months_to_zero": _crossing(averaged["step"], averaged["slope"]),
    }


# --------------------------------------------------------------------------- pre-trends


@dataclass(frozen=True)
class TrendForm:
    """A form of pre-trend: the basis it builds (``_trend_basis``), how many positions it
    searches and its name in the tables."""

    trend: str
    n_knots: int
    label: str


# Six forms of pre-trend, none with more than two terms beyond a straight line: no change, a curve,
# a change of slope (one or two), a change of level, and a change of level and slope in the same
# month. Other two-term forms, such as two changes of level, are not fitted.
PRETREND_FORMS: dict[str, TrendForm] = {
    "straight": TrendForm("linear", 0, "Straight line"),
    "curve": TrendForm("quadratic", 0, "Curve"),
    "bend": TrendForm("piecewise", 1, "One bend"),
    "two_bends": TrendForm("piecewise", 2, "Two bends"),
    "shift": TrendForm("shift", 1, "Change of level"),
    "shift_bend": TrendForm("shift_bend", 1, "Change of level and bend"),
}
# A bend or change of level must leave this many months of the pre-period on each side, and two
# bends must be at least ``MIN_BEND_GAP`` months apart, so that no change is fitted to a few
# months at an end of the window and two bends do not stand in for one change of level.
EDGE_MONTHS = 18
MIN_BEND_GAP = 12


def pretrend_candidates(
    pre: pd.DataFrame, *, edge_months: int = EDGE_MONTHS, min_gap: int = MIN_BEND_GAP
) -> list[tuple[str, tuple[pd.Timestamp, ...]]]:
    """Every (form, knots) of ``PRETREND_FORMS`` that ``pre``, the months before the break,
    allows: a knot may fall in any month that leaves ``edge_months`` on each side."""
    positions = list(pre.period.iloc[edge_months:-edge_months])
    out: list[tuple[str, tuple[pd.Timestamp, ...]]] = []
    for form, spec in PRETREND_FORMS.items():
        if spec.n_knots == 0:
            out.append((form, ()))
        elif spec.n_knots == 1:
            out.extend((form, (knot,)) for knot in positions)
        else:
            out.extend(
                (form, pair)
                for pair in itertools.combinations(positions, 2)
                if _months_between(*pair) >= min_gap
            )
    return out


def _pretrend_label(form: str, knots: tuple[pd.Timestamp, ...]) -> str:
    label = PRETREND_FORMS[form].label
    if not knots:
        return label
    return f"{label}, " + " and ".join(f"{pd.Timestamp(knot):%B %Y}" for knot in knots)


def _knots(row: pd.Series) -> tuple[pd.Timestamp, ...]:
    return tuple(pd.Timestamp(row[k]) for k in ("knot1", "knot2") if pd.notna(row.get(k)))


def _trend_description(params: dict[str, float], last: float) -> dict[str, float]:
    """The annual change of a fitted pre-trend at the start of the window and in its last month
    (``last`` months later), and its change of level, from its trend coefficients."""
    start = params["t"]
    end = start + sum(v for name, v in params.items() if name.startswith("t_hinge"))
    end += 2.0 * params.get("t2", 0.0) * last / 144.0
    return {
        "slope_before": float(np.expm1(12.0 * start)),
        "slope_after": float(np.expm1(12.0 * end)),
        "level_shift": float(np.expm1(params["t_shift1"])) if "t_shift1" in params else np.nan,
    }


def pretrend_table(pre: pd.DataFrame) -> pd.DataFrame:
    """Every candidate pre-trend fitted to ``pre`` alone, compared on QAIC and weighted.

    Each candidate (``pretrend_candidates``) is a Poisson regression of the months before the
    break on its trend and month-of-year terms, and nothing else. QAIC is the Poisson AIC with
    the log-likelihood divided by one dispersion for every candidate, the Pearson dispersion of
    the best-fitting candidate with most terms (floored at 1), because monthly deaths vary more
    than a Poisson model assumes; as in the long-run joinpoint search, a searched position costs
    one parameter beyond its coefficient. The best position of each form is kept
    (``best_of_form``), and those forms are weighted by ``exp(-ΔQAIC / 2)`` (``weight``; zero for
    every other row). ``slope_before`` and ``slope_after`` are the fitted trend's annual change at
    the start and in the last month of ``pre``; ``level_shift`` is its change of level.
    """
    import statsmodels.api as sm

    y = pre.deaths.to_numpy(dtype=float)
    origin = pre.period.iloc[0]
    t = _months_since(pre.period, origin)
    fixed = np.column_stack([np.ones(len(pre)), _month_dummies(pre.period).to_numpy()])
    records = []
    for form, knots in pretrend_candidates(pre):
        offsets = tuple(float(_months_between(origin, knot)) for knot in knots)
        basis = _trend_basis(t, PRETREND_FORMS[form].trend, offsets)
        design = np.column_stack([fixed[:, :1], *basis.values(), fixed[:, 1:]])
        result = sm.GLM(y, design, family=sm.families.Poisson()).fit()
        coefficients = dict(zip(basis, (float(v) for v in result.params[1 : 1 + len(basis)])))
        records.append(
            {
                "form": form,
                "label": _pretrend_label(form, knots),
                "knot1": knots[0] if knots else pd.NaT,
                "knot2": knots[1] if len(knots) > 1 else pd.NaT,
                "n_coefficients": design.shape[1],
                "n_parameters": design.shape[1] + len(knots),
                "log_likelihood": float(result.llf),
                "deviance": float(result.deviance),
                "pearson_dispersion": float(result.pearson_chi2 / result.df_resid),
                **_trend_description(coefficients, float(t[-1])),
            }
        )
    table = pd.DataFrame.from_records(records)
    largest = table[table.n_coefficients == table.n_coefficients.max()]
    dispersion = max(1.0, float(largest.loc[largest.deviance.idxmin(), "pearson_dispersion"]))
    table["dispersion"] = dispersion
    table["qaic"] = -2 * table.log_likelihood / dispersion + 2 * table.n_parameters
    table["delta_qaic"] = table.qaic - table.qaic.min()
    best = table.groupby("form", sort=False).qaic.idxmin().to_numpy()
    table["best_of_form"] = table.index.isin(best)
    relative = np.exp(-0.5 * table.loc[best, "delta_qaic"])
    table["weight"] = 0.0
    table.loc[best, "weight"] = relative / relative.sum()
    return table


@dataclass
class PreTrendFits:
    """The pre-trend candidates of one window and the segmented fit under each form's best."""

    table: pd.DataFrame  # every candidate (``pretrend_table``)
    chosen: pd.DataFrame  # the best candidate of each form, best first
    fits: list[ItsFit]  # the segmented fit under each row of ``chosen``

    @property
    def weights(self) -> np.ndarray:
        return self.chosen.weight.to_numpy(dtype=float)


def _chosen_fits(
    series: pd.DataFrame, intervention: Intervention, chosen: pd.DataFrame, **kwargs
) -> list[ItsFit]:
    return [
        segmented_fit(
            series,
            intervention,
            variant=str(row.form),
            trend=PRETREND_FORMS[str(row.form)].trend,
            knots=_knots(row),
            **kwargs,
        )
        for _, row in chosen.iterrows()
    ]


def fit_pretrends(
    series: pd.DataFrame,
    intervention: Intervention,
    *,
    start: pd.Timestamp | None = None,
    break_date: pd.Timestamp | None = None,
    **kwargs,
) -> PreTrendFits:
    """Choose and weight the pre-trends on the months before the break, then fit the segmented
    model under the best of each form over the whole window (``kwargs`` go to
    ``segmented_fit``)."""
    start = start or intervention.pre_start
    break_date = break_date or intervention.date
    table = pretrend_table(_pre_period(series, start, break_date))
    chosen = table[table.best_of_form].sort_values("qaic").reset_index(drop=True)
    fits = _chosen_fits(series, intervention, chosen, start=start, break_date=break_date, **kwargs)
    return PreTrendFits(table, chosen, fits)


# The Ljung–Box tests read the residuals at every lag up to two years of months.
LJUNG_BOX_LAGS = 24


def residual_diagnostics(fit: ItsFit, max_lag: int = LJUNG_BOX_LAGS) -> dict[str, float]:
    """Serial correlation in a Poisson fit's Pearson residuals: the lag-one autocorrelation, the
    smallest Ljung–Box p-value over lags 1 to ``max_lag`` and the Durbin–Watson statistic."""
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import acorr_ljungbox

    if fit.family != "poisson":
        raise ValueError("residual_diagnostics reads the Pearson residuals of a Poisson fit")
    residuals = (fit.series.deaths - fit.series.fitted) / np.sqrt(fit.series.fitted)
    residuals = residuals.to_numpy(dtype=float)
    ljung_box = acorr_ljungbox(residuals, lags=max_lag, return_df=True)
    return {
        "residual_lag1": float(sm.tsa.acf(residuals, nlags=1, fft=False)[1]),
        "ljung_box_min_p": float(ljung_box.lb_pvalue.min()),
        "durbin_watson": float(sm.stats.durbin_watson(residuals)),
    }


# --------------------------------------------------------------------- calendar falsification

# The calendar-matched placebo fits use a shorter pre-window than the main fit so that enough
# other Julys qualify: 60 months before the break and the true post-window of 17 months after it.
CALENDAR_PRE_MONTHS = 60
# The pandemic months, first and last both included: no placebo window and no twelve-month
# comparison may hold any of them.
EXCLUDED_WINDOW = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-01"))
# The two ways each July is fitted: the six pre-trends chosen and weighted on that window's own
# earlier months, as the main estimate is, and one straight line.
PLACEBO_DESIGNS = ("weighted", "straight")


def _overlaps_excluded(start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """Whether the months from ``start`` to ``end``, both included, share at least one month with
    ``EXCLUDED_WINDOW``."""
    return start <= EXCLUDED_WINDOW[1] and end >= EXCLUDED_WINDOW[0]


def _window_is_clean(
    start: pd.Timestamp, end: pd.Timestamp, intervention: Intervention, series: pd.DataFrame
) -> bool:
    """A placebo window must lie inside the series, miss the true break and miss the pandemic."""
    if start < series.period.min() or end > series.period.max():
        return False
    if start <= intervention.date <= end:
        return False
    if _overlaps_excluded(start, end):
        return False
    return True


def calendar_placebo_years(
    series: pd.DataFrame, intervention: Intervention, month: int = 7
) -> list[pd.Timestamp]:
    """Every year whose ``month`` can carry a placebo break on a clean, equally shaped window."""
    post = intervention.post_months
    years = range(int(series.period.dt.year.min()), int(series.period.dt.year.max()) + 1)
    out = []
    for year in years:
        date = pd.Timestamp(year=year, month=month, day=1)
        if date == intervention.date:
            continue
        start = date - pd.DateOffset(months=CALENDAR_PRE_MONTHS)
        end = date + pd.DateOffset(months=post - 1)
        if _window_is_clean(start, end, intervention, series):
            out.append(date)
    return out


def _calendar_windows(
    series: pd.DataFrame, intervention: Intervention, month: int
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """(break, start, end) of the true July and of every placebo July, in that order."""
    post = intervention.post_months
    dates = [intervention.date, *calendar_placebo_years(series, intervention, month)]
    return [
        (
            date,
            date - pd.DateOffset(months=CALENDAR_PRE_MONTHS),
            date + pd.DateOffset(months=post - 1),
        )
        for date in dates
    ]


def calendar_pretrends(
    series: pd.DataFrame, intervention: Intervention, month: int = 7
) -> list[tuple[pd.Timestamp, PreTrendFits]]:
    """The pre-trends of each July window (``_calendar_windows``), chosen and weighted on its own
    60 earlier months and fitted over the window (``fit_pretrends``): the input of both the
    placebos and the forecasts, which are fitted once and passed to each."""
    return [
        (date, fit_pretrends(series, intervention, start=start, break_date=date, end=end))
        for date, start, end in _calendar_windows(series, intervention, month)
    ]


def calendar_placebo_fits(
    series: pd.DataFrame,
    intervention: Intervention,
    month: int = 7,
    pretrends: list[tuple[pd.Timestamp, PreTrendFits]] | None = None,
) -> pd.DataFrame:
    """The same segmented model with the break at the same calendar month of other years.

    A break at an arbitrary month answers "is a drop this size unusual for this series?" but not
    the question a sceptic asks of a July intervention: Spanish road deaths usually peak in July
    or August (``peak_month`` in ``seasonal_transitions``), so is the summer 2006 movement
    unusual *for a July*? Each fit here uses a window of the same shape, 60 months before the
    break and 17 after, placed at July of a year the points licence cannot have affected, and the
    true break is refitted on that same shape so the comparison is like for like.

    Each window is fitted in both ``PLACEBO_DESIGNS``: ``weighted`` chooses and weights the six
    pre-trends on that window's 60 earlier months, as the main estimate does (``fit_pretrends``);
    ``straight`` fits one straight line. Each row carries the step and the change averaged over
    the post-period with their 95 % intervals; ``rank`` orders the Julys of a design by the step
    and ``mean_rank`` by the average, smallest (the largest fall) first.
    """
    post = intervention.post_months
    records: list[dict[str, object]] = []
    for date, fits in pretrends or calendar_pretrends(series, intervention, month):
        straight = fits.fits[list(fits.chosen.form).index("straight")]
        for design, values in (
            ("weighted", weighted_changes(fits.fits, fits.weights, post)),
            ("straight", {**_fit_values(straight), **post_period_change(straight, post)}),
        ):
            records.append(
                {
                    "design": design,
                    "break_date": date,
                    "year": int(date.year),
                    "level_change": values["level_change"],
                    "low": values["level_low"],
                    "high": values["level_high"],
                    "mean_change": values["mean_change"],
                    "mean_low": values["mean_low"],
                    "mean_high": values["mean_high"],
                    "is_true": date == intervention.date,
                }
            )
    out = pd.DataFrame.from_records(records)
    out["design"] = pd.Categorical(out.design, categories=PLACEBO_DESIGNS, ordered=True)
    out = out.sort_values(["design", "break_date"]).reset_index(drop=True)
    by_design = out.groupby("design", observed=True)
    out["rank"] = by_design.level_change.rank(method="min").astype(int)
    out["mean_rank"] = by_design.mean_change.rank(method="min").astype(int)
    out["n_fits"] = by_design.year.transform("size").astype(int)
    out["design"] = out.design.astype(str)
    return out


def placebo_calibration(
    calendar: pd.DataFrame,
    alpha: float = 0.05,
    value: str = "level_change",
    low: str = "low",
    high: str = "high",
) -> pd.DataFrame:
    """How well the model's own intervals hold up at the July placebos, and an interval that
    uses the placebos instead, for one estimate (``value``, with its interval ``low``-``high``).

    No change is known to have been introduced at a placebo July. If nothing changed there, a
    model whose 95 % intervals were right would exclude zero at about one placebo in twenty;
    ``n_excluding_zero`` counts how often the interval does. ``placebo_sd`` is the standard
    deviation of the placebo estimates on the log scale: how much the estimate moves from July to
    July, which includes the error of projecting a trend that is not the true one and any real
    change at those Julys. ``se_ratio`` compares it with the median standard error the model
    reports for those same fits. The calibrated interval for the true July is its estimate plus
    or minus the Student t quantile (``n_placebos - 1`` degrees of freedom) times
    ``placebo_sd``; it is computed for the calendar-matched fit, which has the same window shape
    as the placebos, and for no other specification. Neighbouring placebo windows share most of
    their months, so the placebo estimates are not independent and ``placebo_sd`` is only a rough
    measure of that movement.
    """
    from scipy import stats

    z = float(stats.norm.ppf(1 - alpha / 2))
    placebos = calendar[~calendar.is_true.astype(bool)]
    true = calendar[calendar.is_true.astype(bool)].iloc[0]
    estimates = np.log1p(placebos[value].to_numpy(dtype=float))
    nominal_se = (
        np.log1p(placebos[high].to_numpy(dtype=float))
        - np.log1p(placebos[low].to_numpy(dtype=float))
    ) / (2 * z)
    excluding = int(((placebos[low] > 0) | (placebos[high] < 0)).sum())
    spread = float(np.std(estimates, ddof=1))
    quantile = float(stats.t.ppf(1 - alpha / 2, len(estimates) - 1))
    estimate = float(np.log1p(true[value]))
    return pd.DataFrame(
        [
            {
                "year": int(true.year),
                "estimate": float(true[value]),
                "nominal_low": float(true[low]),
                "nominal_high": float(true[high]),
                "n_placebos": len(placebos),
                "n_excluding_zero": excluding,
                "expected_excluding_zero": alpha * len(placebos),
                "placebo_sd": spread,
                "median_nominal_se": float(np.median(nominal_se)),
                "se_ratio": spread / float(np.median(nominal_se)),
                "t_quantile": quantile,
                "calibrated_low": float(np.expm1(estimate - quantile * spread)),
                "calibrated_high": float(np.expm1(estimate + quantile * spread)),
            }
        ]
    )


# The estimates the placebos calibrate: the step and the change averaged over the post-period.
CALIBRATED = {
    "step": ("level_change", "low", "high"),
    "mean": ("mean_change", "mean_low", "mean_high"),
}


def calendar_calibration(calendar: pd.DataFrame) -> pd.DataFrame:
    """``placebo_calibration`` for each design of ``calendar`` and each of ``CALIBRATED``."""
    rows = []
    for design in PLACEBO_DESIGNS:
        fits = calendar[calendar.design == design]
        for measure, (value, low, high) in CALIBRATED.items():
            row = placebo_calibration(fits, value=value, low=low, high=high)
            rows.append(row.assign(design=design, measure=measure))
    out = pd.concat(rows, ignore_index=True)
    return out[["design", "measure", *[c for c in out.columns if c not in ("design", "measure")]]]


def seasonal_transitions(series: pd.DataFrame) -> pd.DataFrame:
    """Year-by-year change across July in monthly deaths, with no model between them.

    For every year the frame carries the log ratio of the twelve months from July to the twelve
    months before July. It has the same number of each
    calendar month on both sides, so seasonality cancels exactly and what is left is the level
    change across that July. A year whose twenty-four months, from July of the year before to
    June of the year after, share a month with the pandemic (``EXCLUDED_WINDOW``) is marked
    ``excluded``. ``rank`` orders the other years by that statistic, smallest first, and
    ``n_ranked`` counts them. ``peak_month`` is the calendar month with most deaths in the year
    (the first, on a tie).
    """
    values = series.set_index("period").deaths
    records: list[dict[str, object]] = []
    for year in sorted(series.period.dt.year.unique()):
        row: dict[str, object] = {"year": int(year)}

        def month(y: int, m: int) -> float:
            return float(values.get(pd.Timestamp(year=y, month=m, day=1), np.nan))

        months = [month(year, m) for m in range(1, 13)]
        row["peak_month"] = int(np.nanargmax(months)) + 1 if not np.isnan(months).all() else np.nan

        after = [month(year, m) for m in range(7, 13)] + [month(year + 1, m) for m in range(1, 7)]
        before = [month(year - 1, m) for m in range(7, 13)] + [month(year, m) for m in range(1, 7)]
        if any(np.isnan(after)) or any(np.isnan(before)):
            row["twelve_month_ratio"] = np.nan
        else:
            row["twelve_month_ratio"] = float(np.log(np.sum(after) / np.sum(before)))
        records.append(row)
    out = pd.DataFrame.from_records(records)
    out["excluded"] = [
        _overlaps_excluded(
            pd.Timestamp(year=int(year) - 1, month=7, day=1),
            pd.Timestamp(year=int(year) + 1, month=6, day=1),
        )
        for year in out.year
    ]
    ranked = out[out.twelve_month_ratio.notna() & ~out.excluded]
    out["rank"] = np.nan
    out.loc[ranked.index, "rank"] = ranked.twelve_month_ratio.rank(method="min")
    out["n_ranked"] = len(ranked)
    return out


def _pre_forecast(pre: pd.DataFrame, ahead: pd.DataFrame, form: str, knots) -> np.ndarray:
    """Deaths in the months of ``ahead`` predicted by one pre-trend fitted to ``pre`` alone."""
    import statsmodels.api as sm

    origin = pre.period.iloc[0]
    offsets = tuple(float(_months_between(origin, knot)) for knot in knots)
    trend = PRETREND_FORMS[form].trend

    def design(frame: pd.DataFrame) -> np.ndarray:
        basis = _trend_basis(_months_since(frame.period, origin), trend, offsets)
        return np.column_stack(
            [np.ones(len(frame)), *basis.values(), _month_dummies(frame.period).to_numpy()]
        )

    fit = sm.GLM(pre.deaths.to_numpy(dtype=float), design(pre), family=sm.families.Poisson()).fit()
    return np.exp(design(ahead) @ np.asarray(fit.params))


def forecast_validation(
    series: pd.DataFrame,
    intervention: Intervention,
    month: int = 7,
    pretrends: list[tuple[pd.Timestamp, PreTrendFits]] | None = None,
) -> pd.DataFrame:
    """How far the months after each July fall below a model fitted only on the months before it.

    For each break date the model (a pre-trend and month-of-year terms, no intervention term at
    all) is fitted on the 60 months before it and used to predict the 17 months after it, in each
    of ``PLACEBO_DESIGNS``: ``straight`` with one straight line, ``weighted`` with the best of
    each pre-trend form chosen on those 60 months, the forms' predictions averaged month by month
    on the log scale with their weights. The statistic is the log ratio of observed to predicted
    deaths over the forecast window, the proportional shortfall the page describes; ``rank``
    orders the Julys of a design by it, largest shortfall first. Running the same exercise at
    July of other years turns the true year's forecast error into a rank inside an empirical
    distribution, rather than a number with nothing to compare it to.
    """
    records: list[dict[str, object]] = []
    windows = {
        date: (start, end) for date, start, end in _calendar_windows(series, intervention, month)
    }
    for date, fits in pretrends or calendar_pretrends(series, intervention, month):
        start, end = windows[date]
        pre = _pre_period(series, start, date)
        ahead = window(series, date, end)
        chosen = fits.chosen
        predictions = {
            str(row.form): _pre_forecast(pre, ahead, str(row.form), _knots(row))
            for _, row in chosen.iterrows()
        }
        weights = dict(zip(chosen.form, chosen.weight))
        weighted = np.exp(sum(weights[form] * np.log(p) for form, p in predictions.items()))
        observed = float(ahead.deaths.sum())
        for design, predicted in (("weighted", weighted), ("straight", predictions["straight"])):
            total = float(np.sum(predicted))
            records.append(
                {
                    "design": design,
                    "break_date": date,
                    "year": int(date.year),
                    "observed": observed,
                    "predicted": total,
                    "log_ratio": float(np.log(observed / total)),
                    "is_true": date == intervention.date,
                }
            )
    out = pd.DataFrame.from_records(records)
    out["design"] = pd.Categorical(out.design, categories=PLACEBO_DESIGNS, ordered=True)
    out = out.sort_values(["design", "break_date"]).reset_index(drop=True)
    by_design = out.groupby("design", observed=True)
    out["rank"] = by_design.log_ratio.rank(method="min").astype(int)
    out["n_fits"] = by_design.year.transform("size").astype(int)
    out["design"] = out.design.astype(str)
    return out


# --------------------------------------------------------------------------- Q8 tables


def _fit_values(fit: ItsFit) -> dict[str, float]:
    return {
        "level_change": fit.level_change,
        "level_low": fit.level_low,
        "level_high": fit.level_high,
        "slope_change_annual": fit.slope_change,
        "slope_low": fit.slope_low,
        "slope_high": fit.slope_high,
    }


def _window_text(start: pd.Timestamp, end: pd.Timestamp) -> str:
    return f"{start:%b %Y} to {end:%b %Y}"


def _pretrend_rows(pretrends: PreTrendFits, window_text: str, months: int) -> pd.DataFrame:
    """One row per chosen pre-trend and a last row, ``weighted``, for their weighted average.

    A pre-trend's row carries its fit to the months before the break (QAIC behind the best,
    weight, and the trend's annual change at the start and end of those months and its change
    of level, from ``pretrend_table``), its segmented fit over the window, and the serial
    correlation of that fit's residuals."""
    rows = []
    for (_, choice), fit in zip(pretrends.chosen.iterrows(), pretrends.fits):
        rows.append(
            {
                "form": choice.form,
                "label": choice.label,
                "knot1": choice.knot1,
                "knot2": choice.knot2,
                "delta_qaic": choice.delta_qaic,
                "weight": choice.weight,
                "slope_before": choice.slope_before,
                "slope_after": choice.slope_after,
                "level_shift": choice.level_shift,
                "window": window_text,
                "n_months": fit.n,
                "post_months": months,
                **_fit_values(fit),
                **post_period_change(fit, months),
                "dispersion": fit.dispersion,
                **residual_diagnostics(fit),
            }
        )
    rows.append(
        {
            "form": "weighted",
            "label": "Weighted by fit",
            "weight": float(pretrends.weights.sum()),
            "window": window_text,
            "n_months": pretrends.fits[0].n,
            "post_months": months,
            **weighted_changes(pretrends.fits, pretrends.weights, months),
        }
    )
    return pd.DataFrame(rows)


def _every_position_weights(table: pd.DataFrame) -> np.ndarray:
    """Weights over every candidate rather than the best of each form: ``exp(-ΔQAIC / 2)`` with
    each form given the same prior weight, shared equally among its positions."""
    prior = 1.0 / table.groupby("form", sort=False).form.transform("size").to_numpy(dtype=float)
    relative = prior * np.exp(-0.5 * table.delta_qaic.to_numpy(dtype=float))
    return relative / relative.sum()


def _weighted_post2(fits: list[ItsFit], weights: np.ndarray) -> float:
    """The weighted change at the second break, as a proportional change."""
    terms = [fit.coefficients.set_index("term").estimate["post2"] for fit in fits]
    return float(np.expm1(np.asarray(weights) @ np.asarray(terms, dtype=float)))


def points_licence_fits() -> dict[str, pd.DataFrame]:
    """Main fits, falsification tests and sensitivity tables for the 2006 points licence.

    The main estimate is the segmented model (month-of-year terms, a pre-trend, and a level and
    slope change at the break) under each of the six forms of pre-trend, each form's knot or knots
    chosen by QAIC on the pre-intervention months alone, and the forms' estimates weighted by
    QAIC (``fit_pretrends``, ``weighted_changes``). No single pre-trend is preferred: the forms
    that fit the earlier months about as well disagree on whether the step lasted. Every
    specification carries its change averaged over the post-period and in its last month
    (``post_period_change``), which the step alone does not show. The sensitivity table refits
    the same weighted estimate under other specifications; ``window_start_fits`` moves the
    window's start.
    """
    it = INTERVENTIONS["points_licence"]
    series = monthly_series()
    months = it.post_months
    main_window = _window_text(it.pre_start, it.post_end)
    pretrends = fit_pretrends(series, it)
    weights = pretrends.weights
    pretrend_rows = _pretrend_rows(pretrends, main_window, months)

    every_fits = _chosen_fits(series, it, pretrends.table)
    long_fits = _chosen_fits(
        series, it, pretrends.chosen, end=it.long_post_end, second_break=it.second_break
    )
    variants: list[tuple[str, str, str, list[ItsFit], np.ndarray, pd.Timestamp]] = [
        (
            "main",
            "Weighted over the six pre-trends",
            "poisson",
            pretrends.fits,
            weights,
            it.post_end,
        ),
        (
            "every_position",
            "Weighted over every position of every pre-trend",
            "poisson",
            every_fits,
            _every_position_weights(pretrends.table),
            it.post_end,
        ),
        (
            "no_slope",
            "Level change only, no slope term",
            "poisson",
            _chosen_fits(series, it, pretrends.chosen, slope=False),
            weights,
            it.post_end,
        ),
        (
            "negative_binomial",
            "Negative binomial",
            "negative_binomial",
            _chosen_fits(series, it, pretrends.chosen, family="negative_binomial"),
            weights,
            it.post_end,
        ),
        (
            "long",
            "Post-period to December 2009 with a second break in December 2007",
            "poisson",
            long_fits,
            weights,
            it.long_post_end,  # type: ignore[list-item]
        ),
    ]
    sensitivity = pd.DataFrame(
        [
            {
                "label": label,
                "variant": variant,
                "family": family,
                "window": _window_text(it.pre_start, end),
                "n_months": fits[0].n,
                "post_months": months,
                **weighted_changes(fits, variant_weights, months),
            }
            for variant, label, family, fits, variant_weights, end in variants
        ]
    )
    sensitivity["second_break_change"] = np.nan
    sensitivity.loc[sensitivity.variant == "long", "second_break_change"] = _weighted_post2(
        long_fits, weights
    )

    series_out = pretrends.fits[0].series[["period", "deaths", "post"]].copy()
    log_fitted = np.zeros(len(series_out))
    log_counterfactual = np.zeros(len(series_out))
    for weight, fit in zip(weights, pretrends.fits):
        series_out[f"fitted_{fit.variant}"] = fit.series.fitted.to_numpy()
        series_out[f"counterfactual_{fit.variant}"] = fit.series.counterfactual.to_numpy()
        log_fitted += weight * np.log(fit.series.fitted.to_numpy())
        log_counterfactual += weight * np.log(fit.series.counterfactual.to_numpy())
    series_out["fitted_weighted"] = np.exp(log_fitted)
    series_out["counterfactual_weighted"] = np.exp(log_counterfactual)

    coefficients = pd.concat(
        [
            fit.coefficients.assign(
                form=fit.variant, label=fit.coefficients.term.map(SEGMENTED_TERMS)
            )
            for fit in pretrends.fits
        ],
        ignore_index=True,
    )
    coefficients["label"] = coefficients.label.fillna(coefficients.term)
    coefficients = coefficients[["form", "term", "estimate", "se", "low", "high", "label"]]

    # The published candidates: the best of each form and the ten best overall, best first.
    table = pretrends.table
    shown = table[table.best_of_form | (table.qaic.rank(method="first") <= 10)]
    trend_choice = shown.sort_values("qaic").reset_index(drop=True)[
        [
            "form",
            "label",
            "knot1",
            "knot2",
            "n_parameters",
            "deviance",
            "dispersion",
            "qaic",
            "delta_qaic",
            "best_of_form",
            "weight",
            "slope_before",
            "slope_after",
            "level_shift",
        ]
    ]
    july = calendar_pretrends(series, it)
    calendar = calendar_placebo_fits(series, it, pretrends=july)
    return {
        "q8_points_fit": coefficients,
        "q8_points_series": series_out,
        "q8_points_pretrends": pretrend_rows,
        "q8_points_sensitivity": sensitivity,
        "q8_points_trend_choice": trend_choice,
        "q8_points_calendar_placebo": calendar,
        "q8_points_calibration": calendar_calibration(calendar),
        "q8_points_transitions": seasonal_transitions(series),
        "q8_points_forecast": forecast_validation(series, it, pretrends=july),
    }


# The two pre-trends Figure 1 projects: one under which the fall wears off, one under which it
# lasts.
PROJECTED_PRETRENDS = ("bend", "shift")


def projection_names(pretrends: pd.DataFrame) -> dict[str, str]:
    """The names of the two projections Figure 1 draws (``PROJECTED_PRETRENDS``), shared by its
    legend and the page: each says which pre-trend it comes from and where that trend changes.
    ``pretrends`` is ``q8_points_pretrends``."""
    rows = pretrends.set_index("form")
    bend, shift = (rows.loc[form] for form in PROJECTED_PRETRENDS)
    if not float(shift.level_shift) < 0:
        raise ValueError("the change of level before the licence is no longer a drop")
    return {
        "bend": f"Projection from a bend in {pd.Timestamp(bend.knot1):%B %Y}",
        "shift": f"Projection from a drop in level in {pd.Timestamp(shift.knot1):%B %Y}",
    }


def leaves_room_for_every_form(pre_months: int) -> bool:
    """Whether ``pre_months`` months before the break can hold every form of pre-trend: two
    bends ``MIN_BEND_GAP`` months apart, each leaving ``EDGE_MONTHS`` on either side
    (``pretrend_candidates``)."""
    return pre_months - 2 * EDGE_MONTHS - 1 >= MIN_BEND_GAP


# The Januaries the fitting window may open in: every one from 1993, the first of the series, to
# 2002, the last whose months before the change leave room for every form of pre-trend.
WINDOW_STARTS = tuple(range(1993, 2003))


def window_start_fits(starts: tuple[int, ...] = WINDOW_STARTS) -> pd.DataFrame:
    """The weighted estimate with the fitting window opened in January of each of ``starts``.

    The window's start is a judgement: a longer window holds more of the earlier trend but asks
    more of a pre-trend with at most two changes. ``WINDOW_STARTS`` takes every January from the
    first of the series to the last that leaves room for every form of pre-trend
    (``leaves_room_for_every_form``), with none left out. Each start repeats the whole
    procedure, the pre-trends chosen and weighted on its own months before the break.
    ``best_form`` and ``best_label`` name the best-fitting pre-trend, and ``best_knot1`` and
    ``best_knot2`` the months in which it changes.
    """
    it = INTERVENTIONS["points_licence"]
    series = monthly_series()
    months = it.post_months
    rows = []
    for year in starts:
        start = pd.Timestamp(year=year, month=1, day=1)
        pretrends = fit_pretrends(series, it, start=start)
        best = pretrends.chosen.iloc[0]
        rows.append(
            {
                "start_year": int(year),
                "window": _window_text(start, it.post_end),
                "n_months": pretrends.fits[0].n,
                "post_months": months,
                "best_form": best.form,
                "best_label": best.label,
                "best_knot1": best.knot1,
                "best_knot2": best.knot2,
                **weighted_changes(pretrends.fits, pretrends.weights, months),
            }
        )
    return pd.DataFrame(rows)
