"""Crash-severity logistic models: fitting, tidy odds ratios and diagnostics.

The design is main effects only, built by hand from the ordered categoricals of
:mod:`dgt_stats.features` (reference level dropped), fitted by iteratively reweighted least squares
with cluster-robust covariance by province. Zone and road type describe one location between them,
and the locations are read from the same model refitted with the two as one factor
(:func:`fit_locations`), so that each rests on its own crashes. The fits live behind
``scripts/model.py`` (about four to five minutes in CI), which writes the result tables the site
reads.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from dgt_stats import features
from dgt_stats.paths import MICRODATA_YEARS

log = logging.getLogger(__name__)

# The first year DGT's records for the Catalan provinces code the junction flag the wrong way
# round (data.html's coding breaks; ``scripts/model.py`` stops if the records' own first inverted
# year is another). ``period_refits`` fits the years before it and from it apart, and
# ``junction_sensitivity`` refits the years from it, to check the corrected flag.
JUNCTION_RECODING_YEAR = 2023
# The holdout scores every year from that break and is fitted on the years before it, so that the
# model scored never sees a flag the analysis reads the other way round and the whole period with
# the inverted flag is held out. The split stays at the break as years are added: a new year joins
# the years scored, and the years fitted do not change.
HOLDOUT_YEARS = tuple(year for year in MICRODATA_YEARS if year >= JUNCTION_RECODING_YEAR)
# The terms ``period_refits`` reports: every term but the year's when None.
PERIOD_TERMS: tuple[tuple[str, str], ...] | None = None
# The year the named crash profiles are predicted in: the latest.
PROFILE_YEAR = str(MICRODATA_YEARS[-1])
# A level whose crashes with the outcome come from fewer provinces than this gets no interval. The
# standard errors are clustered by province: they measure how far a level's crashes stray from the
# fit in one province and another, so they need many provinces with such crashes. With one or two
# the fit follows those provinces and the clustered variance misses most of the uncertainty. In
# the regressions for a death and for a death or a hospitalisation, and in the two with zone and
# road type as one factor, leaving one province out (by one Newton step from the fit) moves 14 of
# the 43 levels under this number beyond their own 95% interval, takes eight away with it and
# leaves four that can no longer be told apart from other levels; it moves none of the 171 at or
# over it further than two thirds of the way to an end of theirs. The severity page states the same
# rule under its Table 1.
MIN_EVENT_PROVINCES = 20
# A level gets no interval either when its standard error rests on fewer effective degrees of
# freedom than this. The rule above counts provinces and does not see a level whose crashes nearly
# all lie in two or three of them. The effective degrees of freedom (Bell and McCaffrey's,
# :func:`_effective`) do: one fewer than the provinces when each weighs the same, and fewer the more
# a few of them carry. With so few the clustered standard error is itself hardly measured, and an
# interval from the normal distribution is far too narrow.
MIN_EFFECTIVE_DF = 5
# A fit that no longer has a finite estimate stops the run (:func:`_check_fit`,
# :func:`_refuse_thin_reference`). Across every fit of ``scripts/model.py`` the log odds ratio
# furthest from 0 is 2.4; the smallest reciprocal condition number of the scaled information matrix
# is 5e-5, with a term for each province; and no reference cell holds fewer than 471 crashes with
# the outcome. In trial fits where two levels part the outcomes between them the first runs to
# between 8.3 and 25 and the second falls to between 2e-9 and 2e-7. The first alone would miss some
# of them: where deaths are rare and the two levels are a crash or a few apart, the odds ratios
# stop short of its limit, and the condition number gives the fit away.
MAX_LOG_ODDS = 10.0
MIN_RCOND = 1e-6
MIN_REFERENCE_CRASHES = 10

# Named crash profiles for the predicted-probability table. Each gives every circumstance its name
# does, those at the reference level too, so that the crashes with them can be counted; every other
# predictor sits at its reference.
PROFILES: dict[str, dict[str, str]] = {
    "Urban street, side or front-side collision, daylight, two vehicles": {
        "zone": "street",
        "road": "urban street",
        "crash_type": "side or front-side collision",
        "lighting": "daylight",
        "vehicles": "2 vehicles",
    },
    "Urban street, pedestrian struck, dark with lighting, one vehicle": {
        "zone": "street",
        "road": "urban street",
        "crash_type": "pedestrian struck",
        "lighting": "dark, street lighting",
        "vehicles": "1 vehicle",
    },
    "Conventional road, head-on collision, daylight, two vehicles": {
        "zone": "interurban road",
        "road": "conventional",
        "crash_type": "head-on collision",
        "lighting": "daylight",
        "vehicles": "2 vehicles",
    },
    "Conventional road, run-off in a curve, dark without lighting, one vehicle, 00:00–06:59": {
        "zone": "interurban road",
        "road": "conventional",
        "crash_type": "run-off or overturn",
        "alignment": "curve",
        "lighting": "dark, no lighting",
        "vehicles": "1 vehicle",
        "hour_band": "00-06",
    },
    "Motorway, rear-end collision, daylight, two vehicles": {
        "zone": "interurban road",
        "road": "motorway",
        "crash_type": "rear-end or chain collision",
        "lighting": "daylight",
        "vehicles": "2 vehicles",
    },
    "Autovía, run-off, dark without lighting, one vehicle, weekend, 00:00–06:59": {
        "zone": "interurban road",
        "road": "autovía",
        "crash_type": "run-off or overturn",
        "lighting": "dark, no lighting",
        "vehicles": "1 vehicle",
        "weekend": "weekend",
        "hour_band": "00-06",
    },
}


@dataclass
class Fit:
    outcome: str
    predictors: tuple[str, ...]
    columns: list[str]  # design columns after the intercept, "predictor=level"
    params: pd.Series
    cov: pd.DataFrame  # empty in the rows and columns of ``without_interval``
    n: int
    events: int
    separated: list[str]  # levels with no events (or only events) in this fit, left out
    # levels that repeat other columns of this design exactly (a rank-deficient subset), left out
    aliased: list[str] = dataclasses.field(default_factory=list)
    # every level but the references with a crash in this fit, those left out included, in the
    # model's order: "predictor=level"
    levels: list[str] = dataclasses.field(default_factory=list)
    # the columns whose crashes with the outcome come from fewer than ``MIN_EVENT_PROVINCES``
    # clusters, or whose variance rests on fewer than ``MIN_EFFECTIVE_DF`` effective degrees of
    # freedom: estimated, with no variance to give an interval
    without_interval: list[str] = dataclasses.field(default_factory=list)
    # The parts of a clustered covariance, kept so that two fits on disjoint crashes in the same
    # clusters can be set against each other (:func:`cross_covariance`) and so that a combination
    # of terms has its effective degrees of freedom (:func:`_effective`): the model-based
    # covariance (the sandwich's bread), each cluster's summed score contributions and its part of
    # the information matrix, and the small-sample factor. Empty for a fit without clusters.
    bread: pd.DataFrame | None = None
    cluster_scores: pd.DataFrame | None = None
    cluster_information: np.ndarray | None = None
    small_sample: float = 1.0
    # Each column's effective degrees of freedom (``df``) and bias-reduced standard error
    # (``cr2_se``), for every column estimated, those of ``without_interval`` included.
    effective: pd.DataFrame | None = None


def design_matrix(frame: pd.DataFrame, predictors: tuple[str, ...]) -> pd.DataFrame:
    """Intercept plus one 0/1 column per non-reference level, named ``predictor=level``.

    Levels with no crash in ``frame`` (a subset of years, say) get no column, so the design
    never carries an all-zero column into the fit.
    """
    blocks = [pd.Series(1.0, index=frame.index, name="intercept")]
    for name in predictors:
        column = frame[name]
        for level in column.cat.categories[1:]:
            indicator = (column == level).astype(float)
            if indicator.any():
                blocks.append(indicator.rename(f"{name}={level}"))
    return pd.concat(blocks, axis=1)


def _log_likelihood(design: np.ndarray, y: np.ndarray, coefficients: np.ndarray) -> float:
    eta = np.clip(design @ coefficients, -30, 30)
    return float(np.sum(y * eta - np.log1p(np.exp(eta))))


def _irls(
    design: np.ndarray, y: np.ndarray, max_iter: int = 25, tol: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logistic regression by iteratively reweighted least squares, written to keep memory low.

    Returns the coefficients, the fitted probabilities and the inverse information matrix
    (the model-based covariance, the "bread" of the sandwich). Raises when the iterations do not
    converge, rather than returning a drifting estimate.
    """
    n, k = design.shape
    beta = np.zeros(k)
    beta[0] = np.log(y.mean() / (1 - y.mean()))

    probability = np.empty(n)
    converged = False
    current = _log_likelihood(design, y, beta)
    for _ in range(max_iter):
        linear = design @ beta
        np.clip(linear, -30, 30, out=linear)
        probability = 1 / (1 + np.exp(-linear))
        weights = probability * (1 - probability)
        information = design.T @ (design * weights[:, None])
        gradient = design.T @ (y - probability)
        step = np.linalg.solve(information, gradient)
        # A full Newton step can overshoot on a level with a handful of events; halve it until
        # the likelihood improves, which leaves the converged estimate unchanged. The step that is
        # applied is the one whose likelihood was evaluated, and a step that lowers the likelihood
        # by more than rounding is never taken.
        accepted: tuple[float, float] | None = None
        scale = 1.0
        for _halving in range(12):
            candidate = _log_likelihood(design, y, beta + scale * step)
            if candidate >= current:
                accepted = (scale, candidate)
                break
            scale /= 2
        if accepted is None:
            # At the maximum the last step gains less than the sum's rounding error, and whether
            # the likelihood then seems to rise or to fall depends on the processor. The gain the
            # step promises (half the gradient times the step) tells that from a real failure.
            if 0 <= gradient @ step / 2 < 1e-9 * max(1.0, abs(current)):
                beta = beta + step
                converged = True
                break
            raise RuntimeError("IRLS line search failed to improve the likelihood")
        scale, candidate = accepted
        beta = beta + scale * step
        improvement = candidate - current
        current = candidate
        # Converged when the coefficients stop moving, judged on the undamped Newton step so that
        # a small damping factor cannot pass for a small estimate, or when the likelihood has
        # stopped rising.
        if np.max(np.abs(step)) < tol or abs(improvement) < 1e-9 * max(1.0, abs(current)):
            converged = True
            break
    if not converged:
        raise RuntimeError(f"IRLS did not converge in {max_iter} iterations")
    linear = np.clip(design @ beta, -30, 30)
    probability = 1 / (1 + np.exp(-linear))
    weights = probability * (1 - probability)
    information = design.T @ (design * weights[:, None])
    return beta, probability, np.linalg.inv(information)


def _dependent_columns(matrix: np.ndarray, names: list[str], tol: float = 1e-9) -> list[str]:
    """Columns that are an exact linear combination of the columns before them.

    Two levels can coincide inside a single year (in 2023 "lighting not specified" and "surface
    not specified" are the same 31 crashes) and the information matrix is then singular, so the
    iterations drift instead of converging. The later column of such a pair is dropped and reported
    like a separated level. The test is an incremental Cholesky of the Gram matrix: a column is
    dependent when the variance left after projecting it on the kept columns is a negligible share
    of its own.
    """
    gram = matrix.T @ matrix
    kept: list[int] = []
    factor = np.zeros((0, 0))
    dependent: list[str] = []
    for index, name in enumerate(names):
        projected = (
            np.linalg.solve(factor, gram[np.ix_(kept, [index])]).ravel() if kept else np.zeros(0)
        )
        residual = float(gram[index, index] - projected @ projected)
        if residual <= tol * float(gram[index, index]):
            dependent.append(name)
            continue
        extended = np.zeros((len(kept) + 1, len(kept) + 1))
        extended[:-1, :-1] = factor
        extended[-1, :-1] = projected
        extended[-1, -1] = np.sqrt(residual)
        factor = extended
        kept.append(index)
    return dependent


def _cluster_scores(design: np.ndarray, residual: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Each cluster's summed score contributions (one row per cluster code in ``groups``)."""
    scores = np.zeros((int(groups.max()) + 1, design.shape[1]))
    np.add.at(scores, groups, design * residual[:, None])
    return scores


def _small_sample(n: int, k: int, n_groups: int) -> float:
    """The usual small-sample factor of a cluster-robust (sandwich) covariance."""
    return (n_groups / (n_groups - 1)) * ((n - 1) / (n - k))


def _cluster_information(design: np.ndarray, weights: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Each cluster's part of the information matrix, ``X_g' W_g X_g``, one matrix per cluster code
    in ``groups``; they add up to the fit's."""
    sizes = np.bincount(groups)
    out = np.empty((len(sizes), design.shape[1], design.shape[1]))
    order = np.argsort(groups, kind="stable")
    for cluster, rows in enumerate(np.split(order, np.cumsum(sizes)[:-1])):
        part = design[rows]
        out[cluster] = part.T @ (part * weights[rows, None])
    return out


def _effective(
    bread: np.ndarray, information: np.ndarray, scores: np.ndarray, contrasts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The effective degrees of freedom of the clustered variance of each combination of the
    coefficients (a column of ``contrasts``), and its bias-reduced standard error.

    A clustered variance is a sum of one square per cluster. Where a few clusters hold most of
    what the data say of a term it rests on those few squares, and is too small besides, because
    the fit follows the same clusters. The bias-reduced estimator (CR2) scales each cluster's
    scores up by what the fit has taken from them, and Bell and McCaffrey's degrees of freedom
    are those of the multiple of a chi-squared variable that has its mean and variance when the
    crashes are independent: one fewer than the clusters when each weighs the same. Both need
    only each cluster's part of the information matrix (``information``) and of the scores. With
    ``L L'`` the model-based covariance and ``T_g = L' S_g L`` a cluster's share of the
    information, the weight of a combination ``c`` in cluster ``g`` is
    ``b_g = (I - T_g)^(-1/2) L'c``, the variance is the sum of ``(b_g' L' s_g)²``, and the degrees
    of freedom are ``tr(P)² / tr(P²)`` with ``P_gh = [g = h] b_g'T_g b_g - (T_g b_g)'(T_h b_h)``. A
    direction that one cluster alone determines (a share of 1) tells nothing of how clusters
    differ and drops out."""
    root = np.linalg.cholesky(bread)
    spread = root.T @ contrasts
    pulls = np.empty((len(information), *spread.shape))
    own = np.empty((len(information), spread.shape[1]))
    variance = np.zeros(spread.shape[1])
    for cluster, (part, score) in enumerate(zip(information, scores)):
        shares, axes = np.linalg.eigh(root.T @ part @ root)
        left = 1 - shares
        scale = np.zeros_like(left)
        np.divide(1.0, np.sqrt(np.abs(left)), out=scale, where=left > 1e-8)
        weights = axes @ (scale[:, None] * (axes.T @ spread))
        pulls[cluster] = axes @ (shares[:, None] * (axes.T @ weights))
        own[cluster] = np.sum(weights * pulls[cluster], axis=0)
        variance += (score @ root @ weights) ** 2
    degrees = np.empty(spread.shape[1])
    for column in range(spread.shape[1]):
        products = np.diag(own[:, column]) - pulls[:, :, column] @ pulls[:, :, column].T
        total = float(np.sum(products**2))
        degrees[column] = np.trace(products) ** 2 / total if total > 0 else np.nan
    return degrees, np.sqrt(variance)


def _width_ratio(df: float, cr2_se: float, se: float) -> float:
    """How many times as wide as the published 95% interval, from the clustered standard error
    ``se`` and the normal distribution, the one from the bias-reduced standard error and Student's
    t on ``df`` degrees of freedom is; empty where there is no published interval."""
    from scipy import stats

    if not se > 0:
        return np.nan
    return float(stats.t.ppf(0.975, df) * cr2_se / (stats.norm.ppf(0.975) * se))


def _combination(fit: Fit, weights: pd.Series) -> tuple[float, float, float, float]:
    """A combination of the fit's coefficients (``weights``, by design column): its estimate, its
    clustered standard error, and that error's effective degrees of freedom and bias-reduced twin
    (:func:`_effective`). The standard error is empty where the fit gives one of the terms none, or
    where it rests on fewer than ``MIN_EFFECTIVE_DF``. No term at all is the reference: 0, known."""
    columns = list(weights.index)
    if not columns:
        return 0.0, 0.0, np.nan, np.nan
    estimate = float(weights @ fit.params[columns])
    se = float(np.sqrt(weights @ fit.cov.loc[columns, columns] @ weights))
    if fit.cluster_information is None:
        return estimate, se, np.nan, np.nan
    assert fit.bread is not None and fit.cluster_scores is not None
    contrast = weights.reindex(fit.bread.index, fill_value=0.0).to_numpy()
    degrees, reduced = _effective(
        fit.bread.to_numpy(),
        fit.cluster_information,
        fit.cluster_scores.to_numpy(),
        contrast[:, None],
    )
    df = float(degrees[0])
    return estimate, se if df >= MIN_EFFECTIVE_DF else np.nan, df, float(reduced[0])


def _in_words(column: str) -> str:
    """A design column as a message names it: "crash_type=fall" as "crash_type 'fall'"."""
    predictor, _, level = column.partition("=")
    return f"{predictor} {level!r}" if level else predictor


def _check_fit(where: str, columns: list[str], beta: np.ndarray, bread: np.ndarray) -> None:
    """Stop when a converged fit cannot be read, naming the fit (``where``) and its levels.

    A level whose crashes all share one outcome is left out before the fit, but levels of two
    predictors can part the crashes with the outcome from the others between them. The iterations
    then stop where the likelihood flattens, at estimates that differ from one machine to another.
    Two signs give such a fit away: a term whose log odds ratio lies further from 0 than
    ``MAX_LOG_ODDS``, and an information matrix, scaled to a unit diagonal, whose reciprocal
    condition number is below ``MIN_RCOND``, which says that some combination of the terms is
    hardly measured at all. The second is needed where no single term runs that far."""
    far = [(abs(value), column) for column, value in zip(columns[1:], beta[1:])]
    distance, column = max(far, default=(0.0, ""))
    if distance > MAX_LOG_ODDS:
        value = beta[columns.index(column)]
        raise ValueError(
            f"{where}: the log odds ratio of {_in_words(column)} is {value:.1f}, further from 0 "
            f"than {MAX_LOG_ODDS:g}: with other levels it parts the crashes with the outcome from "
            "those without, so it has no finite estimate; merge the level or leave its crashes out"
        )
    try:
        information = np.linalg.inv(bread)
        scale = np.sqrt(np.diag(information))
        values, vectors = np.linalg.eigh(information / scale[:, None] / scale[None, :])
        rcond, weakest = float(values[0] / values[-1]), np.abs(vectors[:, 0])
    except np.linalg.LinAlgError:
        rcond, weakest = 0.0, np.ones(len(columns))
    if not rcond >= MIN_RCOND:
        involved = [
            _in_words(name) for name, weight in zip(columns, weakest) if weight >= weakest.max() / 2
        ]
        raise ValueError(
            f"{where}: the information matrix is close to singular (reciprocal condition number "
            f"{rcond:.1g}, below {MIN_RCOND:g}): the crashes hardly tell apart "
            f"{', '.join(involved)}; merge a level or leave its crashes out"
        )


def _held_by_few(
    matrix: np.ndarray, y: np.ndarray, groups: np.ndarray, columns: list[str]
) -> list[str]:
    """The columns whose crashes with the outcome come from fewer than ``MIN_EVENT_PROVINCES``
    clusters (``groups``, a cluster code per crash)."""
    with_outcome = y > 0
    events = np.zeros((int(groups.max()) + 1, matrix.shape[1]))
    np.add.at(events, groups[with_outcome], matrix[with_outcome])
    clusters = (events > 0).sum(axis=0)
    return [
        column
        for column, held in zip(columns, clusters)
        if column != "intercept" and held < MIN_EVENT_PROVINCES
    ]


def fit_severity(
    frame: pd.DataFrame,
    outcome: str,
    predictors: tuple[str, ...] | None = None,
    cluster: str | None = "province",
    name: str = "",
) -> Fit:
    """Logistic regression (IRLS) with cluster-robust covariance; returns the parameters and cov.

    A level whose crashes with the outcome come from fewer than ``MIN_EVENT_PROVINCES`` clusters,
    or whose variance rests on fewer than ``MIN_EFFECTIVE_DF`` effective degrees of freedom,
    keeps its estimate, but its row and column of the covariance are left empty
    (``Fit.without_interval``), and with them every standard error, interval and p-value read from
    it; no other variance changes. A fit that could not be read stops the run: one with too few
    crashes of either outcome at a reference (:func:`_refuse_thin_reference`), one whose iterations
    do not converge and one whose estimates have run away (:func:`_check_fit`). ``name`` says in
    those messages which fit it is.
    """
    predictors = predictors or tuple(features.PREDICTORS)
    where = f"{outcome}, {name}" if name else outcome
    design = design_matrix(frame, predictors)
    levels = list(design.columns[1:])
    y = frame[outcome].astype(float).to_numpy()
    # A level whose crashes all share one outcome cannot be estimated (the odds ratio would run
    # to zero or infinity); it is left out of the design and its crashes count as the reference.
    events_per_column = y @ design.to_numpy(dtype=float)
    crashes_per_column = design.sum(axis=0).to_numpy()
    separated = [
        column
        for column, events, crashes in zip(design.columns, events_per_column, crashes_per_column)
        if column != "intercept" and (events == 0 or events == crashes)
    ]
    design = design.drop(columns=separated)
    _refuse_thin_reference(frame, design, y, where, predictors)
    # A level that repeats another column exactly cannot be estimated either; it is dropped so the
    # information matrix stays invertible and reported like a separated level.
    aliased = _dependent_columns(design.to_numpy(dtype=float), list(design.columns))
    if aliased:
        log.info("%s: dropping aliased columns %s", where, ", ".join(aliased))
        design = design.drop(columns=aliased)
    matrix = design.to_numpy(dtype=float)
    try:
        beta, probability, bread = _irls(matrix, y)
    except (RuntimeError, np.linalg.LinAlgError) as error:
        raise RuntimeError(f"{where}: {error}") from error
    _check_fit(where, list(design.columns), beta, bread)
    parts: dict[str, object] = {}
    without_interval: list[str] = []
    if cluster is not None:
        groups, labels = pd.factorize(frame[cluster])
        scores = _cluster_scores(matrix, y - probability, groups)
        factor = _small_sample(len(frame), matrix.shape[1], scores.shape[0])
        cov = factor * bread @ (scores.T @ scores) @ bread
        information = _cluster_information(matrix, probability * (1 - probability), groups)
        degrees, cr2_se = _effective(bread, information, scores, np.eye(matrix.shape[1]))
        held = _held_by_few(matrix, y, groups, list(design.columns))
        without_interval = [
            column
            for column, df in zip(design.columns[1:], degrees[1:])
            if column in held or not df >= MIN_EFFECTIVE_DF
        ]
        parts = {
            "bread": pd.DataFrame(bread, index=design.columns, columns=design.columns),
            "cluster_scores": pd.DataFrame(scores, index=labels, columns=design.columns),
            "cluster_information": information,
            "small_sample": factor,
            "effective": pd.DataFrame({"df": degrees, "cr2_se": cr2_se}, index=design.columns),
        }
    else:
        cov = bread
    params = pd.Series(beta, index=design.columns)
    covariance = pd.DataFrame(cov, index=design.columns, columns=design.columns)
    covariance.loc[without_interval, :] = np.nan
    covariance.loc[:, without_interval] = np.nan
    return Fit(
        outcome=outcome,
        predictors=predictors,
        columns=list(design.columns[1:]),
        params=params,
        cov=covariance,
        n=len(frame),
        events=int(y.sum()),
        separated=separated,
        aliased=aliased,
        levels=levels,
        without_interval=without_interval,
        **parts,  # type: ignore[arg-type]
    )


def cross_covariance(first: Fit, second: Fit) -> pd.DataFrame:
    """The clustered covariance between the estimates of two fits on disjoint crashes in the same
    clusters, ``bread₁ S₁ᵀ S₂ bread₂`` with ``S`` each fit's summed score contributions by
    cluster: the cross block of the sandwich of the two fits stacked into one, so that a
    difference between them, ``var(a) + var(b) − 2 cov(a, b)``, allows for what each province's
    crashes of both share. A cluster missing from one fit contributes nothing to the cross
    block. The small-sample factor is the geometric mean of the two fits'."""
    if first.cluster_scores is None or second.cluster_scores is None:
        raise ValueError("cross_covariance needs two fits with clustered covariances")
    clusters = first.cluster_scores.index.union(second.cluster_scores.index)
    a = first.cluster_scores.reindex(clusters, fill_value=0.0).to_numpy()
    b = second.cluster_scores.reindex(clusters, fill_value=0.0).to_numpy()
    factor = float(np.sqrt(first.small_sample * second.small_sample))
    assert first.bread is not None and second.bread is not None
    block = factor * first.bread.to_numpy() @ (a.T @ b) @ second.bread.to_numpy()
    return pd.DataFrame(block, index=first.params.index, columns=second.params.index)


def odds_ratios(fit: Fit, alpha: float = 0.05, left_out: bool = False) -> pd.DataFrame:
    """Tidy table of the levels the fit estimates, in the model's order: predictor, level, log odds
    ratio with its standard error, odds ratio with its interval and p-value, the last four empty
    for a level in ``Fit.without_interval``. ``effective_df`` gives the effective degrees of
    freedom each level's standard error rests on, with an interval or without, and
    ``cr2_width_ratio`` how many times as wide the interval would be from the bias-reduced
    standard error with those degrees of freedom (:func:`_effective`), empty without an interval;
    both are empty for a fit without clusters. With ``left_out`` the levels the fit leaves out,
    those separated and those aliased, have their rows too, in their place and empty."""
    from scipy import stats

    z = stats.norm.ppf(1 - alpha / 2)
    records = []
    for name in fit.predictors:
        for column in fit.levels if left_out else fit.columns:
            if not column.startswith(f"{name}="):
                continue
            level = column.split("=", 1)[1]
            fitted = column in fit.params.index
            estimate = float(fit.params[column]) if fitted else np.nan
            se = float(np.sqrt(fit.cov.loc[column, column])) if fitted else np.nan
            df, cr2_se = np.nan, np.nan
            if fitted and fit.effective is not None:
                df, cr2_se = (float(value) for value in fit.effective.loc[column])
            records.append(
                {
                    "outcome": fit.outcome,
                    "predictor": name,
                    "predictor_label": features.PREDICTOR_LABELS.get(name, name),
                    "level": level,
                    "is_reference": False,
                    "log_odds": estimate,
                    "se": se,
                    "odds_ratio": float(np.exp(estimate)),
                    "or_low": float(np.exp(estimate - z * se)),
                    "or_high": float(np.exp(estimate + z * se)),
                    "p_value": float(2 * stats.norm.sf(abs(estimate / se))) if se > 0 else np.nan,
                    "effective_df": df,
                    "cr2_width_ratio": _width_ratio(df, cr2_se, se),
                }
            )
    return pd.DataFrame.from_records(records)


def _reference_rows(frame: pd.DataFrame, fit: Fit) -> pd.DataFrame:
    records = []
    for name in fit.predictors:
        reference = str(frame[name].cat.categories[0])
        records.append(
            {
                "outcome": fit.outcome,
                "predictor": name,
                "predictor_label": features.PREDICTOR_LABELS.get(name, name),
                "level": reference,
                "is_reference": True,
                "log_odds": 0.0,
                "se": 0.0,
                "odds_ratio": 1.0,
                "or_low": 1.0,
                "or_high": 1.0,
                "p_value": np.nan,
                "effective_df": np.nan,
                "cr2_width_ratio": np.nan,
            }
        )
    return pd.DataFrame.from_records(records)


def reference_levels(frame: pd.DataFrame, fit: Fit, predictor: str) -> str:
    """The levels whose crashes ``predictor``'s other levels are set against in ``fit``, fitted on
    ``frame``: its first level, and each level left out because all its crashes share one outcome,
    whose crashes count with the first ("clear; hail or snow"). A level left out because it repeats
    other columns is not among them: those columns' terms carry its crashes."""
    separated = [
        column.split("=", 1)[1] for column in fit.separated if column.split("=", 1)[0] == predictor
    ]
    return "; ".join([str(frame[predictor].cat.categories[0]), *separated])


def left_out_levels(fit: Fit) -> dict[str, list[str]]:
    """The levels ``fit`` leaves out, by predictor: those whose crashes all share one outcome and
    those that repeat other columns."""
    gone = {*fit.separated, *fit.aliased}
    out: dict[str, list[str]] = {}
    for column in fit.levels:
        if column in gone:
            name, level = column.split("=", 1)
            out.setdefault(name, []).append(level)
    return out


def _levels_text(levels: dict[str, list[str]]) -> str:
    """Levels by predictor in one cell: "weather: not read; surface: not read, unknown"."""
    return "; ".join(f"{name}: {', '.join(values)}" for name, values in levels.items())


def coefficient_table(frame: pd.DataFrame, fit: Fit) -> pd.DataFrame:
    """Odds ratios plus the reference rows (and, empty, any level left out for having no events, or
    for repeating other columns), in predictor and level order, with level counts."""
    parts = [_reference_rows(frame, fit), odds_ratios(fit, left_out=True)]
    table = pd.concat([part for part in parts if not part.empty], ignore_index=True)
    counts = []
    shares = []
    for row in table.itertuples():
        mask = frame[row.predictor] == row.level
        counts.append(int(mask.sum()))
        shares.append(float(frame.loc[mask, fit.outcome].mean()) if mask.any() else np.nan)
    table["crashes"] = counts
    table["observed_share"] = shares
    order = {name: i for i, name in enumerate(fit.predictors)}
    level_order = {
        (name, level): i
        for name in fit.predictors
        for i, level in enumerate(frame[name].cat.categories)
    }
    table["_p"] = table.predictor.map(order)
    table["_l"] = [level_order[(p, lv)] for p, lv in zip(table.predictor, table.level)]
    table = table.sort_values(["_p", "_l"]).drop(columns=["_p", "_l"]).reset_index(drop=True)
    table["n"] = fit.n
    table["events"] = fit.events
    # A missing-state level records how the form was filled in, not what happened: flagged so no
    # figure or headline reads it as an effect.
    table["is_nuisance"] = table.level.map(features.is_nuisance)
    return table


def predict(fit: Fit, design: pd.DataFrame) -> np.ndarray:
    """Fitted probability for each row; levels the fit never saw count as the reference."""
    aligned = design.reindex(columns=fit.params.index, fill_value=0.0)
    linear = np.clip(aligned.to_numpy() @ fit.params.to_numpy(), -30, 30)
    return 1 / (1 + np.exp(-linear))


def _merge_small_levels(
    train: pd.DataFrame, test: pd.DataFrame, predictors: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Merge into the reference every level with fewer than ``MIN_LEVEL_CRASHES`` training crashes.

    :func:`features.model_frame` decides its merges on all years; a level small over all years is
    smaller still in the training years, so repeating the rule on the training counts alone gives
    exactly the merges the training years would have chosen, and the held-out years decide nothing.
    A level that marks a field not read is never merged, as in the model frame.
    """
    train, test = train.copy(), test.copy()
    merged: dict[str, list[str]] = {}
    for name in predictors:
        reference = str(train[name].cat.categories[0])
        counts = train[name].value_counts()
        small = [
            str(level)
            for level, count in counts.items()
            if count < features.MIN_LEVEL_CRASHES
            and str(level) != reference
            and str(level) not in features.NOT_READ_LEVELS
        ]
        if not small:
            continue
        merged[name] = small
        for part in (train, test):
            values = part[name].astype(str).where(~part[name].isin(small), reference)
            kept = [level for level in part[name].cat.categories if level not in small]
            part[name] = pd.Categorical(values, categories=kept, ordered=True)
    return train, test, merged


def _recode_missing(frame: pd.DataFrame, predictors: tuple[str, ...], keep: bool) -> pd.DataFrame:
    """Each predictor reduced to its recorded values or to its missing states.

    With ``keep`` False every missing-state level is folded into the predictor's reference level,
    so a model sees only recorded values. With ``keep`` True every recorded value becomes one
    reference level, "recorded", and only the missing states stay apart, so a model sees only
    which fields were left unrecorded.
    """
    out = frame.copy()
    for name in predictors:
        column = out[name]
        missing = [level for level in column.cat.categories if features.is_nuisance(level)]
        values = column.astype(str)
        if keep:
            values = values.where(values.isin(missing), "recorded")
            categories = ["recorded", *missing]
        else:
            reference = str(column.cat.categories[0])
            values = values.where(~values.isin(missing), reference)
            categories = [level for level in column.cat.categories if level not in missing]
        out[name] = pd.Categorical(values, categories=categories, ordered=True)
    return out


def _holdout_split(
    frame: pd.DataFrame, holdout_years: tuple[int, ...], predictors: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """The training and held-out crashes, with the small-level merges decided on the first."""
    train = frame[~frame.crash_year.isin(holdout_years)]
    test = frame[frame.crash_year.isin(holdout_years)]
    return _merge_small_levels(train, test, predictors)


def holdout_check(
    frame: pd.DataFrame,
    outcome: str,
    holdout_years: tuple[int, ...] = HOLDOUT_YEARS,
    city_years_read: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit on the years before ``holdout_years``, score the held-out years.

    Returns (calibration by decile, summary with Brier score, Brier skill, AUC and base rates).
    The year predictor is excluded from the holdout fit, so the model has to carry across years
    unaided, and the small-level merges are decided on the training years alone
    (:func:`_merge_small_levels`). The Brier skill is against a forecast that gives every held-out
    crash the training years' base rate, which needs nothing from the held-out years;
    ``brier_test_mean`` scores the held-out years' own mean, an oracle shown for comparison only.

    Part of any ranking from these records comes from how the form was filled in rather than from
    the crash. Two refits on the same years measure it
    for this model's own predictors: ``auc_recorded_only`` folds every missing-state level into
    its reference, and ``auc_missing_only`` sees nothing but which fields were left unrecorded.
    ``city_years_read``, the model frame with the fields left unread in some city-years read as
    recorded there (``features.model_frame`` with ``city_years=False``), is fitted and scored the
    same way for ``auc_city_years_read``: the ranking those fields would add, outcome-filled
    recording included, which leaving them unread gives up. The summary names the levels merged on
    the training years and those the fit on them leaves out.
    """
    predictors = tuple(name for name in features.PREDICTORS if name != "year")
    train, test, merged = _holdout_split(frame, holdout_years, predictors)
    training = f"the years before {min(holdout_years)} for the holdout"
    fit = fit_severity(train, outcome, predictors, cluster=None, name=training)
    scores = predict(fit, design_matrix(test, predictors))
    y = test[outcome].astype(int).to_numpy()
    partial_auc = {}
    for label, keep, part in (
        ("auc_recorded_only", False, "the recorded values alone"),
        ("auc_missing_only", True, "the missing values alone"),
    ):
        part_train = _recode_missing(train, predictors, keep)
        part_test = _recode_missing(test, predictors, keep)
        part_fit = fit_severity(
            part_train, outcome, predictors, cluster=None, name=f"{training}, {part}"
        )
        partial_auc[label] = float(
            roc_auc_score(y, predict(part_fit, design_matrix(part_test, predictors)))
        )
    if city_years_read is not None:
        read_train, read_test, _ = _holdout_split(city_years_read, holdout_years, predictors)
        if not read_test.index.equals(test.index):
            raise ValueError("the frame with the city-years read holds other crashes")
        read_fit = fit_severity(
            read_train,
            outcome,
            predictors,
            cluster=None,
            name=f"{training}, the city-years' fields read as recorded",
        )
        partial_auc["auc_city_years_read"] = float(
            roc_auc_score(y, predict(read_fit, design_matrix(read_test, predictors)))
        )
    deciles = pd.qcut(scores, 10, labels=False, duplicates="drop")
    calibration = (
        pd.DataFrame({"decile": deciles + 1, "predicted": scores, "observed": y})
        .groupby("decile")
        .agg(
            crashes=("observed", "size"),
            predicted=("predicted", "mean"),
            observed=("observed", "mean"),
        )
        .reset_index()
    )
    calibration["outcome"] = outcome
    base_rate_train = float(train[outcome].mean())
    brier = float(brier_score_loss(y, scores))
    brier_train_rate = float(brier_score_loss(y, np.full_like(scores, base_rate_train)))
    summary = pd.DataFrame(
        [
            {
                "outcome": outcome,
                "train_years": f"{train.crash_year.min()}–{train.crash_year.max()}",
                "test_years": f"{test.crash_year.min()}–{test.crash_year.max()}",
                "first_train_year": int(train.crash_year.min()),
                "last_train_year": int(train.crash_year.max()),
                "first_test_year": int(test.crash_year.min()),
                "last_test_year": int(test.crash_year.max()),
                "train_crashes": len(train),
                "test_crashes": len(test),
                "test_events": int(y.sum()),
                "base_rate_train": base_rate_train,
                "base_rate_test": float(y.mean()),
                "mean_predicted": float(scores.mean()),
                "brier": brier,
                "brier_train_rate": brier_train_rate,
                "brier_skill": 1 - brier / brier_train_rate,
                "brier_test_mean": float(brier_score_loss(y, np.full_like(scores, y.mean()))),
                "auc": float(roc_auc_score(y, scores)),
                **partial_auc,
                "levels_merged_on_training_years": _levels_text(merged),
                "levels_left_out_on_training_years": _levels_text(left_out_levels(fit)),
            }
        ]
    )
    return calibration, summary


PERIODS = ("before", "from")
# The rows of :func:`period_refits` that read zone and road type together, as one location: the
# predictor :func:`location_factor` makes of the two.
LOCATION = "location"
LOCATION_LABEL = "Zone and road type"
# The level of :func:`location_factor` that pools every combination of zone and road type with too
# few crashes to stand alone: fitted, never reported.
OTHER_LOCATION = "other combinations"
# How a message names a fit with that factor in place of its two terms.
_AS_ONE_FACTOR = "zone and road type as one factor"


def location_factor(
    frame: pd.DataFrame,
    parts: list[pd.Series],
    min_crashes: int = features.MIN_LEVEL_CRASHES,
) -> pd.Series:
    """Zone and road type as one factor, each combination ``"zone, road"`` a level of its own.

    In a main-effects fit a location's log odds ratio is the sum of its zone's and its road type's
    terms, each estimated from every location that shares it, so a location rests partly on other
    locations' crashes, and one on the reference zone or the reference road type is a single term.
    As levels of one factor, the locations kept each rest on their own crashes. The reference is
    the two references together (an urban street in the street zone); a level is kept for every
    other combination with at least ``min_crashes`` crashes in each of ``parts`` (masks of
    ``frame``, such as two periods) and no missing-value level, in the model's order of zones and
    road types; the others are pooled in ``OTHER_LOCATION``, fitted but never reported.
    """
    combination = frame.zone.astype(str) + ", " + frame.road.astype(str)
    reference = f"{frame.zone.cat.categories[0]}, {frame.road.cat.categories[0]}"
    counts = [combination[part].value_counts() for part in parts]
    kept = [
        f"{zone}, {road}"
        for zone in frame.zone.cat.categories
        for road in frame.road.cat.categories
        if not (features.is_nuisance(zone) or features.is_nuisance(road))
        and f"{zone}, {road}" != reference
        and all(int(count.get(f"{zone}, {road}", 0)) >= min_crashes for count in counts)
    ]
    levels = [reference, *kept, OTHER_LOCATION]
    values = combination.where(combination.isin(levels[:-1]), OTHER_LOCATION)
    return pd.Series(
        pd.Categorical(values, categories=levels, ordered=True), index=frame.index, name=LOCATION
    )


def with_location(
    frame: pd.DataFrame,
    parts: list[pd.Series] | None = None,
    min_crashes: int = features.MIN_LEVEL_CRASHES,
) -> pd.DataFrame:
    """``frame`` with zone and road type as one factor in a column ``LOCATION``
    (:func:`location_factor`), by default with one part, every crash of ``frame``."""
    if parts is None:
        parts = [pd.Series(True, index=frame.index)]
    return frame.assign(**{LOCATION: location_factor(frame, parts, min_crashes)})


def location_predictors(predictors: tuple[str, ...]) -> tuple[str, ...]:
    """``predictors`` with zone and road type replaced by their one factor, ``LOCATION``."""
    return (*(name for name in predictors if name not in ("zone", "road")), LOCATION)


def fit_locations(
    frame: pd.DataFrame,
    outcome: str,
    predictors: tuple[str, ...] | None = None,
    name: str = "",
) -> tuple[pd.DataFrame, Fit]:
    """The model refitted on ``frame`` with zone and road type as one factor in place of their two
    terms, every other predictor of ``predictors`` (by default the model's) as before: returns
    the frame with its ``LOCATION`` column and the fit, from which :func:`location_contrasts`
    reads each location on its own crashes. ``name`` says which fit's crashes these are."""
    located = with_location(frame)
    return located, fit_severity(
        located,
        outcome,
        location_predictors(predictors or tuple(features.PREDICTORS)),
        name=f"{name}, {_AS_ONE_FACTOR}" if name else _AS_ONE_FACTOR,
    )


def period_refits(
    frame: pd.DataFrame,
    outcome: str = "fatal",
    break_year: int = JUNCTION_RECODING_YEAR,
    terms: tuple[tuple[str, str], ...] | None = PERIOD_TERMS,
    provinces: tuple[str, ...] = features.CATALAN_PROVINCES,
) -> pd.DataFrame:
    """The full model refitted on the years before ``break_year`` and on the years from it, and
    how each odds ratio moves between the two.

    From 2023 DGT's records for the Catalan provinces code the junction flag the wrong way round;
    the model frame reads it the other way round there (``features.junction_codes``), and the
    two periods fitted apart check that the corrected flag means the same in both, and that the
    full model's odds ratios, averages over every year, describe both periods. Each period is
    fitted with every predictor, year included, on all provinces and again without ``provinces``
    (``provinces`` alone are too few clusters for the province-clustered errors). One row per
    scope, term (every term but the year's, or those in ``terms``, with a crash in the period;
    empty where the period's fit leaves the level out) and period. ``share_at_level`` is the share
    of the scope's crashes at the term's level and ``share_at_level_inside`` the same share among
    the period's crashes in ``provinces``, so the share of crashes at a junction can be read
    beside the odds ratio.

    On the rows of the years from the break, ``ratio_to_before`` is the odds ratio as a multiple
    of the one before the break, with its 95% interval and the p-value of the difference of the
    two log odds ratios, both empty where either period gives the term no interval. Their variance
    adds the two fits' and takes away twice the covariance between them (:func:`cross_covariance`):
    the periods' crashes are disjoint, but each province's records of both periods share what
    their province-clustered errors allow for.

    Zone and road type describe one location between them, and in the main-effects fits each
    location is the sum of a zone term and a road-type term, which can trade places between two
    fits; a location on the reference zone or the reference road type is one of them alone and
    moves with it, whatever its own crashes do. Rows with ``predictor`` ``LOCATION`` therefore come
    from each period refitted with zone and road type as one factor (:func:`location_factor`, a
    level for every combination with at least ``MIN_LEVEL_CRASHES`` crashes in each period of the
    scope, the others pooled), every other predictor as before: each such location's odds ratio
    against an urban street in the street zone, and how it moves, rests on its own crashes.
    """
    from scipy import stats

    z = float(stats.norm.ppf(0.975))

    def change(before: Fit, after: Fit, cross: pd.DataFrame, columns: list[str]) -> dict:
        """How the sum of ``columns``' log odds ratios moves from ``before`` to ``after``."""
        if not columns or any(
            column not in fit.params.index for column in columns for fit in (before, after)
        ):
            return {}
        weights = pd.Series(1.0, index=columns)
        estimate = float(weights @ (after.params[columns] - before.params[columns]))
        variance = float(
            weights @ after.cov.loc[columns, columns] @ weights
            + weights @ before.cov.loc[columns, columns] @ weights
            - 2 * weights @ cross.loc[columns, columns] @ weights
        )
        se = float(np.sqrt(variance))
        return {
            "ratio_to_before": float(np.exp(estimate)),
            "ratio_to_before_low": float(np.exp(estimate - z * se)),
            "ratio_to_before_high": float(np.exp(estimate + z * se)),
            "p_value_change": float(2 * stats.norm.sf(abs(estimate) / se)),
        }

    periods = dict(zip(PERIODS, (frame.crash_year < break_year, frame.crash_year >= break_year)))
    spans = dict(zip(PERIODS, (f"the years before {break_year}", f"the years from {break_year}")))
    inside = frame.province.isin(provinces)
    empty = dict.fromkeys(
        ("ratio_to_before", "ratio_to_before_low", "ratio_to_before_high", "p_value_change"),
        np.nan,
    )
    records = []
    everywhere = pd.Series(True, index=frame.index)
    for scope, in_scope in (("all provinces", everywhere), ("outside Catalonia", ~inside)):
        fits = {}
        for period, mask in periods.items():
            rows = _drop_unused(frame[mask & in_scope])
            fits[period] = (rows, fit_severity(rows, outcome, name=f"{spans[period]}, {scope}"))
        before, after = fits["before"][1], fits["from"][1]
        cross = cross_covariance(before, after)

        def record(period: str, rows: pd.DataFrame, at_level: pd.Series, row: object) -> dict:
            """The columns of one period's row. ``at_level`` marks the period's crashes, in every
            province, at the term's level: the scope's share counts its own, and
            ``share_at_level_inside`` those in ``provinces``, whatever the scope."""
            in_scope = at_level.reindex(rows.index)
            in_provinces = at_level[inside.reindex(at_level.index)]
            return {
                "outcome": outcome,
                "period": period,
                "first_year": int(rows.crash_year.min()),
                "last_year": int(rows.crash_year.max()),
                "scope": scope,
                "n": len(rows),
                "n_level": int(in_scope.sum()),
                "share_at_level": float(in_scope.mean()),
                "share_at_level_inside": float(in_provinces.mean())
                if len(in_provinces)
                else np.nan,
                "odds_ratio": float(row.odds_ratio),  # type: ignore[attr-defined]
                "or_low": float(row.or_low),  # type: ignore[attr-defined]
                "or_high": float(row.or_high),  # type: ignore[attr-defined]
            }

        for period, (rows, fit) in fits.items():
            for row in odds_ratios(fit, left_out=True).itertuples():
                if row.predictor == "year" or (
                    terms is not None and (row.predictor, row.level) not in terms
                ):
                    continue
                at_level = (frame[row.predictor] == row.level)[periods[period]]
                records.append(
                    {
                        "predictor": row.predictor,
                        "predictor_label": features.PREDICTOR_LABELS[row.predictor],
                        "level": row.level,
                        "is_nuisance": features.is_nuisance(row.level),
                        **record(period, rows, at_level, row),
                        **empty,
                        **(
                            change(before, after, cross, [f"{row.predictor}={row.level}"])
                            if period == "from"
                            else {}
                        ),
                    }
                )
        if terms is not None or not {"zone", "road"} <= set(before.predictors):
            continue
        # Zone and road type read together: each period refitted with the two as one factor, a
        # level for every combination with enough crashes in both periods of the scope, so that
        # each location and its change rest on its own crashes rather than on the two terms the
        # main-effects fits add up.
        scoped = frame[in_scope]
        located = with_location(scoped, [mask[in_scope] for mask in periods.values()])
        predictors = location_predictors(before.predictors)
        location_fits = {
            period: fit_severity(
                _drop_unused(located[mask[in_scope]]),
                outcome,
                predictors,
                name=f"{spans[period]}, {scope}, {_AS_ONE_FACTOR}",
            )
            for period, mask in periods.items()
        }
        first, second = (location_fits[period] for period in PERIODS)
        location_cross = cross_covariance(first, second)
        combination = frame.zone.astype(str) + ", " + frame.road.astype(str)
        for period, fit in location_fits.items():
            rows = fits[period][0]
            for row in odds_ratios(fit, left_out=True).itertuples():
                column = f"{LOCATION}={row.level}"
                if row.predictor != LOCATION or row.level == OTHER_LOCATION:
                    continue
                at_level = (combination == row.level)[periods[period]]
                records.append(
                    {
                        "predictor": LOCATION,
                        "predictor_label": LOCATION_LABEL,
                        "level": row.level,
                        "is_nuisance": False,
                        **record(period, rows, at_level, row),
                        **empty,
                        **(
                            change(first, second, location_cross, [column])
                            if period == "from"
                            else {}
                        ),
                    }
                )
    out = pd.DataFrame.from_records(records)
    if out.empty:
        return out
    # Rows in the model's order of predictors and levels (locations after road type, by their
    # odds ratio in the earlier period), each term's two periods together.
    order = {name: float(i) for i, name in enumerate(features.PREDICTORS)}
    order[LOCATION] = order.get("road", len(order)) + 0.5
    levels: dict[tuple[str, str], float] = {
        (name, level): float(i)
        for name in features.PREDICTORS
        if name in frame
        for i, level in enumerate(frame[name].cat.categories)
    }
    earlier = out[(out.predictor == LOCATION) & (out.period == PERIODS[0])]
    for _, rows in earlier.groupby("scope"):
        for rank, level in enumerate(rows.sort_values("odds_ratio", ascending=False).level):
            levels.setdefault((LOCATION, level), float(rank))
    out["_s"] = out.scope.map({"all provinces": 0, "outside Catalonia": 1})
    out["_p"] = out.predictor.map(order)
    out["_l"] = [levels.get(key, -1.0) for key in zip(out.predictor, out.level, strict=True)]
    out["_t"] = out.period.map({name: i for i, name in enumerate(PERIODS)})
    out = out.sort_values(["_s", "_p", "_l", "_t"]).drop(columns=["_s", "_p", "_l", "_t"])
    columns = [
        "outcome",
        "period",
        "first_year",
        "last_year",
        "scope",
        "predictor",
        "predictor_label",
        "level",
        "is_nuisance",
        "n",
        "n_level",
        "share_at_level",
        "share_at_level_inside",
        "odds_ratio",
        "or_low",
        "or_high",
        *empty,
    ]
    return out[columns].reset_index(drop=True)


def junction_sensitivity(
    crashes: pd.DataFrame,
    treatments: dict[str, str] | None = None,
    outcomes: tuple[str, ...] = features.OUTCOMES,
    break_year: int = JUNCTION_RECODING_YEAR,
) -> pd.DataFrame:
    """The junction odds ratio with the inverted province-years read each way.

    For every treatment in ``features.JUNCTION_TREATMENTS`` (the flag as published and read the
    other way round) the model frame is rebuilt from ``crashes`` and the junction term refitted
    two ways: the full model (``fit`` "full") and the full model on the years from
    ``break_year`` ("from break"). ``recoded`` counts the fit's crashes whose junction level differs
    from the flag as published, ``unrecorded`` those whose junction is a missing level, and
    ``share_at_junction_catalonia`` is the share of the fit's Catalan crashes at a junction.
    """
    key = ("junction", features.AT_JUNCTION)
    published = features.model_frame(crashes, junction="as published").junction.astype(str)
    records = []
    for treatment, label in (treatments or features.JUNCTION_TREATMENTS).items():
        frame = features.model_frame(crashes, junction=treatment)
        levels = frame.junction.astype(str)
        recoded = levels.ne(published)
        unrecorded = levels.map(features.is_nuisance).astype(bool)
        at = levels.eq(features.AT_JUNCTION)
        catalan = frame.province.isin(features.CATALAN_PROVINCES)

        def record(outcome: str, fit_name: str, rows: pd.Index, row: object) -> dict:
            years = frame.loc[rows, "crash_year"]
            return {
                "outcome": outcome,
                "treatment": treatment,
                "treatment_label": label,
                "used": treatment == features.JUNCTION_TREATMENT,
                "fit": fit_name,
                "first_year": int(years.min()),
                "last_year": int(years.max()),
                "n": len(rows),
                "n_at_junction": int(at[rows].sum()),
                "recoded": int(recoded[rows].sum()),
                "unrecorded": int(unrecorded[rows].sum()),
                "share_at_junction_catalonia": float(at[rows][catalan[rows]].mean()),
                "odds_ratio": float(row.odds_ratio),
                "or_low": float(row.or_low),
                "or_high": float(row.or_high),
            }

        for outcome in outcomes:
            later = _drop_unused(frame[frame.crash_year >= break_year])
            for fit_name, rows, years in (
                ("full", frame, "every year"),
                ("from break", later, f"the years from {break_year}"),
            ):
                fit = fit_severity(rows, outcome, name=f"junction flag read {treatment!r}, {years}")
                table = odds_ratios(fit, left_out=True).set_index(["predictor", "level"])
                records.append(record(outcome, fit_name, rows.index, table.loc[key]))
    return pd.DataFrame.from_records(records)


def location_contrasts(frame: pd.DataFrame, fit: Fit, terms: Fit | None = None) -> pd.DataFrame:
    """The odds ratio of each combination of zone and road type against an urban street in the
    street zone, read from ``fit``, the model with the two as one factor (:func:`fit_locations`)
    fitted on ``frame`` with its ``LOCATION`` column.

    Zone and road type describe one location between them (the urban-street road type lies almost
    entirely in the street zone, and the only interurban crashes on it are the 2025 crashes on
    Barcelona's rondes inside the city, whose zone ``features.zone_codes`` reads as in every
    other year while their road type stays as published, a combination too small for a level of
    its own). In a main-effects fit a location's log odds ratio is the sum of its zone's and its
    road type's terms, each estimated from every location that shares it, so a location rests
    partly on other locations' crashes; as a level of one factor it rests on its own. One row per
    level of ``LOCATION`` in ``fit``, the reference first, at 1, a level the fit leaves out empty,
    and never the level pooling the combinations with too few crashes (``OTHER_LOCATION``).

    The intervals are clustered by province, which is reliable when many provinces contribute to
    a location's crashes with the outcome: ``events`` counts them, ``provinces_with_events``
    the provinces they come from and ``effective_df`` the effective degrees of freedom of its
    standard error, and a location with fewer than ``MIN_EVENT_PROVINCES`` of the second or
    ``MIN_EFFECTIVE_DF`` of the third has no interval (:func:`fit_severity`). ``cr2_width_ratio``
    is as in :func:`odds_ratios`. ``largest_province`` and ``largest_province_share`` give the
    province with more of the location's crashes than any other. With ``terms``, the main-effects
    model fitted on the same crashes, each row also gives the location as the sum of its two terms
    (``odds_ratio_terms``, with its interval from their covariance in that fit,
    ``var(a) + var(b) + 2 cov(a, b)``, empty when it gives either term none or the sum's own
    ``effective_df_terms`` is below ``MIN_EFFECTIVE_DF``), so that the two readings can be set side
    by side.
    """
    from scipy import stats

    z = float(stats.norm.ppf(0.975))
    column = frame[LOCATION]
    reference = str(column.cat.categories[0])
    zone_reference = str(frame.zone.cat.categories[0])
    road_reference = str(frame.road.cat.categories[0])
    records = []
    for level in column.cat.categories:
        name = f"{LOCATION}={level}"
        is_reference = str(level) == reference
        if level == OTHER_LOCATION or not (is_reference or name in fit.levels):
            continue
        in_cell = column == level
        if not in_cell.any():
            continue
        zone, road = str(level).split(", ", 1)
        cell = frame.loc[in_cell, [fit.outcome, "province"]]
        provinces = cell.province.value_counts()
        with_events = cell.province[cell[fit.outcome].astype(bool)]
        estimate, se = (0.0, 0.0) if is_reference else (np.nan, np.nan)
        df, cr2_se = np.nan, np.nan
        if name in fit.params.index:
            estimate, se = float(fit.params[name]), float(np.sqrt(fit.cov.loc[name, name]))
            if fit.effective is not None:
                df, cr2_se = (float(value) for value in fit.effective.loc[name])
        record = {
            "outcome": fit.outcome,
            "zone": zone,
            "road": road,
            "is_reference": is_reference,
            "crashes": int(in_cell.sum()),
            "observed_share": float(cell[fit.outcome].mean()),
            "events": int(cell[fit.outcome].sum()),
            "provinces_with_events": int(with_events.nunique()),
            "largest_province": str(provinces.index[0]),
            "largest_province_share": float(provinces.iloc[0] / len(cell)),
            "log_odds": estimate,
            "se": se,
            "odds_ratio": float(np.exp(estimate)),
            "or_low": float(np.exp(estimate - z * se)),
            "or_high": float(np.exp(estimate + z * se)),
            "effective_df": df,
            "cr2_width_ratio": _width_ratio(df, cr2_se, se),
        }
        if terms is not None:
            columns = [
                *([f"zone={zone}"] if zone != zone_reference else []),
                *([f"road={road}"] if road != road_reference else []),
            ]
            summed, spread, df, cr2_se = np.nan, np.nan, np.nan, np.nan
            if all(term in terms.params.index for term in columns):
                summed, spread, df, cr2_se = _combination(terms, pd.Series(1.0, index=columns))
            record |= {
                "odds_ratio_terms": float(np.exp(summed)),
                "or_low_terms": float(np.exp(summed - z * spread)),
                "or_high_terms": float(np.exp(summed + z * spread)),
                "effective_df_terms": df,
                "cr2_width_ratio_terms": _width_ratio(df, cr2_se, spread),
            }
        records.append(record)
    out = pd.DataFrame.from_records(records)
    return out.sort_values(["is_reference", "odds_ratio"], ascending=[False, False]).reset_index(
        drop=True
    )


# The specifications :func:`location_sensitivity` fits the location contrasts under. Every one but
# the last keeps the outcome out of the predictors in its own way; the last reads the fields the
# model leaves unread in the Catalan records (``features.NOT_READ_FIELDS``) as recorded, the reading
# the model rejects, to show what those fields do to the contrasts.
_NOT_READ_TEXT = features.labels_in_text(features.NOT_READ_FIELDS)
LOCATION_SPECIFICATIONS: dict[str, str] = {
    "model": f"As fitted: {_NOT_READ_TEXT} not read in the Catalan records",
    "no_alignment": "Alignment left out of the model",
    "province_terms": "A term for each province",
    "missing_folded": "Every other missing-value level folded into its reference",
    "without_catalonia": "The Catalan provinces' crashes left out",
    "as_recorded": f"The Catalan records' {_NOT_READ_TEXT} read as recorded",
}
PROVINCE_TERM = "province_term"


def _fold_missing(frame: pd.DataFrame, keep: tuple[str, ...] = features.NOT_READ_LEVELS):
    """Every missing-value level but those in ``keep`` folded into its predictor's reference: by
    default the levels that mark a field not read stay, since folded they would read the field as
    recorded at the reference."""
    out = frame.copy()
    for name in features.PREDICTORS:
        column = out[name]
        reference = str(column.cat.categories[0])
        folded = [
            level
            for level in column.cat.categories
            if features.is_nuisance(level) and level not in keep
        ]
        if not folded:
            continue
        values = column.astype(str).where(~column.isin(folded), reference)
        kept = [level for level in column.cat.categories if level not in folded]
        out[name] = pd.Categorical(values, categories=kept, ordered=True)
    return out


def location_sensitivity(
    crashes: pd.DataFrame,
    frame: pd.DataFrame,
    fits: dict[str, Fit],
    provinces: tuple[str, ...] = features.CATALAN_PROVINCES,
) -> pd.DataFrame:
    """The location contrasts (:func:`location_contrasts`) under each of
    ``LOCATION_SPECIFICATIONS``, for every outcome in ``fits``, the model with zone and road type
    as one factor fitted on ``frame`` (:func:`fit_locations`); each other specification is
    refitted the same way, its locations those with enough crashes among its own.

    The Catalan records fill lighting, road surface and alignment in according to the outcome
    (``features.OUTCOME_FILLED_FIELDS``), and the model reads none of them there, nor the weather
    (``features.NOT_READ_FIELDS``). That is one way of keeping the outcome out of the predictors;
    the others here are leaving alignment out, giving each province a term of its own, folding
    the remaining missing-value levels into their reference (they lean towards crashes without
    the outcome too, though far less) and leaving the Catalan crashes out. The last specification
    reads the Catalan fields as recorded, so the table shows how far those fields move the
    contrasts. ``used`` marks the model's own specification and ``catalan_fields_read`` the one
    that lets the outcome in.
    """
    if any(LOCATION not in fit.predictors for fit in fits.values()):
        raise ValueError(
            "location_sensitivity needs the fits with zone and road type as one factor"
        )
    inside = frame.province.isin(provinces)
    largest = frame.province.value_counts().index[0]
    ordered = [largest, *sorted((p for p in frame.province.unique() if p != largest), key=int)]
    with_provinces = frame.assign(
        **{PROVINCE_TERM: pd.Categorical(frame.province, categories=ordered, ordered=True)}
    )
    every = tuple(features.PREDICTORS)
    variants: dict[str, tuple[pd.DataFrame, tuple[str, ...]]] = {
        "no_alignment": (frame, tuple(p for p in every if p != "alignment")),
        "province_terms": (with_provinces, (*every, PROVINCE_TERM)),
        "missing_folded": (_fold_missing(frame), every),
        "without_catalonia": (_drop_unused(frame[~inside]), every),
        "as_recorded": (features.model_frame(crashes, not_read=()), every),
    }
    parts = []
    located = with_location(frame)
    for outcome, fit in fits.items():
        for key, label in LOCATION_SPECIFICATIONS.items():
            if key == "model":
                rows, refit = located, fit
            else:
                variant, predictors = variants[key]
                rows, refit = fit_locations(
                    variant, outcome, predictors, name=f"specification {key!r}"
                )
            part = location_contrasts(rows, refit)
            part.insert(1, "specification", key)
            part.insert(2, "specification_label", label)
            part.insert(3, "used", key == "model")
            part.insert(4, "catalan_fields_read", key == "as_recorded")
            part["n"] = refit.n
            parts.append(part)
    return pd.concat(parts, ignore_index=True)


# The zones :func:`zone_strata` fits apart, with the predictors each leaves out: zone in both, and
# road type on urban streets, where it is almost always the urban street.
ZONE_STRATA: dict[str, tuple[str, ...]] = {
    "street": ("zone", "road"),
    "interurban road": ("zone",),
}
# The crashes a zone fitted apart leaves out, by predictor and level. On interurban roads: the
# crashes with the road type of an urban street. These are the crashes on Barcelona's rondes
# inside the city that DGT's 2025 records code as urban crossings with a street's road type, and
# whose zone the study reads as interurban (``dgt_coding.rondes_coded_urban``); the rondes crashes
# outside the city keep their road types and stay in. With no death among them, every road type
# there would run to an infinite odds ratio against them (:func:`fit_severity` refuses such a
# reference), and with all of them in one province the sandwich covariance cannot measure their
# own variance. Left out, the road types are set against conventional roads, the zone's most
# common. The full model keeps them, at DGT's road type.
ZONE_LEAVE_OUT: dict[str, dict[str, tuple[str, ...]]] = {
    "interurban road": {"road": ("urban street",)},
}
# The records the crashes left out come from, as the q3_zone_strata entry says (_check_left_out).
LEFT_OUT_YEAR = 2025


def _check_left_out(zone: str, left: pd.DataFrame) -> None:
    """Stop the build when the crashes a zone's fits leave out no longer match what the
    q3_zone_strata entry says of them (inside Barcelona city, from the ``LEFT_OUT_YEAR`` records,
    none with a death), so that a new edition is read again before it is fitted."""
    if left.empty:
        return
    facts = {
        "inside Barcelona city": set(left.municipality) == {features.BARCELONA_CITY},
        f"from the {LEFT_OUT_YEAR} records": set(left.crash_year.astype(int)) == {LEFT_OUT_YEAR},
        "without a death": not bool(left.fatal.any()),
    }
    broken = [fact for fact, holds in facts.items() if not holds]
    if broken:
        raise ValueError(
            f"{zone}: the {len(left):,} crashes the zone's fits leave out are no longer all "
            f"{' and '.join(broken)}: read ZONE_LEAVE_OUT and the q3_zone_strata entry again"
        )


def zone_rows(frame: pd.DataFrame, zone: str) -> pd.DataFrame:
    """The crashes of one zone, fitted apart: those at a level ``ZONE_LEAVE_OUT`` names for the
    zone left out and the levels with no crash left dropped, so that each predictor is set against
    its first level left. A predictor the frame does not carry is passed over."""
    rows = frame[frame.zone == zone]
    for name, levels in ZONE_LEAVE_OUT.get(zone, {}).items():
        if name in rows:
            rows = rows[~rows[name].isin(levels)]
    return _drop_unused(rows)


# The pairs of levels whose odds ratios the severity page sets against each other, in the full model
# and in each zone fitted apart: (predictor, level, against).
LEVEL_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("crash_type", "run-off or overturn", "pedestrian struck"),
)
# The full model's rows in :func:`level_ratios`.
ALL_ZONES = "all zones"


def level_ratio(fit: Fit, predictor: str, level: str, against: str) -> dict[str, float]:
    """The ratio of two levels' odds ratios in one fit, with its 95% interval from the fit's
    covariance: ``exp(b_level - b_against)``, with variance ``var(a) + var(b) - 2 cov(a, b)``. A
    reference level counts as 0 on the log scale. ``effective_df`` and ``cr2_width_ratio`` are the
    ratio's own (:func:`odds_ratios`). Empty when the fit leaves either level out, and without an
    interval when it gives either none or the ratio's standard error rests on fewer than
    ``MIN_EFFECTIVE_DF`` effective degrees of freedom."""
    from scipy import stats

    z = float(stats.norm.ppf(0.975))
    columns = [f"{predictor}={name}" for name in (level, against)]
    if any(column in [*fit.separated, *fit.aliased] for column in columns):
        return dict.fromkeys(
            ("ratio", "ratio_low", "ratio_high", "p_value", "effective_df", "cr2_width_ratio"),
            np.nan,
        )
    present = [column for column in columns if column in fit.params.index]
    weights = pd.Series(
        [1.0 if column == columns[0] else -1.0 for column in present], index=present, dtype=float
    )
    estimate, se, df, cr2_se = _combination(fit, weights)
    return {
        "ratio": float(np.exp(estimate)),
        "ratio_low": float(np.exp(estimate - z * se)),
        "ratio_high": float(np.exp(estimate + z * se)),
        "p_value": float(2 * stats.norm.sf(abs(estimate / se))) if se > 0 else np.nan,
        "effective_df": df,
        "cr2_width_ratio": _width_ratio(df, cr2_se, se),
    }


def level_ratios(
    fits: dict[str, Fit], pairs: tuple[tuple[str, str, str], ...] = LEVEL_PAIRS
) -> pd.DataFrame:
    """For each fit in ``fits`` (keyed by stratum: the full model as ``ALL_ZONES``, each zone fitted
    apart by its name) and each pair of ``pairs``, the two odds ratios and the ratio of the first
    to the second (:func:`level_ratio`). An interval of that ratio that includes 1 means the data
    cannot tell the two levels apart in that fit. A level the fit leaves out has no odds ratio, and
    its pair no ratio."""
    records = []
    for stratum, fit in fits.items():
        table = odds_ratios(fit, left_out=True).set_index(["predictor", "level"])
        for predictor, level, against in pairs:
            odds = {
                name: float(table.loc[(predictor, name), "odds_ratio"])
                if (predictor, name) in table.index
                else 1.0
                for name in (level, against)
            }
            records.append(
                {
                    "outcome": fit.outcome,
                    "stratum": stratum,
                    "predictor": predictor,
                    "level": level,
                    "against": against,
                    "odds_ratio_level": odds[level],
                    "odds_ratio_against": odds[against],
                    **level_ratio(fit, predictor, level, against),
                    "n": fit.n,
                    "events": fit.events,
                }
            )
    return pd.DataFrame.from_records(records)


# The crash types that mostly have one vehicle, while their reference, a side or front-side
# collision, has two or more. The number of vehicles is a predictor, so a crash type's own odds
# ratio compares crashes of as many vehicles, which these types and the reference hardly ever are.
ONE_VEHICLE_TYPES: tuple[str, ...] = ("pedestrian struck", "run-off or overturn")
ONE_VEHICLE = "1 vehicle"


def one_vehicle_types(
    frame: pd.DataFrame, fits: dict[str, Fit], types: tuple[str, ...] = ONE_VEHICLE_TYPES
) -> pd.DataFrame:
    """The odds ratio of each crash type in ``types`` with one vehicle against the reference crash
    type with two, the reference number of vehicles, in each fit of ``fits`` (keyed by stratum, as
    in :func:`level_ratios`): ``exp(b_type + b_one_vehicle)``, with its 95% interval from the fit's
    covariance, ``var(a) + var(b) + 2 cov(a, b)``. ``odds_ratio_same_vehicles`` is the crash type's
    own, at the same number of vehicles, and ``share_one_vehicle`` and ``share_one_vehicle_against``
    are the shares of the two types' crashes with one vehicle. The interval follows the rules of
    :func:`odds_ratios`, with the sum's own ``effective_df`` and ``cr2_width_ratio``."""
    from scipy import stats

    z = float(stats.norm.ppf(0.975))
    against = str(frame.crash_type.cat.categories[0])
    records = []
    for stratum, fit in fits.items():
        rows = frame if stratum == ALL_ZONES else zone_rows(frame, stratum)
        one = rows.vehicles == ONE_VEHICLE
        shares = {level: float(one[rows.crash_type == level].mean()) for level in (against, *types)}
        for level in types:
            columns = [f"crash_type={level}", f"vehicles={ONE_VEHICLE}"]
            estimate, se, df, cr2_se = np.nan, np.nan, np.nan, np.nan
            if all(column in fit.params.index for column in columns):
                estimate, se, df, cr2_se = _combination(fit, pd.Series(1.0, index=columns))
            records.append(
                {
                    "outcome": fit.outcome,
                    "stratum": stratum,
                    "level": level,
                    "against": against,
                    "crashes": int((rows.crash_type == level).sum()),
                    "share_one_vehicle": shares[level],
                    "share_one_vehicle_against": shares[against],
                    "odds_ratio_same_vehicles": float(np.exp(fit.params.get(columns[0], np.nan))),
                    "odds_ratio": float(np.exp(estimate)),
                    "or_low": float(np.exp(estimate - z * se)),
                    "or_high": float(np.exp(estimate + z * se)),
                    "effective_df": df,
                    "cr2_width_ratio": _width_ratio(df, cr2_se, se),
                }
            )
    return pd.DataFrame.from_records(records)


def zone_strata(
    frame: pd.DataFrame, outcome: str = "fatal", fits: dict[str, Fit] | None = None
) -> pd.DataFrame:
    """The full model fitted on urban streets alone and on interurban roads alone.

    The model has main effects only, so each crash type has one odds ratio for every location,
    an average over the zones weighted by where the outcome falls. Fitted apart, each zone has
    its own. Each zone's fit leaves out the crashes ``ZONE_LEAVE_OUT`` names (:func:`zone_rows`),
    and each predictor is set against its first level left there, with the crashes of any level
    left out because they all share one outcome (``reference`` names them for every row,
    :func:`reference_levels`): the full model's reference, except the road types on interurban
    roads, set against conventional roads. One row per stratum and non-reference level (year
    aside), empty for a level the fit leaves out, with the crashes fitted (``n``), those with the
    outcome (``events``) and their share of all such crashes in ``frame`` (``share_of_events``).
    Each stratum's fit is stored in ``fits`` when one is passed, for :func:`level_ratios`.
    """
    total = int(frame[outcome].sum())
    parts = []
    for stratum, drop in ZONE_STRATA.items():
        rows = zone_rows(frame, stratum)
        _check_left_out(stratum, frame[(frame.zone == stratum) & ~frame.index.isin(rows.index)])
        predictors = tuple(name for name in features.PREDICTORS if name not in drop)
        fit = fit_severity(rows, outcome, predictors, name=f"{stratum} alone")
        if fits is not None:
            fits[stratum] = fit
        table = odds_ratios(fit, left_out=True)
        table = table[table.predictor != "year"].copy()
        table.insert(1, "stratum", stratum)
        # The levels whose crashes each odds ratio is set against in this stratum.
        table.insert(
            int(table.columns.get_loc("level")) + 1,
            "reference",
            [reference_levels(rows, fit, predictor) for predictor in table.predictor],
        )
        table["crashes"] = [
            int((rows[predictor] == level).sum())
            for predictor, level in zip(table.predictor, table.level)
        ]
        table["is_nuisance"] = table.level.map(features.is_nuisance)
        table["n"] = fit.n
        table["events"] = fit.events
        table["share_of_events"] = fit.events / total
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def _profile_design(frame: pd.DataFrame, fit: Fit, settings: dict[str, str]) -> pd.DataFrame:
    row = {"intercept": 1.0}
    for column in fit.columns:
        row[column] = 0.0
    for name in fit.predictors:
        level = settings.get(name)
        if name == "year" and level is None:
            level = PROFILE_YEAR
        if level is None or level == str(frame[name].cat.categories[0]):
            continue
        column = f"{name}={level}"
        if column not in row:
            raise ValueError(f"profile level not in the model: {column}")
        row[column] = 1.0
    return pd.DataFrame([row])


def profiles(frame: pd.DataFrame, fits: dict[str, Fit]) -> pd.DataFrame:
    """Predicted probability of each outcome for the named crash profiles in ``PROFILE_YEAR`` (the
    ``year`` column, when the fits have a year term), one column per outcome named by what it is
    (``features.outcome_column``). Beside them, the ``crashes`` of the frame with the circumstances
    the profile names, whatever their others, and the share of these with each outcome
    (``recorded_`` and its column): the fits are main effects, so they can miss a combination."""
    has_year = any("year" in fit.predictors for fit in fits.values())
    records = []
    for name, settings in PROFILES.items():
        record: dict[str, object] = {"profile": name}
        if has_year:
            record["year"] = int(settings.get("year", PROFILE_YEAR))
        named = np.ones(len(frame), dtype=bool)
        for predictor, level in settings.items():
            if predictor != "year":
                named &= frame[predictor].eq(level).to_numpy(dtype=bool)
        for outcome, fit in fits.items():
            value = float(predict(fit, _profile_design(frame, fit, settings))[0])
            record[features.outcome_column(outcome)] = value
        record["crashes"] = int(named.sum())
        for outcome in fits:
            column = f"recorded_{features.outcome_column(outcome)}"
            record[column] = float(frame.loc[named, outcome].mean())
        records.append(record)
    return pd.DataFrame.from_records(records)


def label_outcomes(table: pd.DataFrame) -> pd.DataFrame:
    """``table`` with an ``outcome_label`` column after ``outcome`` (``features.OUTCOME_LABELS``),
    so that "serious" in a result table reads as the death or hospitalisation it is."""
    if "outcome" not in table or "outcome_label" in table:
        return table
    out = table.copy()
    labels = out.outcome.map(features.OUTCOME_LABELS)
    if labels.isna().any():
        raise ValueError(f"outcomes without a label: {sorted(set(out.outcome[labels.isna()]))}")
    out.insert(out.columns.get_loc("outcome") + 1, "outcome_label", labels)
    return out


# --------------------------------------------------------- adverse conditions, tested

# The levels the severity page leads with: conditions a reader would expect to make a crash worse,
# whose adjusted odds of a fatal outcome are below the reference.
ADVERSE_LEVELS: tuple[tuple[str, str], ...] = (
    ("weather", "rain"),
    ("surface", "wet"),
    ("junction", "at a junction"),
)

# Model variants that test the two obvious explanations: that weather and surface are measuring
# each other (each left out in turn), and that the effect is really about where adverse weather
# falls (interurban roads and urban streets fitted apart).
ADVERSE_VARIANTS: dict[str, dict[str, object]] = {
    "full": {"label": "Full model", "drop": (), "subset": None, "levels": ADVERSE_LEVELS},
    "no_surface": {
        "label": "Without road surface",
        "drop": ("surface",),
        "subset": None,
        "levels": ADVERSE_LEVELS,
    },
    "no_weather": {
        "label": "Without weather",
        "drop": ("weather",),
        "subset": None,
        "levels": ADVERSE_LEVELS,
    },
    "interurban": {
        "label": "Interurban roads only",
        "drop": ("zone",),
        "subset": ("zone", "interurban road"),
        "levels": ADVERSE_LEVELS,
    },
    "street": {
        "label": "Urban streets only",
        "drop": ("zone", "road"),
        "subset": ("zone", "street"),
        "levels": ADVERSE_LEVELS,
    },
}


def adverse_conditions(frame: pd.DataFrame, outcome: str = "fatal") -> pd.DataFrame:
    """The adverse-condition odds ratios refitted under each variant of ``ADVERSE_VARIANTS``.

    Weather and road surface describe overlapping things (it rains, the road is wet), so a model
    carrying both can be splitting one effect between two predictors. Dropping each in turn says
    whether either result depends on the other. The two subsets say whether the result is really
    about *where* adverse weather falls: a stratified fit holds the road context fixed by
    construction instead of adjusting for it. ``effective_df`` and ``cr2_width_ratio`` are as in
    :func:`odds_ratios`.
    """
    records = []
    for key, spec in ADVERSE_VARIANTS.items():
        drop = tuple(spec["drop"])  # type: ignore[arg-type]
        subset = spec["subset"]
        rows = frame
        if subset is not None:
            column, level = subset  # type: ignore[misc]
            if column == "zone":
                # A zone fitted apart, leaving out what :func:`zone_rows` leaves out, as in
                # :func:`zone_strata`.
                rows = zone_rows(frame, str(level))
            else:
                rows = _drop_unused(frame[frame[column] == level])
        predictors = tuple(name for name in features.PREDICTORS if name not in drop)
        fit = fit_severity(rows, outcome, predictors=predictors, name=f"variant {key!r}")
        table = odds_ratios(fit, left_out=True).set_index(["predictor", "level"])
        for predictor, level in spec.get("levels", ADVERSE_LEVELS):  # type: ignore[attr-defined]
            if predictor in drop or (predictor, level) not in table.index:
                continue
            row = table.loc[(predictor, level)]
            crashes = int((rows[predictor] == level).sum())
            records.append(
                {
                    "outcome": outcome,
                    "variant": key,
                    "variant_label": spec["label"],
                    "predictor": predictor,
                    "predictor_label": features.PREDICTOR_LABELS[predictor],
                    "level": level,
                    "n_crashes": len(rows),
                    "n_level": crashes,
                    "odds_ratio": float(row.odds_ratio),
                    "or_low": float(row.or_low),
                    "or_high": float(row.or_high),
                    "effective_df": float(row.effective_df),
                    "cr2_width_ratio": float(row.cr2_width_ratio),
                }
            )
    return pd.DataFrame.from_records(records)


def _refuse_thin_reference(
    frame: pd.DataFrame,
    design: pd.DataFrame,
    y: np.ndarray,
    where: str,
    predictors: tuple[str, ...],
) -> None:
    """Stop when a predictor's reference level holds fewer than ``MIN_REFERENCE_CRASHES`` crashes
    with the outcome, or fewer than that without it.

    Every other level of that predictor is set against it. Where its crashes all share one
    outcome, none of them has a finite odds ratio: the iterations stop where the likelihood
    flattens, at log odds ratios of about 12 whose standard errors differ from one machine to
    another. Where one or two crashes differ, every level's odds ratio is finite and rests on them,
    and neither check of :func:`_check_fit` sees it. The crashes at the reference include those
    of the levels left out as separated, which count as the reference; the message names the fit
    (``where``) and every level whose crashes are there. The caller must leave those crashes out or
    set the levels against another (``ZONE_LEAVE_OUT`` does the first for the zones fitted apart).
    A predictor with no column left drops out of the fit and is passed over."""
    columns = list(design.columns)
    for name in predictors:
        own = [column for column in columns if column.startswith(f"{name}=")]
        if not own:
            continue
        at_reference = ~design[own].to_numpy(dtype=bool).any(axis=1)
        crashes = int(at_reference.sum())
        events = int(y[at_reference].sum())
        if crashes and min(events, crashes - events) < MIN_REFERENCE_CRASHES:
            present = set(frame[name].to_numpy()[at_reference])
            levels = [str(level) for level in frame[name].cat.categories if level in present]
            if events in (0, crashes):
                share = "none" if events == 0 else "all"
                reason = "so its other levels have no finite odds ratio against them"
            else:
                few_with = events < crashes - events
                share = f"only {events}" if few_with else f"all but {crashes - events}"
                reason = (
                    f"fewer than {MIN_REFERENCE_CRASHES} {'with' if few_with else 'without'} it, "
                    "too few to set its other levels against"
                )
            raise ValueError(
                f"{where}: {share} of the {crashes:,} crashes at the reference of {name} "
                f"({', '.join(repr(level) for level in levels)}) "
                f"{'has' if share == 'only 1' else 'have'} the outcome, {reason}: leave those "
                "crashes out or set the levels against another"
            )


# --------------------------------------------------------------------------- recording regime


def _drop_unused(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(
        **{
            name: frame[name].cat.remove_unused_categories()
            for name in frame.columns
            if isinstance(frame[name].dtype, pd.CategoricalDtype)
        }
    )


def recording_regime(
    frame: pd.DataFrame,
    provinces: tuple[str, ...] = features.CATALAN_PROVINCES,
    predictors: tuple[str, ...] | None = None,
    regimes: dict[str, Regime] | None = None,
) -> pd.DataFrame:
    """How the missing-state levels split between ``provinces`` (Cataluña's) and the rest of Spain,
    and where each level's crashes are.

    One row per predictor and nuisance level present in ``frame``: its crashes in each part, the
    share of each part's crashes it holds, the share of the level's crashes that are in
    ``provinces``, the share in each of ``REGIMES`` (``share_in_<regime>``), and the province-year
    with more of the level's crashes than any other (``main_province``, ``main_year``) with its
    share of them.
    Counted from the model frame, so from the same processed crash table the models are fitted
    to; the Catalan "not read" levels hold every Catalan crash and no other, and crash type's holds
    Barcelona city's.
    """
    regimes = REGIMES if regimes is None else regimes
    in_regime = {key: regime.rows(frame) for key, regime in regimes.items()}
    inside = frame.province.isin(provinces)
    n_inside, n_outside = int(inside.sum()), int((~inside).sum())
    records = []
    for name in predictors or tuple(features.PREDICTORS):
        if name not in frame:
            continue
        for level in frame[name].cat.categories:
            if not features.is_nuisance(level):
                continue
            at_level = frame[name] == level
            a, b = int((at_level & inside).sum()), int((at_level & ~inside).sum())
            if a + b == 0:
                continue
            places = frame.loc[at_level].groupby(["province", "crash_year"]).size()
            main_province, main_year = places.idxmax()
            records.append(
                {
                    "predictor": name,
                    "predictor_label": features.PREDICTOR_LABELS.get(name, name),
                    "level": str(level),
                    "crashes": a + b,
                    "crashes_catalonia": a,
                    "crashes_elsewhere": b,
                    "share_of_catalan_crashes": a / n_inside if n_inside else np.nan,
                    "share_of_other_crashes": b / n_outside if n_outside else np.nan,
                    "catalan_share_of_level": a / (a + b),
                    "catalan_share_of_all_crashes": n_inside / (n_inside + n_outside),
                    **{
                        f"share_in_{key}": float((at_level & rows).sum() / (a + b))
                        for key, rows in in_regime.items()
                    },
                    "main_province": str(main_province),
                    "main_year": int(main_year),
                    "main_province_year_share": float(places.max() / (a + b)),
                }
            )
    return pd.DataFrame.from_records(records)


@dataclass(frozen=True)
class Regime:
    """Records that code some fields their own way (data.html's coding breaks): the crashes of
    ``provinces``, of one ``municipality`` if given, up to ``last_year`` if given; or, with
    ``mark``, those a True-or-False column of the model frame marks (``features.LOW_JUNCTION``)."""

    label: str
    provinces: tuple[str, ...] = ()
    municipality: str | None = None
    last_year: int | None = None
    mark: str | None = None

    def rows(self, frame: pd.DataFrame) -> pd.Series:
        if self.mark is not None:
            return frame[self.mark].astype(bool)
        out = frame.province.isin(self.provinces)
        if self.municipality is not None:
            out &= frame.municipality.eq(self.municipality)
        if self.last_year is not None:
            out &= frame.crash_year.le(self.last_year)
        return out


# The regimes the regressions are refitted without (:func:`regime_refits`). The Catalan records
# fill some fields in according to the outcome, and the model leaves those unread there; the
# Basque Country's records code crash type, weather, road surface and alignment their own way in
# some years; Madrid city's records of 2016-2018 code almost no head-on or side collision, give
# weather and other fields "not specified" (999) en bloc and hold most of the urban-motorway zone;
# Andalusia's records of 2016-2018 hold most of the weather and surface "unknown" outside the
# Basque Country.
REGIMES: dict[str, Regime] = {
    "catalonia": Regime("Catalonia (the four provinces)", features.CATALAN_PROVINCES),
    "basque_country": Regime("Basque Country", features.BASQUE_PROVINCES),
    "madrid_city_2016_2018": Regime(
        "Madrid city, 2016–2018",
        ("28",),
        features.MADRID_CITY,
        last_year=features.EARLY_REGIME_LAST_YEAR,
    ),
    "andalusia_2016_2018": Regime(
        "Andalusia, 2016–2018",
        features.ANDALUSIAN_PROVINCES,
        last_year=features.EARLY_REGIME_LAST_YEAR,
    ),
}
# Two fields that single cities' records code their own way in some years, found by the rules of
# ``features.city_coding_table``. The model reads both as recorded, and ``q3_regime_sensitivity``
# sets its odds ratios beside those refitted without the crashes concerned.
CITY_REGIMES: dict[str, Regime] = {
    "low_junction_years": Regime(
        "Cities whose share of crashes at a junction jumps, in the years it is low",
        mark=features.LOW_JUNCTION,
    ),
    "hour_zero_filled": Regime(
        "Crashes at hour 0 where a city's records give it to crashes with no hour",
        mark=features.HOUR_FILLED,
    ),
}


def _within(estimate: pd.Series, low: pd.Series, high: pd.Series) -> pd.Series:
    """Whether each estimate lies inside the interval beside it: False for an estimate that is
    missing, and empty where there is no interval to set it against."""
    inside = ((estimate >= low) & (estimate <= high)).astype("boolean")
    return inside.mask(low.isna() | high.isna())


def regime_refits(
    frame: pd.DataFrame,
    fits: dict[str, Fit],
    regimes: dict[str, Regime] | None = None,
    location_fits: dict[str, Fit] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every odds ratio and location contrast of the full models beside the same models refitted
    without the crashes of each of ``regimes`` (by default ``REGIMES``).

    A recording regime could lean on the coefficients through the fields the model reads. Each
    refit drops one regime's crashes and keeps the specification, so ``odds_ratio_without /
    odds_ratio`` says how much a coefficient moves when that regime is out of the data. Returns
    (odds ratios, location contrasts). In the first, year terms and reference rows are left out
    and nuisance levels kept and flagged, a level the full model leaves out with its odds ratio
    empty. The second reads the locations from the models with zone and road type as one factor
    (:func:`location_contrasts`): ``location_fits``, those fitted on ``frame`` by outcome (fitted
    here when not given, and the second table empty when given empty), beside the same refitted
    without the regime's crashes, a location with
    too few crashes left among the rest pooled and not estimated; ``crashes_in_regime`` counts the
    location's crashes that the refit leaves out. In both, ``within_full_interval`` says whether
    the refit's odds ratio lies inside the full model's interval: False where the refit does not
    estimate it, empty where the full model gives no interval to set it against.
    """
    if location_fits is None:
        location_fits = {
            outcome: fit_locations(frame, outcome, fit.predictors)[1]
            for outcome, fit in fits.items()
            if {"zone", "road"} <= set(fit.predictors)
        }
    located = with_location(frame) if location_fits else frame
    coefficients, locations = [], []
    for key, regime in (regimes or REGIMES).items():
        inside = regime.rows(frame)
        kept = _drop_unused(frame[~inside])
        for outcome, full in fits.items():
            name = f"without {regime.label}"
            refit = fit_severity(kept, outcome, full.predictors, name=name)
            base = odds_ratios(full, left_out=True).set_index(["predictor", "level"])
            other = odds_ratios(refit, left_out=True).set_index(["predictor", "level"])
            for (predictor, level), row in base.iterrows():
                if predictor == "year":
                    continue
                got = other.loc[(predictor, level)] if (predictor, level) in other.index else None
                coefficients.append(
                    {
                        "regime": key,
                        "regime_label": regime.label,
                        "outcome": outcome,
                        "predictor": predictor,
                        "predictor_label": row.predictor_label,
                        "level": level,
                        "is_nuisance": features.is_nuisance(level),
                        "odds_ratio": float(row.odds_ratio),
                        "or_low": float(row.or_low),
                        "or_high": float(row.or_high),
                        "odds_ratio_without": np.nan if got is None else float(got.odds_ratio),
                        "or_low_without": np.nan if got is None else float(got.or_low),
                        "or_high_without": np.nan if got is None else float(got.or_high),
                        "crashes": int((frame[predictor] == level).sum()),
                        "crashes_without": int((kept[predictor] == level).sum()),
                        "n": full.n,
                        "n_without": refit.n,
                    }
                )
            if outcome not in location_fits:
                continue
            full_contrasts = location_contrasts(located, location_fits[outcome])
            full_contrasts = full_contrasts.set_index(["zone", "road"])
            refit_contrasts = location_contrasts(
                *fit_locations(kept, outcome, full.predictors, name=name)
            )
            refit_contrasts = refit_contrasts.set_index(["zone", "road"])
            cells = frame[inside].groupby(["zone", "road"], observed=True).size()
            for (zone, road), row in full_contrasts.iterrows():
                if bool(row.is_reference):
                    continue
                got = (
                    refit_contrasts.loc[(zone, road)]
                    if (zone, road) in refit_contrasts.index
                    else None
                )
                locations.append(
                    {
                        "regime": key,
                        "regime_label": regime.label,
                        "outcome": outcome,
                        "zone": zone,
                        "road": road,
                        "crashes": int(row.crashes),
                        "crashes_in_regime": int(cells.get((zone, road), 0)),
                        "odds_ratio": float(row.odds_ratio),
                        "or_low": float(row.or_low),
                        "or_high": float(row.or_high),
                        "odds_ratio_without": np.nan if got is None else float(got.odds_ratio),
                        "or_low_without": np.nan if got is None else float(got.or_low),
                        "or_high_without": np.nan if got is None else float(got.or_high),
                    }
                )
    out = []
    for table in (pd.DataFrame.from_records(coefficients), pd.DataFrame.from_records(locations)):
        if table.empty:
            out.append(table)
            continue
        table["ratio_without_to_full"] = table.odds_ratio_without / table.odds_ratio
        table["within_full_interval"] = _within(
            table.odds_ratio_without, table.or_low, table.or_high
        )
        out.append(table)
    return out[0], out[1]


def regime_sensitivity(
    frame: pd.DataFrame,
    fits: dict[str, Fit],
    regimes: dict[str, Regime] | None = None,
) -> pd.DataFrame:
    """The odds ratios of :func:`regime_refits` alone."""
    return regime_refits(frame, fits, regimes)[0]


def city_year_sensitivity(
    crashes: pd.DataFrame,
    frame: pd.DataFrame,
    fits: dict[str, Fit],
    recorded: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Every odds ratio of the full models beside the same models with the fields left unread in
    some municipality-year-zone cells (``features.city_year_rows``) read as recorded there instead
    (``recorded``, built from ``crashes`` when not given).

    Reading them lets the outcome in through those cells' records, so the comparison shows what
    leaving them unread changes. One row per outcome and level of either fit (year terms and
    reference rows aside): the model's odds ratio and interval, the one read as recorded, their
    ratio, and whether it lies inside the model's interval; a level only one of the two fits has,
    or that a fit leaves out, is kept with that side empty. ``within_model_interval`` is False for
    a level of the model that the reading as recorded lacks, and empty where the model gives no
    interval.
    """
    if recorded is None:
        recorded = features.model_frame(crashes, city_years=False)
    records = []
    for outcome, fit in fits.items():
        refit = fit_severity(
            recorded, outcome, fit.predictors, name="the city-years' fields read as recorded"
        )
        model = odds_ratios(fit, left_out=True).set_index(["predictor", "level"])
        other = odds_ratios(refit, left_out=True).set_index(["predictor", "level"])
        keys = list(dict.fromkeys([*model.index, *other.index]))
        for predictor, level in keys:
            if predictor == "year":
                continue
            row = model.loc[(predictor, level)] if (predictor, level) in model.index else None
            got = other.loc[(predictor, level)] if (predictor, level) in other.index else None

            def value(source: pd.Series | None, column: str) -> float:
                return np.nan if source is None else float(source[column])

            records.append(
                {
                    "outcome": outcome,
                    "predictor": predictor,
                    "predictor_label": features.PREDICTOR_LABELS.get(predictor, predictor),
                    "level": level,
                    "is_nuisance": features.is_nuisance(level),
                    "odds_ratio": value(row, "odds_ratio"),
                    "or_low": value(row, "or_low"),
                    "or_high": value(row, "or_high"),
                    "odds_ratio_as_recorded": value(got, "odds_ratio"),
                    "or_low_as_recorded": value(got, "or_low"),
                    "or_high_as_recorded": value(got, "or_high"),
                    "crashes": int((frame[predictor] == level).sum()),
                    "crashes_as_recorded": int((recorded[predictor] == level).sum()),
                }
            )
    out = pd.DataFrame.from_records(records)
    out["ratio_as_recorded_to_model"] = out.odds_ratio_as_recorded / out.odds_ratio
    out["within_model_interval"] = _within(out.odds_ratio_as_recorded, out.or_low, out.or_high)
    return out
