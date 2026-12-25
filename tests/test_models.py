import re

import numpy as np
import pandas as pd
import pytest

from dgt_stats import dictionary, features, models, source_profile, summaries
from dgt_stats.paths import DGT_PROCESSED_CRASHES, PROJECT_ROOT, TABLES_DIR

# The provinces of the frames below: enough for every level to have an interval
# (``models.MIN_EVENT_PROVINCES``) unless a test puts its crashes in a few of them.
PROVINCES = [str(i) for i in range(1, 31)]


def _synthetic(n: int = 40_000, seed: int = 7) -> pd.DataFrame:
    """Two predictors with known effects: level b doubles the odds, level c halves them.

    Seeded per call, so a test's data do not depend on which tests ran before it.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.choice(["a", "b", "c"], size=n, p=[0.5, 0.3, 0.2])
    x2 = rng.choice(["p", "q"], size=n)
    log_odds = -2.5 + np.log(2) * (x1 == "b") + np.log(0.5) * (x1 == "c") + 0.4 * (x2 == "q")
    y = rng.random(n) < 1 / (1 + np.exp(-log_odds))
    return pd.DataFrame(
        {
            "crash_year": rng.choice([2016, 2017, 2023, 2024], size=n),
            "province": rng.choice(PROVINCES, size=n),
            "fatal": y,
            "serious": y,
            "x1": pd.Categorical(x1, categories=["a", "b", "c"], ordered=True),
            "x2": pd.Categorical(x2, categories=["p", "q"], ordered=True),
        }
    )


def test_fit_recovers_known_odds_ratios() -> None:
    frame = _synthetic()
    fit = models.fit_severity(frame, "fatal", ("x1", "x2"))
    table = models.odds_ratios(fit).set_index("level")
    assert table.loc["b", "odds_ratio"] == pytest.approx(2.0, rel=0.15)
    assert table.loc["c", "odds_ratio"] == pytest.approx(0.5, rel=0.2)
    assert (table.or_low < table.odds_ratio).all() and (table.odds_ratio < table.or_high).all()
    assert fit.events == int(frame.fatal.sum())


def _with_held_levels() -> pd.DataFrame:
    """:func:`_synthetic` with a third predictor. Its levels "few" and "enough" have crashes in
    every province, "few" with deaths in one province fewer than an interval needs and "enough"
    with deaths in exactly as many."""
    frame = _synthetic()
    level = np.random.default_rng(17).choice(
        ["base", "few", "enough"], size=len(frame), p=[0.6, 0.2, 0.2]
    )
    for name, held in (
        ("few", models.MIN_EVENT_PROVINCES - 1),
        ("enough", models.MIN_EVENT_PROVINCES),
    ):
        beyond = frame.fatal & ~frame.province.isin(PROVINCES[:held])
        level = np.where((level == name) & beyond, "base", level)
    levels = ["base", "few", "enough"]
    return frame.assign(x3=pd.Categorical(level, categories=levels, ordered=True))


def test_a_level_with_the_outcome_in_few_provinces_has_an_estimate_and_no_interval() -> None:
    frame = _with_held_levels()
    names = ("x1", "x2", "x3")
    # The rule counts the provinces of the deaths, not those of the crashes, which are everywhere.
    crashes = frame.groupby("x3", observed=True).province.nunique()
    deaths = frame[frame.fatal].groupby("x3", observed=True).province.nunique()
    assert set(crashes) == {len(PROVINCES)}
    assert (deaths["few"], deaths["enough"]) == (
        models.MIN_EVENT_PROVINCES - 1,
        models.MIN_EVENT_PROVINCES,
    )
    fit = models.fit_severity(frame, "fatal", names)
    assert fit.without_interval == ["x3=few"]
    interval = ["se", "or_low", "or_high", "p_value"]
    table = models.odds_ratios(fit).set_index("level")
    assert table.loc["few", interval].isna().all()
    assert table.drop(index="few")[interval].notna().all(axis=None)
    coefficients = models.coefficient_table(frame, fit).set_index("level")
    assert coefficients.loc["few", interval].isna().all()
    assert np.isfinite(coefficients.loc["few", "odds_ratio"])
    # Its estimate is the likelihood's, and a fit without clusters gives every level its interval.
    plain = models.fit_severity(frame, "fatal", names, cluster=None)
    assert np.allclose(fit.params, plain.params)
    assert plain.without_interval == [] and plain.cov.notna().all(axis=None)
    # Its row and column of the covariance are empty and every other value is the sandwich's.
    matrix = models.design_matrix(frame, names).to_numpy()
    y = frame.fatal.astype(float).to_numpy()
    _, probability, bread = models._irls(matrix, y)
    groups = pd.factorize(frame.province)[0]
    scores = models._cluster_scores(matrix, y - probability, groups)
    factor = models._small_sample(len(frame), matrix.shape[1], len(PROVINCES))
    sandwich = pd.DataFrame(
        factor * bread @ (scores.T @ scores) @ bread, index=fit.cov.index, columns=fit.cov.columns
    )
    others = fit.cov.columns.drop("x3=few")
    assert fit.cov.loc["x3=few"].isna().all() and fit.cov["x3=few"].isna().all()
    assert np.allclose(fit.cov.loc[others, others], sandwich.loc[others, others], rtol=1e-12)
    # A ratio of two levels' odds ratios has an interval only where both have one.
    against_few = models.level_ratio(fit, "x3", "enough", "few")
    assert against_few["ratio"] == pytest.approx(
        table.loc["enough", "odds_ratio"] / table.loc["few", "odds_ratio"]
    )
    assert np.isnan([against_few[name] for name in ("ratio_low", "ratio_high", "p_value")]).all()
    assert np.isfinite(list(models.level_ratio(fit, "x3", "enough", "base").values())).all()


def _uneven() -> pd.DataFrame:
    """A small frame in nine provinces of very different sizes."""
    frame = _synthetic(1_800, seed=11)
    sizes = np.array([400, 330, 260, 220, 200, 150, 120, 80, 40])
    return frame.assign(province=np.repeat([str(i + 1) for i in range(len(sizes))], sizes))


def test_the_effective_degrees_of_freedom_are_those_of_the_explicit_vectors() -> None:
    # The bias-reduced standard error and Bell and McCaffrey's degrees of freedom worked out
    # crash by crash: each province's residuals scaled by the inverse square root of what the fit
    # leaves of them, and the variance of the estimator when the crashes are independent.
    frame = _uneven()
    names = ("x1", "x2")
    fit = models.fit_severity(frame, "fatal", names)
    design = models.design_matrix(frame, names)
    matrix = design.to_numpy()
    probability = models.predict(fit, design)
    root = np.sqrt(probability * (1 - probability))
    weighted = matrix * root[:, None]
    residual = (frame.fatal.to_numpy(dtype=float) - probability) / root
    bread = np.linalg.inv(weighted.T @ weighted)
    hat = weighted @ bread @ weighted.T
    groups = [np.flatnonzero(frame.province == name) for name in frame.province.unique()]

    def explicit(contrast: np.ndarray) -> tuple[float, float]:
        vectors, total = [], 0.0
        for rows in groups:
            values, axes = np.linalg.eigh(np.eye(len(rows)) - hat[np.ix_(rows, rows)])
            scaled = (axes / np.sqrt(values)) @ axes.T @ (weighted[rows] @ bread @ contrast)
            total += float(scaled @ residual[rows]) ** 2
            vectors.append((np.eye(len(frame))[:, rows] - hat[:, rows]) @ scaled)
        products = np.array(vectors) @ np.array(vectors).T
        return float(np.trace(products) ** 2 / np.sum(products**2)), float(np.sqrt(total))

    assert fit.effective is not None
    for position, column in enumerate(design.columns):
        df, se = explicit(np.eye(matrix.shape[1])[position])
        assert fit.effective.df[column] == pytest.approx(df, rel=1e-9)
        assert fit.effective.cr2_se[column] == pytest.approx(se, rel=1e-9)
    # The ratio of two levels has its own, not either level's.
    against = np.array([0.0, 1.0, -1.0, 0.0])
    ratio = models.level_ratio(fit, "x1", "b", "c")
    df, _ = explicit(against)
    assert ratio["effective_df"] == pytest.approx(df, rel=1e-9)
    assert min(abs(df - fit.effective.df[column]) for column in ("x1=b", "x1=c")) > 0.01


def test_even_provinces_give_one_degree_of_freedom_fewer_than_their_number() -> None:
    # The mean of ten provinces of the same size, each of the same weight.
    n, provinces = 1_000, 10
    groups = np.repeat(np.arange(provinces), n // provinces)
    weights = np.full(n, 0.09)
    ones = np.ones((n, 1))
    information = models._cluster_information(ones, weights, groups)
    assert information.sum() == pytest.approx(n * 0.09)
    scores = np.random.default_rng(2).normal(size=(provinces, 1))
    scores -= scores.mean()
    bread = np.linalg.inv(information.sum(axis=0))
    df, se = models._effective(bread, information, scores, np.eye(1))
    assert df[0] == pytest.approx(provinces - 1)
    # The bias-reduced variance is then the usual one of a mean of ten provinces' means.
    means = scores[:, 0] / (n / provinces * 0.09)
    assert se[0] == pytest.approx(means.std(ddof=1) / np.sqrt(provinces))
    # A term that one province alone determines tells nothing of how provinces differ.
    alone = np.column_stack([ones[:, 0], groups == 0]).astype(float)
    information = models._cluster_information(alone, weights, groups)
    bread = np.linalg.inv(information.sum(axis=0))
    scores = np.column_stack([scores[:, 0], np.zeros(provinces)])
    df, se = models._effective(bread, information, scores, np.eye(2))
    assert df[0] == pytest.approx(provinces - 2) and np.isfinite(se).all()


def _with_a_level_in_two_provinces() -> pd.DataFrame:
    """:func:`_synthetic` with a third predictor whose level "two places" has deaths in every
    province but nearly all of its crashes in two, and whose level "spread" lies everywhere."""
    frame = _synthetic()
    rng = np.random.default_rng(19)
    held = np.where(frame.province.isin(PROVINCES[:2]), 0.8, 0.02)
    level = np.where(rng.random(len(frame)) < held, "two places", "base")
    level = np.where((level == "base") & (rng.random(len(frame)) < 0.2), "spread", level)
    levels = ["base", "two places", "spread"]
    return frame.assign(x3=pd.Categorical(level, categories=levels, ordered=True))


def test_a_level_resting_on_a_few_provinces_has_no_interval_whatever_their_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _with_a_level_in_two_provinces()
    deaths = frame[frame.fatal].groupby("x3", observed=True).province.nunique()
    assert deaths.min() >= models.MIN_EVENT_PROVINCES
    fit = models.fit_severity(frame, "fatal", ("x1", "x2", "x3"))
    assert fit.without_interval == ["x3=two places"]
    interval = ["se", "or_low", "or_high", "p_value", "cr2_width_ratio"]
    table = models.odds_ratios(fit).set_index("level")
    few = table.loc["two places"]
    # Its effective degrees of freedom are published with the odds ratio, and are the reason.
    assert few[interval].isna().all() and np.isfinite(few.odds_ratio)
    assert 1 <= few.effective_df < models.MIN_EFFECTIVE_DF
    others = table.drop(index="two places")
    assert others[interval].notna().all(axis=None)
    assert (others.effective_df >= models.MIN_EFFECTIVE_DF).all()
    # An interval from the bias-reduced standard error and Student's t, beside the published one.
    from scipy import stats

    assert fit.effective is not None
    spread = table.loc["spread"]
    wider = stats.t.ppf(0.975, spread.effective_df) * fit.effective.cr2_se["x3=spread"]
    published = (np.log(spread.or_high) - np.log(spread.or_low)) / 2
    assert spread.cr2_width_ratio == pytest.approx(wider / published)
    # A ratio with that level has no interval either.
    ratio = models.level_ratio(fit, "x3", "spread", "two places")
    assert np.isfinite([ratio["ratio"], ratio["effective_df"]]).all()
    assert np.isnan([ratio[name] for name in ("ratio_low", "ratio_high", "cr2_width_ratio")]).all()
    # A fit without clusters has neither, and every level its interval.
    plain = models.fit_severity(frame, "fatal", ("x1", "x2", "x3"), cluster=None)
    alone = models.odds_ratios(plain)
    assert alone[["effective_df", "cr2_width_ratio"]].isna().all(axis=None)
    assert alone.or_low.notna().all()
    # And one of two levels with an interval each has none when its own degrees of freedom are
    # too few.
    ratio = models.level_ratio(fit, "x1", "b", "c")
    assert np.isfinite(list(ratio.values())).all()
    monkeypatch.setattr(models, "MIN_EFFECTIVE_DF", ratio["effective_df"] + 1)
    ratio = models.level_ratio(fit, "x1", "b", "c")
    assert np.isfinite(ratio["ratio"]) and np.isnan(ratio["ratio_low"])


def _with_left_out_levels(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with two levels no fit can estimate: "d" of x1, a twentieth of the crashes and
    none with a death (separated), and "same" of x3, the crashes of level c (aliased)."""
    rare = np.random.default_rng(23).random(len(frame)) < 0.05
    return frame.assign(
        fatal=frame.fatal & ~rare,
        x1=pd.Categorical(
            np.where(rare, "d", frame.x1.astype(str)),
            categories=["a", "d", "b", "c"],
            ordered=True,
        ),
        x3=pd.Categorical(
            np.where((frame.x1 == "c") & ~rare, "same", "base"),
            categories=["base", "same"],
            ordered=True,
        ),
    )


def test_the_levels_a_fit_leaves_out_keep_their_places_with_empty_cells() -> None:
    frame = _with_left_out_levels(_synthetic())
    fit = models.fit_severity(frame, "fatal", ("x1", "x2", "x3"))
    assert (fit.separated, fit.aliased) == (["x1=d"], ["x3=same"])
    assert fit.levels == ["x1=d", "x1=b", "x1=c", "x2=q", "x3=same"]
    assert models.left_out_levels(fit) == {"x1": ["d"], "x3": ["same"]}
    values = ["log_odds", "se", "odds_ratio", "or_low", "or_high", "p_value"]
    table = models.odds_ratios(fit, left_out=True)
    assert list(table.predictor + "=" + table.level) == fit.levels
    gone = table.level.isin(["d", "same"])
    assert table[gone][values].isna().all(axis=None)
    assert table[~gone][values].notna().all(axis=None)
    pd.testing.assert_frame_equal(
        models.odds_ratios(fit), table[~gone].reset_index(drop=True), check_exact=True
    )
    coefficients = models.coefficient_table(frame, fit)
    assert list(coefficients.level) == ["a", "d", "b", "c", "p", "q", "base", "same"]
    # The separated level's crashes count with the reference; the repeated level's do not: the
    # level they repeat has their term.
    assert models.reference_levels(frame, fit, "x1") == "a; d"
    assert models.reference_levels(frame, fit, "x2") == "p"
    assert models.reference_levels(frame, fit, "x3") == "base"
    # A pair with either level has no ratio.
    ratios = models.level_ratios(
        {"all zones": fit}, (("x1", "b", "d"), ("x1", "b", "c"))
    ).set_index("against")
    assert ratios.loc["d", ["odds_ratio_against", "ratio", "ratio_low", "ratio_high"]].isna().all()
    assert ratios.loc["d", "odds_ratio_level"] == pytest.approx(ratios.loc["c", "odds_ratio_level"])
    assert ratios.loc["c"].notna().all()


def test_coefficient_table_and_predictions() -> None:
    frame = _synthetic(20_000)
    fit = models.fit_severity(frame, "fatal", ("x1", "x2"), cluster=None)
    table = models.coefficient_table(frame, fit)
    assert table.is_reference.sum() == 2 and len(table) == 5
    assert not table.is_nuisance.any()  # no level here stands for a missing value
    assert table.crashes.sum() == 2 * len(frame)
    design = models.design_matrix(frame, ("x1", "x2"))
    assert list(design.columns) == ["intercept", "x1=b", "x1=c", "x2=q"]
    probabilities = models.predict(fit, design)
    assert probabilities.mean() == pytest.approx(frame.fatal.mean(), abs=0.005)


def test_holdout_on_synthetic_years(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _synthetic(30_000)
    monkeypatch.setattr(
        features,
        "PREDICTORS",
        {"x1": {"source": "x1"}, "x2": {"source": "x2"}, "year": {"source": "crash_year"}},
    )
    monkeypatch.setattr(features, "PREDICTOR_LABELS", {"x1": "X1", "x2": "X2", "year": "Year"})
    calibration, summary = models.holdout_check(frame, "fatal", (2023, 2024))
    assert calibration.crashes.sum() == (frame.crash_year >= 2023).sum()
    assert 0.5 < summary.auc.iloc[0] < 1.0
    assert summary.brier.iloc[0] <= summary.brier_train_rate.iloc[0] + 1e-6
    assert summary.brier_skill.iloc[0] == pytest.approx(
        1 - summary.brier.iloc[0] / summary.brier_train_rate.iloc[0]
    )
    # With no missing-value level, folding them away changes nothing and they alone rank nothing.
    assert summary.auc_recorded_only.iloc[0] == pytest.approx(summary.auc.iloc[0])
    assert summary.auc_missing_only.iloc[0] == pytest.approx(0.5)
    # The training fit estimates every level here. With the deaths at level c in the held-out
    # years alone, it leaves that level out, and the summary's last column names it.
    left_out = "levels_left_out_on_training_years"
    assert summary.columns[-1] == left_out and summary[left_out].iloc[0] == ""
    frame["fatal"] = frame.fatal & ~((frame.x1 == "c") & (frame.crash_year < 2023))
    _, summary = models.holdout_check(frame, "fatal", (2023, 2024))
    assert summary[left_out].iloc[0] == "x1: c"
    assert summary.levels_merged_on_training_years.iloc[0] == ""


def test_holdout_measures_what_the_missing_levels_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _synthetic(30_000)
    # A field left unrecorded far more often in fatal crashes: the missing-value level alone
    # ranks crashes, and folding it into the reference loses that.
    rng = np.random.default_rng(3)
    blank = rng.random(len(frame)) < np.where(frame.fatal, 0.5, 0.05)
    frame["x2"] = pd.Categorical(
        np.where(blank, features.UNKNOWN, frame.x2.astype(str)),
        categories=["p", "q", features.UNKNOWN],
        ordered=True,
    )
    monkeypatch.setattr(
        features,
        "PREDICTORS",
        {"x1": {"source": "x1"}, "x2": {"source": "x2"}, "year": {"source": "crash_year"}},
    )
    monkeypatch.setattr(features, "PREDICTOR_LABELS", {"x1": "X1", "x2": "X2", "year": "Year"})
    _, summary = models.holdout_check(frame, "fatal", (2023, 2024))
    row = summary.iloc[0]
    assert row.auc_missing_only > 0.6
    assert row.auc_recorded_only < row.auc


def test_period_refits_fit_the_two_coding_regimes_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _synthetic(40_000)
    # Level b doubles the odds before the break year and does nothing from it, and only in the
    # first six provinces, which stand for the region whose coding changed.
    region = tuple(PROVINCES[:6])
    rng = np.random.default_rng(9)
    late = (frame.crash_year >= 2023) & frame.province.isin(region)
    log_odds = -2.5 + np.log(2) * ((frame.x1 == "b") & ~late) + 0.4 * (frame.x2 == "q")
    frame["fatal"] = rng.random(len(frame)) < 1 / (1 + np.exp(-log_odds))
    monkeypatch.setattr(features, "PREDICTORS", {"x1": {}, "x2": {}})
    monkeypatch.setattr(features, "PREDICTOR_LABELS", {"x1": "X1", "x2": "X2"})
    out = models.period_refits(
        frame, "fatal", break_year=2023, terms=(("x1", "b"),), provinces=region
    ).set_index(["period", "scope"])
    assert set(out.index) == {
        ("before", "all provinces"),
        ("before", "outside Catalonia"),
        ("from", "all provinces"),
        ("from", "outside Catalonia"),
    }
    assert out.loc[("before", "all provinces"), "last_year"] == 2017
    assert out.loc[("from", "all provinces"), "first_year"] == 2023
    assert out.loc[("before", "all provinces"), "odds_ratio"] == pytest.approx(2.0, rel=0.2)
    assert out.loc[("from", "outside Catalonia"), "odds_ratio"] == pytest.approx(2.0, rel=0.25)
    assert (
        out.loc[("from", "all provinces"), "odds_ratio"]
        < out.loc[("from", "outside Catalonia"), "odds_ratio"]
    )
    assert out.loc[("from", "outside Catalonia"), "n"] == int(
        ((frame.crash_year >= 2023) & ~frame.province.isin(region)).sum()
    )
    inside_late = frame[(frame.crash_year >= 2023) & frame.province.isin(region)]
    assert out.loc[("from", "all provinces"), "share_at_level_inside"] == pytest.approx(
        (inside_late.x1 == "b").mean()
    )


def test_the_holdout_scores_every_year_from_the_junction_break() -> None:
    from dgt_stats.paths import MICRODATA_YEARS

    # Split at the first year with the inverted Catalan junction flag, whatever the last year.
    assert models.HOLDOUT_YEARS == tuple(
        year for year in MICRODATA_YEARS if year >= models.JUNCTION_RECODING_YEAR
    )
    assert min(models.HOLDOUT_YEARS) == models.JUNCTION_RECODING_YEAR


def test_the_holdout_scores_the_frame_read_as_recorded_the_same_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _synthetic(30_000)
    monkeypatch.setattr(
        features,
        "PREDICTORS",
        {"x1": {"source": "x1"}, "x2": {"source": "x2"}, "year": {"source": "crash_year"}},
    )
    monkeypatch.setattr(features, "PREDICTOR_LABELS", {"x1": "X1", "x2": "X2", "year": "Year"})
    # The same frame read again gives the same ranking; another frame of other crashes is refused.
    _, summary = models.holdout_check(frame, "fatal", (2023, 2024), city_years_read=frame)
    assert summary.auc_city_years_read.iloc[0] == pytest.approx(summary.auc.iloc[0])
    with pytest.raises(ValueError, match="other crashes"):
        models.holdout_check(frame, "fatal", (2023, 2024), city_years_read=frame.iloc[:-10])


def test_the_covariance_between_two_fits_is_that_of_the_two_stacked_into_one() -> None:
    # Two fits on disjoint crashes in the same provinces, against one fit of every term interacted
    # with the period: the stacked fit's sandwich holds the two fits' covariances on its diagonal
    # blocks and their cross covariance off it, up to the small-sample factors.
    frame = _synthetic(30_000, seed=3)
    later = frame.crash_year >= 2023
    first = models.fit_severity(frame[~later], "fatal", ("x1", "x2"))
    second = models.fit_severity(frame[later], "fatal", ("x1", "x2"))
    cross = models.cross_covariance(first, second)
    design = models.design_matrix(frame, ("x1", "x2"))
    stacked = pd.concat(
        [design.mul(~later, axis=0).add_suffix(" before"), design.mul(later, axis=0)], axis=1
    ).astype(float)
    y = frame.fatal.astype(float).to_numpy()
    matrix = stacked.to_numpy()
    beta, probability, bread = models._irls(matrix, y)
    groups = pd.factorize(frame.province)[0]
    scores = models._cluster_scores(matrix, y - probability, groups)
    sandwich = bread @ (scores.T @ scores) @ bread * (len(set(groups)) / (len(set(groups)) - 1))
    k = design.shape[1]
    assert np.allclose(beta[:k], first.params.to_numpy(), atol=1e-6)
    assert np.allclose(beta[k:], second.params.to_numpy(), atol=1e-6)
    assert np.allclose(sandwich[:k, k:], cross.to_numpy(), rtol=1e-3, atol=1e-9)
    assert np.allclose(sandwich[:k, :k], first.cov.to_numpy(), rtol=1e-3, atol=1e-9)


def test_period_refits_give_each_change_with_its_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _synthetic(40_000)
    rng = np.random.default_rng(9)
    # Level b doubles the odds before 2023 and triples them from it, everywhere.
    late = frame.crash_year >= 2023
    log_odds = (
        -2.5 + np.where(late, np.log(3), np.log(2)) * (frame.x1 == "b") + 0.4 * (frame.x2 == "q")
    )
    frame["fatal"] = rng.random(len(frame)) < 1 / (1 + np.exp(-log_odds))
    monkeypatch.setattr(features, "PREDICTORS", {"x1": {}, "x2": {}})
    monkeypatch.setattr(features, "PREDICTOR_LABELS", {"x1": "X1", "x2": "X2"})
    out = models.period_refits(frame, "fatal", break_year=2023, terms=None, provinces=("1",))
    rows = out[(out.scope == "all provinces") & (out.level == "b")].set_index("period")
    assert np.isnan(rows.loc["before", "ratio_to_before"])
    change = rows.loc["from"]
    assert change.ratio_to_before == pytest.approx(
        change.odds_ratio / rows.loc["before", "odds_ratio"]
    )
    assert change.ratio_to_before_low < 1.5 < change.ratio_to_before_high
    assert change.p_value_change < 0.05
    # A term with no change: its interval holds 1.
    same = out[(out.scope == "all provinces") & (out.level == "q") & (out.period == "from")]
    assert same.ratio_to_before_low.iloc[0] < 1 < same.ratio_to_before_high.iloc[0]
    # Each term's two periods side by side, no location without zone and road type.
    assert list(out.period.iloc[:2]) == ["before", "from"]
    assert models.LOCATION not in set(out.predictor)


def test_a_change_between_the_periods_needs_an_interval_in_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _synthetic()
    late = frame.crash_year >= 2023
    # The deaths at level q before 2023 come from twelve provinces, and there are none at level c
    # from it.
    beyond = (frame.x2 == "q") & ~frame.province.isin(PROVINCES[:12])
    frame["fatal"] = frame.fatal & ~(~late & beyond) & ~(late & (frame.x1 == "c"))
    monkeypatch.setattr(features, "PREDICTORS", {"x1": {}, "x2": {}})
    monkeypatch.setattr(features, "PREDICTOR_LABELS", {"x1": "X1", "x2": "X2"})
    out = models.period_refits(frame, "fatal", break_year=2023, terms=None, provinces=("1",))
    rows = out[out.scope == "all provinces"].set_index(["level", "period"])
    interval = ["or_low", "or_high"]
    change = ["ratio_to_before_low", "ratio_to_before_high", "p_value_change"]
    before, after = rows.loc[("q", "before")], rows.loc[("q", "from")]
    assert np.isfinite(before.odds_ratio) and before[interval].isna().all()
    assert after[interval].notna().all()
    assert after.ratio_to_before == pytest.approx(after.odds_ratio / before.odds_ratio)
    assert after[change].isna().all()
    assert rows.loc[("b", "from"), change].notna().all()
    # The level the later fit leaves out keeps its row there, with its crashes and no odds ratio.
    before, after = rows.loc[("c", "before")], rows.loc[("c", "from")]
    assert before[interval].notna().all()
    assert after.n_level == int((late & (frame.x1 == "c")).sum())
    assert after[["odds_ratio", *interval, "ratio_to_before", *change]].isna().all()


def _locations(n: int = 60_000, seed: int = 5) -> pd.DataFrame:
    """Crashes in seven combinations of zone and road type over two periods. Each combination has
    log odds of its own, not the sum of a zone term and a road term, and only a street-zone crash
    on another road changes between the periods; one rare combination stands for those pooled."""
    rng = np.random.default_rng(seed)
    cells = {
        ("street", "urban street"): (0.40, -4.0, -4.0),
        ("street", "other road"): (0.10, -3.3, -2.6),
        ("interurban road", "conventional"): (0.25, -2.4, -2.4),
        ("interurban road", "other road"): (0.10, -2.6, -2.6),
        ("urban crossing", "conventional"): (0.10, -2.7, -2.7),
        ("urban crossing", "urban street"): (0.045, -3.5, -3.5),
        ("interurban road", "urban street"): (0.005, -3.0, -3.0),
    }
    keys = list(cells)
    pick = rng.choice(len(keys), size=n, p=[share for share, _, _ in cells.values()])
    year = rng.choice([2016, 2017, 2023, 2024], size=n)
    late = year >= 2023
    log_odds = np.array([cells[keys[i]][2 if later else 1] for i, later in zip(pick, late)])
    return pd.DataFrame(
        {
            "crash_year": year,
            "province": rng.choice(PROVINCES, size=n),
            "fatal": rng.random(n) < 1 / (1 + np.exp(-log_odds)),
            "zone": pd.Categorical(
                [keys[i][0] for i in pick],
                categories=["street", "interurban road", "urban crossing"],
                ordered=True,
            ),
            "road": pd.Categorical(
                [keys[i][1] for i in pick],
                categories=["urban street", "conventional", "other road"],
                ordered=True,
            ),
        }
    )


def test_the_location_factor_gives_each_combination_with_enough_crashes_a_level() -> None:
    frame = _locations()
    late = frame.crash_year >= 2023
    location = models.location_factor(frame, [~late, late], min_crashes=500)
    assert list(location.cat.categories) == [
        "street, urban street",
        "street, other road",
        "interurban road, conventional",
        "interurban road, other road",
        "urban crossing, urban street",
        "urban crossing, conventional",
        models.OTHER_LOCATION,
    ]
    # The rare combination, under 500 crashes in each period, is pooled; nothing else is.
    rare = (frame.zone == "interurban road") & (frame.road == "urban street")
    assert (location[rare] == models.OTHER_LOCATION).all()
    assert (location[~rare] != models.OTHER_LOCATION).all()
    # A combination needs the crashes in every part: one period alone is not enough.
    assert (
        "urban crossing, urban street"
        not in models.location_factor(
            frame, [~late, late & (frame.zone != "urban crossing")], min_crashes=500
        ).cat.categories
    )


def test_period_refits_read_each_location_on_its_own_crashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _locations()
    monkeypatch.setattr(features, "PREDICTORS", {"zone": {}, "road": {}})
    monkeypatch.setattr(features, "PREDICTOR_LABELS", {"zone": "Zone", "road": "Road type"})
    out = models.period_refits(frame, "fatal", break_year=2023, terms=None, provinces=("1",))
    rows = out[(out.scope == "all provinces") & (out.period == "from")].set_index(
        ["predictor", "level"]
    )
    places = rows.loc[models.LOCATION]
    assert set(places.index) == {
        "street, other road",
        "interurban road, conventional",
        "interurban road, other road",
        "urban crossing, urban street",
        "urban crossing, conventional",
    }
    # The one location whose odds change is found, with about its true change ...
    moved = places.loc["street, other road"]
    assert moved.ratio_to_before == pytest.approx(np.exp(0.7), rel=0.2)
    assert moved.ratio_to_before_low > 1 and moved.p_value_change < 0.05
    # ... and a location on the reference road type keeps its own odds, although the zone term it
    # would be read off in the main-effects fits takes up the other change.
    kept = places.loc["urban crossing, urban street"]
    assert kept.ratio_to_before_low < 1 < kept.ratio_to_before_high
    zone = rows.loc[("zone", "urban crossing")]
    assert zone.ratio_to_before_high < 1
    assert kept.odds_ratio != pytest.approx(zone.odds_ratio, rel=1e-6)
    earlier = out[(out.scope == "all provinces") & (out.period == "before")]
    earlier = earlier.set_index(["predictor", "level"]).odds_ratio
    assert earlier[(models.LOCATION, "urban crossing, urban street")] == pytest.approx(
        np.exp(-3.5 + 4.0), rel=0.3
    )
    # The pooled combinations are fitted but never reported.
    assert models.OTHER_LOCATION not in set(out.level)
    # A location with no death in one period keeps its row in both, empty where it is left out.
    gone = "urban crossing, urban street"
    late = frame.crash_year >= 2023
    street = (frame.zone == "urban crossing") & (frame.road == "urban street")
    frame["fatal"] = frame.fatal & ~(late & street)
    out = models.period_refits(frame, "fatal", break_year=2023, terms=None, provinces=("1",))
    rows = out[(out.scope == "all provinces") & (out.level == gone)].set_index("period")
    assert np.isfinite(rows.loc["before", "odds_ratio"])
    assert rows.loc["from", ["odds_ratio", "or_low", "ratio_to_before"]].isna().all()
    assert rows.loc["from", "n_level"] == int((late & street).sum())


def _non_additive_locations(n: int = 60_000, seed: int = 4) -> pd.DataFrame:
    """Crashes in seven zone and road-type combinations whose log odds do not add up from a zone
    term and a road-type term: another road through a town is no deadlier than an urban street,
    though the zone and that road type each are elsewhere. One combination is too rare for a level
    of its own."""
    rng = np.random.default_rng(seed)
    cells = {
        ("street", "urban street"): (0.50, 0.0),
        ("street", "other road"): (0.06, 0.7),
        ("interurban road", "conventional"): (0.30, 1.6),
        ("interurban road", "other road"): (0.08, 1.4),
        ("urban crossing", "conventional"): (0.03, 1.5),
        ("urban crossing", "other road"): (0.0125, 0.0),
        ("urban crossing", "urban street"): (0.0115, 0.4),
        ("interurban road", "urban street"): (0.004, 1.0),
    }
    keys = list(cells)
    shares = np.array([share for share, _ in cells.values()])
    picked = rng.choice(len(keys), size=n, p=shares / shares.sum())
    zone = np.array([keys[i][0] for i in picked])
    road = np.array([keys[i][1] for i in picked])
    log_odds = -2.5 + np.array([cells[keys[i]][1] for i in picked])
    return pd.DataFrame(
        {
            "province": rng.choice(PROVINCES, size=n),
            "fatal": rng.random(n) < 1 / (1 + np.exp(-log_odds)),
            "zone": pd.Categorical(
                zone, categories=["street", "interurban road", "urban crossing"], ordered=True
            ),
            "road": pd.Categorical(
                road, categories=["urban street", "conventional", "other road"], ordered=True
            ),
        }
    )


def test_location_contrasts_read_each_location_from_its_own_level() -> None:
    frame = _non_additive_locations()
    terms = models.fit_severity(frame, "fatal", ("zone", "road"))
    located, fit = models.fit_locations(frame, "fatal", ("zone", "road"))
    assert fit.predictors == (models.LOCATION,)
    out = models.location_contrasts(located, fit, terms=terms).set_index(["zone", "road"])
    reference = out.loc[("street", "urban street")]
    assert bool(reference.is_reference) and reference.odds_ratio == 1.0
    assert out.index[0] == ("street", "urban street")
    # Each location is its own level's coefficient, with its own standard error.
    for (zone, road), row in out.drop(index=[("street", "urban street")]).iterrows():
        column = f"{models.LOCATION}={zone}, {road}"
        assert row.log_odds == pytest.approx(fit.params[column])
        assert row.se == pytest.approx(np.sqrt(fit.cov.loc[column, column]))
        cell = frame[(frame.zone == zone) & (frame.road == road)]
        assert row.crashes == len(cell) and row.events == int(cell.fatal.sum())
        assert row.provinces_with_events == cell[cell.fatal].province.nunique()
        biggest = cell.province.value_counts()
        assert row.largest_province == biggest.index[0]
        assert row.largest_province_share == pytest.approx(biggest.iloc[0] / len(cell))
        # Beside it, the sum of the zone and road-type terms with its interval from their
        # covariance.
        columns = [
            *([f"zone={zone}"] if zone != "street" else []),
            *([f"road={road}"] if road != "urban street" else []),
        ]
        summed = float(terms.params[columns].sum())
        spread = float(np.sqrt(terms.cov.loc[columns, columns].to_numpy().sum()))
        assert row.odds_ratio_terms == pytest.approx(np.exp(summed))
        assert row.or_low_terms == pytest.approx(np.exp(summed - 1.959964 * spread), rel=1e-5)
        # ... and what that sum's own standard error rests on.
        assert terms.bread is not None and terms.cluster_scores is not None
        degrees, reduced = models._effective(
            terms.bread.to_numpy(),
            terms.cluster_information,
            terms.cluster_scores.to_numpy(),
            np.isin(terms.bread.index, columns).astype(float)[:, None],
        )
        assert row.effective_df_terms == pytest.approx(degrees[0])
        assert row.cr2_width_ratio_terms == pytest.approx(
            models._width_ratio(degrees[0], reduced[0], spread)
        )
    # The location whose odds the two terms do not add up to: read on its own crashes it is about
    # that of an urban street, where the sum of the two terms puts it far above.
    alone = out.loc[("urban crossing", "other road")]
    assert alone.or_low < 1 < alone.or_high
    assert alone.or_low_terms > 1.5 and alone.odds_ratio_terms > alone.or_high
    # A location the two terms do describe agrees with its sum.
    conventional = out.loc[("interurban road", "conventional")]
    assert conventional.odds_ratio == pytest.approx(np.exp(1.6), rel=0.15)
    assert conventional.or_low_terms < conventional.odds_ratio < conventional.or_high_terms
    # A combination with too few crashes for a level of its own is pooled, never reported.
    assert ("interurban road", "urban street") not in out.index
    assert models.OTHER_LOCATION not in {f"{zone}, {road}" for zone, road in out.index}
    # Without the main-effects fit the sums are not given.
    assert "odds_ratio_terms" not in models.location_contrasts(located, fit).columns
    # The specifications are refitted from the model with the one factor, not from the terms.
    with pytest.raises(ValueError, match="one factor"):
        models.location_sensitivity(frame, frame, {"fatal": terms})


def test_a_location_with_few_or_no_deaths_keeps_its_row_without_an_interval() -> None:
    frame = _non_additive_locations()
    # Another road through a town with its deaths in five provinces at most, an urban street
    # through one with none.
    crossing = frame.zone == "urban crossing"
    beyond = ~frame.province.isin(PROVINCES[:5]) & (frame.road == "other road")
    frame["fatal"] = frame.fatal & ~(crossing & (beyond | (frame.road == "urban street")))
    terms = models.fit_severity(frame, "fatal", ("zone", "road"))
    located, fit = models.fit_locations(frame, "fatal", ("zone", "road"))
    out = models.location_contrasts(located, fit, terms=terms).set_index(["zone", "road"])
    few = out.loc[("urban crossing", "other road")]
    none = out.loc[("urban crossing", "urban street")]
    assert 0 < few.provinces_with_events <= 5 and np.isfinite(few.odds_ratio)
    assert few[["se", "or_low", "or_high"]].isna().all()
    assert none.events == 0 and none.crashes > 0
    assert none[["log_odds", "se", "odds_ratio", "or_low", "or_high"]].isna().all()
    enough = (out.provinces_with_events >= models.MIN_EVENT_PROVINCES) & (
        out.effective_df >= models.MIN_EFFECTIVE_DF
    )
    assert (out.or_low.notna() == (enough | out.is_reference)).all()
    assert (out.cr2_width_ratio.notna() == enough).all()
    # The sums keep their intervals: both terms have deaths in every province.
    assert out.loc[enough, "or_low_terms"].notna().all() and np.isfinite(few.or_low_terms)


def test_a_sum_of_two_terms_on_few_degrees_of_freedom_has_no_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _non_additive_locations()
    terms = models.fit_severity(frame, "fatal", ("zone", "road"))
    located, fit = models.fit_locations(frame, "fatal", ("zone", "road"))
    given = models.location_contrasts(located, fit, terms=terms)
    reference = given.is_reference.astype(bool)
    assert given.or_low_terms.notna().all()
    assert (given.cr2_width_ratio_terms.notna() == ~reference).all()
    # With both regressions fitted, a limit between the sums' own degrees of freedom reaches them
    # alone: those on fewer lose the interval and keep the odds ratio.
    limit = float(given.effective_df_terms.median())
    monkeypatch.setattr(models, "MIN_EFFECTIVE_DF", limit)
    out = models.location_contrasts(located, fit, terms=terms)
    few = out.effective_df_terms < limit
    assert few.any() and (~few & ~reference).any()
    interval = ["or_low_terms", "or_high_terms", "cr2_width_ratio_terms"]
    assert out.loc[few, interval].isna().all(axis=None)
    pd.testing.assert_frame_equal(out[~few], given[~few])
    pd.testing.assert_frame_equal(out.drop(columns=interval), given.drop(columns=interval))


def test_the_regime_refits_read_their_locations_from_the_one_factor() -> None:
    frame = _non_additive_locations(seed=6)
    regime = models.Regime("provinces 1 to 10", tuple(str(i) for i in range(1, 11)))
    terms = models.fit_severity(frame, "fatal", ("zone", "road"))
    _, locations = models.regime_refits(frame, {"fatal": terms}, {"first_ten": regime})
    locations = locations.set_index(["zone", "road"])
    full = models.location_contrasts(*models.fit_locations(frame, "fatal", ("zone", "road")))
    full = full.set_index(["zone", "road"])
    kept = models._drop_unused(frame[~regime.rows(frame)])
    without = models.location_contrasts(*models.fit_locations(kept, "fatal", ("zone", "road")))
    without = without.set_index(["zone", "road"])
    assert set(locations.index) == set(full.index) - {("street", "urban street")}
    for key, row in locations.iterrows():
        assert row.odds_ratio == pytest.approx(full.loc[key, "odds_ratio"])
        assert row.crashes_in_regime == int(
            ((frame.zone == key[0]) & (frame.road == key[1]) & regime.rows(frame)).sum()
        )
        if key in without.index:
            assert row.odds_ratio_without == pytest.approx(without.loc[key, "odds_ratio"])
        else:
            # Fewer crashes than a level needs are left without the regime's: not estimated.
            assert np.isnan(row.odds_ratio_without)
    assert locations.odds_ratio_without.isna().any()


def _zone_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(features, "PREDICTORS", {"road": {}, "zone": {}, "lighting": {}})
    monkeypatch.setattr(
        features,
        "PREDICTOR_LABELS",
        {"road": "Road type", "zone": "Zone", "lighting": "Lighting"},
    )
    monkeypatch.setattr(
        models, "ZONE_STRATA", {"urban street": ("zone", "road"), "interurban road": ("zone",)}
    )


def _with_left_out_facts(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with what the zone fits check of the crashes they leave out (the interurban
    crashes on an urban street): inside Barcelona city, from the ``LEFT_OUT_YEAR`` records, none
    with a death. The other crashes are elsewhere and earlier."""
    out = frame.assign(municipality="01059", crash_year=models.LEFT_OUT_YEAR - 1)
    left = (out.zone == "interurban road") & (out.road == "urban street")
    out.loc[left, "municipality"] = features.BARCELONA_CITY
    out.loc[left, "crash_year"] = models.LEFT_OUT_YEAR
    out.loc[left, "fatal"] = False
    return out


def test_zone_strata_fit_each_zone_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _with_left_out_facts(_road_frame())
    _zone_setup(monkeypatch)
    out = models.zone_strata(frame, "fatal").set_index(["stratum", "predictor", "level"])
    # Each stratum's fit holds the zone's crashes less those ZONE_LEAVE_OUT names: on interurban
    # roads, those with the road type of an urban street.
    interurban_street = (frame.zone == "interurban road") & (frame.road == "urban street")
    assert interurban_street.any()
    kept = frame[~interurban_street]
    for stratum, rows in kept.groupby("zone", observed=True):
        part = out.loc[str(stratum)]
        assert set(part.n) == {len(rows)} and set(part.events) == {int(rows.fatal.sum())}
        assert part.share_of_events.iloc[0] == pytest.approx(rows.fatal.sum() / frame.fatal.sum())
    # The left-out predictors have no rows in the stratum that drops them.
    assert ("urban street", "road", "conventional") not in out.index
    assert ("urban street", "road", "urban street") not in out.index
    # On interurban roads the urban street is left out, so the road types are set against
    # conventional roads; every other predictor keeps the full model's reference.
    interurban = out.loc["interurban road"]
    assert set(interurban.loc["road"].reference) == {"conventional"}
    assert ("interurban road", "road", "urban street") not in out.index
    assert ("interurban road", "road", "conventional") not in out.index
    assert ("interurban road", "road", "motorway") in out.index
    assert set(interurban.loc["lighting"].reference) == {"daylight"}
    assert set(out.loc["urban street"].reference) == {"daylight"}
    # Each stratum's odds ratio is that of a fit on the crashes it keeps.
    rows = kept[kept.zone == "interurban road"]
    alone = models.fit_severity(models._drop_unused(rows), "fatal", ("road", "lighting"))
    for predictor, level in (("lighting", "dark, no lighting"), ("road", "motorway")):
        assert out.loc[("interurban road", predictor, level), "odds_ratio"] == pytest.approx(
            float(np.exp(alone.params[f"{predictor}={level}"]))
        )
        assert out.loc[("interurban road", predictor, level), "crashes"] == int(
            (rows[predictor] == level).sum()
        )
    assert out.loc[("urban street", "lighting", "dark, no lighting"), "odds_ratio"] > 1


def test_each_zone_fit_names_its_reference_and_lists_the_levels_it_leaves_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _with_left_out_facts(_road_frame())
    # At dusk no crash on a street is fatal; on interurban roads some are.
    dusk = np.random.default_rng(29).random(len(frame)) < 0.1
    frame["lighting"] = pd.Categorical(
        np.where(dusk, "dusk", frame.lighting.astype(str)),
        categories=["daylight", "dusk", "dark, no lighting"],
        ordered=True,
    )
    frame["fatal"] = frame.fatal & ~(dusk & (frame.zone == "urban street"))
    _zone_setup(monkeypatch)
    out = models.zone_strata(frame, "fatal").set_index(["stratum", "predictor", "level"])
    street, interurban = out.loc["urban street"], out.loc["interurban road"]
    # The street fit leaves dusk out and counts its crashes with daylight's: the reference column
    # names both, in every row of the predictor, the empty one included.
    assert set(street.loc["lighting"].reference) == {"daylight; dusk"}
    gone = street.loc[("lighting", "dusk")]
    assert gone.crashes == int((dusk & (frame.zone == "urban street")).sum())
    assert gone[["log_odds", "se", "odds_ratio", "or_low", "or_high", "p_value"]].isna().all()
    assert set(interurban.loc["lighting"].reference) == {"daylight"}
    assert np.isfinite(interurban.loc[("lighting", "dusk"), "odds_ratio"])
    # Set against the two together: the odds ratio of a fit with dusk's crashes as daylight's.
    rows = models.zone_rows(frame, "urban street")
    merged = rows.lighting.astype(str).replace("dusk", "daylight")
    rows = rows.assign(
        lighting=pd.Categorical(merged, ["daylight", "dark, no lighting"], ordered=True)
    )
    alone = models.fit_severity(rows, "fatal", ("lighting",))
    assert street.loc[("lighting", "dark, no lighting"), "log_odds"] == pytest.approx(
        alone.params["lighting=dark, no lighting"]
    )


def test_the_zone_fits_stand_where_the_left_out_crashes_hold_no_death(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The interurban crashes on an urban street hold no death, as the 2025 rondes crashes do: kept,
    # they would be the road's reference with every crash sharing one outcome, which the fit
    # refuses. The zone fits and the adverse-conditions variant fitted on interurban roads alone
    # both leave them out (zone_rows) and stand.
    frame = _with_left_out_facts(_road_frame())
    _zone_setup(monkeypatch)
    interurban_street = (frame.zone == "interurban road") & (frame.road == "urban street")
    rows = frame[frame.zone == "interurban road"]
    with pytest.raises(ValueError, match="none of the .* crashes at the reference of road"):
        models.fit_severity(models._drop_unused(rows), "fatal", ("road", "lighting"))
    strata = models.zone_strata(frame, "fatal").set_index(["stratum", "predictor", "level"])
    assert np.isfinite(strata.odds_ratio).all()
    monkeypatch.setattr(
        models,
        "ADVERSE_VARIANTS",
        {
            "interurban": {
                "label": "Interurban roads only",
                "drop": ("zone",),
                "subset": ("zone", "interurban road"),
                "levels": (("lighting", "dark, no lighting"), ("road", "motorway")),
            }
        },
    )
    adverse = models.adverse_conditions(frame, "fatal").set_index(["predictor", "level"])
    kept = frame[~interurban_street & (frame.zone == "interurban road")]
    assert set(adverse.n_crashes) == {len(kept)}
    for key in (("lighting", "dark, no lighting"), ("road", "motorway")):
        assert adverse.loc[key, "odds_ratio"] == pytest.approx(
            strata.loc[("interurban road", *key), "odds_ratio"]
        )


@pytest.mark.parametrize(
    ("change", "fact"),
    [
        ("death", "without a death"),
        ("municipality", "inside Barcelona city"),
        ("year", "from the"),
    ],
)
def test_the_zone_fits_stop_when_the_crashes_left_out_change(
    monkeypatch: pytest.MonkeyPatch, change: str, fact: str
) -> None:
    # What the q3_zone_strata entry says of the crashes the interurban fits leave out must hold
    # of the records fitted, or the build stops until the entry is read again.
    frame = _with_left_out_facts(_road_frame())
    _zone_setup(monkeypatch)
    models.zone_strata(frame, "fatal")  # as the entry says: the fits stand
    left = frame.index[(frame.zone == "interurban road") & (frame.road == "urban street")]
    if change == "death":
        frame.loc[left[0], "fatal"] = True
    elif change == "municipality":
        frame.loc[left[0], "municipality"] = "08015"
    else:
        frame.loc[left[0], "crash_year"] = models.LEFT_OUT_YEAR + 1
    with pytest.raises(ValueError, match=f"no longer all {fact}"):
        models.zone_strata(frame, "fatal")


def test_a_reference_level_whose_crashes_share_one_outcome_is_refused() -> None:
    # The urban street, the road's reference, holds no fatal crash: every other road type would
    # run to an infinite odds ratio against it.
    frame = _road_frame()
    frame.loc[frame.road == "urban street", "fatal"] = False
    with pytest.raises(ValueError, match="none of the .* crashes at the reference of road"):
        models.fit_severity(frame, "fatal", ("road", "lighting"))
    # Or every one of them is fatal.
    frame.loc[frame.road == "urban street", "fatal"] = True
    with pytest.raises(ValueError, match="all of the .* crashes at the reference of road"):
        models.fit_severity(frame, "fatal", ("road", "lighting"))


def test_the_reference_cell_holds_the_separated_levels_crashes() -> None:
    frame = _road_frame()
    # A reference with no death beside a separated level whose every crash is fatal: the
    # separated crashes count as the reference, which then holds both outcomes, and the fit stands.
    frame.loc[frame.road == "urban street", "fatal"] = False
    frame.loc[frame.road == "motorway", "fatal"] = True
    fit = models.fit_severity(frame, "fatal", ("road", "lighting"))
    assert fit.separated == ["road=motorway"]
    assert np.isfinite(fit.params).all()
    # A first level with no crash, and a separated level with no death: the reference's crashes
    # are the separated level's, all without the outcome, and the message names that level.
    frame = _road_frame()
    frame = frame[frame.road != "urban street"].copy()
    frame.loc[frame.road == "conventional", "fatal"] = False
    assert list(frame.road.cat.categories)[0] == "urban street"
    with pytest.raises(ValueError, match=r"crashes at the reference of road \('conventional'\)"):
        models.fit_severity(frame, "fatal", ("road", "lighting"))


def test_a_reference_with_a_handful_of_deaths_is_refused() -> None:
    # One death among 300 crashes at the reference: every odds ratio against it is finite and
    # rests on that crash. The message names the fit and the level.
    frame = _synthetic()
    at_reference = frame.index < 300
    levels = np.where(frame.index % 2, "u", "v")
    frame["x3"] = pd.Categorical(
        np.where(at_reference, "base", levels), categories=["base", "u", "v"], ordered=True
    )
    frame.loc[at_reference, "fatal"] = False
    frame.loc[0, "fatal"] = True
    with pytest.raises(
        ValueError,
        match=r"^fatal, a named fit: only 1 of the 300 crashes at the reference of x3 \('base'\) "
        "has the outcome, fewer than 10 with it",
    ):
        models.fit_severity(frame, "fatal", ("x1", "x3"), name="a named fit")
    # As many deaths as the rule asks for, and the fit stands.
    frame.loc[range(models.MIN_REFERENCE_CRASHES), "fatal"] = True
    assert np.isfinite(models.fit_severity(frame, "fatal", ("x1", "x3")).params).all()
    # The same few crashes without the outcome, among 300 that have it.
    frame.loc[at_reference, "fatal"] = True
    frame.loc[range(3), "fatal"] = False
    with pytest.raises(ValueError, match="^fatal: all but 3 of the 300 crashes .* without it"):
        models.fit_severity(frame, "fatal", ("x1", "x3"))


def _parting_levels(frame: pd.DataFrame, apart: np.ndarray) -> pd.DataFrame:
    """``frame`` with x3 and x4 both missing in the same tenth of the crashes, and x3 alone in
    those ``apart`` marks, none with a death: each level has deaths, and between them the two part
    the crashes ``apart`` from every other."""
    both = (np.random.default_rng(2).random(len(frame)) < 0.1) & ~apart
    categories = ["recorded", features.UNKNOWN]
    marks = {"x3": both | apart, "x4": both}
    return frame.assign(
        fatal=frame.fatal & ~apart,
        **{
            name: pd.Categorical(np.where(mark, categories[1], categories[0]), categories)
            for name, mark in marks.items()
        },
    )


def test_a_fit_whose_levels_part_the_outcomes_is_refused_by_name() -> None:
    names = ("x1", "x3", "x4")
    # Thirty crashes apart: the two odds ratios run away from each other, one to 0 and the other
    # without bound, and a missing-value level is held to the same limit as any other.
    frame = _synthetic()
    with pytest.raises(
        ValueError,
        match=r"^fatal, a named fit: the log odds ratio of x[34] 'unknown' is -?1\d\.\d, further "
        "from 0 than 10",
    ):
        models.fit_severity(
            _parting_levels(frame, frame.index < 30), "fatal", names, name="a named fit"
        )
    # One crash apart where deaths are rare: the likelihood flattens before either odds ratio gets
    # that far, and the information matrix gives the fit away. The message names the two levels.
    rare = np.random.default_rng(31).random(len(frame)) < 0.1
    parted = _parting_levels(frame.assign(fatal=frame.fatal & rare), frame.index < 1)
    with pytest.raises(
        ValueError,
        match=r"^fatal: the information matrix is close to singular .* hardly tell apart "
        "x3 'unknown', x4 'unknown';",
    ):
        models.fit_severity(parted, "fatal", names)


def test_a_fit_at_its_maximum_is_not_refused_for_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    # On some processors rounding makes the last, negligible step look like a tiny fall.
    rng = np.random.default_rng(20261225)
    design = np.column_stack([np.ones(5000), rng.integers(0, 2, (5000, 3))]).astype(float)
    y = (rng.random(5000) < 1 / (1 + np.exp(3 - design[:, 1]))).astype(float)
    expected, _, expected_bread = models._irls(design, y)
    exact, calls = models._log_likelihood, []

    def falling(fall: float):
        def likelihood(*arguments: np.ndarray) -> float:
            calls.append(1)
            return exact(*arguments) - fall * len(calls)

        return likelihood

    monkeypatch.setattr(models, "_log_likelihood", falling(1e-7))
    beta, _, bread = models._irls(design, y)
    np.testing.assert_allclose(beta, expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(bread, expected_bread, rtol=1e-6)
    # A likelihood that falls while the step still promises a gain is a failure as before.
    calls.clear()
    monkeypatch.setattr(models, "_log_likelihood", falling(1e6))
    with pytest.raises(RuntimeError, match="line search failed"):
        models._irls(design, y)


def test_a_fit_that_does_not_converge_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    def stuck(*_: object) -> None:
        raise RuntimeError("IRLS did not converge in 25 iterations")

    monkeypatch.setattr(models, "_irls", stuck)
    with pytest.raises(RuntimeError, match="^fatal, a named fit: IRLS did not converge"):
        models.fit_severity(_synthetic(2_000), "fatal", ("x1", "x2"), name="a named fit")


def test_folding_the_missing_levels_keeps_the_not_read_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _synthetic(2_000)
    values = np.where(frame.index % 3 == 0, features.UNKNOWN, frame.x2.astype(str))
    values = np.where(frame.index % 5 == 0, features.NOT_READ, values)
    frame["x2"] = pd.Categorical(
        values, categories=["p", "q", features.UNKNOWN, features.NOT_READ], ordered=True
    )
    monkeypatch.setattr(features, "PREDICTORS", {"x1": {}, "x2": {}})
    out = models._fold_missing(frame)
    assert list(out.x2.cat.categories) == ["p", "q", features.NOT_READ]
    assert (out.x2[frame.x2 == features.UNKNOWN] == "p").all()
    assert (out.x2[frame.x2 == features.NOT_READ] == features.NOT_READ).all()
    assert out.x1.equals(frame.x1)


def test_model_frame_levels() -> None:
    # Provinces outside Cataluña, whose records the model reads field by field (the Catalan
    # provinces' lighting, weather, surface and alignment are not read: tests/test_features.py).
    raw = pd.DataFrame(
        {
            "ANYO": [2019, 2020, 2024],
            "COD_PROVINCIA": [28, 18, 46],
            features.MUNICIPALITY: ["28079", "18087", "00000"],
            "fatal": [False, True, False],
            "serious": [True, True, False],
            "ZONA": [3, 1, 999],
            "TIPO_VIA": [9, 5, 999],
            "TIPO_ACCIDENTE": [2, 7, 13],
            "NUDO": [2, 1, pd.NA],
            "NUDO_INFO": [pd.NA, 2, pd.NA],
            "CONDICION_ILUMINACION": [1, 6, 999],
            "CONDICION_METEO": [1, 4, 7],
            "CONDICION_FIRME": [1, 3, 9],
            "TRAZADO_PLANTA": [998, 2, 4],
            "HORA": [12, 3, 21],
            "hour_band": ["10-13", "00-06", "20-23"],
            "weekend": [False, True, False],
            "TOTAL_VEHICULOS": [2, 1, 5],
            "TOTAL_MU24H": [0, 1, 0],
            "TOTAL_HG24H": [1, 0, 0],
        }
    )
    frame = features.model_frame(raw)
    assert list(frame.zone) == ["street", "interurban road", "not specified"]
    # Code 5, a conventional road with two carriageways, is a conventional road: DGT recoded most
    # of its crashes as code 6 in 2021, and one level keeps that recoding inside it.
    assert list(frame.road) == ["urban street", "conventional", "not specified"]
    assert features.PREDICTORS["road"]["map"][5] == features.PREDICTORS["road"]["map"][6]
    assert list(frame.crash_type) == [
        "side or front-side collision",
        "pedestrian struck",
        "run-off or overturn",
    ]
    assert list(frame.junction) == ["not at a junction", "at a junction", "not specified"]
    assert list(frame.lighting) == ["daylight", "dark, no lighting", "not specified"]
    # Each field's explicit unknown code (7, 9, 4) is a level of its own, apart from 999.
    assert list(frame.weather) == ["clear", "rain", "unknown"]
    assert list(frame.surface) == ["dry", "wet", "unknown"]
    assert list(frame.alignment) == ["straight", "curve", "unknown"]  # 998 folds to reference
    assert list(frame.vehicles) == ["2 vehicles", "1 vehicle", "3 or more vehicles"]
    assert list(frame.year) == ["2019", "2020", "2024"]
    assert frame.year.cat.categories[0] == "2019"


def test_a_repeated_column_is_dropped_and_reported() -> None:
    """Two levels that mark the same crashes make the design singular; the later one is dropped."""
    frame = _synthetic(5_000)
    frame = frame.assign(
        x3=pd.Categorical(
            np.where(frame.x1 == "c", "same", "base"), categories=["base", "same"], ordered=True
        )
    )
    fit = models.fit_severity(frame, "fatal", ("x1", "x3"), cluster=None)
    assert fit.aliased == ["x3=same"]
    assert "x3=same" not in fit.params.index
    table = models.coefficient_table(frame, fit)
    left_out = table[table.level == "same"].iloc[0]
    assert np.isnan(left_out.odds_ratio) and np.isnan(left_out.or_low)
    assert models.odds_ratios(fit).set_index("level").loc["c", "odds_ratio"] == pytest.approx(
        0.5, rel=0.3
    )


def test_every_predictor_level_list_starts_with_its_reference() -> None:
    for name, spec in features.PREDICTORS.items():
        first = list(spec["levels"])[0]
        assert first in set(spec["map"].values()), name
        assert features.levels(name)[0] == first


def test_small_levels_merge_into_the_reference() -> None:
    n = 2_000
    raw = pd.DataFrame(
        {
            "ANYO": [2019] * n,
            "COD_PROVINCIA": [28] * n,
            features.MUNICIPALITY: ["28079"] * n,
            "fatal": [False] * n,
            "serious": [False] * n,
            "ZONA": [3] * n,
            "TIPO_VIA": [9] * n,
            "TIPO_ACCIDENTE": [2] * (n - 10) + [999] * 10,
            "NUDO": [2] * n,
            "NUDO_INFO": [pd.NA] * n,
            "CONDICION_ILUMINACION": [1] * n,
            "CONDICION_METEO": [1] * n,
            "CONDICION_FIRME": [1] * n,
            "TRAZADO_PLANTA": [998] * n,
            "HORA": [12] * n,
            "hour_band": ["10-13"] * n,
            "weekend": [False] * n,
            "TOTAL_VEHICULOS": [2] * n,
            "TOTAL_MU24H": [0] * n,
            "TOTAL_HG24H": [0] * n,
        }
    )
    frame = features.model_frame(raw)
    assert list(frame.crash_type.cat.categories) == ["side or front-side collision"]
    assert list(frame.alignment.cat.categories) == ["straight"]
    assert frame.attrs["merged_levels"] == {"crash_type": {"not specified": 10}}


def test_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _synthetic()
    fit = models.fit_severity(frame, "fatal", ("x1", "x2"))
    monkeypatch.setattr(models, "PROFILES", {"ref": {}, "b": {"x1": "b"}})
    out = models.profiles(frame, {"fatal": fit})
    reference = 1 / (1 + np.exp(-fit.params["intercept"]))
    # The column is named by what the outcome is, not by the short code.
    death = features.outcome_column("fatal")
    assert death == "death_within_30_days" and "fatal" not in out.columns
    out = out.set_index("profile")
    assert out[death]["ref"] == pytest.approx(reference, rel=1e-6)
    assert out[death].between(0, 1).all()
    # Beside them, the crashes with the circumstances the profile names and their recorded share.
    named = frame[frame.x1 == "b"]
    assert out.crashes.to_dict() == {"ref": len(frame), "b": len(named)}
    assert out[f"recorded_{death}"]["b"] == pytest.approx(named.fatal.mean())
    # A circumstance named at its reference level leaves the prediction alone.
    base = str(frame.x1.cat.categories[0])
    monkeypatch.setattr(models, "PROFILES", {"ref": {"x1": base}})
    again = models.profiles(frame, {"fatal": fit}).set_index("profile")
    assert again[death]["ref"] == out[death]["ref"]
    assert again.crashes["ref"] == (frame.x1 == base).sum()


def test_each_profile_gives_the_circumstances_its_name_does() -> None:
    # Its recorded crashes are counted by them, so none may be left to the reference unsaid.
    for name, settings in models.PROFILES.items():
        assert {"zone", "road", "crash_type", "lighting", "vehicles"} <= set(settings), name
        assert ("one vehicle" in name) == (settings["vehicles"] == "1 vehicle"), name
        assert ("two vehicles" in name) == (settings["vehicles"] == "2 vehicles"), name


def test_every_result_table_says_what_its_outcome_is() -> None:
    # "serious" counts the deaths too: a result table carries the outcome's meaning beside its code.
    table = pd.DataFrame({"outcome": ["fatal", "serious", "fatal"], "odds_ratio": [1.0, 2.0, 3.0]})
    out = models.label_outcomes(table)
    assert list(out.columns) == ["outcome", "outcome_label", "odds_ratio"]
    assert list(out.outcome_label) == [
        "death within 30 days",
        "death or hospitalisation within 30 days",
        "death within 30 days",
    ]
    assert set(features.OUTCOME_LABELS) == set(features.OUTCOMES)
    assert features.outcome_column("serious") == "death_or_hospitalisation_within_30_days"


def _road_frame(n: int = 20_000) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    road = rng.choice(["urban street", "conventional", "motorway"], size=n)
    zone = rng.choice(["urban street", "interurban road"], size=n)
    lighting = rng.choice(["daylight", "dark, no lighting"], size=n)
    log_odds = -2.5 + 0.5 * (road == "conventional") + 0.3 * (lighting == "dark, no lighting")
    y = rng.random(n) < 1 / (1 + np.exp(-log_odds))
    return pd.DataFrame(
        {
            "province": rng.choice(PROVINCES, size=n),
            "fatal": y,
            "road": pd.Categorical(
                road, categories=["urban street", "conventional", "motorway"], ordered=True
            ),
            "zone": pd.Categorical(
                zone, categories=["urban street", "interurban road"], ordered=True
            ),
            "lighting": pd.Categorical(
                lighting, categories=["daylight", "dark, no lighting"], ordered=True
            ),
        }
    )


def test_a_crash_type_with_one_vehicle_is_set_against_the_reference_with_two() -> None:
    # A pedestrian struck mostly has one vehicle and a side collision two: the crash type's own
    # term compares crashes of as many vehicles, the row its one vehicle against the reference's
    # two, which is the ratio of the odds the fit predicts for the two crashes.
    rng = np.random.default_rng(5)
    n = 30_000
    kinds = ["side or front-side collision", "pedestrian struck", "run-off or overturn"]
    kind = rng.choice(kinds, size=n)
    likely = np.where(kind == kinds[0], 0.02, 0.9)
    one = rng.random(n) < likely
    log_odds = -3 + 1.0 * (kind == kinds[1]) + 1.3 * (kind == kinds[2]) + 0.8 * one
    frame = pd.DataFrame(
        {
            "province": rng.choice(PROVINCES, size=n),
            "fatal": rng.random(n) < 1 / (1 + np.exp(-log_odds)),
            "crash_type": pd.Categorical(kind, categories=kinds, ordered=True),
            "vehicles": pd.Categorical(
                np.where(one, "1 vehicle", "2 vehicles"),
                categories=["2 vehicles", "1 vehicle"],
                ordered=True,
            ),
        }
    )
    fit = models.fit_severity(frame, "fatal", ("crash_type", "vehicles"))
    out = models.one_vehicle_types(frame, {models.ALL_ZONES: fit}).set_index("level")
    assert list(out.index) == list(models.ONE_VEHICLE_TYPES) and set(out.against) == {kinds[0]}
    both = models._profile_design(frame, fit, {})
    reference = float(models.predict(fit, both)[0])
    for level, row in out.iterrows():
        settings = {"crash_type": level, "vehicles": models.ONE_VEHICLE}
        share = float(models.predict(fit, models._profile_design(frame, fit, settings))[0])
        assert row.odds_ratio == pytest.approx(share / (1 - share) / (reference / (1 - reference)))
        columns = [f"{name}={value}" for name, value in settings.items()]
        se = np.sqrt(fit.cov.loc[columns, columns].to_numpy().sum())
        assert np.log(row.or_high / row.or_low) == pytest.approx(2 * 1.959964 * se, rel=1e-5)
        assert row.odds_ratio_same_vehicles == pytest.approx(np.exp(fit.params[columns[0]]))
        assert row.share_one_vehicle == pytest.approx(one[kind == level].mean())
        assert row.share_one_vehicle_against == pytest.approx(one[kind == kinds[0]].mean())
        assert row.effective_df >= models.MIN_EFFECTIVE_DF and row.cr2_width_ratio > 1


def test_a_profile_is_a_valid_design_and_rejects_unknown_levels() -> None:
    frame = _road_frame()
    fit = models.fit_severity(frame, "fatal", ("road", "zone", "lighting"), cluster=None)
    motorway = models._profile_design(
        frame, fit, {"road": "motorway", "lighting": "daylight", "zone": "interurban road"}
    )
    urban = models._profile_design(frame, fit, {"road": "urban street", "lighting": "daylight"})
    for design in (motorway, urban):
        assert 0 < float(models.predict(fit, design)[0]) < 1
    with pytest.raises(ValueError):
        models._profile_design(frame, fit, {"road": "no such road"})


def _adverse_frame(n: int = 60_000, seed: int = 11) -> pd.DataFrame:
    """Weather and surface that partly measure the same thing, with a known joint effect.

    Rain drives the surface wet nine times in ten, and only the *wet conditions* state lowers the
    odds. A model carrying both predictors has to split one effect; dropping either must recover
    it. That is the sensitivity the severity page reports, so it is tested on data whose answer
    is known.
    """
    rng = np.random.default_rng(seed)
    rain = rng.random(n) < 0.15
    wet = rain & (rng.random(n) < 0.9) | (~rain & (rng.random(n) < 0.02))
    zone = rng.choice(["street", "interurban road"], size=n)
    log_odds = -3.0 + np.log(0.5) * wet + 0.5 * (zone == "interurban road")
    y = rng.random(n) < 1 / (1 + np.exp(-log_odds))
    return pd.DataFrame(
        {
            "crash_year": rng.choice([2016, 2024], size=n),
            "province": rng.choice(PROVINCES, size=n),
            "fatal": y,
            "serious": y,
            "weather": pd.Categorical(
                np.where(rain, "rain", "clear"), categories=["clear", "rain"], ordered=True
            ),
            "surface": pd.Categorical(
                np.where(wet, "wet", "dry"), categories=["dry", "wet"], ordered=True
            ),
            "zone": pd.Categorical(zone, categories=["street", "interurban road"], ordered=True),
        }
    )


def test_adverse_conditions_separates_two_collinear_predictors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _adverse_frame()
    monkeypatch.setattr(
        features, "PREDICTORS", {"weather": {}, "surface": {}, "zone": {}}, raising=False
    )
    monkeypatch.setattr(
        features,
        "PREDICTOR_LABELS",
        {"weather": "Weather", "surface": "Road surface", "zone": "Zone"},
        raising=False,
    )
    monkeypatch.setattr(
        models,
        "ADVERSE_LEVELS",
        (("weather", "rain"), ("surface", "wet")),
        raising=False,
    )
    monkeypatch.setattr(
        models,
        "ADVERSE_VARIANTS",
        {
            "full": {"label": "Full model", "drop": (), "subset": None},
            "no_surface": {"label": "Without road surface", "drop": ("surface",), "subset": None},
            "no_weather": {"label": "Without weather", "drop": ("weather",), "subset": None},
            "interurban": {
                "label": "Interurban roads only",
                "drop": ("zone",),
                "subset": ("zone", "interurban road"),
            },
        },
        raising=False,
    )
    out = models.adverse_conditions(frame, "fatal").set_index(["variant", "level"])
    # With both predictors in, the rain coefficient is pulled towards no effect, because the
    # surface column is carrying what rain does; on its own rain recovers the true effect.
    assert out.loc[("full", "rain"), "odds_ratio"] > out.loc[("no_surface", "rain"), "odds_ratio"]
    # Dropping either predictor recovers roughly the whole 0.5.
    assert out.loc[("no_weather", "wet"), "odds_ratio"] == pytest.approx(0.5, abs=0.08)
    assert out.loc[("no_surface", "rain"), "odds_ratio"] == pytest.approx(0.5, abs=0.08)
    # A level a variant does not contain is absent rather than silently reported.
    assert ("no_weather", "rain") not in out.index
    assert ("no_surface", "wet") not in out.index
    # A stratified fit uses only its own rows.
    assert out.loc[("interurban", "wet"), "n_crashes"] < len(frame)
    # A level the variant's fit leaves out, here with no death on interurban roads, keeps its row.
    frame["fatal"] = frame.fatal & ~((frame.zone == "interurban road") & (frame.surface == "wet"))
    out = models.adverse_conditions(frame, "fatal").set_index(["variant", "level"])
    gone = out.loc[("interurban", "wet")]
    assert gone[["odds_ratio", "or_low", "or_high"]].isna().all()
    assert np.isfinite(out.loc[("full", "wet"), "odds_ratio"])


def test_missing_state_levels_are_flagged_as_nuisance() -> None:
    for level in features.MISSING_LEVELS:
        assert features.is_nuisance(level)
    assert not features.is_nuisance("wet") and not features.is_nuisance("curve")
    frame = _synthetic(20_000)
    frame["x2"] = pd.Categorical(
        np.where(frame.x2 == "q", features.UNKNOWN, "p"),
        categories=["p", features.UNKNOWN],
        ordered=True,
    )
    fit = models.fit_severity(frame, "fatal", ("x1", "x2"), cluster=None)
    table = models.coefficient_table(frame, fit).set_index("level")
    assert bool(table.loc[features.UNKNOWN, "is_nuisance"]) and not table.loc["b", "is_nuisance"]


def test_holdout_merges_are_decided_on_the_training_years() -> None:
    frame = _synthetic(6_000)
    # Level "c" of x1 is common in the held-out years and rare in the training years: merged into
    # the reference on the training counts alone, in both parts.
    late = frame.crash_year >= 2023
    values = frame.x1.astype(str).to_numpy()
    values = np.where(~late & (values == "c") & (frame.index >= 100), "a", values)
    frame["x1"] = pd.Categorical(values, categories=["a", "b", "c"], ordered=True)
    train, test = frame[~late], frame[late]
    assert (train.x1 == "c").sum() < features.MIN_LEVEL_CRASHES <= (test.x1 == "c").sum()
    new_train, new_test, merged = models._merge_small_levels(train, test, ("x1", "x2"))
    assert merged == {"x1": ["c"]}
    assert list(new_test.x1.cat.categories) == ["a", "b"]
    assert (new_test.x1 == "a").sum() == (test.x1.isin(["a", "c"])).sum()
    assert len(new_train) == len(train) and len(new_test) == len(test)


def test_a_level_marking_a_field_not_read_is_never_merged_on_the_training_years(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _synthetic(6_000)
    # A not-read level held by few training crashes stays a level of its own in both parts:
    # merged, its crashes would be read as recorded at the reference.
    late = frame.crash_year >= 2023
    values = frame.x2.astype(str).to_numpy()
    values = np.where((frame.index % 40 == 0), features.NOT_READ_CITY_YEAR, values)
    frame["x2"] = pd.Categorical(
        values, categories=["p", "q", features.NOT_READ_CITY_YEAR], ordered=True
    )
    train, test = frame[~late], frame[late]
    assert (train.x2 == features.NOT_READ_CITY_YEAR).sum() < features.MIN_LEVEL_CRASHES
    new_train, new_test, merged = models._merge_small_levels(train, test, ("x1", "x2"))
    assert "x2" not in merged
    assert features.NOT_READ_CITY_YEAR in list(new_test.x2.cat.categories)
    # Folding the other missing levels keeps it too.
    monkeypatch.setattr(features, "PREDICTORS", {"x1": {}, "x2": {}})
    folded = models._fold_missing(frame)
    assert (folded.x2[frame.x2 == features.NOT_READ_CITY_YEAR] == features.NOT_READ_CITY_YEAR).all()


def test_the_ratio_of_two_levels_takes_its_interval_from_the_covariance() -> None:
    frame = _synthetic()
    fit = models.fit_severity(frame, "fatal", ("x1", "x2"))
    out = models.level_ratio(fit, "x1", "b", "c")
    b, c = fit.params["x1=b"], fit.params["x1=c"]
    variance = (
        fit.cov.loc["x1=b", "x1=b"] + fit.cov.loc["x1=c", "x1=c"] - 2 * fit.cov.loc["x1=b", "x1=c"]
    )
    assert out["ratio"] == pytest.approx(float(np.exp(b - c)))
    assert out["ratio_low"] == pytest.approx(float(np.exp(b - c - 1.959964 * np.sqrt(variance))))
    assert out["ratio_high"] == pytest.approx(float(np.exp(b - c + 1.959964 * np.sqrt(variance))))
    # b doubles the odds and c halves them: four times apart, clearly.
    assert out["ratio"] == pytest.approx(4.0, rel=0.25) and out["ratio_low"] > 1
    # Against the reference level the ratio is the level's own odds ratio.
    against_reference = models.level_ratio(fit, "x1", "b", "a")
    table = models.odds_ratios(fit).set_index("level")
    assert against_reference["ratio"] == pytest.approx(table.loc["b", "odds_ratio"])
    assert against_reference["ratio_low"] == pytest.approx(table.loc["b", "or_low"])
    ratios = models.level_ratios({"all zones": fit}, (("x1", "b", "c"),)).iloc[0]
    assert ratios.stratum == "all zones" and ratios.against == "c"
    assert ratios.odds_ratio_level == pytest.approx(table.loc["b", "odds_ratio"])
    assert ratios.ratio == pytest.approx(out["ratio"])


def test_a_regime_selects_its_records() -> None:
    frame = pd.DataFrame(
        {
            "province": ["28", "28", "28", "8", "48", "41", "41"],
            "municipality": ["28079", "28079", "28005", "08019", "48020", "41091", "41091"],
            "crash_year": [2018, 2019, 2017, 2018, 2024, 2016, 2019],
        }
    )
    regimes = models.REGIMES
    assert list(regimes["madrid_city_2016_2018"].rows(frame)) == [1, 0, 0, 0, 0, 0, 0]
    assert list(regimes["catalonia"].rows(frame)) == [0, 0, 0, 1, 0, 0, 0]
    assert list(regimes["basque_country"].rows(frame)) == [0, 0, 0, 0, 1, 0, 0]
    assert list(regimes["andalusia_2016_2018"].rows(frame)) == [0, 0, 0, 0, 0, 1, 0]
    # The page names each regime's records from the same keys.
    assert list(regimes) == list(features.REGIME_RECORDS)
    # The two codings of single cities are marked in the model frame, crash by crash.
    marked = frame.assign(
        **{
            features.LOW_JUNCTION: frame.crash_year.eq(2018),
            features.HOUR_FILLED: frame.municipality.eq("08019"),
        }
    )
    assert list(models.CITY_REGIMES["low_junction_years"].rows(marked)) == [1, 0, 0, 1, 0, 0, 0]
    assert list(models.CITY_REGIMES["hour_zero_filled"].rows(marked)) == [0, 0, 0, 1, 0, 0, 0]
    assert not set(models.CITY_REGIMES) & set(regimes)


def test_recording_regime_and_the_refit_without_some_provinces() -> None:
    frame = _synthetic(30_000)
    frame["municipality"] = frame.province.str.zfill(2) + "001"
    inside = frame.province.isin(["1", "2"])
    rng = np.random.default_rng(5)
    unknown = inside & (rng.random(len(frame)) < 0.4)
    frame["x2"] = pd.Categorical(
        np.where(unknown, features.UNKNOWN, frame.x2.astype(str)),
        categories=["p", "q", features.UNKNOWN],
        ordered=True,
    )
    regimes = {
        "first_two": models.Regime("provinces 1 and 2", ("1", "2")),
        "early_third": models.Regime("province 3 until 2017", ("3",), last_year=2017),
    }
    regime = models.recording_regime(frame, ("1", "2"), ("x1", "x2"), regimes)
    row = regime.set_index("level").loc[features.UNKNOWN]
    assert row.crashes == int(unknown.sum()) and row.catalan_share_of_level == 1.0
    assert row.share_of_catalan_crashes == pytest.approx(unknown.sum() / inside.sum())
    assert row.share_of_other_crashes == 0
    # Where the level's crashes are: all in the first regime, none in the second, and the
    # province-year with most of them.
    assert row.share_in_first_two == 1.0 and row.share_in_early_third == 0.0
    places = frame[unknown].groupby(["province", "crash_year"]).size()
    assert (row.main_province, row.main_year) == places.idxmax()
    assert row.main_province_year_share == pytest.approx(places.max() / unknown.sum())
    fit = models.fit_severity(frame, "fatal", ("x1", "x2"))
    out = models.regime_sensitivity(frame, {"fatal": fit}, {"first_two": regimes["first_two"]})
    assert set(out.regime) == {"first_two"} and set(out.regime_label) == {"provinces 1 and 2"}
    out = out.set_index(["predictor", "level"])
    assert int(out.n_without.iloc[0]) == int((~inside).sum())
    # The level that exists only inside the dropped provinces cannot be refitted, and held by two
    # provinces it has no interval to be inside or outside of.
    assert np.isnan(out.loc[("x2", features.UNKNOWN), "odds_ratio_without"])
    assert bool(out.loc[("x2", features.UNKNOWN), "is_nuisance"])
    assert np.isnan(out.loc[("x2", features.UNKNOWN), "or_low"])
    assert pd.isna(out.loc[("x2", features.UNKNOWN), "within_full_interval"])
    # The true effect of level b is the same everywhere, so it survives the refit.
    assert bool(out.loc[("x1", "b"), "within_full_interval"])


def test_a_flag_is_false_for_a_missing_estimate_and_empty_without_an_interval() -> None:
    table = pd.DataFrame(
        {
            "low": [0.5, 0.5, 0.5, np.nan, np.nan],
            "high": [2.0, 2.0, 2.0, np.nan, np.nan],
            "estimate": [1.0, 3.0, np.nan, 1.0, np.nan],
        }
    )
    table["inside"] = models._within(table.estimate, table.low, table.high)
    lines = table.to_csv(index=False).splitlines()[1:]
    assert [line.rsplit(",", 1)[1] for line in lines] == ["True", "False", "False", "", ""]


def test_a_regime_refit_lists_the_levels_either_fit_leaves_out() -> None:
    frame = _with_left_out_levels(_synthetic(60_000))
    # Outside the regime's provinces no crash at level b is fatal: the refit leaves it out.
    regime = models.Regime("the first 22 provinces", tuple(PROVINCES[:22]))
    frame["fatal"] = frame.fatal & ~((frame.x1 == "b") & ~regime.rows(frame))
    fit = models.fit_severity(frame, "fatal", ("x1", "x2", "x3"))
    out = models.regime_sensitivity(frame, {"fatal": fit}, {"first": regime})
    assert list(out.predictor + "=" + out.level) == fit.levels
    out = out.set_index("level")
    # The full model gives it an interval and the refit no odds ratio: not inside.
    lost = out.loc["b"]
    assert np.isfinite(lost.or_low) and np.isnan(lost.odds_ratio_without)
    assert pd.notna(lost.within_full_interval) and not lost.within_full_interval
    assert lost.crashes_without == int(((frame.x1 == "b") & ~regime.rows(frame)).sum())
    # A level the full model leaves out has no interval to be inside of.
    for level in ("d", "same"):
        assert out.loc[level, ["odds_ratio", "or_low", "or_high"]].isna().all()
        assert out.loc[level, "crashes"] > 0 and pd.isna(out.loc[level, "within_full_interval"])


def test_a_level_the_reading_as_recorded_lacks_is_outside_the_models_interval() -> None:
    # The fields of some records are left unread in the model and read in the comparison, which
    # then has no such level: its flag is False, neither True nor empty, since the model gives an
    # interval and the reading no odds ratio to lie inside it.
    recorded = _synthetic()
    unread = np.random.default_rng(37).random(len(recorded)) < 0.1
    categories = ["p", "q", features.NOT_READ_CITY_YEAR]
    frame = recorded.assign(
        x2=pd.Categorical(
            np.where(unread, features.NOT_READ_CITY_YEAR, recorded.x2.astype(str)),
            categories=categories,
            ordered=True,
        )
    )
    # A level only the reading as recorded has, for the other side.
    recorded["x2"] = recorded.x2.cat.add_categories(features.UNKNOWN)
    recorded.loc[np.random.default_rng(41).random(len(recorded)) < 0.1, "x2"] = features.UNKNOWN
    fit = models.fit_severity(frame, "fatal", ("x1", "x2"))
    out = models.city_year_sensitivity(frame, frame, {"fatal": fit}, recorded=recorded)
    out = out.set_index("level")
    lost = out.loc[features.NOT_READ_CITY_YEAR]
    assert np.isfinite([lost.odds_ratio, lost.or_low, lost.or_high]).all()
    assert np.isnan(lost.odds_ratio_as_recorded) and lost.crashes_as_recorded == 0
    assert pd.notna(lost.within_model_interval) and not lost.within_model_interval
    gained = out.loc[features.UNKNOWN]
    assert np.isnan(gained.odds_ratio) and np.isfinite(gained.odds_ratio_as_recorded)
    assert pd.isna(gained.within_model_interval)
    assert bool(out.loc["b", "within_model_interval"])


# ---- the committed tables, and the document that quotes them ----------------------------------

needs_tables = pytest.mark.skipif(
    not summaries.model_tables_present(), reason="run `python scripts/model.py` first"
)

# Each table's estimates with their intervals, and what is empty where the interval is.
INTERVALS = {
    "q3_model_coefficients": [
        ("odds_ratio", "or_low", "or_high", ("se", "p_value", "cr2_width_ratio"))
    ],
    "q3_zone_strata": [("odds_ratio", "or_low", "or_high", ("se", "p_value", "cr2_width_ratio"))],
    "q3_location_contrasts": [
        ("odds_ratio", "or_low", "or_high", ("se", "cr2_width_ratio")),
        ("odds_ratio_terms", "or_low_terms", "or_high_terms", ("cr2_width_ratio_terms",)),
    ],
    "q3_location_sensitivity": [("odds_ratio", "or_low", "or_high", ("se", "cr2_width_ratio"))],
    "q3_period_refits": [
        ("odds_ratio", "or_low", "or_high", ()),
        ("ratio_to_before", "ratio_to_before_low", "ratio_to_before_high", ("p_value_change",)),
    ],
    "q3_regime_sensitivity": [
        ("odds_ratio", "or_low", "or_high", ("within_full_interval",)),
        ("odds_ratio_without", "or_low_without", "or_high_without", ()),
    ],
    "q3_regime_locations": [
        ("odds_ratio", "or_low", "or_high", ("within_full_interval",)),
        ("odds_ratio_without", "or_low_without", "or_high_without", ()),
    ],
    "q3_city_year_sensitivity": [
        ("odds_ratio", "or_low", "or_high", ("within_model_interval",)),
        ("odds_ratio_as_recorded", "or_low_as_recorded", "or_high_as_recorded", ()),
    ],
    "q3_adverse_conditions": [("odds_ratio", "or_low", "or_high", ("cr2_width_ratio",))],
    "q3_junction_sensitivity": [("odds_ratio", "or_low", "or_high", ())],
    "q3_level_ratios": [("ratio", "ratio_low", "ratio_high", ("p_value", "cr2_width_ratio"))],
    "q3_one_vehicle_types": [("odds_ratio", "or_low", "or_high", ("cr2_width_ratio",))],
}


@needs_tables
@pytest.mark.parametrize("name", INTERVALS)
def test_a_published_interval_goes_with_its_estimate_and_its_test(name: str) -> None:
    table = pd.read_csv(TABLES_DIR / f"{name}.csv")
    known = {column for estimates in INTERVALS[name] for column in estimates[1:3]}
    assert known == {c for c in table if re.search(r"(^|_)(low|high)(_|$)", c)}, name
    for estimate, low, high, others in INTERVALS[name]:
        empty = table[low].isna()
        # Both ends or neither, and none without an odds ratio; the interval holds the odds ratio.
        assert (table[high].isna() == empty).all(), low
        given = table[~empty]
        assert given[estimate].between(given[low], given[high]).all(), estimate
        # The standard error, the p-value and the flag are empty with it, but for a reference
        # level's p-value.
        reference = table.get("is_reference", pd.Series(False, index=table.index)).astype(bool)
        for column in others:
            assert (table[column].isna() == empty)[~reference].all(), column


@needs_tables
@pytest.mark.parametrize(
    ("name", "flag", "refitted"),
    [
        ("q3_regime_sensitivity", "within_full_interval", "odds_ratio_without"),
        ("q3_regime_locations", "within_full_interval", "odds_ratio_without"),
        ("q3_city_year_sensitivity", "within_model_interval", "odds_ratio_as_recorded"),
    ],
)
def test_a_published_flag_says_where_the_other_odds_ratio_lies(
    name: str, flag: str, refitted: str
) -> None:
    table = pd.read_csv(TABLES_DIR / f"{name}.csv")
    with_interval = table[table.or_low.notna()]
    inside = with_interval[refitted].between(with_interval.or_low, with_interval.or_high)
    # An odds ratio the other fit does not give is not inside.
    assert (with_interval[flag].eq(True) == inside).all()
    assert (with_interval[flag].eq(False) == ~inside).all()
    assert inside.any()
    assert table.loc[table.or_low.isna(), flag].isna().all()


@needs_tables
@pytest.mark.parametrize(
    ("name", "ratio", "refitted"),
    [
        ("q3_regime_sensitivity", "ratio_without_to_full", "odds_ratio_without"),
        ("q3_city_year_sensitivity", "ratio_as_recorded_to_model", "odds_ratio_as_recorded"),
    ],
)
def test_a_published_ratio_is_empty_where_either_odds_ratio_is_and_says_so(
    name: str, ratio: str, refitted: str
) -> None:
    table = pd.read_csv(TABLES_DIR / f"{name}.csv")
    either = table.odds_ratio.isna() | table[refitted].isna()
    assert either.any() and (table[ratio].isna() == either).all()
    assert (table[ratio] / (table[refitted] / table.odds_ratio) - 1).abs().max() < 1e-4
    assert dictionary.TABLES[name].columns[ratio] == (
        f"{refitted} ÷ odds_ratio; empty where either of them is."
    )


@needs_tables
def test_the_published_intervals_rest_on_enough_provinces_and_the_methods_say_so() -> None:
    if not DGT_PROCESSED_CRASHES.exists():
        pytest.skip("run `python scripts/build_tables.py` first (processed crashes missing)")
    frame = features.model_frame()
    table = pd.read_csv(TABLES_DIR / "q3_model_coefficients.csv")
    table = table[~table.is_reference.astype(bool) & table.odds_ratio.notna()]
    provinces = {
        (outcome, predictor, str(level)): count
        for outcome in features.OUTCOMES
        for predictor in table.predictor.unique()
        for level, count in frame[frame[outcome].astype(bool)]
        .groupby(predictor, observed=True)
        .province.nunique()
        .items()
    }
    # The rule reads each level's own crashes. No level is set against a reference whose crashes
    # with the outcome come from too few provinces either, which it would not see.
    references = [(p, str(frame[p].cat.categories[0])) for p in table.predictor.unique()]
    assert all(
        provinces[(outcome, *reference)] >= models.MIN_EVENT_PROVINCES
        for outcome in features.OUTCOMES
        for reference in references
    )
    held = pd.Series(
        [provinces[(row.outcome, row.predictor, str(row.level))] for row in table.itertuples()],
        index=table.index,
    )
    enough = held >= models.MIN_EVENT_PROVINCES
    assert enough.any() and not enough.all()
    assert (
        table.or_low.notna() == (enough & (table.effective_df >= models.MIN_EFFECTIVE_DF))
    ).all()

    # The methods document states the rule, the checks on each fit and what the refits without a
    # set of records show, with the numbers of the tables.
    methods = " ".join(
        (PROJECT_ROOT / "docs" / "methodology.md").read_text(encoding="utf-8").split()
    )
    assert (
        "so a level whose crashes with the outcome come from fewer than "
        f"{models.MIN_EVENT_PROVINCES} provinces has an odds ratio and no interval" in methods
    )
    assert models.MIN_REFERENCE_CRASHES == 10
    assert (
        f"(a log odds ratio beyond {models.MAX_LOG_ODDS:g} either way, terms that nearly repeat "
        "one another, or a reference level with fewer than ten crashes with the outcome or "
        "without it)" in methods
    )
    refits = pd.read_csv(TABLES_DIR / "q3_regime_sensitivity.csv")
    refits = refits[refits.regime != "catalonia"]
    assert not refits.within_full_interval.eq(False).any()
    locations = pd.read_csv(TABLES_DIR / "q3_regime_locations.csv")
    locations = locations[locations.regime != "catalonia"]
    assert not locations.within_full_interval.eq(False).any()
    assert (
        "Without each of the last three, the odds ratio of every recorded circumstance and of "
        "every contrast of zone and road type stays inside the full model's interval wherever "
        "there is one, in both regressions" in methods
    )
    recorded = refits[~refits.is_nuisance.astype(bool)]
    without_one = recorded[recorded.or_low.isna()]
    assert set(without_one.level) == {"urban motorway or dual carriageway"}
    counts = [
        provinces[(o, "zone", "urban motorway or dual carriageway")] for o in ("fatal", "serious")
    ]
    assert (
        "Of the recorded circumstances only the urban-motorway zone has none: its crashes with a "
        f"death come from {counts[0]} provinces, and those with a death or a hospitalisation from "
        f"{counts[1]}" in methods
    )

    def moved(rows: pd.DataFrame, regime: str, level: str) -> list[str]:
        """'1.01 to 1.60' for each outcome, the largest move among ``rows`` in both."""
        moves = []
        for outcome in features.OUTCOMES:
            part = rows[rows.outcome == outcome]
            row = part.loc[np.log(part.ratio_without_to_full).abs().idxmax()]
            assert (row.regime, row.level) == (regime, level), outcome
            moves.append(f"{row.odds_ratio:.2f} to {row.odds_ratio_without:.2f}")
        return moves

    zone = moved(recorded, "madrid_city_2016_2018", "urban motorway or dual carriageway")
    row = without_one[without_one.regime == "madrid_city_2016_2018"].iloc[0]
    assert (
        f"It is also the one that moves most, from {zone[0]} for a death and from {zone[1]} for a "
        "death or a hospitalisation, without Madrid city's records of 2016-2018, which hold "
        f"{1 - row.crashes_without / row.crashes:.0%} of all the crashes" in methods
    )
    # The contrasts of zone and road type are a set of their own: how many of them have no
    # interval, the same ones in both regressions, and the one that moves most.
    contrasts = locations.assign(level=locations.zone + ", " + locations.road)
    contrast = moved(
        contrasts, "madrid_city_2016_2018", "urban motorway or dual carriageway, autovía"
    )
    fatal, serious = (
        set(contrasts[contrasts.or_low.isna() & (contrasts.outcome == o)].level)
        for o in ("fatal", "serious")
    )
    assert fatal == serious
    number = source_profile.NUMBER_WORDS
    assert (
        f"{number[len(fatal)].capitalize()} of the {number[contrasts.level.nunique()]} contrasts "
        "have no interval in either regression. The one that moves most, again without Madrid "
        "city's records of 2016-2018, is the urban motorway or dual carriageway coded autovía, "
        f"from {contrast[0]} for a death and from {contrast[1]} for a death or a hospitalisation"
        in methods
    )
    missing = refits[refits.is_nuisance.astype(bool) & refits.or_low.notna()]
    assert set(zip(missing.outcome, missing.predictor, missing.level, strict=True)) == {
        ("fatal", "weather", "unknown"),
        ("fatal", "surface", "unknown"),
        ("serious", "weather", "unknown"),
        ("serious", "surface", "unknown"),
        ("serious", "alignment", "unknown"),
    }
    assert (
        "those with an interval stay inside it: the weather's and the road surface's \"unknown\" in "
        "both regressions and the alignment's in the one for a death or a hospitalisation"
        in methods
    )
    weather = refits[
        (refits.regime == "madrid_city_2016_2018")
        & (refits.predictor == "weather")
        & (refits.level == features.NOT_SPECIFIED)
    ].set_index("outcome")
    share = pd.read_csv(TABLES_DIR / "q3_recording_regime.csv").query(
        "predictor == 'weather' and level == @features.NOT_SPECIFIED"
    )
    fatal, serious = (
        f"{weather.loc[o].odds_ratio:.2f} to {weather.loc[o].odds_ratio_without:.2f}"
        for o in ("fatal", "serious")
    )
    assert (
        f'The weather "not specified", {share.iloc[0].share_in_madrid_city_2016_2018:.1%} of '
        "whose crashes are Madrid city's of 2016-2018, moves without those records from "
        f"{fatal} for a death and from {serious} for a death or a hospitalisation" in methods
    )
