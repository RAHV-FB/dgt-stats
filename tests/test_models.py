import numpy as np
import pandas as pd
import pytest

from dgt_stats import features, models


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
            "province": rng.choice([str(i) for i in range(1, 11)], size=n),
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
    # Level b doubles the odds before the break year and does nothing from it, and only in
    # provinces 1 and 2, which stand for the region whose coding changed.
    rng = np.random.default_rng(9)
    late = (frame.crash_year >= 2023) & frame.province.isin(["1", "2"])
    log_odds = -2.5 + np.log(2) * ((frame.x1 == "b") & ~late) + 0.4 * (frame.x2 == "q")
    frame["fatal"] = rng.random(len(frame)) < 1 / (1 + np.exp(-log_odds))
    monkeypatch.setattr(features, "PREDICTORS", {"x1": {}, "x2": {}})
    monkeypatch.setattr(features, "PREDICTOR_LABELS", {"x1": "X1", "x2": "X2"})
    out = models.period_refits(
        frame, "fatal", break_year=2023, terms=(("x1", "b"),), provinces=("1", "2")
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
        ((frame.crash_year >= 2023) & ~frame.province.isin(["1", "2"])).sum()
    )
    inside_late = frame[(frame.crash_year >= 2023) & frame.province.isin(["1", "2"])]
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
            "province": rng.choice([str(i) for i in range(1, 21)], size=n),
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
    log_odds = -3.5 + np.array([cells[keys[i]][1] for i in picked])
    return pd.DataFrame(
        {
            "province": rng.choice([str(i) for i in range(1, 31)], size=n),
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
            "TIPO_ACCIDENTE": [2, 13, 7],
            "NUDO": [2, 1, pd.NA],
            "NUDO_INFO": [pd.NA, 2, pd.NA],
            "CONDICION_ILUMINACION": [1, 6, 999],
            "CONDICION_METEO": [1, 4, 7],
            "CONDICION_FIRME": [1, 3, 9],
            "TRAZADO_PLANTA": [998, 2, 4],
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
        "run-off or overturn",
        "pedestrian struck",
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
    assert out.set_index("profile")[death]["ref"] == pytest.approx(reference, rel=1e-6)
    assert out[death].between(0, 1).all()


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
            "province": rng.choice([str(i) for i in range(1, 11)], size=n),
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
            "province": rng.choice([str(i) for i in range(1, 11)], size=n),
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
    # The level that exists only inside the dropped provinces cannot be refitted.
    assert np.isnan(out.loc[("x2", features.UNKNOWN), "odds_ratio_without"])
    assert bool(out.loc[("x2", features.UNKNOWN), "is_nuisance"])
    # The true effect of level b is the same everywhere, so it survives the refit.
    assert bool(out.loc[("x1", "b"), "within_full_interval"])
