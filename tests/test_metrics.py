"""The scoring functions behind the severity model's evaluation.

A constant prediction (a prevalence benchmark) has no calibration slope, and must return one as
missing rather than fail; a perfectly calibrated prediction must score a slope near 1 and an
intercept near 0; the Brier skill of the prevalence itself is 0.
"""

from __future__ import annotations

import numpy as np
import pytest

from dgt_stats import metrics
from dgt_stats.microdata.common import wilson


def test_constant_prediction_has_no_calibration_slope() -> None:
    y = np.array([0, 1, 0, 0, 1, 0, 0, 0])
    slope, intercept = metrics.calibration_fit(y, np.full(len(y), y.mean()))
    assert np.isnan(slope) and np.isnan(intercept)
    scores = metrics.scores(y, np.full(len(y), y.mean()))
    assert scores["brier_skill"] == pytest.approx(0.0)
    assert scores["calibration_in_the_large"] == pytest.approx(0.0, abs=1e-8)


def test_the_calibration_slope_has_its_interval() -> None:
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.6, 4_000)
    y = (rng.random(p.size) < p).astype(int)
    result = metrics.scores(y, p)
    slope = result["calibration_slope"]
    low, high = result["calibration_slope_low"], result["calibration_slope_high"]
    assert low < slope < high
    assert np.isclose(low + high, 2 * slope)
    # Four times the crashes, half the width.
    more = metrics.scores(np.tile(y, 4), np.tile(p, 4))
    width = more["calibration_slope_high"] - more["calibration_slope_low"]
    assert np.isclose(width, (high - low) / 2, rtol=1e-6)


def test_calibrated_prediction_scores_slope_one() -> None:
    rng = np.random.default_rng(3)
    p = rng.uniform(0.02, 0.6, 40_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    slope, intercept = metrics.calibration_fit(y, p)
    assert slope == pytest.approx(1.0, abs=0.05)
    assert intercept == pytest.approx(0.0, abs=0.05)


def test_wilson_interval_stays_inside_zero_and_one() -> None:
    low, high = metrics.wilson(0, 20)
    assert low == 0.0 and 0 < high < 0.2
    low, high = metrics.wilson(20, 20)
    assert high == 1.0 and 0.8 < low < 1
    assert all(np.isnan(v) for v in metrics.wilson(0, 0))
    # With no event the lower end is exactly 0, and with nothing but events the upper end exactly
    # 1, for every size of group: a residue of 1e-17 would put the share outside its own interval.
    totals = np.arange(1, 5_000)
    low, high = wilson(np.zeros(totals.size), totals)
    assert (low == 0.0).all() and (high > 0).all() and (high < 1).all()
    low, high = wilson(totals, totals)
    assert (high == 1.0).all() and (low > 0).all() and (low < 1).all()


def test_the_ratio_of_two_shares_has_an_interval_that_turns_with_it() -> None:
    ratio, low, high = metrics.share_ratio(30, 100, 60, 400)
    assert ratio == pytest.approx(2.0)
    # The interval is symmetric on the logarithm, and the other way round it is its inverse.
    assert low * high == pytest.approx(ratio**2) and low < ratio < high
    other_way = metrics.share_ratio(60, 400, 30, 100)
    assert other_way == pytest.approx((1 / ratio, 1 / high, 1 / low))
    # Its spread is that of the delta method: 1/k - 1/n of each share, added up.
    spread = 1.96 * np.sqrt(1 / 30 - 1 / 100 + 1 / 60 - 1 / 400)
    assert np.log(high / ratio) == pytest.approx(spread)
    with pytest.raises(ValueError, match="an event on both sides"):
        metrics.share_ratio(0, 100, 60, 400)
