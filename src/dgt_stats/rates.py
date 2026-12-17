"""Rates with exact Poisson intervals, rate ratios, and Wilson intervals for shares.

Counts of deaths or involved drivers are treated as Poisson and their denominators as known.
Intervals are 95 % unless ``alpha`` says otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def poisson_interval(count: float, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Garwood) confidence interval for a Poisson count."""
    if np.isnan(count):
        return (np.nan, np.nan)
    low = 0.0 if count == 0 else stats.chi2.ppf(alpha / 2, 2 * count) / 2
    high = stats.chi2.ppf(1 - alpha / 2, 2 * (count + 1)) / 2
    return (float(low), float(high))


def rate(
    count: float, exposure: float, per: float = 100_000, alpha: float = 0.05
) -> tuple[float, float, float]:
    """``(rate, low, high)`` per ``per`` units of exposure."""
    if exposure is None or np.isnan(exposure) or exposure <= 0 or np.isnan(count):
        return (np.nan, np.nan, np.nan)
    low, high = poisson_interval(count, alpha)
    scale = per / exposure
    return (count * scale, low * scale, high * scale)


def add_rate(
    frame: pd.DataFrame,
    count: str,
    exposure: str,
    name: str,
    per: float = 100_000,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Add ``name``, ``name_low`` and ``name_high`` columns to a copy of ``frame``."""
    values = [
        rate(c, e, per, alpha)
        for c, e in zip(frame[count].astype(float), frame[exposure].astype(float))
    ]
    out = frame.copy()
    out[name] = [v[0] for v in values]
    out[f"{name}_low"] = [v[1] for v in values]
    out[f"{name}_high"] = [v[2] for v in values]
    return out


def rate_ratio(
    count_1: float,
    exposure_1: float,
    count_2: float,
    exposure_2: float,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Ratio of two Poisson rates with a log-normal interval.

    The bounds are NaN when either count is 0, and the ratio itself is NaN when the reference
    count is, since there is then nothing to divide by.
    """
    if min(exposure_1, exposure_2) <= 0 or np.isnan(count_1) or np.isnan(count_2):
        return (np.nan, np.nan, np.nan)
    if count_2 == 0:
        return (np.nan, np.nan, np.nan)
    ratio = (count_1 / exposure_1) / (count_2 / exposure_2)
    if count_1 == 0:
        return (ratio, np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(1 / count_1 + 1 / count_2)
    return (ratio, ratio * np.exp(-z * se), ratio * np.exp(z * se))


def mh_rate_ratio(
    strata: list[tuple[float, float, float, float]], alpha: float = 0.05
) -> tuple[float, float, float]:
    """Mantel-Haenszel ratio of two Poisson rates over strata, with a log-normal interval.

    Each stratum is ``(count_1, exposure_1, count_2, exposure_2)``. The ratio compares the two
    groups stratum by stratum and weights the comparisons by the strata's exposures, so it
    compares the groups as if they had the same mix of strata (of age bands, say). The variance
    of its logarithm is Greenland and Robins's for person-time (1985, *Biometrics* 41:55-68). With
    one stratum the ratio and its interval are :func:`rate_ratio`'s.
    """
    numerator = denominator = variance = 0.0
    for count_1, exposure_1, count_2, exposure_2 in strata:
        total = exposure_1 + exposure_2
        if total <= 0:
            continue
        numerator += count_1 * exposure_2 / total
        denominator += count_2 * exposure_1 / total
        variance += (count_1 + count_2) * exposure_1 * exposure_2 / total**2
    if numerator <= 0 or denominator <= 0:
        return (np.nan, np.nan, np.nan)
    ratio = numerator / denominator
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(variance / (numerator * denominator))
    return (ratio, ratio * np.exp(-z * se), ratio * np.exp(z * se))


def wilson_interval(share: float, n: float, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a share of ``n`` observations.

    No analysis calls it: the crash explorer computes the same interval in the browser
    (``dgt_stats/site/assets/tools.js``), and the browser tests check the page against this
    function.
    """
    if np.isnan(share) or np.isnan(n) or n <= 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    centre = (share + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (max(centre - half, 0.0), min(centre + half, 1.0))
