"""Seeded percentile bootstrap CIs (architecture §6).

Resampling unit is the CASE, not the slice: slices of one scan are correlated, so each
resample draws cases with replacement and pools all their slices (cluster bootstrap).
Seed, resample count and CI level come from thresholds.yaml `bootstrap`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

Stat = Callable[[np.ndarray], float]


def median(x: np.ndarray) -> float:
    return float(np.median(x))


def percentile(q: float) -> Stat:
    def stat(x: np.ndarray) -> float:
        return float(np.percentile(x, q))

    return stat


def bootstrap_ci(
    groups: Sequence[np.ndarray],
    stat: Stat,
    *,
    n_resamples: int,
    ci_level: float,
    seed: int,
) -> tuple[float, float] | None:
    """Percentile CI of `stat` over pooled values, resampling groups (cases) with replacement.

    `groups[i]` holds the values of case i (one value for per-case metrics).
    Returns None if there are no values.
    """
    groups = [np.asarray(g, float) for g in groups if len(g)]
    if not groups:
        return None
    rng = np.random.default_rng(seed)
    n = len(groups)
    stats = np.empty(n_resamples)
    for b in range(n_resamples):
        pick = rng.integers(0, n, size=n)
        stats[b] = stat(np.concatenate([groups[i] for i in pick]))
    alpha = (1.0 - ci_level) / 2.0
    lo, hi = np.percentile(stats, [100 * alpha, 100 * (1 - alpha)])
    return float(lo), float(hi)
