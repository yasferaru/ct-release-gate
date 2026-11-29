"""SMA relative error and Bland-Altman agreement (architecture §6, R3).

Relative error (%) = 100 * (model - reference) / reference, per case.
Bland-Altman on those relative errors: bias = mean, 95% LoA = bias ± 1.96 * SD (ddof=1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

LOA_Z = 1.96


def relative_error_pct(model: float | None, reference: float | None) -> float | None:
    """None when either value is missing or the reference is not positive."""
    if model is None or reference is None or not np.isfinite(model) or reference <= 0:
        return None
    return 100.0 * (model - reference) / reference


@dataclass(frozen=True)
class BlandAltman:
    n: int
    bias: float
    sd: float
    loa_low: float
    loa_high: float


def bland_altman(rel_errors_pct: Sequence[float]) -> BlandAltman | None:
    """Bias and 95% limits of agreement of relative errors; None if fewer than 2 values."""
    x = np.asarray([v for v in rel_errors_pct if v is not None and np.isfinite(v)], float)
    if x.size < 2:
        return None
    bias, sd = float(x.mean()), float(x.std(ddof=1))
    return BlandAltman(int(x.size), bias, sd, bias - LOA_Z * sd, bias + LOA_Z * sd)
