"""2D overlap and boundary metrics on one axial slice (architecture §6).

Conventions for empty masks (stated once, used everywhere):

    pred empty | ref empty | Dice  | HD95
    -----------+-----------+-------+-------------------------------------------
        no     |    no    | value | value
        yes    |    yes   | None  | None   -> "undefined"; excluded from medians and
                                             counted as n_undefined in metrics.parquet
        yes    |    no    | 0.0   | image diagonal (mm): the worst possible value
        no     |    yes   | 0.0   | image diagonal (mm)

HD95 = max of the two directed 95th-percentile surface distances (pred->ref, ref->pred),
in millimetres, using the in-plane pixel spacing.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def dice_2d(pred: np.ndarray, ref: np.ndarray) -> float | None:
    """Dice = 2|P∩R| / (|P|+|R|). None when both masks are empty."""
    p, r = pred.astype(bool), ref.astype(bool)
    total = int(p.sum()) + int(r.sum())
    if total == 0:
        return None  # both empty: undefined, not "perfect"
    return 2.0 * int((p & r).sum()) / total


def _surface(mask: np.ndarray) -> np.ndarray:
    """Boundary pixels: in the mask, with a 4-neighbour outside it (image edge = outside)."""
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def _directed_p95(src: np.ndarray, dst: np.ndarray, spacing: tuple[float, float]) -> float:
    """95th percentile of distances (mm) from each src surface pixel to the dst surface."""
    # distance_transform_edt measures distance to the nearest zero, so zero the dst surface
    dist_to_dst = ndimage.distance_transform_edt(~dst, sampling=spacing)
    return float(np.percentile(dist_to_dst[src], 95))


def hd95_2d(pred: np.ndarray, ref: np.ndarray, spacing: tuple[float, float]) -> float | None:
    """Symmetric in-plane HD95 in mm. See the module docstring for empty masks."""
    p, r = pred.astype(bool), ref.astype(bool)
    if not p.any() and not r.any():
        return None
    if not p.any() or not r.any():
        # one side empty: worst case = the image diagonal in mm
        return float(np.hypot(p.shape[0] * spacing[0], p.shape[1] * spacing[1]))
    sp, sr = _surface(p), _surface(r)
    return max(_directed_p95(sp, sr, spacing), _directed_p95(sr, sp, spacing))
