"""L3 localisation from the vertebrae_L3 mask (architecture §5).

Missing or fragmented L3 is flagged with a status, never a crash.
Array layout: mask[x, y, z] in RAS, z = slice index.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy import ndimage

L3Status = Literal["ok", "fragmented", "missing"]


CentreSource = Literal["vertebral_body", "whole_vertebra"]


@dataclass(frozen=True)
class L3Result:
    status: L3Status
    z_lo: int | None = None  # inclusive slice range of the L3 vertebral BODY
    z_hi: int | None = None
    centre: int | None = None  # centroid slice of the vertebral body
    n_components: int = 0
    largest_fraction: float | None = None  # share of L3 voxels in the largest component
    centre_source: CentreSource | None = None
    evidence: dict[str, object] = field(default_factory=dict)

    @property
    def range(self) -> tuple[int, int] | None:
        return None if self.z_lo is None or self.z_hi is None else (self.z_lo, self.z_hi)


def _largest_component(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels, _ = ndimage.label(m)  # 6-connected
    sizes = np.bincount(labels.ravel())[1:]
    return labels == (int(np.argmax(sizes)) + 1), sizes


def vertebral_body(
    vertebra: np.ndarray, min_canal_fraction: float
) -> tuple[np.ndarray, float | None]:
    """The vertebral body of a whole-vertebra mask (array [x, y, z] in RAS: y = anterior).

    TotalSegmentator-style vertebra masks include the posterior elements (pedicles, laminae,
    spinous process), which reach well below the body. The body is the part ANTERIOR to the
    spinal canal: per axial slice the canal is the largest enclosed hole in the mask; slices
    whose hole is smaller than `min_canal_fraction` of the largest one are ignored; the cut is
    the median anterior edge of the canal. Returns (body mask, cut y) or (input, None) if no
    canal is found (then the caller falls back to the whole vertebra and says so). Pure."""
    m = vertebra.astype(bool)
    areas, fronts = [], []
    for z in np.nonzero(m.any(axis=(0, 1)))[0]:
        sl = m[:, :, z]
        holes, n = ndimage.label(ndimage.binary_fill_holes(sl) & ~sl)
        if n == 0:
            continue
        sizes = np.bincount(holes.ravel())[1:]
        k = int(np.argmax(sizes)) + 1
        areas.append(int(sizes.max()))
        fronts.append(int(np.nonzero(holes == k)[1].max()))
    if not areas:
        return m, None
    a, f = np.asarray(areas), np.asarray(fronts)
    cut = float(np.median(f[a >= min_canal_fraction * a.max()]))
    body = m.copy()
    body[:, : int(np.floor(cut)) + 1, :] = False
    if not body.any():
        return m, None
    return _largest_component(body)[0], cut


def l3_from_mask(mask: np.ndarray, min_canal_fraction: float) -> L3Result:
    """z-range and centroid slice of the L3 vertebral BODY.

    The largest 3D connected component is taken first ("fragmented" = the mask had more than
    one component; on the sanity cases these were 1-4 voxel specks, not a split vertebra).
    Then the body is isolated anterior to the spinal canal (`vertebral_body`), because the
    whole vertebra's posterior elements extend ~20 mm below the body and would widen the
    L3 range (the readout slab is "slices spanning the L3 vertebral body", readout.yaml)."""
    m = mask.astype(bool)
    if not m.any():
        return L3Result("missing", evidence={"reason": "vertebrae_L3 mask is empty"})
    largest, sizes = _largest_component(m)
    n = len(sizes)
    body, cut = vertebral_body(largest, min_canal_fraction)
    source: CentreSource = "vertebral_body" if cut is not None else "whole_vertebra"
    zs = np.nonzero(body.any(axis=(0, 1)))[0]
    centre = round(float(np.nonzero(body)[2].mean()))
    status: L3Status = "fragmented" if n > 1 else "ok"
    evidence: dict[str, object] = {"component_sizes": sorted(sizes.tolist(), reverse=True)}
    if n > 1:
        evidence["note"] = "range and centre taken from the largest component"
    if cut is None:
        evidence["centre_note"] = "spinal canal not found: whole-vertebra range and centre used"
    else:
        evidence["canal_anterior_edge_y"] = cut
    return L3Result(
        status,
        int(zs[0]),
        int(zs[-1]),
        centre,
        int(n),
        float(sizes.max() / sizes.sum()),
        source,
        evidence,
    )


# --------------------------------------------------------------------------- R6 by level
# Audit 2026-11-29, decision D1: R6 is scored by vertebral LEVEL, not in L3-body-height units.

VERTEBRAE: tuple[str, ...] = (
    *(f"C{i}" for i in range(1, 8)),
    *(f"T{i}" for i in range(1, 13)),
    *(f"L{i}" for i in range(1, 6)),
    "S1",
)

LevelStatus = Literal["ok", "no_reference_l3", "l3_missing", "outside_reference_coverage"]


@dataclass(frozen=True)
class ZExtent:
    lo: int  # inclusive slice range of the vertebra's largest component
    hi: int
    centre: float  # centroid slice (not rounded)


def z_extent(mask: np.ndarray, min_canal_fraction: float) -> ZExtent | None:
    """z-range and centroid of a vertebra's BODY (largest component, anterior to the canal);
    None if the mask is empty. Same body definition as the predicted L3 (l3_from_mask)."""
    m = mask.astype(bool)
    if not m.any():
        return None
    body, _ = vertebral_body(_largest_component(m)[0], min_canal_fraction)
    z = np.nonzero(body)[2]
    return ZExtent(int(z.min()), int(z.max()), float(z.mean()))


def level_offset(
    reference: Mapping[str, ZExtent], pred_centre: float | None, target: str = "L3"
) -> tuple[LevelStatus, int | None, str | None]:
    """Which reference vertebra the predicted `target` centre falls in, as a level offset.

    Returns (status, offset in levels [+ = caudal], matched reference level). Pure.
    - The predicted centre slice is matched to the reference vertebra whose z-range contains
      it (nearest centroid if several overlap); if it falls in a disc gap between reference
      vertebrae, to the vertebra with the nearest centroid.
    - Outside the z-coverage of all reference vertebrae: "outside_reference_coverage" (the
      level cannot be told; counted as a failure by R6, never as a pass).
    """
    if target not in reference:
        return "no_reference_l3", None, None
    if pred_centre is None:
        return "l3_missing", None, None
    known = {k: v for k, v in reference.items() if k in VERTEBRAE}
    lo, hi = min(v.lo for v in known.values()), max(v.hi for v in known.values())
    if not lo <= pred_centre <= hi:
        return "outside_reference_coverage", None, None
    containing = {k: v for k, v in known.items() if v.lo <= pred_centre <= v.hi}
    pool = containing or known
    level = min(pool, key=lambda k: (abs(pool[k].centre - pred_centre), VERTEBRAE.index(k)))
    return "ok", VERTEBRAE.index(level) - VERTEBRAE.index(target), level
