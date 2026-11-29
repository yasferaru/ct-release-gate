"""Input QC flags Q1-Q5 (architecture §4).

QC runs on the image before inference. Every number comes from config/qc.yaml via
`QCConfig`; this module contains no thresholds of its own.

Array layout: `hu[x, y, z]`, RAS (x -> Right, y -> Anterior, z -> Superior).
L3 range: inclusive slice indices `(lo, hi)`, either provisional (middle of the body
z-extent, before inference) or from the model (after inference).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import ndimage

from ctgate.data.ingest import Volume

Severity = Literal["none", "soft", "hard"]
L3Source = Literal["provisional", "model"]
L3Range = tuple[int, int]


@dataclass(frozen=True)
class PhaseEstimate:
    """What a contrast-phase estimator says about one scan. A model estimate, not a
    reference: `phase` is the estimator's own label (mapped to a declared phase by
    qc.yaml Q5.estimator_phase_map), `probability` its own confidence for that label."""

    phase: str | None
    probability: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    unavailable: str | None = None  # why there is no estimate for this scan


PhaseEstimator = Callable[[Path], PhaseEstimate | str | None]

_CONNECTIVITY_2D = ndimage.generate_binary_structure(2, 2)  # 8-connected


# --------------------------------------------------------------------------- config


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProvisionalL3(_Strict):
    basis: Literal["body_z_extent"]
    window_fraction: float = Field(gt=0, le=1)


class Q1Params(_Strict):
    name: str
    detects: str
    body_hu_threshold: float
    edge_touch_fraction_exclude: float = Field(ge=0, le=1)


class Q2Params(_Strict):
    name: str
    detects: str
    muscle_hu_min: float
    muscle_hu_max: float
    min_component_area_cm2: float = Field(ge=0)


class Q3Params(_Strict):
    name: str
    detects: str
    metal_hu_threshold: float
    metal_hu_threshold_alternative: float
    spine_box_half_width_mm: float = Field(gt=0)
    spine_box_depth_mm: float = Field(gt=0)
    # Volumes, not voxel counts: a count means a different amount of metal at every voxel
    # size (0.6 mm x 0.6 mm x 1 mm = 0.36 mm^3 vs 1 mm x 1 mm x 5 mm = 5 mm^3 per voxel).
    min_metal_volume_mm3: float = Field(gt=0)
    metal_volume_hard_mm3: float = Field(gt=0)


class Q4Params(_Strict):
    name: str
    detects: str
    z_gap_tolerance_factor: float = Field(gt=1)


class Q5Params(_Strict):
    name: str
    detects: str
    phase_source_order: list[Literal["metadata", "totalseg_get_phase"]]
    phases: list[str]
    # estimator label -> declared phase (totalseg_get_phase says e.g. "arterial_late")
    estimator_phase_map: dict[str, str]

    @model_validator(mode="after")
    def _map_targets_are_declared_phases(self) -> Q5Params:
        bad = sorted(v for v in self.estimator_phase_map.values() if v not in self.phases)
        if bad:
            raise ValueError(f"estimator_phase_map maps to undeclared phases {bad}")
        return self


class QCFlags(_Strict):
    Q1: Q1Params
    Q2: Q2Params
    Q3: Q3Params
    Q4: Q4Params
    Q5: Q5Params


class Ingest(_Strict):
    max_direction_deviation: float = Field(gt=0, le=1e-2)


class QCConfig(_Strict):
    schema_version: int
    ingest: Ingest
    provisional_l3: ProvisionalL3
    flags: QCFlags
    routing: dict[str, str]


# --------------------------------------------------------------------------- result


@dataclass(frozen=True)
class FlagResult:
    flag: str  # e.g. "Q1_truncated_fov"
    value: float | str | None
    severity: Severity
    evidence: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- 2D helpers


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Largest 8-connected component of a 2D boolean mask (empty if none)."""
    labels, n = ndimage.label(mask, structure=_CONNECTIVITY_2D)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())[1:]
    return labels == (int(np.argmax(sizes)) + 1)


def torso_mask(hu2d: np.ndarray, body_hu_threshold: float) -> np.ndarray:
    """Largest component of HU > threshold on one axial slice, with internal holes filled.

    Filling matters: bowel gas and lungs are below the body threshold, and without filling
    their edges would count as "body boundary" and dilute Q1's edge-touch fraction.
    """
    return ndimage.binary_fill_holes(largest_component(hu2d > body_hu_threshold))


def boundary(mask: np.ndarray) -> np.ndarray:
    """Mask pixels with a 4-neighbour outside the mask (the image edge counts as outside)."""
    padded = np.pad(mask, 1, constant_values=False)
    return mask & ~ndimage.binary_erosion(padded)[1:-1, 1:-1]


def edge_touch_fraction(mask: np.ndarray) -> float:
    """Fraction of the mask's boundary pixels that lie on the image border."""
    edge = boundary(mask)
    n_boundary = int(edge.sum())
    if n_boundary == 0:
        return 0.0
    border = np.zeros_like(mask, dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    return float((edge & border).sum()) / n_boundary


def arm_mask(
    hu2d: np.ndarray, torso: np.ndarray, pixel_area_cm2: float, p: Q2Params
) -> tuple[np.ndarray, list[float]]:
    """Muscle-HU components disconnected from and lateral to the torso, above the area threshold.

    Returns the union mask and each qualifying component's area (cm^2).
    """
    out = np.zeros_like(torso, dtype=bool)
    if not torso.any():
        return out, []
    xs = np.nonzero(torso.any(axis=1))[0]
    x_min, x_max = int(xs.min()), int(xs.max())
    muscle = (hu2d >= p.muscle_hu_min) & (hu2d <= p.muscle_hu_max)
    labels, n = ndimage.label(muscle, structure=_CONNECTIVITY_2D)
    areas: list[float] = []
    for i in range(1, n + 1):
        comp = labels == i
        if (comp & torso).any():
            continue
        cx = float(np.nonzero(comp)[0].mean())
        area = float(comp.sum()) * pixel_area_cm2
        if (cx < x_min or cx > x_max) and area > p.min_component_area_cm2:
            out |= comp
            areas.append(area)
    return out, areas


def spine_box(torso: np.ndarray, spacing_xy: tuple[float, float], p: Q3Params) -> np.ndarray:
    """Box centred left-right on the torso centroid, from the posterior torso edge forward."""
    box = np.zeros_like(torso, dtype=bool)
    if not torso.any():
        return box
    xs, ys = np.nonzero(torso)
    cx = round(float(xs.mean()))
    half_w = max(1, round(p.spine_box_half_width_mm / spacing_xy[0]))
    depth = max(1, round(p.spine_box_depth_mm / spacing_xy[1]))
    y0 = int(ys.min())  # posterior edge (y increases toward Anterior)
    box[max(0, cx - half_w) : cx + half_w + 1, y0 : y0 + depth] = True
    return box


# --------------------------------------------------------------------------- L3 window


def body_z_extent(hu: np.ndarray, body_hu_threshold: float) -> tuple[int, int] | None:
    """First and last slice index containing any body voxel."""
    has_body = (hu > body_hu_threshold).any(axis=(0, 1))
    idx = np.nonzero(has_body)[0]
    return None if idx.size == 0 else (int(idx[0]), int(idx[-1]))


def provisional_l3_range(hu: np.ndarray, cfg: QCConfig) -> L3Range | None:
    """Middle `window_fraction` of the body z-extent (used before the model has run)."""
    extent = body_z_extent(hu, cfg.flags.Q1.body_hu_threshold)
    if extent is None:
        return None
    lo, hi = extent
    n = hi - lo + 1
    width = max(1, round(n * cfg.provisional_l3.window_fraction))
    start = lo + (n - width) // 2
    return start, start + width - 1


def _l3_slices(l3: L3Range, n_slices: int) -> range:
    lo, hi = max(0, l3[0]), min(n_slices - 1, l3[1])
    return range(lo, hi + 1)


# --------------------------------------------------------------------------- flags


def q1_truncated_fov(vol: Volume, l3: L3Range, p: Q1Params) -> FlagResult:
    """Worst-slice fraction of the torso boundary on the image border, over L3 slices."""
    fractions: dict[int, float] = {}
    for k in _l3_slices(l3, vol.hu.shape[2]):
        torso = torso_mask(vol.hu[:, :, k], p.body_hu_threshold)
        if torso.any():
            fractions[k] = edge_touch_fraction(torso)
    if not fractions:
        return FlagResult(
            "Q1_truncated_fov", None, "hard", {"reason": "no body found on L3 slices", "l3": l3}
        )
    worst = max(fractions, key=lambda k: fractions[k])
    value = fractions[worst]
    severity: Severity = (
        "hard" if value > p.edge_touch_fraction_exclude else "soft" if value > 0 else "none"
    )
    evidence = {
        "worst_slice": worst,
        "n_slices": len(fractions),
        "n_slices_touching": sum(f > 0 for f in fractions.values()),
        "hard_above": p.edge_touch_fraction_exclude,
    }
    return FlagResult("Q1_truncated_fov", value, severity, evidence)


def q2_arms_in_field(vol: Volume, l3: L3Range, q1: Q1Params, p: Q2Params) -> FlagResult:
    """Largest lateral, disconnected muscle-HU component area (cm^2) over L3 slices."""
    pixel_area_cm2 = vol.spacing[0] * vol.spacing[1] / 100.0
    worst_area, worst_slice, n_slices_flagged = 0.0, None, 0
    for k in _l3_slices(l3, vol.hu.shape[2]):
        hu2d = vol.hu[:, :, k]
        _, areas = arm_mask(hu2d, torso_mask(hu2d, q1.body_hu_threshold), pixel_area_cm2, p)
        if areas:
            n_slices_flagged += 1
            if max(areas) > worst_area:
                worst_area, worst_slice = max(areas), k
    severity: Severity = "soft" if n_slices_flagged else "none"
    evidence = {
        "worst_slice": worst_slice,
        "n_slices_flagged": n_slices_flagged,
        "min_component_area_cm2": p.min_component_area_cm2,
    }
    return FlagResult("Q2_arms_in_field", worst_area, severity, evidence)


def q3_metal(vol: Volume, l3: L3Range, q1: Q1Params, p: Q3Params) -> FlagResult:
    """Volume (mm^3) of voxels above metal_hu_threshold inside the spine box over L3 slices.

    soft if volume >= min_metal_volume_mm3; hard if volume > metal_volume_hard_mm3."""
    voxel_mm3 = float(vol.spacing[0] * vol.spacing[1] * vol.spacing[2])
    count, per_slice = 0, {}
    for k in _l3_slices(l3, vol.hu.shape[2]):
        hu2d = vol.hu[:, :, k]
        box = spine_box(torso_mask(hu2d, q1.body_hu_threshold), vol.spacing[:2], p)
        n = int(((hu2d > p.metal_hu_threshold) & box).sum())
        if n:
            per_slice[k] = n
        count += n
    volume_mm3 = count * voxel_mm3
    severity: Severity = (
        "hard"
        if volume_mm3 > p.metal_volume_hard_mm3
        else "soft"
        if volume_mm3 >= p.min_metal_volume_mm3
        else "none"
    )
    evidence = {
        "metal_hu_threshold": p.metal_hu_threshold,
        "slices_with_metal": sorted(per_slice),
        "metal_voxels": count,
        "voxel_mm3": voxel_mm3,
        "soft_at_or_above_mm3": p.min_metal_volume_mm3,
        "hard_above_mm3": p.metal_volume_hard_mm3,
    }
    return FlagResult("Q3_metal", volume_mm3, severity, evidence)


def q4_missing_slices(vol: Volume, l3: L3Range, p: Q4Params) -> FlagResult:
    """Largest z-spacing / median spacing; gaps above tolerance are flagged."""
    if vol.z_source != "dicom" or len(vol.z_positions) < 3:
        return FlagResult(
            "Q4_missing_slices",
            None,
            "none",
            {
                "assessable": False,
                "reason": f"z positions from {vol.z_source} are uniform by construction"
                if vol.z_source != "dicom"
                else "fewer than 3 slices",
            },
        )
    diffs = np.diff(np.asarray(vol.z_positions, dtype=float))
    median = float(np.median(diffs))
    gaps = [int(k) for k in np.nonzero(diffs > p.z_gap_tolerance_factor * median)[0]]
    lo, hi = l3
    gaps_in_l3 = [k for k in gaps if k + 1 >= lo and k <= hi]
    severity: Severity = "hard" if gaps_in_l3 else "soft" if gaps else "none"
    evidence = {
        "assessable": True,
        "median_spacing_mm": median,
        "gap_after_slices": gaps,
        "gaps_overlapping_l3": gaps_in_l3,
        "tolerance_factor": p.z_gap_tolerance_factor,
    }
    return FlagResult("Q4_missing_slices", float(diffs.max() / median), severity, evidence)


def _as_estimate(raw: PhaseEstimate | str | None) -> PhaseEstimate:
    return raw if isinstance(raw, PhaseEstimate) else PhaseEstimate(phase=raw)


def q5_contrast_phase(
    p: Q5Params,
    metadata_phase: str | None,
    image_path: Path | None = None,
    estimator: PhaseEstimator | None = None,
    estimator_unavailable_reason: str = "no estimator supplied",
) -> FlagResult:
    """Contrast phase as a subgroup variable. Severity is always "none".

    An estimator failure never excludes a scan: it is recorded and the phase is "unknown"."""
    tried: list[str] = []
    for source in p.phase_source_order:
        if source == "metadata":
            if metadata_phase in p.phases:
                return FlagResult("Q5_contrast_phase", metadata_phase, "none", {"source": source})
            tried.append(f"metadata: {metadata_phase or 'absent'}")
        elif source == "totalseg_get_phase":
            if estimator is None or image_path is None:
                tried.append(f"totalseg_get_phase: {estimator_unavailable_reason}")
                continue
            try:
                est = _as_estimate(estimator(image_path))
            except Exception as exc:  # recorded, never an exclusion
                tried.append(f"totalseg_get_phase: failed ({type(exc).__name__}: {exc})")
                continue
            if est.unavailable:
                tried.append(f"totalseg_get_phase: {est.unavailable}")
                continue
            phase = p.estimator_phase_map.get(est.phase or "", est.phase)
            if phase in p.phases:
                evidence = {
                    "source": source,
                    "estimator_phase": est.phase,
                    "probability": est.probability,
                    **est.detail,
                }
                return FlagResult("Q5_contrast_phase", phase, "none", evidence)
            tried.append(f"totalseg_get_phase: returned {est.phase!r}")
    return FlagResult("Q5_contrast_phase", "unknown", "none", {"source": "none", "tried": tried})


def evaluate_qc(
    vol: Volume,
    l3: L3Range,
    cfg: QCConfig,
    *,
    metadata_phase: str | None = None,
    image_path: Path | None = None,
    phase_estimator: PhaseEstimator | None = None,
    estimator_unavailable_reason: str = "no estimator supplied",
) -> list[FlagResult]:
    """All five flags for one scan and one L3 range."""
    f = cfg.flags
    return [
        q1_truncated_fov(vol, l3, f.Q1),
        q2_arms_in_field(vol, l3, f.Q1, f.Q2),
        q3_metal(vol, l3, f.Q1, f.Q3),
        q4_missing_slices(vol, l3, f.Q4),
        q5_contrast_phase(
            f.Q5, metadata_phase, image_path, phase_estimator, estimator_unavailable_reason
        ),
    ]
