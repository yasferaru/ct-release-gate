"""SMA, SMRA and SAT at L3 (architecture §5).

muscle = skeletal_muscle ∩ HU window; SAT = subcutaneous_fat ∩ HU window (config/readout.yaml).
When QC Q2 (arms in field) fired, both are restricted to the torso component per slice.
Primary SMA = mean over the slices spanning L3; secondary = L3 centre slice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ctgate.qc.flags import torso_mask
from ctgate.readout.l3 import L3Result


class VertebralBodyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    min_canal_fraction: float = Field(gt=0, lt=1)


class ReadoutConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: int
    muscle_hu: tuple[float, float]
    sat_hu: tuple[float, float]
    vertebral_body: VertebralBodyConfig


@dataclass(frozen=True)
class SliceComp:
    z: int
    sma_cm2: float
    smra_hu: float | None  # None when the slice has no muscle pixels
    sat_cm2: float


@dataclass(frozen=True)
class BodyComp:
    slices: tuple[SliceComp, ...]
    sma_mean_cm2: float
    sma_centre_cm2: float
    smra_mean_hu: float | None  # voxel-weighted over the L3 slab
    smra_centre_hu: float | None
    sat_mean_cm2: float
    sat_centre_cm2: float
    torso_restricted: bool


def in_window(hu: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    return (hu >= window[0]) & (hu <= window[1])


def slice_comp(
    z: int,
    hu2d: np.ndarray,
    muscle_seg: np.ndarray,
    sat_seg: np.ndarray,
    pixel_area_cm2: float,
    cfg: ReadoutConfig,
    torso: np.ndarray | None = None,
) -> SliceComp:
    """Areas and mean muscle HU on one slice. Pure."""
    muscle = muscle_seg.astype(bool) & in_window(hu2d, cfg.muscle_hu)
    sat = sat_seg.astype(bool) & in_window(hu2d, cfg.sat_hu)
    if torso is not None:
        muscle &= torso
        sat &= torso
    n_muscle = int(muscle.sum())
    return SliceComp(
        z=z,
        sma_cm2=n_muscle * pixel_area_cm2,
        smra_hu=float(hu2d[muscle].mean()) if n_muscle else None,
        sat_cm2=float(sat.sum()) * pixel_area_cm2,
    )


def bodycomp(
    hu: np.ndarray,
    muscle_seg: np.ndarray,
    sat_seg: np.ndarray,
    spacing: tuple[float, float, float],
    l3: L3Result,
    cfg: ReadoutConfig,
    *,
    restrict_to_torso: bool = False,
    body_hu_threshold: float = -500.0,
) -> BodyComp:
    """Body composition over the L3 slab. Requires l3.range (status ok or fragmented)."""
    if l3.range is None or l3.centre is None:
        raise ValueError("bodycomp needs an L3 range")
    pixel_area_cm2 = spacing[0] * spacing[1] / 100.0
    slices = []
    for z in range(l3.range[0], l3.range[1] + 1):
        hu2d = hu[:, :, z]
        torso = torso_mask(hu2d, body_hu_threshold) if restrict_to_torso else None
        slices.append(
            slice_comp(z, hu2d, muscle_seg[:, :, z], sat_seg[:, :, z], pixel_area_cm2, cfg, torso)
        )
    centre = next(s for s in slices if s.z == l3.centre)
    weights = [s.sma_cm2 for s in slices if s.smra_hu is not None]
    smra_mean = (
        float(np.average([s.smra_hu for s in slices if s.smra_hu is not None], weights=weights))
        if weights and sum(weights) > 0
        else None
    )
    return BodyComp(
        slices=tuple(slices),
        sma_mean_cm2=float(np.mean([s.sma_cm2 for s in slices])),
        sma_centre_cm2=centre.sma_cm2,
        smra_mean_hu=smra_mean,
        smra_centre_hu=centre.smra_hu,
        sat_mean_cm2=float(np.mean([s.sat_cm2 for s in slices])),
        sat_centre_cm2=centre.sat_cm2,
        torso_restricted=restrict_to_torso,
    )
