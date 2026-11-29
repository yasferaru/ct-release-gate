"""Per-case readout rows for runs/<run_id>/readout.parquet (architecture §5).

Continuous values come first; sarcopenia flags last. Every manifest case gets a row,
including cases whose prediction or L3 failed (status says why).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ctgate.data.ingest import (
    GridMismatchError,
    Volume,
    assert_same_grid,
    read_image_file,
    volume_from_sitk,
)
from ctgate.readout.bodycomp import BodyComp, ReadoutConfig, bodycomp
from ctgate.readout.l3 import L3Result, l3_from_mask
from ctgate.readout.sarcopenia import CutoffsConfig, normalise_sex, sarcopenia_flags, smi

BASE_COLUMNS: tuple[str, ...] = (
    "run_id",
    "dataset",
    "case_id",
    "status",
    "error",
    "l3_status",
    "l3_z_lo",
    "l3_z_hi",
    "l3_centre",
    "l3_centre_source",
    "l3_n_components",
    "l3_largest_fraction",
    "n_l3_slices",
    "torso_restricted",
    "contrast_phase",
    "sma_mean_cm2",
    "sma_centre_cm2",
    "smra_mean_hu",
    "smra_centre_hu",
    "sat_mean_cm2",
    "sat_centre_cm2",
    "height_m",
    "sex",
    "bmi",
    "smi_cm2_m2",
)


def _num(value: object) -> float | None:
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def load_mask(path: Path, ct: Volume) -> np.ndarray:
    """Mask on the CT's RAS grid. Raises GridMismatchError unless shape, spacing, origin and
    direction all match the CT (a same-shape mask on another grid is never accepted)."""
    vol = volume_from_sitk(read_image_file(path))
    assert_same_grid(vol, ct, f"mask {path.name} vs CT")
    return vol.hu > 0.5


def readout_row(
    run_id: str,
    dataset: str,
    case_id: str,
    cutoffs: CutoffsConfig,
    *,
    status: str,
    error: str | None = None,
    l3: L3Result | None = None,
    comp: BodyComp | None = None,
    subject: dict[str, Any] | None = None,
    contrast_phase: str | None = None,
) -> dict[str, Any]:
    """One readout row. SMI and flags only when SMA and height exist (rule 7)."""
    subject = subject or {}
    height = _num(subject.get("height_m"))
    bmi = _num(subject.get("bmi"))
    sex = normalise_sex(subject.get("sex") or subject.get("gender"))
    sma = comp.sma_mean_cm2 if comp else None
    smi_value = smi(sma, height)
    row: dict[str, Any] = {
        "run_id": run_id,
        "dataset": dataset,
        "case_id": case_id,
        "status": status,
        "error": error,
        "l3_status": l3.status if l3 else None,
        "l3_z_lo": l3.z_lo if l3 else None,
        "l3_z_hi": l3.z_hi if l3 else None,
        "l3_centre": l3.centre if l3 else None,
        "l3_centre_source": l3.centre_source if l3 else None,
        "l3_n_components": l3.n_components if l3 else None,
        "l3_largest_fraction": l3.largest_fraction if l3 else None,
        "n_l3_slices": len(comp.slices) if comp else None,
        "torso_restricted": comp.torso_restricted if comp else None,
        "contrast_phase": contrast_phase,
        "sma_mean_cm2": sma,
        "sma_centre_cm2": comp.sma_centre_cm2 if comp else None,
        "smra_mean_hu": comp.smra_mean_hu if comp else None,
        "smra_centre_hu": comp.smra_centre_hu if comp else None,
        "sat_mean_cm2": comp.sat_mean_cm2 if comp else None,
        "sat_centre_cm2": comp.sat_centre_cm2 if comp else None,
        "height_m": height,
        "sex": sex,
        "bmi": bmi,
        "smi_cm2_m2": smi_value,
    }
    for name, flag in sarcopenia_flags(smi_value, sex, bmi, cutoffs).items():
        row[f"sarcopenia_{name}"] = flag
    return row


def case_readout(
    run_id: str,
    dataset: str,
    case_id: str,
    ct: Volume,
    masks: dict[str, Path],
    cfg: ReadoutConfig,
    cutoffs: CutoffsConfig,
    *,
    restrict_to_torso: bool,
    body_hu_threshold: float,
    subject: dict[str, Any],
    contrast_phase: str | None,
) -> dict[str, Any]:
    """Full readout for one predicted case. Missing L3 => row with status, no crash."""
    common = {"subject": subject, "contrast_phase": contrast_phase}
    try:
        l3_mask = load_mask(masks["vertebrae_L3"], ct)
        l3 = l3_from_mask(l3_mask, cfg.vertebral_body.min_canal_fraction)
        if l3.range is None:
            return readout_row(
                run_id, dataset, case_id, cutoffs, status="l3_missing", l3=l3, **common
            )
        muscle = load_mask(masks["skeletal_muscle"], ct)
        sat = load_mask(masks["subcutaneous_fat"], ct)
    except (KeyError, ValueError, RuntimeError) as exc:
        return readout_row(
            run_id,
            dataset,
            case_id,
            cutoffs,
            status="grid_mismatch" if isinstance(exc, GridMismatchError) else "mask_error",
            error=f"{type(exc).__name__}: {exc}",
            **common,
        )
    comp = bodycomp(
        ct.hu,
        muscle,
        sat,
        ct.spacing,
        l3,
        cfg,
        restrict_to_torso=restrict_to_torso,
        body_hu_threshold=body_hu_threshold,
    )
    status = "ok" if l3.status == "ok" else "l3_fragmented"
    return readout_row(run_id, dataset, case_id, cutoffs, status=status, l3=l3, comp=comp, **common)


def readout_table(rows: list[dict[str, Any]], cutoffs: CutoffsConfig) -> pd.DataFrame:
    flag_cols = [f"sarcopenia_{n}" for n in sorted(cutoffs.cutoffs)]
    df = pd.DataFrame(rows, columns=[*BASE_COLUMNS, *flag_cols])
    ints = ["l3_z_lo", "l3_z_hi", "l3_centre", "l3_n_components", "n_l3_slices"]
    return df.astype({c: "Int64" for c in ints} | {c: "boolean" for c in flag_cols})


# --------------------------------------------------------------------------- L3-window restriction

RESTRICTABLE_STATUSES = frozenset({"ok", "l3_fragmented"})
RESTRICTION_WINDOWS = ("l3_window", "provisional_fallback")


def torso_restriction_plan(
    readout: pd.DataFrame, wanted: dict[tuple[str, str], tuple[bool, str]]
) -> dict[tuple[str, str], bool]:
    """Cases whose readout must be recomputed, with the restriction to use. Pure.

    `wanted`: per case, (restrict to torso?, which QC window decided: "l3_window" or
    "provisional_fallback"). Only cases with a body-composition readout (status ok or
    l3_fragmented) are restricted; a case is recomputed only if its restriction changes, so
    every other row keeps its predict-time values."""
    out: dict[tuple[str, str], bool] = {}
    for rec in readout[["dataset", "case_id", "status", "torso_restricted"]].itertuples():
        key = (str(rec.dataset), str(rec.case_id))
        if rec.status not in RESTRICTABLE_STATUSES or key not in wanted:
            continue
        want = wanted[key][0]
        if bool(rec.torso_restricted) != want:
            out[key] = want
    return out
