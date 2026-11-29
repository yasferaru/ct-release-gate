"""Route scans to retain / review / exclude and write the QC table (architecture §4).

Routing never removes a scan: every case in the manifest gets rows in qc.parquet,
including cases that failed to load (flag "load_error", severity hard, with the reason).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import pandas as pd

from ctgate.data.ingest import Volume
from ctgate.qc.flags import (
    FlagResult,
    L3Range,
    L3Source,
    PhaseEstimator,
    QCConfig,
    arm_mask,
    evaluate_qc,
    provisional_l3_range,
    spine_box,
    torso_mask,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

Route = Literal["retain", "review", "exclude"]
QC_COLUMNS: tuple[str, ...] = (
    "run_id",
    "dataset",
    "case_id",
    "l3_source",
    "l3_lo",
    "l3_hi",
    "flag",
    "value_num",
    "value_str",
    "severity",
    "evidence_json",
    "route",
    "route_reasons",
    "thumbnail",
)


def route(flags: Sequence[FlagResult]) -> tuple[Route, list[str]]:
    """exclude if any hard; review if any soft; else retain. Q5 is always severity none."""
    hard = [f.flag for f in flags if f.severity == "hard"]
    soft = [f.flag for f in flags if f.severity == "soft"]
    if hard:
        return "exclude", [*(f"hard:{x}" for x in hard), *(f"soft:{x}" for x in soft)]
    if soft:
        return "review", [f"soft:{x}" for x in soft]
    return "retain", []


@dataclass(frozen=True)
class CaseQC:
    dataset: str
    case_id: str
    l3_source: L3Source
    l3: L3Range | None
    flags: tuple[FlagResult, ...]
    route: Route
    reasons: tuple[str, ...]
    thumbnail: str | None = None


def load_error_case(dataset: str, case_id: str, l3_source: L3Source, error: str) -> CaseQC:
    """A case that could not be QC'd is excluded with its reason, never dropped."""
    flag = FlagResult("load_error", error, "hard", {"error": error})
    reasons = ("hard:load_error",)
    return CaseQC(dataset, case_id, l3_source, None, (flag,), "exclude", reasons)


REJECTED_FLAG = "rejected_at_conversion"


def rejected_case(dataset: str, case_id: str, reason: str) -> CaseQC:
    """A selected case with no usable CT (rejected when its DICOM was converted): excluded with
    its reason, so it stays in the all-scans denominator and the R5 excluded fraction."""
    flag = FlagResult(REJECTED_FLAG, reason, "hard", {"reason": reason})
    return CaseQC(
        dataset, case_id, "provisional", None, (flag,), "exclude", (f"hard:{REJECTED_FLAG}",)
    )


def qc_case(
    vol: Volume,
    cfg: QCConfig,
    *,
    dataset: str,
    case_id: str,
    l3: L3Range | None = None,
    metadata_phase: str | None = None,
    image_path: Path | None = None,
    phase_estimator: PhaseEstimator | None = None,
    estimator_unavailable_reason: str = "no estimator supplied",
) -> CaseQC:
    """QC one scan. Without a model L3 range, uses the provisional window."""
    l3_source: L3Source = "model" if l3 is not None else "provisional"
    l3_range = l3 if l3 is not None else provisional_l3_range(vol.hu, cfg)
    if l3_range is None:
        return load_error_case(dataset, case_id, l3_source, "no body voxels found in scan")
    flags = evaluate_qc(
        vol,
        l3_range,
        cfg,
        metadata_phase=metadata_phase,
        image_path=image_path,
        phase_estimator=phase_estimator,
        estimator_unavailable_reason=estimator_unavailable_reason,
    )
    r, reasons = route(flags)
    return CaseQC(dataset, case_id, l3_source, l3_range, tuple(flags), r, tuple(reasons))


Q5_FLAG = "Q5_contrast_phase"


def q5_results(
    qc_df: pd.DataFrame, l3_source: str = "provisional"
) -> dict[tuple[str, str], FlagResult]:
    """Per case, the Q5 (contrast phase) result recorded in a QC table. Pure."""
    rows = qc_df[(qc_df["flag"] == Q5_FLAG) & (qc_df["l3_source"] == l3_source)]
    return {
        (str(r.dataset), str(r.case_id)): FlagResult(
            Q5_FLAG,
            r.value_str if isinstance(r.value_str, str) else None,
            "none",
            json.loads(r.evidence_json) if isinstance(r.evidence_json, str) else {},
        )
        for r in rows.itertuples()
    }


def with_q5(case: CaseQC, q5: FlagResult | None, note: str) -> CaseQC:
    """The case with its Q5 flag replaced by `q5` (phase does not depend on the L3 window, so
    the L3-window QC reuses the provisional estimate instead of running the estimator again).
    Routing is unchanged: Q5 never counts."""
    if q5 is None or not any(f.flag == Q5_FLAG for f in case.flags):
        return case
    reused = FlagResult(q5.flag, q5.value, "none", {**q5.evidence, "reused_from": note})
    flags = tuple(reused if f.flag == Q5_FLAG else f for f in case.flags)
    return CaseQC(**{**case.__dict__, "flags": flags})


def qc_rows(run_id: str, case: CaseQC) -> list[dict[str, Any]]:
    """Long-format rows (one per flag) for qc.parquet."""
    lo, hi = case.l3 if case.l3 is not None else (None, None)
    return [
        {
            "run_id": run_id,
            "dataset": case.dataset,
            "case_id": case.case_id,
            "l3_source": case.l3_source,
            "l3_lo": lo,
            "l3_hi": hi,
            "flag": f.flag,
            "value_num": float(f.value) if isinstance(f.value, int | float) else None,
            "value_str": f.value if isinstance(f.value, str) else None,
            "severity": f.severity,
            "evidence_json": json.dumps(f.evidence, sort_keys=True, default=str),
            "route": case.route,
            "route_reasons": ";".join(case.reasons),
            "thumbnail": case.thumbnail,
        }
        for f in case.flags
    ]


def qc_table(run_id: str, cases: Sequence[CaseQC]) -> pd.DataFrame:
    rows = [row for c in cases for row in qc_rows(run_id, c)]
    df = pd.DataFrame(rows, columns=list(QC_COLUMNS))
    return df.astype({"l3_lo": "Int64", "l3_hi": "Int64", "value_num": "float64"})


def route_counts(cases: Sequence[CaseQC]) -> dict[str, int]:
    counts = {"retain": 0, "review": 0, "exclude": 0}
    for c in cases:
        counts[c.route] += 1
    return counts


# --------------------------------------------------------------------------- thumbnails


def _display(slice2d: np.ndarray) -> np.ndarray:
    """RAS (x, y) slice -> radiological display: anterior up, patient right on viewer left."""
    return slice2d.T[:, ::-1]


def save_thumbnail(vol: Volume, case: CaseQC, cfg: QCConfig, out_path: Path) -> Path:
    """L3 centre slice with torso outline, arm components and metal/spine-box overlays."""
    if case.l3 is None:
        raise ValueError(f"{case.case_id}: no L3 range, cannot render a thumbnail")
    k = (case.l3[0] + case.l3[1]) // 2
    hu2d = vol.hu[:, :, k]
    f = cfg.flags
    torso = torso_mask(hu2d, f.Q1.body_hu_threshold)
    arms, _ = arm_mask(hu2d, torso, vol.spacing[0] * vol.spacing[1] / 100.0, f.Q2)
    box = spine_box(torso, vol.spacing[:2], f.Q3)
    metal = (hu2d > f.Q3.metal_hu_threshold) & box

    fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
    ax.imshow(_display(np.clip(hu2d, -250, 250)), cmap="gray", origin="lower")
    ax.contour(_display(torso.astype(float)), levels=[0.5], colors="#2a9d8f", linewidths=1)
    ax.contour(_display(box.astype(float)), levels=[0.5], colors="#e9c46a", linewidths=0.8)
    if arms.any():
        ax.imshow(
            np.ma.masked_where(~_display(arms), _display(arms)),
            cmap="autumn",
            alpha=0.6,
            origin="lower",
        )
    if metal.any():
        ax.imshow(
            np.ma.masked_where(~_display(metal), _display(metal)),
            cmap="cool",
            alpha=0.9,
            origin="lower",
        )
    ax.set_title(f"{case.case_id}  {case.route}  ({case.l3_source} L3, z={k})", fontsize=8)
    ax.text(
        0.01,
        0.01,
        "\n".join(case.reasons),
        transform=ax.transAxes,
        fontsize=6,
        color="white",
        va="bottom",
    )
    ax.axis("off")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- run


def run_qc(
    rows: Sequence[dict[str, str]],
    cfg: QCConfig,
    *,
    resolve_image: Callable[[str], Path],
    load: Callable[[Path], Volume],
    thumbs_dir: Path,
    phase_estimator: PhaseEstimator | None = None,
    estimator_unavailable_reason: str = "no estimator supplied",
    l3_windows: dict[tuple[str, str], L3Range] | None = None,
) -> list[CaseQC]:
    """QC every manifest row (sorted by case_id). Thumbnails for review/exclude cases.

    Without `l3_windows`: the provisional window. With it: only the rows that have a window
    are QC'd, on that window (l3_source "model"); the caller keeps the provisional result
    for the others."""
    out: list[CaseQC] = []
    for row in sorted(rows, key=lambda r: (r["dataset"], r["case_id"])):
        dataset, case_id = row["dataset"], row["case_id"]
        window = None
        if l3_windows is not None:
            window = l3_windows.get((dataset, case_id))
            if window is None:
                continue
        try:
            path = resolve_image(row["image_path"])
            vol = load(path)
        except Exception as exc:  # recorded as an exclusion with its reason, never dropped
            source: L3Source = "provisional" if window is None else "model"
            out.append(load_error_case(dataset, case_id, source, f"{type(exc).__name__}: {exc}"))
            continue
        case = qc_case(
            vol,
            cfg,
            dataset=dataset,
            case_id=case_id,
            l3=window,
            metadata_phase=row.get("contrast_phase") or None,
            image_path=path,
            phase_estimator=phase_estimator,
            estimator_unavailable_reason=estimator_unavailable_reason,
        )
        if case.route != "retain" and case.l3 is not None:
            suffix = "" if window is None else "__l3window"
            thumb = save_thumbnail(vol, case, cfg, thumbs_dir / f"{dataset}__{case_id}{suffix}.png")
            case = CaseQC(**{**case.__dict__, "thumbnail": thumb.name})
        out.append(case)
    return out
