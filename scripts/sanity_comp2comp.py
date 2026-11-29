"""Comp2Comp sanity check on 3 TotalSegmentator TRAIN-split cases (audit 2026-11-29, D3).

    PYTHONPATH=src .venv/bin/python scripts/sanity_comp2comp.py

NOT an evaluation and NOT evidence: train-split cases are never in an evaluation manifest,
and stanford_spine was trained on TotalSegmentator data, so agreement here is expected to
look better than on unseen data. Purpose: check that the runner, the label mapping and the
mask geometry are right before any evaluation run. Writes overlays for human review to
`runs/comp2comp-sanity/` (gitignored). Writes no ledger events.

Case choice is deterministic: the first 3 train-split ids (sorted) whose study type includes
"abdomen" and whose reference T12-L5 are all inside the field of view.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

# Runs from a fresh clone as `.venv/bin/python scripts/<name>.py`, without relying on the
# editable install's .pth file (on macOS, iCloud-synced folders hide everything under .venv,
# and Python skips hidden .pth files). Always this checkout's src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctgate import cli
from ctgate.config import load_paths, resolve_data_path
from ctgate.data.ingest import header_tolerance, read_image_file, volume_from_sitk
from ctgate.readout.l3 import l3_from_mask, level_offset, z_extent

LEVELS = ("T12", "L1", "L2", "L3", "L4", "L5")
OUT = Path("runs/comp2comp-sanity")
N_CASES = 3


def ras(path: Path) -> np.ndarray:
    return volume_from_sitk(read_image_file(path)).hu


def pick_cases(root: Path, meta: list[dict[str, str]]) -> list[str]:
    out = []
    for r in sorted(meta, key=lambda r: r["image_id"]):
        if r["split"] != "train" or "abdomen" not in r["study_type"]:
            continue
        ok = True
        for v in LEVELS:
            m = ras(root / r["image_id"] / "segmentations" / f"vertebrae_{v}.nii.gz") > 0.5
            z = np.nonzero(m.any(axis=(0, 1)))[0]
            if z.size == 0 or z.min() == 0 or z.max() == m.shape[2] - 1:
                ok = False
                break
        if ok:
            out.append(r["image_id"])
        if len(out) == N_CASES:
            return out
    raise SystemExit("not enough eligible train-split cases")


def overlay(
    case: str, ct: Path, masks: dict[str, Path], ref_dir: Path, dest: Path, frac: float
) -> dict[str, Any]:
    vol = volume_from_sitk(read_image_file(ct))
    hu, (sx, sy, sz) = vol.hu, vol.spacing
    spine = ras(masks["spine_seg"]).astype(int)
    pred_l3 = l3_from_mask(ras(masks["vertebrae_L3"]) > 0.5, frac)
    ref = {}
    for v in ("T11", *LEVELS, "S1"):
        f = ref_dir / f"vertebrae_{v}.nii.gz"
        e = z_extent(ras(f) > 0.5, frac) if f.is_file() else None
        if e is not None:
            ref[v] = e
    status, offset, matched = level_offset(ref, pred_l3.centre)
    zc = pred_l3.centre if pred_l3.centre is not None else hu.shape[2] // 2
    xs = np.nonzero((ras(masks["vertebrae_L3"]) > 0.5).any(axis=(1, 2)))[0]
    xc = int(xs.mean()) if xs.size else hu.shape[0] // 2

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7), gridspec_kw={"width_ratios": [1, 1.3]})
    # sagittal: predicted vertebrae T12-L5 (colour) + reference L3 outline (white)
    a1.imshow(np.clip(hu[xc].T, -250, 1000), cmap="gray", origin="lower", aspect=sz / sy)
    labels = json.loads((masks["vertebrae_L3"].parent / "comp2comp_summary.json").read_text())
    names = {v: k for k, v in labels["level_labels"].items()}
    cmap = plt.get_cmap("tab10")
    for i, lab in enumerate(sorted(names)):
        m = (spine[xc] == lab).T
        if m.any():
            a1.contour(m, levels=[0.5], colors=[cmap(i % 10)], linewidths=1.2)
            zz, yy = np.nonzero(m)
            a1.text(yy.max() + 4, zz.mean(), names[lab], color=cmap(i % 10), fontsize=8)
    if "L3" in ref:
        r3 = (ras(ref_dir / "vertebrae_L3.nii.gz") > 0.5)[xc].T
        a1.contour(r3, levels=[0.5], colors="white", linewidths=0.8, linestyles="--")
    a1.axhline(zc, color="red", linewidth=0.6)
    a1.set_title(
        f"{case} sagittal x={xc}: Comp2Comp levels (colour), reference L3 (white dashed)",
        fontsize=8,
    )
    a1.axis("off")
    # axial at predicted L3 centre: filled masks (contours hide each other where they touch)
    a2.imshow(np.clip(hu[:, :, zc].T, -160, 240), cmap="gray", origin="lower", aspect=sy / sx)
    colours = {
        "skeletal_muscle": (0.9, 0.1, 0.1),
        "subcutaneous_fat": (0.95, 0.85, 0.1),
        "comp2comp_vat": (0.1, 0.8, 0.2),
        "comp2comp_imat": (0.1, 0.6, 1.0),  # drawn last: IMAT is inside muscle
    }
    rgba = np.zeros((*hu[:, :, zc].T.shape, 4))
    for name, col in colours.items():
        m = (ras(masks[name]) > 0.5)[:, :, zc].T
        rgba[m] = (*col, 0.45)
    a2.imshow(rgba, origin="lower", aspect=sy / sx)
    a2.invert_xaxis()  # radiological: patient right on the left
    a2.set_title(
        f"axial z={zc} (predicted L3 centre), filled: muscle red, IMAT blue, SAT yellow, VAT green",
        fontsize=8,
    )
    a2.axis("off")
    fig.suptitle(
        "SANITY CHECK ONLY: TotalSegmentator TRAIN split; Comp2Comp spine model was "
        "trained on TotalSegmentator data. Not evidence.",
        fontsize=9,
        color="darkred",
    )
    fig.savefig(dest, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return {
        "case_id": case,
        "pred_l3_centre_z": pred_l3.centre,
        "pred_l3_status": pred_l3.status,
        "pred_l3_centre_source": pred_l3.centre_source,
        "pred_l3_body_z_range": f"{pred_l3.z_lo}-{pred_l3.z_hi}",
        "fragment_sizes": str(pred_l3.evidence.get("component_sizes")),
        "matched_reference_level": matched,
        "level_offset": offset,
        "status": status,
        "levels_predicted": ",".join(labels.get("levels_present", [])),
        "overlay": dest.name,
    }


def main(config_dir: Path = Path("config")) -> int:
    paths = load_paths(config_dir)
    root = resolve_data_path(paths, paths["datasets"]["totalseg"]["root"])
    meta_csv = resolve_data_path(paths, paths["datasets"]["totalseg"]["meta_csv"])
    with meta_csv.open(encoding="utf-8-sig") as fh:
        meta = list(csv.DictReader(fh, delimiter=";"))
    split = {m["image_id"]: m["split"] for m in meta}
    cases = pick_cases(root, meta)
    assert all(split[c] == "train" for c in cases), "sanity check must use TRAIN cases only"
    adapter = cli.ADAPTER_FACTORIES["comp2comp"](config_dir)
    info = adapter.version_info()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    qc = yaml.safe_load((config_dir / "qc.yaml").read_text())
    ro = yaml.safe_load((config_dir / "readout.yaml").read_text())
    frac = float(ro["vertebral_body"]["min_canal_fraction"])
    with header_tolerance(float(qc["ingest"]["max_direction_deviation"])) as tol:
        for case in cases:
            print(f"{case}: running Comp2Comp (CPU, several minutes) ...", flush=True)
            masks = adapter.predict(root / case / "ct.nii.gz", OUT / case)
            rows.append(
                overlay(
                    case,
                    root / case / "ct.nii.gz",
                    masks,
                    root / case / "segmentations",
                    OUT / f"{case}_overlay.png",
                    frac,
                )
            )
            print(f"  {rows[-1]}", flush=True)
    if tol.accepted:
        import pandas as pd

        pd.DataFrame(tol.accepted).to_csv(OUT / "header_tolerance.csv", index=False)
    with (OUT / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "version_info.json").write_text(json.dumps(info, indent=2))
    (OUT / "README.txt").write_text(
        "Comp2Comp sanity check on TotalSegmentator TRAIN-split cases " + ", ".join(cases) + ".\n"
        "Not an evaluation and not evidence: the spine model was trained on "
        "TotalSegmentator data.\n"
        "Review the *_overlay.png files: vertebra levels (sagittal) and muscle/fat (axial).\n"
    )
    print(f"overlays and summary in {OUT}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
