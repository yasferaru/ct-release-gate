"""Calibrate the five open qc.yaml values on TotalSegmentator TRAIN-split cases only. Offline.

    .venv/bin/python scripts/qc_calibration.py [--seed 20261201] [--n 30] [--n-arms 8]

Never reads SAROS or the TotalSegmentator test/val splits (it refuses any non-train case).
Nothing here is declared and nothing is written to the ledger; qc.yaml is not touched.

Cases: `--n` train cases drawn with `--seed` among those whose reference vertebrae_L3 label
lies fully inside the scan, plus up to `--n-arms` "arms down" cases (reference humerus label
reaching the level of L1 or lower), drawn with the same seed. meta.csv identifies neither
metal nor arm position, so no metal cases can be added from metadata.

Per case, on two L3 windows: "reference" (slices of the reference vertebrae_L3 label: what
QC sees once it runs on the model's L3) and "provisional" (what `ctgate qc` uses today):
- spine box anatomy: how far the reference L3 vertebra reaches left-right from the torso
  centroid and forward from the posterior torso edge (mm);
- which reference organs fall inside candidate boxes;
- metal: voxels above 2500 / 3000 HU inside candidate boxes, as volume (mm^3), and max HU;
- arms: largest muscle-HU component disconnected from and lateral to the torso (cm^2).
Outputs: runs/qc_calibration/{cases.csv, per_case.csv, organs_in_box.csv, summary.json}.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Runs from a fresh clone as `.venv/bin/python scripts/<name>.py`, without relying on the
# editable install's .pth file. Always this checkout's src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml

from ctgate.config import load_paths, resolve_data_path
from ctgate.data.ingest import Volume, header_tolerance, load_image
from ctgate.data.manifest import read_totalseg_meta
from ctgate.qc.flags import Q2Params, arm_mask, body_z_extent, torso_mask

BOXES_MM = [
    (30, 60),
    (40, 80),
    (40, 100),
    (40, 120),
    (40, 140),
    (50, 100),
    (50, 120),
    (60, 140),
]  # (half width, depth)
ORGANS = (
    "kidney_left",
    "kidney_right",
    "aorta",
    "inferior_vena_cava",
    "colon",
    "small_bowel",
    "duodenum",
    "iliopsoas_left",
    "iliopsoas_right",
    "autochthon_left",
    "autochthon_right",
)
METAL_HU = (2500.0, 3000.0)


def label(case_dir: Path, name: str) -> np.ndarray | None:
    p = case_dir / "segmentations" / f"{name}.nii.gz"
    return load_image(p).hu > 0.5 if p.is_file() else None


def screen_z(case_dir: Path, name: str) -> tuple[tuple[int, int] | None, int]:
    """(z range of a label in RAS order, number of slices), fast: nibabel canonical, uint8.
    Used only to choose cases; measurements use ctgate's own loader."""
    import nibabel as nib

    p = case_dir / "segmentations" / f"{name}.nii.gz"
    if not p.is_file():
        return None, 0
    img = nib.as_closest_canonical(nib.load(str(p)))
    arr = np.asanyarray(img.dataobj, dtype=np.uint8)
    return z_range(arr > 0), int(arr.shape[2])


def z_range(mask: np.ndarray) -> tuple[int, int] | None:
    z = np.nonzero(mask.any(axis=(0, 1)))[0]
    return None if z.size == 0 else (int(z[0]), int(z[-1]))


def box_mask(
    torso: np.ndarray, spacing: tuple[float, ...], half_w: float, depth: float
) -> np.ndarray:
    """Same geometry as ctgate.qc.flags.spine_box, for any candidate size."""
    box = np.zeros_like(torso, dtype=bool)
    if not torso.any():
        return box
    xs, ys = np.nonzero(torso)
    cx = round(float(xs.mean()))
    hw, d = max(1, round(half_w / spacing[0])), max(1, round(depth / spacing[1]))
    y0 = int(ys.min())
    box[max(0, cx - hw) : cx + hw + 1, y0 : y0 + d] = True
    return box


def measure(vol: Volume, l3: np.ndarray, organs: dict[str, np.ndarray], window: tuple[int, int],
            body_hu: float, q2: Q2Params) -> dict[str, Any]:  # fmt: skip
    sx, sy, sz = vol.spacing
    voxel_mm3 = sx * sy * sz
    out: dict[str, Any] = {"n_slices": window[1] - window[0] + 1}
    lat, ant = [], []
    metal = {(b, t): 0 for b in BOXES_MM for t in METAL_HU}
    metal_torso = dict.fromkeys(METAL_HU, 0)
    max_hu = dict.fromkeys(BOXES_MM, -np.inf)
    organ_in = {(b, o): 0 for b in BOXES_MM for o in organs}
    organ_tot = dict.fromkeys(organs, 0)
    arm_max = 0.0
    px_cm2 = sx * sy / 100.0
    for k in range(window[0], window[1] + 1):
        hu2d = vol.hu[:, :, k]
        torso = torso_mask(hu2d, body_hu)
        if not torso.any():
            continue
        xs, ys = np.nonzero(torso)
        cx, y0 = xs.mean(), ys.min()
        v = l3[:, :, k]
        if v.any():
            vx, vy = np.nonzero(v)
            lat.append(float(np.abs(vx - cx).max() * sx))
            ant.append(float((vy.max() - y0 + 1) * sy))
        for t in METAL_HU:
            metal_torso[t] += int(((hu2d > t) & torso).sum())
        for b in BOXES_MM:
            bm = box_mask(torso, vol.spacing, *b)
            max_hu[b] = max(max_hu[b], float(hu2d[bm].max()))
            for t in METAL_HU:
                metal[(b, t)] += int(((hu2d > t) & bm).sum())
            for o, m in organs.items():
                organ_in[(b, o)] += int((m[:, :, k] & bm).sum())
        for o, m in organs.items():
            organ_tot[o] += int(m[:, :, k].sum())
        _, areas = arm_mask(hu2d, torso, px_cm2, q2)
        arm_max = max([arm_max, *areas])
    out["l3_half_width_needed_mm"] = max(lat) if lat else None
    out["l3_depth_needed_mm"] = max(ant) if ant else None
    out["arm_component_max_cm2"] = arm_max
    for t in METAL_HU:
        out[f"metal_torso_{int(t)}_mm3"] = metal_torso[t] * voxel_mm3
    for b in BOXES_MM:
        tag = f"{b[0]}x{b[1]}"
        out[f"box{tag}_max_hu"] = max_hu[b]
        for t in METAL_HU:
            out[f"box{tag}_metal_{int(t)}_mm3"] = metal[(b, t)] * voxel_mm3
    out["_organs"] = {
        f"{b[0]}x{b[1]}": {o: (organ_in[(b, o)], organ_tot[o]) for o in organs} for b in BOXES_MM
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--n-arms", type=int, default=8)
    ap.add_argument("--config-dir", type=Path, default=Path("config"))
    ap.add_argument("--out", type=Path, default=Path("runs/qc_calibration"))
    a = ap.parse_args()
    paths = load_paths(a.config_dir)
    ts = paths["datasets"]["totalseg"]
    root = resolve_data_path(paths, ts["root"])
    meta = read_totalseg_meta(resolve_data_path(paths, ts["meta_csv"]))
    qc = yaml.safe_load((a.config_dir / "qc.yaml").read_text())
    body_hu = float(qc["flags"]["Q1"]["body_hu_threshold"])
    frac = float(qc["provisional_l3"]["window_fraction"])
    q2 = Q2Params(**{**qc["flags"]["Q2"], "min_component_area_cm2": 0.0})  # every component
    max_dev = float(qc["ingest"]["max_direction_deviation"])

    train = sorted(m["image_id"] for m in meta if m["split"] == "train")
    print(f"{len(train)} train cases; screening reference labels for L3 / arms ...", flush=True)
    eligible, arms_down = [], []
    for cid in train:
        r, nz = screen_z(root / cid, "vertebrae_L3")
        if r is None or r[0] == 0 or r[1] == nz - 1:
            continue  # L3 absent or cut by the scan
        eligible.append(cid)
        l1, _ = screen_z(root / cid, "vertebrae_L1")
        l1_top = l1[1] if l1 is not None else r[1]
        lows = [h[0] for s in ("left", "right") if (h := screen_z(root / cid, f"humerus_{s}")[0])]
        if lows and min(lows) <= l1_top:
            arms_down.append(cid)
    rng = np.random.default_rng(a.seed)
    sample = sorted(rng.choice(eligible, a.n, replace=False).tolist())
    extra_pool = [c for c in arms_down if c not in sample]
    extra = sorted(rng.choice(extra_pool, min(a.n_arms, len(extra_pool)), replace=False).tolist())
    split = {m["image_id"]: m["split"] for m in meta}
    assert all(split[c] == "train" for c in [*sample, *extra]), "non-train case selected"
    print(f"eligible {len(eligible)}, arms-down {len(arms_down)}; sample {len(sample)} + "
          f"arms-down extra {len(extra)}", flush=True)  # fmt: skip

    a.out.mkdir(parents=True, exist_ok=True)
    rows, organ_rows = [], []
    by = {m["image_id"]: m for m in meta}
    with header_tolerance(max_dev):
        for cid in [*sample, *extra]:
            d = root / cid
            vol = load_image(d / "ct.nii.gz")
            l3 = label(d, "vertebrae_L3")
            assert l3 is not None
            organs = {o: m for o in ORGANS if (m := label(d, o)) is not None}
            ref = z_range(l3)
            ext = body_z_extent(vol.hu, body_hu)
            assert ref is not None and ext is not None
            n = ext[1] - ext[0] + 1
            w = max(1, round(n * frac))
            prov = (ext[0] + (n - w) // 2, ext[0] + (n - w) // 2 + w - 1)
            for name, win in (("reference_l3", ref), ("provisional", prov)):
                m = measure(vol, l3, organs, win, body_hu, q2)
                for box, per in m.pop("_organs").items():
                    for o, (inside, total) in per.items():
                        organ_rows.append({"case_id": cid, "window": name, "box": box,
                                           "organ": o, "voxels_in_box": inside,
                                           "voxels_in_window": total})  # fmt: skip
                rows.append({
                    "case_id": cid,
                    "group": "random" if cid in sample else "arms_down_extra",
                    "arms_down_by_label": cid in arms_down,
                    "window": name, "z_lo": win[0], "z_hi": win[1],
                    "window_overlaps_l3": not (win[1] < ref[0] or win[0] > ref[1]),
                    "spacing_mm": "x".join(f"{s:g}" for s in vol.spacing),
                    "study_type": by[cid]["study_type"].strip(),
                    "pathology": by[cid]["pathology"], "kvp": by[cid]["kvp"],
                    "manufacturer": by[cid]["manufacturer"], **m,
                })  # fmt: skip
            print(f"  {cid} done", flush=True)

    with (a.out / "cases.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "group", "split", "arms_down_by_label"])
        for c in [*sample, *extra]:
            w.writerow(
                [c, "random" if c in sample else "arms_down_extra", split[c], c in arms_down]
            )
    for name, data in (("per_case.csv", rows), ("organs_in_box.csv", organ_rows)):
        with (a.out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    summary = {
        "seed": a.seed, "n_random": len(sample), "n_arms_down_extra": len(extra),
        "n_train": len(train), "n_eligible": len(eligible), "n_arms_down_eligible": len(arms_down),
        "random_sample": sample, "arms_down_extra": extra, "boxes_mm": BOXES_MM,
        "metal_hu": METAL_HU, "body_hu_threshold": body_hu, "window_fraction": frac,
    }  # fmt: skip
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
