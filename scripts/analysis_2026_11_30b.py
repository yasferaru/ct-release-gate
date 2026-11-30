"""Descriptive post-hoc analysis of run primary-2026-11-30b (TotalSegmentator). Offline.

    .venv/bin/python scripts/analysis_2026_11_30b.py

Reads the finished run's outputs (runs/primary-2026-11-30b-totalseg/*.parquet and its saved
masks), the run manifest, the SAROS reference labels and the TotalSegmentator test-split
reference vertebra labels. Runs no model, changes no config, writes nothing to the ledger.
Nothing here feeds the gate: it is description for docs/ANALYSIS_2026-11-30b.md.

Outputs:
- runs/analysis-2026-11-30b/*.csv and summary.json (gitignored, regenerable)
- docs/figures/a30b_*.png (small charts; no image data, no paths)

SAROS masks are the reference, not ground truth. Research use only.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import SimpleITK as sitk
import yaml

from ctgate.cli import _qc_lookup
from ctgate.config import load_paths, resolve_data_path
from ctgate.data.ingest import (
    read_image_file,
    resample_like,
    volume_from_sitk,
)
from ctgate.eval.metrics import dice_2d
from ctgate.eval.runner import saros_on_label_grid
from ctgate.qc.flags import torso_mask
from ctgate.readout.bodycomp import in_window

ROOT = Path(__file__).resolve().parents[1]
RUN = "primary-2026-11-30b"
RUN_DIR = ROOT / "runs" / f"{RUN}-totalseg"
OUT = ROOT / "runs" / "analysis-2026-11-30b"
FIG = ROOT / "docs" / "figures"
EDGE_PX = 2  # "edge ring": reference-muscle voxels within 2 in-plane voxels of its border
PARAVERT_MM = 50.0  # "paravertebral": within 50 mm (in-plane) of the model's L3 vertebra mask

# Reference palette (dataviz skill, light surface), fixed order.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


# --------------------------------------------------------------------------- helpers


def _style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y" if ax.name == "rectilinear" else "both", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _iqr(s: pd.Series) -> tuple[float, float]:
    return float(s.quantile(0.25)), float(s.quantile(0.75))


def _bias_loa(x: np.ndarray) -> tuple[float, float, float]:
    m, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    return m, m - 1.96 * sd, m + 1.96 * sd


def edge_ring(mask: np.ndarray, px: int) -> np.ndarray:
    """Voxels of `mask` within `px` in-plane voxels of its outside (2D)."""
    return mask & ~ndimage.binary_erosion(mask, iterations=px, border_value=0)


# --------------------------------------------------------------------------- part 2: voxels


def saros_case_composition(
    row: dict[str, str],
    l3_z: list[int],
    restrict_to_torso: bool,
    paths: dict[str, Any],
    masks: dict[str, str],
    muscle_label: int,
    ignore_label: int,
    muscle_hu: tuple[float, float],
    body_hu_threshold: float,
) -> dict[str, float]:
    """Per case, summed over its annotated L3 slices (areas in cm², averaged per slice)."""
    ct_img = read_image_file(resolve_data_path(paths, row["image_path"]))
    ref_rel = json.loads(row["label_paths"])["reference"]
    label_img = read_image_file(resolve_data_path(paths, ref_rel))
    imgs = {k: read_image_file(ROOT / v) for k, v in masks.items()}
    g = saros_on_label_grid(ct_img, imgs, label_img)
    torso_fat = volume_from_sitk(resample_like(imgs["torso_fat"], label_img, nearest=True)).hu > 0.5
    px = g.spacing[0] * g.spacing[1] / 100.0
    acc: dict[str, float] = {}

    def add(k: str, v: float) -> None:
        acc[k] = acc.get(k, 0.0) + v

    for z in l3_z:
        lab = g.labels[:, :, z]
        valid = lab != ignore_label
        hu = g.hu[:, :, z]
        ref = (lab == muscle_label) & valid
        mus = g.muscle[:, :, z] & valid
        tf = torso_fat[:, :, z] & valid & ~mus
        sat = g.sat[:, :, z] & valid & ~mus & ~tf
        win = in_window(hu, muscle_hu)
        if restrict_to_torso:
            win &= torso_mask(hu, body_hu_threshold)
        ring = edge_ring(ref, EDGE_PX)
        l3s = g.l3[:, :, z]
        near = (
            ndimage.distance_transform_edt(~l3s, sampling=g.spacing[:2]) <= PARAVERT_MM
            if l3s.any()
            else np.zeros_like(l3s)
        )
        # (a) raw labels: what the model calls the reference-muscle voxels
        for k, m in (("muscle", mus), ("torso_fat", tf), ("subcutaneous_fat", sat)):
            add(f"raw_ref_as_{k}_cm2", float((ref & m).sum()) * px)
        add("raw_ref_as_none_cm2", float((ref & ~mus & ~tf & ~sat).sum()) * px)
        add("raw_ref_cm2", float(ref.sum()) * px)
        # (b) SMA-counted voxels (HU window applied to both, as in R3)
        r_sma, m_sma = ref & win, mus & win
        fn, fp = r_sma & ~m_sma, m_sma & ~r_sma
        add("ref_sma_cm2", float(r_sma.sum()) * px)
        add("model_sma_cm2", float(m_sma.sum()) * px)
        add("fn_torso_fat_cm2", float((fn & tf).sum()) * px)
        add("fn_subcutaneous_fat_cm2", float((fn & sat).sum()) * px)
        fn_none = fn & ~tf & ~sat
        add("fn_none_cm2", float(fn_none.sum()) * px)
        add("fn_none_paravert_cm2", float((fn_none & near).sum()) * px)
        add("fn_none_far_cm2", float((fn_none & ~near).sum()) * px)
        add("fn_none_interior_cm2", float((fn_none & ~ring).sum()) * px)
        add("fn_none_interior_hu30_150_cm2", float((fn_none & ~ring & (hu >= 30)).sum()) * px)
        add("fn_none_interior_hu_m29_30_cm2", float((fn_none & ~ring & (hu < 30)).sum()) * px)
        add("fn_edge_cm2", float((fn & ring).sum()) * px)
        add("fn_interior_cm2", float((fn & ~ring).sum()) * px)
        add("fn_hu_m29_0_cm2", float((fn & (hu < 0)).sum()) * px)
        add("fn_hu_0_30_cm2", float((fn & (hu >= 0) & (hu < 30)).sum()) * px)
        add("fn_hu_30_150_cm2", float((fn & (hu >= 30)).sum()) * px)
        add("fp_cm2", float(fp.sum()) * px)
        # Dice variants on this slice
        acc.setdefault("_dice_raw", []).append(dice_2d(mus, ref))  # type: ignore[attr-defined]
        acc.setdefault("_dice_win", []).append(dice_2d(m_sma, r_sma))  # type: ignore[attr-defined]
        acc.setdefault("_dice_oracle_tf", []).append(  # type: ignore[attr-defined]
            dice_2d(mus | (tf & ref), ref)
        )
    n = len(l3_z)
    out = {k: v / n for k, v in acc.items() if not k.startswith("_")}
    for k in ("_dice_raw", "_dice_win", "_dice_oracle_tf"):
        out[k[1:]] = acc[k]  # type: ignore[assignment]
    return out


# --------------------------------------------------------------------------- part 3: R6


def ref_l3_coverage(vertebrae_dir: Path) -> dict[str, Any]:
    """z-extent of the reference vertebrae_L3 label vs the scan's z-extent (voxel grid)."""
    out: dict[str, Any] = {}
    for lvl in ("L2", "L3", "L4"):
        img = sitk.ReadImage(str(vertebrae_dir / f"vertebrae_{lvl}.nii.gz"))
        v = volume_from_sitk(img).hu > 0.5
        zs = np.flatnonzero(v.any(axis=(0, 1)))
        out[f"ref_{lvl}_present"] = bool(len(zs))
        if lvl == "L3":
            n = v.shape[2]
            out["n_slices"] = n
            out["ref_l3_z"] = f"{zs.min()}..{zs.max()}" if len(zs) else ""
            out["ref_l3_voxels"] = int(v.sum())
            out["ref_l3_touches_z_edge"] = bool(len(zs)) and (zs.min() == 0 or zs.max() == n - 1)
    return out


# --------------------------------------------------------------------------- main


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    paths = load_paths(ROOT / "config")
    label_map = yaml.safe_load((ROOT / "config" / "label_map.yaml").read_text())
    readout_cfg = yaml.safe_load((ROOT / "config" / "readout.yaml").read_text())
    qc_cfg = yaml.safe_load((ROOT / "config" / "qc.yaml").read_text())
    muscle_label = next(c for c in label_map["classes"] if c["name"] == "skeletal_muscle")["saros"][
        "label"
    ]
    ignore_label = int(label_map["saros"]["ignore_label"])
    muscle_hu = tuple(readout_cfg["muscle_hu"])
    body_thr = float(qc_cfg["flags"]["Q1"]["body_hu_threshold"]) if "flags" in qc_cfg else -500.0

    mc = pd.read_parquet(RUN_DIR / "metrics_cases.parquet")
    qc = pd.read_parquet(RUN_DIR / "qc_l3window.parquet")
    preds = pd.read_parquet(RUN_DIR / "predictions.parquet")
    with (ROOT / "manifests" / f"{RUN}.csv").open(newline="") as f:
        manifest = {(r["dataset"], r["case_id"]): r for r in csv.DictReader(f)}
    lookup = _qc_lookup(qc, prefer="model")
    summary: dict[str, Any] = {}

    # ---------------------------------------------------------------- 1. R3 per case
    s = mc[(mc.dataset == "saros") & mc.sma_rel_error_pct.notna()].copy()
    s["retained"] = s.route == "retain"
    s["collection"] = s.source_collection.map({"C4KC-KiTS": "KiTS", "Pancreas-CT": "Pancreas-CT"})
    r3: dict[str, Any] = {}
    for name, sub in [("all_scans", s), ("retained", s[s.retained])]:
        e = sub.sma_rel_error_pct
        b, lo, hi = _bias_loa(e.to_numpy())
        r3[name] = {
            "n": len(e),
            "mean": b,
            "loa": [lo, hi],
            "median": float(e.median()),
            "iqr": _iqr(e),
            "min": float(e.min()),
            "max": float(e.max()),
            "sd": float(e.std(ddof=1)),
            "n_within_5pp_of_median": int(((e - e.median()).abs() <= 5).sum()),
            "n_below_minus5": int((e < -5).sum()),
            "n_below_minus10": int((e < -10).sum()),
            "by_collection": {
                c: {
                    "n": len(g),
                    "median": float(g.sma_rel_error_pct.median()),
                    "iqr": _iqr(g.sma_rel_error_pct),
                    "mean": float(g.sma_rel_error_pct.mean()),
                }
                for c, g in sub.groupby("collection")
            },
        }
        worst = sub.reindex(e.abs().sort_values(ascending=False).index).head(5)
        r3[name]["worst5"] = worst[
            ["case_id", "collection", "route", "sma_rel_error_pct", "slice_thickness_mm"]
        ].to_dict("records")
        rest = sub.drop(worst.index).sma_rel_error_pct.to_numpy()
        r3[name]["mean_without_worst5"] = float(rest.mean())
        # leave-5-out of the most negative AND trimmed mean (10%) as robustness views
        r3[name]["trimmed_mean_10pct"] = float(
            np.mean(np.sort(e.to_numpy())[int(0.1 * len(e)) : len(e) - int(0.1 * len(e))])
        )
    summary["r3"] = r3
    s.to_csv(OUT / "r3_per_case.csv", index=False)

    # ---------------------------------------------------------------- 2. composition
    rows = []
    pmask = {
        (r.dataset, r.case_id): json.loads(r.masks_json)
        for r in preds.itertuples()
        if isinstance(r.masks_json, str)
    }
    for r in s.itertuples():
        key = ("saros", r.case_id)
        masks = {
            k: pmask[key][k]
            for k in ("skeletal_muscle", "subcutaneous_fat", "torso_fat", "vertebrae_L3")
        }
        comp = saros_case_composition(
            manifest[key],
            json.loads(r.l3_annotated_z),
            lookup[key]["q2_fired"],
            paths,
            masks,
            muscle_label,
            ignore_label,
            muscle_hu,
            body_thr,
        )
        rows.append({"case_id": r.case_id, "collection": r.collection, "route": r.route, **comp})
        print(f"composition {r.case_id} done", file=sys.stderr)
    comp = pd.DataFrame(rows).merge(
        s[["case_id", "model_sma_cm2", "ref_sma_cm2", "sma_rel_error_pct"]],
        on="case_id",
        suffixes=("", "_gate"),
    )
    # Reproduction check against the gate's own numbers
    comp["repro_ref_diff"] = comp.ref_sma_cm2 - comp.ref_sma_cm2_gate
    comp["repro_model_diff"] = comp.model_sma_cm2 - comp.model_sma_cm2_gate
    for k in (
        "fn_torso_fat",
        "fn_subcutaneous_fat",
        "fn_none",
        "fn_none_paravert",
        "fn_none_far",
        "fn_none_interior",
        "fn_none_interior_hu30_150",
        "fn_none_interior_hu_m29_30",
        "fn_edge",
        "fn_interior",
        "fp",
    ):
        comp[f"{k}_pct"] = 100 * comp[f"{k}_cm2"] / comp.ref_sma_cm2
    for k in ("muscle", "torso_fat", "subcutaneous_fat", "none"):
        comp[f"raw_ref_as_{k}_pct"] = 100 * comp[f"raw_ref_as_{k}_cm2"] / comp.raw_ref_cm2
    for k in ("m29_0", "0_30", "30_150"):
        comp[f"fn_hu_{k}_pct"] = 100 * comp[f"fn_hu_{k}_cm2"] / comp.ref_sma_cm2
    # counterfactual relative error: model SMA + FN voxels it labelled torso_fat (oracle)
    comp["cf_err_torso_fat_pct"] = (
        100 * (comp.model_sma_cm2 + comp.fn_torso_fat_cm2 - comp.ref_sma_cm2) / comp.ref_sma_cm2
    )
    comp["cf_err_edge_pct"] = (
        100 * (comp.model_sma_cm2 + comp.fn_edge_cm2 - comp.ref_sma_cm2) / comp.ref_sma_cm2
    )
    comp["err_pct"] = 100 * (comp.model_sma_cm2 - comp.ref_sma_cm2) / comp.ref_sma_cm2

    def comp_summary(c: pd.DataFrame) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(c)}
        for col in [x for x in c.columns if x.endswith("_pct")]:
            out[col] = {"mean": float(c[col].mean()), "median": float(c[col].median())}
        for col in ("dice_raw", "dice_win", "dice_oracle_tf"):
            vals = [v for lst in c[col] for v in lst if v is not None]
            out[col] = {"median_slice": float(np.median(vals)), "n_slices": len(vals)}
        out["corr_err_vs_fn_torso_fat"] = float(
            np.corrcoef(c.sma_rel_error_pct, c.fn_torso_fat_pct)[0, 1]
        )
        out["corr_err_vs_fn_edge"] = float(np.corrcoef(c.sma_rel_error_pct, c.fn_edge_pct)[0, 1])
        return out

    summary["composition"] = {
        "edge_px": EDGE_PX,
        "paravert_mm": PARAVERT_MM,
        "max_abs_repro_diff_cm2": float(
            max(comp.repro_ref_diff.abs().max(), comp.repro_model_diff.abs().max())
        ),
        "all_scans": comp_summary(comp),
        "retained": comp_summary(comp[comp.route == "retain"]),
    }
    comp.drop(columns=["dice_raw", "dice_win", "dice_oracle_tf"]).to_csv(
        OUT / "composition_per_case.csv", index=False
    )

    # ---------------------------------------------------------------- 3/4. TotalSeg
    t = mc[(mc.dataset == "totalseg")].copy()
    summary["totalseg_routes_all89"] = t.route.value_counts().to_dict()
    summary["totalseg_status_by_route"] = {
        f"{a}|{b}": int(n) for (a, b), n in t.groupby(["route", "status"]).size().items()
    }
    r6 = t[t.status.isin(["ok", "l3_missing"])].copy()
    r6["r6_error"] = (r6.status == "l3_missing") | (r6.l3_level_offset.abs() > 1)
    ql = {k: v for k, v in qc.groupby(["dataset", "case_id"])}
    recs = []
    for r in r6.itertuples():
        key = ("totalseg", r.case_id)
        src = lookup[key]["window"]
        g = ql[key]
        g = g[g.l3_source == src]
        q1 = g[g.flag == "Q1_truncated_fov"].iloc[0]
        ev = json.loads(q1.evidence_json)
        vdir = resolve_data_path(paths, json.loads(manifest[key]["label_paths"])["vertebrae_dir"])
        recs.append(
            {
                "case_id": r.case_id,
                "route": r.route,
                "route_reasons": g.route_reasons.iloc[0] or "",
                "qc_window": src,
                "q1_value": float(q1.value_num),
                "q1_slices_touching": ev.get("n_slices_touching"),
                "q1_n_slices": ev.get("n_slices"),
                "status": r.status,
                "l3_level_offset": r.l3_level_offset,
                "matched_level": r.l3_matched_level,
                "r6_error": bool(r.r6_error),
                "study_type": manifest[key].get("study_type", ""),
                **ref_l3_coverage(vdir),
            }
        )
        print(f"r6 {r.case_id} done", file=sys.stderr)
    r6d = pd.DataFrame(recs).sort_values(["route", "case_id"])
    r6d.to_csv(OUT / "r6_cases.csv", index=False)
    nr = r6d[r6d.route != "retain"]
    summary["r6"] = {
        "n_all": len(r6d),
        "n_retained": int((r6d.route == "retain").sum()),
        "n_not_retained": len(nr),
        "not_retained_by_route": nr.route.value_counts().to_dict(),
        "errors_all": int(r6d.r6_error.sum()),
        "errors_retained": int(r6d[r6d.route == "retain"].r6_error.sum()),
        "errors_not_retained": int(nr.r6_error.sum()),
        "error_kinds_all": r6d[r6d.r6_error].status.value_counts().to_dict(),
        "offsets_all": r6d.l3_level_offset.value_counts(dropna=False).to_dict(),
    }

    # SAROS routes & exclusions (item 6)
    sa = mc[mc.dataset == "saros"]
    summary["saros_routes"] = sa.route.value_counts().to_dict()
    excl = []
    for r in sa[sa.route == "exclude"].itertuples():
        key = ("saros", r.case_id)
        g = ql.get(key)
        if g is None or r.status == "rejected_at_conversion":
            excl.append(
                {"case_id": r.case_id, "rule": "rejected_at_conversion", "detail": r.reason}
            )
            continue
        g = g[g.l3_source == lookup[key]["window"]]
        flagged = g[g.severity != "none"]
        excl.append(
            {
                "case_id": r.case_id,
                "collection": r.source_collection,
                "qc_window": lookup[key]["window"],
                "rule": g.route_reasons.iloc[0],
                "flags": {
                    f.flag: {
                        "severity": f.severity,
                        "value": f.value_num,
                        "evidence": f.evidence_json,
                    }
                    for f in flagged.itertuples()
                },
                "sma_rel_error_pct": r.sma_rel_error_pct,
            }
        )
    summary["saros_exclusions"] = excl
    # review cases too (not excluded, shown for completeness)
    review = []
    for r in sa[sa.route == "review"].itertuples():
        g = ql[("saros", r.case_id)]
        g = g[g.l3_source == lookup[("saros", r.case_id)]["window"]]
        review.append({"case_id": r.case_id, "rule": g.route_reasons.iloc[0]})
    summary["saros_review"] = review

    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    make_figures(s, comp)
    print(json.dumps(summary, indent=1, default=str))


# --------------------------------------------------------------------------- figures


def make_figures(s: pd.DataFrame, comp: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": INK})

    # Fig 1: per-case SMA relative error by collection
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=110)
    _style(ax)
    order = ["Pancreas-CT", "KiTS"]
    rng = np.random.default_rng(20261130)  # jitter only
    ax.axhspan(-5, 5, color="#f2f2f2", zorder=0)
    ax.axhline(0, color=INK2, lw=0.8)
    for i, c in enumerate(order):
        g = s[s.collection == c]
        x = i + rng.uniform(-0.12, 0.12, len(g))
        ret = (g.route == "retain").to_numpy()
        col = [BLUE, ORANGE][i]
        ax.scatter(x[ret], g.sma_rel_error_pct[ret], s=26, color=col, ec="white", lw=1, zorder=3)
        ax.scatter(
            x[~ret], g.sma_rel_error_pct[~ret], s=26, facecolor="white", ec=col, lw=1.4, zorder=3
        )
        med = g.sma_rel_error_pct.median()
        ax.plot([i - 0.25, i + 0.25], [med, med], color=INK, lw=2)
        ax.text(i + 0.28, med, f"median {med:.1f}%", va="center", fontsize=8, color=INK)
    ax.set_xticks(range(2), [f"{c}\n(n={int((s.collection == c).sum())})" for c in order])
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylabel("SMA error vs SAROS reference (%)")
    ax.text(1.88, 4.2, "±5% (R3 bias limit)", ha="right", fontsize=7, color=INK2)
    ax.text(-0.58, 4.2, "filled = retained, hollow = review/exclude", fontsize=7, color=INK2)
    ax.set_ylim(s.sma_rel_error_pct.min() - 2.5, 7)
    ax.set_title(
        "Per-case L3 SMA error, TotalSegmentator vs SAROS reference", fontsize=9, loc="left"
    )
    fig.tight_layout()
    fig.savefig(FIG / "a30b_r3_sma_error_by_collection.png")
    plt.close(fig)

    # Fig 2: mean decomposition of the SMA difference (% of reference SMA)
    parts = [
        ("Missed: model says torso_fat", -comp.fn_torso_fat_pct.mean(), ORANGE),
        ("Missed: model says subcutaneous_fat", -comp.fn_subcutaneous_fat_pct.mean(), YELLOW),
        ("Missed: model gives no tissue label", -comp.fn_none_pct.mean(), AQUA),
        ("Added: model muscle outside reference", comp.fp_pct.mean(), BLUE),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 2.4), dpi=110)
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    ys = np.arange(len(parts))[::-1]
    for y, (_lab, v, col) in zip(ys, parts, strict=True):
        ax.barh(y, v, color=col, height=0.6)
        ax.text(
            v + (0.3 if v >= 0 else -0.3),
            y,
            f"{v:+.1f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8,
            color=INK,
        )
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(ys, [p[0] for p in parts])
    net = sum(p[1] for p in parts)
    ax.set_xlabel(
        f"% of reference SMA, mean of {len(comp)} cases (HU -29..150 both; net {net:+.1f}%)"
    )
    lo = min(p[1] for p in parts)
    ax.set_xlim(lo - 3, max(p[1] for p in parts) + 3)
    ax.set_title("Where the L3 SMA difference comes from", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "a30b_sma_difference_decomposition.png")
    plt.close(fig)

    # Fig 3: per-case error vs fraction of reference SMA the model labelled torso_fat
    fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=110)
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    for c, col in (("Pancreas-CT", BLUE), ("KiTS", ORANGE)):
        g = comp[comp.collection == c]
        ax.scatter(
            g.fn_torso_fat_pct, g.sma_rel_error_pct, s=24, color=col, ec="white", lw=1, label=c
        )
    ax.set_xlabel("reference SMA voxels the model labelled torso_fat (%)")
    ax.set_ylabel("SMA error (%)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_title("Per case: error vs muscle→torso_fat relabelling", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "a30b_error_vs_torso_fat.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
