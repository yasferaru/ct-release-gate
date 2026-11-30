"""Evaluation runner (architecture §6).

SAROS (audit 2026-11-29, decision D4): models run on the native-resolution CT; for scoring,
model masks are resampled onto the SAROS label grid (nearest neighbour, physical space, the
label's own geometry) and the CT is resampled there too (linear) for the HU windows. Only
annotated slices are scored, and voxels with the ignore label are excluded inside them.
(a) slices inside the model's L3 ("l3" scope, gated) and (b) all annotated slices
("abdomen" scope, reported). SAROS has no reference at the L3 centre slice: SMA and SAT are
compared on the annotated slices that fall inside the model's L3 (decision D2).

TotalSegmentator test split (R6, decision D1): the predicted L3 centre is matched to the
reference vertebra it falls in; the gated rule is "within one vertebral level", and exact
level accuracy is reported next to it.

Every metric is summarised for "retained" (QC route = retain) and "all_scans" (every case).
Cases that cannot be scored stay in cases.parquet with a status and reason (rule 4).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk

from ctgate.data.harmonise import annotated_slices
from ctgate.data.ingest import (
    GridMismatchError,
    Volume,
    assert_inside,
    assert_same_grid,
    read_image_file,
    resample_like,
    volume_from_sitk,
)
from ctgate.eval.agreement import LOA_Z, bland_altman, relative_error_pct
from ctgate.eval.bootstrap import bootstrap_ci, median, percentile
from ctgate.eval.metrics import dice_2d, hd95_2d
from ctgate.eval.subgroups import subgroup_medians, thickness_bin
from ctgate.gate.requirements import INFRASTRUCTURE_METRIC, PREDICTION_FAILED, ThresholdsConfig
from ctgate.qc.flags import torso_mask
from ctgate.readout.bodycomp import ReadoutConfig, slice_comp
from ctgate.readout.l3 import VERTEBRAE, ZExtent, l3_from_mask, level_offset, z_extent

CIRCULARITY_NOTE = (
    "SAROS has no vertebra labels: its L3 range comes from the model's own 'total' output. "
    "L3 localisation is validated independently by R6 on the TotalSegmentator test split."
)
NO_CENTRE_NOTE = (
    "SAROS has no reference at the L3 centre slice (only every 5th 5 mm slice is annotated): "
    "SMA is compared on the annotated slices inside the model's L3, not at the centre slice."
)
SAT_NOTE = (
    "Not gated. SAROS 'subcutaneous tissue' includes the skin (cutis); compared after the SAT "
    "HU window on both masks. No fat-accuracy claim is made."
)
POPULATIONS = ("retained", "all_scans")
R6_DENOMINATOR = ("ok", "l3_missing", "outside_reference_coverage")
# Cases with no evidence for a reason unrelated to the model's output (incident 2026-11-30:
# 56 predictions failed with EMFILE). They are never a denominator reduction: summarise()
# counts them per dataset x population as `infrastructure_failures`, and every requirement on
# that dataset/population becomes INSUFFICIENT_EVIDENCE (ctgate.gate.requirements).
INFRASTRUCTURE_STATUSES = (PREDICTION_FAILED, "not_scored")


# --------------------------------------------------------------------------- SAROS per case


@dataclass(frozen=True)
class SarosGrid:
    """One SAROS case, everything on the SAROS label grid (RAS arrays)."""

    hu: np.ndarray  # CT resampled (linear)
    muscle: np.ndarray  # model masks resampled (nearest neighbour)
    sat: np.ndarray
    l3: np.ndarray
    labels: np.ndarray  # SAROS reference integers
    spacing: tuple[float, float, float]


def saros_on_label_grid(
    ct_img: sitk.Image, masks: Mapping[str, sitk.Image], label_img: sitk.Image
) -> SarosGrid:
    """Check grids loudly, then resample CT and model masks onto the SAROS label grid.

    Raises GridMismatchError if a mask is not on the CT grid, or if the label grid is not
    inside the CT's physical extent (e.g. the wrong series was bound to the case)."""
    ct = volume_from_sitk(ct_img)
    for name, img in masks.items():
        assert_same_grid(volume_from_sitk(img), ct, f"model mask {name} vs CT")
    assert_inside(label_img, ct_img, "SAROS reference vs CT")
    hu_img = resample_like(
        sitk.Cast(ct_img, sitk.sitkFloat32), label_img, nearest=False, default=-1024.0
    )
    on_grid = {
        k: volume_from_sitk(resample_like(v, label_img, nearest=True)).hu > 0.5
        for k, v in masks.items()
    }
    lab = volume_from_sitk(label_img)
    return SarosGrid(
        hu=volume_from_sitk(hu_img).hu,
        muscle=on_grid["skeletal_muscle"],
        sat=on_grid["subcutaneous_fat"],
        l3=on_grid["vertebrae_L3"],
        labels=np.rint(lab.hu).astype(np.int32),
        spacing=lab.spacing,
    )


@dataclass(frozen=True)
class SarosScore:
    status: str
    reason: str | None
    slices: list[dict[str, Any]]
    model_sma_cm2: float | None = None  # mean over annotated slices inside the model's L3
    ref_sma_cm2: float | None = None
    model_sat_cm2: float | None = None
    ref_sat_cm2: float | None = None
    n_l3_slices: int = 0
    l3_annotated_z: list[int] = field(default_factory=list)


def score_saros_case(
    g: SarosGrid,
    muscle_label: int,
    sat_label: int,
    ignore_label: int,
    cfg: ReadoutConfig,
    *,
    restrict_to_torso: bool,
    body_hu_threshold: float,
) -> SarosScore:
    """Dice/HD95 on annotated slices; SMA and SAT model vs reference on annotated L3 slices.

    Pure: all inputs are already on the label grid. Ignore-label voxels inside an annotated
    slice are removed from both prediction and reference before scoring."""
    annotated = annotated_slices(g.labels, ignore_label)
    l3 = l3_from_mask(g.l3, cfg.vertebral_body.min_canal_fraction).range
    in_l3 = [z for z in annotated if l3 is not None and l3[0] <= z <= l3[1]]
    px_cm2 = g.spacing[0] * g.spacing[1] / 100.0
    rows: list[dict[str, Any]] = []
    sums: dict[str, list[float]] = {"msma": [], "rsma": [], "msat": [], "rsat": []}
    for z in annotated:
        lab = g.labels[:, :, z]
        valid = lab != ignore_label
        ref, pred = (lab == muscle_label) & valid, g.muscle[:, :, z] & valid
        scopes = ["abdomen", "l3"] if z in in_l3 else ["abdomen"]
        d, h = dice_2d(pred, ref), hd95_2d(pred, ref, g.spacing[:2])
        rows += [{"scope": s, "z": z, "dice": d, "hd95_mm": h} for s in scopes]
        if z in in_l3:
            hu2d = g.hu[:, :, z]
            torso = torso_mask(hu2d, body_hu_threshold) if restrict_to_torso else None
            model = slice_comp(z, hu2d, pred, g.sat[:, :, z] & valid, px_cm2, cfg, torso)
            refc = slice_comp(z, hu2d, ref, (lab == sat_label) & valid, px_cm2, cfg, torso)
            sums["msma"].append(model.sma_cm2)
            sums["rsma"].append(refc.sma_cm2)
            sums["msat"].append(model.sat_cm2)
            sums["rsat"].append(refc.sat_cm2)
    if l3 is None:
        return SarosScore("l3_missing", "model found no L3; only abdomen scope scored", rows)
    if not in_l3:
        return SarosScore("no_annotated_l3_slice", "no annotated slice inside model L3", rows)
    m = {k: float(np.mean(v)) for k, v in sums.items()}
    return SarosScore(
        "ok", None, rows, m["msma"], m["rsma"], m["msat"], m["rsat"], len(in_l3), in_l3
    )


# --------------------------------------------------------------------------- R6 per case


def reference_extents(
    vertebrae_dir: Path, ct: Volume, min_canal_fraction: float
) -> dict[str, ZExtent]:
    """z-extent of every reference vertebra mask present (vertebrae_<LEVEL>.nii.gz)."""
    out = {}
    for level in VERTEBRAE:
        path = vertebrae_dir / f"vertebrae_{level}.nii.gz"
        if not path.is_file():
            continue
        vol = volume_from_sitk(read_image_file(path))
        assert_same_grid(vol, ct, f"reference {path.name} vs CT")
        ext = z_extent(vol.hu > 0.5, min_canal_fraction)
        if ext is not None:
            out[level] = ext
    return out


# --------------------------------------------------------------------------- whole run


def _read_mask_images(paths: Mapping[str, str]) -> dict[str, sitk.Image]:
    keys = ("skeletal_muscle", "subcutaneous_fat", "vertebrae_L3")
    missing = [k for k in keys if k not in paths]
    if missing:
        raise LookupError(f"model produced no mask for {missing}")
    return {k: read_image_file(Path(paths[k])) for k in keys}


def evaluate_cases(
    rows: Sequence[dict[str, str]],
    *,
    routes: dict[tuple[str, str], str],
    phases: dict[tuple[str, str], str | None],
    q2_fired: dict[tuple[str, str], bool],
    readout: pd.DataFrame,
    masks: dict[tuple[str, str], dict[str, str]],
    resolve: Callable[[str], Path],
    read_image: Callable[[Path], sitk.Image],
    label_ints: dict[str, int] | None,
    ignore_label: int | None,
    readout_cfg: ReadoutConfig,
    body_hu_threshold: float,
    thickness_edges: Sequence[float],
    prediction_errors: Mapping[tuple[str, str], str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every manifest case. Returns (slices, cases).

    `prediction_errors`: (dataset, case_id) -> error for cases whose prediction failed; they
    get status `prediction_failed` with that error (never a generic not_scored)."""
    failed_pred = prediction_errors or {}
    ro = readout.set_index(["dataset", "case_id"])
    slice_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    for r in rows:
        key = (r["dataset"], r["case_id"])
        base: dict[str, Any] = {
            "dataset": key[0],
            "case_id": key[1],
            "route": routes.get(key, "exclude"),
            "contrast_phase": phases.get(key),
            "manufacturer": r.get("manufacturer") or None,
            "source_collection": r.get("source_collection") or None,
        }
        refs = _json(r.get("label_paths", ""))
        centre = ro.loc[key, "l3_centre"] if key in ro.index else None
        centre = None if centre is None or pd.isna(centre) else float(centre)
        if key not in masks and key in failed_pred:
            base |= {"status": PREDICTION_FAILED, "reason": failed_pred[key]}
            base["thickness_bin"] = thickness_bin(None, thickness_edges)
            case_rows.append(base)
            continue
        try:
            if key not in masks:
                raise LookupError("no prediction for this case")
            ct_img = read_image(resolve(r["image_path"]))
            base["slice_thickness_mm"] = float(ct_img.GetSpacing()[2])
            if key[0] == "saros":
                if label_ints is None or ignore_label is None:
                    raise LookupError("label_map.yaml TODOs: SAROS label integers unconfirmed")
                label_img = read_image_file(resolve(refs["reference"]))
                grid = saros_on_label_grid(ct_img, _read_mask_images(masks[key]), label_img)
                score = score_saros_case(
                    grid,
                    label_ints["skeletal_muscle"],
                    label_ints["subcutaneous_fat"],
                    ignore_label,
                    readout_cfg,
                    restrict_to_torso=q2_fired.get(key, False),
                    body_hu_threshold=body_hu_threshold,
                )
                slice_rows += [{"dataset": key[0], "case_id": key[1], **s} for s in score.slices]
                base |= {
                    "status": score.status,
                    "reason": score.reason,
                    "n_l3_slices": score.n_l3_slices,
                    "l3_annotated_z": json_list(score.l3_annotated_z),
                    "model_sma_cm2": score.model_sma_cm2,
                    "ref_sma_cm2": score.ref_sma_cm2,
                    "sma_rel_error_pct": relative_error_pct(score.model_sma_cm2, score.ref_sma_cm2),
                    "model_sat_cm2": score.model_sat_cm2,
                    "ref_sat_cm2": score.ref_sat_cm2,
                    "sat_rel_error_pct": relative_error_pct(score.model_sat_cm2, score.ref_sat_cm2),
                }
            else:  # totalseg: R6 only
                ct = volume_from_sitk(ct_img)
                ext = reference_extents(
                    resolve(refs["vertebrae_dir"]),
                    ct,
                    readout_cfg.vertebral_body.min_canal_fraction,
                )
                status, offset, level = level_offset(ext, centre)
                base |= {
                    "status": status,
                    "reason": None,
                    "l3_level_offset": offset,
                    "l3_matched_level": level,
                }
        except GridMismatchError as exc:
            base |= {"status": "grid_mismatch", "reason": str(exc)}
        except (LookupError, KeyError, ValueError, OSError, RuntimeError) as exc:
            base |= {"status": "not_scored", "reason": f"{type(exc).__name__}: {exc}"}
        base["thickness_bin"] = thickness_bin(base.get("slice_thickness_mm"), thickness_edges)
        case_rows.append(base)
    slices = pd.DataFrame(
        slice_rows, columns=["dataset", "case_id", "scope", "z", "dice", "hd95_mm"]
    )
    return slices, pd.DataFrame(case_rows)


def add_rejected_cases(cases: pd.DataFrame, rejected: Sequence[Mapping[str, str]]) -> pd.DataFrame:
    """Append selected cases that had no usable CT as excluded, unscored case rows, so they
    count in the all-scans denominator and the R5 excluded fraction (rule 4). Pure."""
    present = set(zip(cases.get("dataset", []), cases.get("case_id", []), strict=False))
    rows = [
        {
            "dataset": r["dataset"],
            "case_id": r["case_id"],
            "route": "exclude",
            "status": "rejected_at_conversion",
            "reason": r["reason"],
            "source_collection": r.get("source_collection") or None,
        }
        for r in rejected
        if (r["dataset"], r["case_id"]) not in present
    ]
    return pd.concat([cases, pd.DataFrame(rows)], ignore_index=True) if rows else cases


def json_list(values: Sequence[int]) -> str:
    import json

    return json.dumps([int(v) for v in values])


def _json(value: str) -> dict[str, str]:
    import json

    return json.loads(value) if value else {}


# --------------------------------------------------------------------------- summary


def infrastructure_rows(cases: pd.DataFrame, population: str) -> list[dict[str, Any]]:
    """One `infrastructure_failures` row per dataset: n_cases = cases of the dataset in the
    population, n_values = how many of them have no evidence for an infrastructure reason
    (INFRASTRUCTURE_STATUSES), note = their ids. Always written, also when the count is 0, so
    the gate can tell "none" from "not recorded". Pure."""
    rows = []
    for ds in ("saros", "totalseg"):
        sub = cases[cases["dataset"] == ds] if "dataset" in cases else cases.iloc[0:0]
        bad = sub[sub["status"].isin(INFRASTRUCTURE_STATUSES)] if len(sub) else sub
        ids = [
            f"{d}/{c}:{s}"
            for d, c, s in zip(bad["dataset"], bad["case_id"], bad["status"], strict=True)
        ]
        rows.append(
            {
                "metric": INFRASTRUCTURE_METRIC,
                "population": population,
                "dataset": ds,
                "n_cases": len(sub),
                "n_values": len(bad),
                "value": len(bad) / len(sub) if len(sub) else 0.0,
                "note": ", ".join(ids) if ids else None,
            }
        )
    return rows


def _groups(df: pd.DataFrame, col: str) -> list[np.ndarray]:
    return [g[col].dropna().to_numpy(float) for _, g in df.groupby("case_id")]


def summarise(
    slices: pd.DataFrame,
    cases: pd.DataFrame,
    cfg: ThresholdsConfig,
    readout: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """metrics.parquet: one row per metric x population (x subgroup), with bootstrap CIs."""
    b = cfg.bootstrap
    boot = {"n_resamples": b.n_resamples, "ci_level": b.ci_level, "seed": b.seed}
    r4 = next(r for r in cfg.requirements if r.id == "R4")
    r6 = next(r for r in cfg.requirements if r.id == "R6")
    out: list[dict[str, Any]] = []

    def add(
        metric: str,
        pop: str,
        dataset: str,
        groups: list[np.ndarray],
        stat: Callable[[np.ndarray], float],
        **extra: object,
    ) -> None:
        vals = np.concatenate(groups) if groups else np.array([])
        ci = bootstrap_ci(groups, stat, **boot) if vals.size else None
        out.append(
            {
                "metric": metric,
                "population": pop,
                "dataset": dataset,
                "n_cases": sum(1 for g in groups if len(g)),
                "n_values": int(vals.size),
                "value": stat(vals) if vals.size else None,
                "ci_lo": ci[0] if ci else None,
                "ci_hi": ci[1] if ci else None,
                **extra,
            }
        )

    for pop in POPULATIONS:
        keep = cases if pop == "all_scans" else cases[cases["route"] == "retain"]
        ids = set(zip(keep["dataset"], keep["case_id"], strict=False))
        in_pop = [k in ids for k in zip(slices["dataset"], slices["case_id"], strict=False)]
        sl = slices[np.array(in_pop, dtype=bool)]  # array: an empty list would select columns
        for scope in ("l3", "abdomen"):
            s = sl[(sl["dataset"] == "saros") & (sl["scope"] == scope)]
            note = CIRCULARITY_NOTE if scope == "l3" else None
            n_undef = int(s["dice"].isna().sum())
            add(
                "dice_median",
                pop,
                "saros",
                _groups(s, "dice"),
                median,
                scope=scope,
                n_undefined=n_undef,
                note=note,
            )
            add(
                "dice_p5",
                pop,
                "saros",
                _groups(s, "dice"),
                percentile(5),
                scope=scope,
                n_undefined=n_undef,
                note=note,
            )
            add(
                "hd95_median_mm",
                pop,
                "saros",
                _groups(s, "hd95_mm"),
                median,
                scope=scope,
                n_undefined=int(s["hd95_mm"].isna().sum()),
                note=note,
            )

        sc = keep[(keep["dataset"] == "saros")]
        rel = [np.array([v]) for v in sc.get("sma_rel_error_pct", pd.Series(dtype=float)).dropna()]
        ba = bland_altman([float(g[0]) for g in rel])
        for metric, fn in (
            ("sma_rel_error_bias_pct", lambda x: float(x.mean())),
            ("sma_rel_error_loa_low_pct", lambda x: float(x.mean() - LOA_Z * x.std(ddof=1))),
            ("sma_rel_error_loa_high_pct", lambda x: float(x.mean() + LOA_Z * x.std(ddof=1))),
        ):
            add(
                metric,
                pop,
                "saros",
                rel if ba else [],
                fn,
                scope="l3",
                note=f"{CIRCULARITY_NOTE} {NO_CENTRE_NOTE}",
            )

        rel_sat = [
            np.array([v]) for v in sc.get("sat_rel_error_pct", pd.Series(dtype=float)).dropna()
        ]
        ba_sat = bland_altman([float(g[0]) for g in rel_sat])
        for metric, fn in (
            ("sat_rel_error_bias_pct", lambda x: float(x.mean())),
            ("sat_rel_error_loa_low_pct", lambda x: float(x.mean() - LOA_Z * x.std(ddof=1))),
            ("sat_rel_error_loa_high_pct", lambda x: float(x.mean() + LOA_Z * x.std(ddof=1))),
        ):
            add(metric, pop, "saros", rel_sat if ba_sat else [], fn, scope="l3", note=SAT_NOTE)

        tc = keep[(keep["dataset"] == "totalseg") & (keep["status"].isin(R6_DENOMINATOR))]
        max_off = int(r6.thresholds["max_vertebral_offset"])
        offsets = tc.get("l3_level_offset", pd.Series(dtype=float))
        ok = tc["status"] == "ok" if len(tc) else pd.Series(dtype=bool)
        within = [
            np.array([float(bool(s) and abs(float(o)) <= max_off)])
            for s, o in zip(ok, offsets, strict=False)
        ]
        exact = [
            np.array([float(bool(s) and float(o) == 0)]) for s, o in zip(ok, offsets, strict=False)
        ]
        add("l3_within_fraction", pop, "totalseg", within, lambda x: float(x.mean()))
        add(
            "l3_exact_level_fraction",
            pop,
            "totalseg",
            exact,
            lambda x: float(x.mean()),
            note="Not gated: predicted L3 centre inside the reference L3.",
        )

        sub = subgroup_medians(
            sl[(sl["dataset"] == "saros") & (sl["scope"] == "l3")],
            keep[keep["dataset"] == "saros"],
            "dice",
            r4.subgroups or [],
            int(r4.thresholds["min_subgroup_n"]),
        )
        for _, g in sub.iterrows():
            out.append(
                {
                    "metric": "dice_median_subgroup",
                    "population": pop,
                    "dataset": "saros",
                    "scope": "l3",
                    "subgroup_var": g["subgroup_var"],
                    "subgroup_level": g["subgroup_level"],
                    "n_cases": g["n_cases"],
                    "value": g["median"],
                    "evidence": g["evidence"],
                }
            )

    if readout is not None and {"sarcopenia_prado", "sarcopenia_martin"} <= set(readout):
        both = readout.dropna(subset=["sarcopenia_prado", "sarcopenia_martin"])
        agree = (both["sarcopenia_prado"] == both["sarcopenia_martin"]).to_numpy(float)
        out.append(
            {
                "metric": "sarcopenia_flag_agreement_prado_martin",
                "population": "all_scans",
                "dataset": "all",
                "n_cases": len(both),
                "n_values": len(both),
                "value": float(agree.mean()) if len(both) else None,
                "note": "needs height; SMI is null without it" if not len(both) else None,
            }
        )

    for pop in POPULATIONS:
        keep = cases if pop == "all_scans" else cases[cases["route"] == "retain"]
        out += infrastructure_rows(keep, pop)

    saros_all = cases[cases["dataset"] == "saros"]
    n_excl = int((saros_all["route"] == "exclude").sum())
    out.append(
        {
            "metric": "excluded_fraction",
            "population": "all_scans",
            "dataset": "saros",
            "n_cases": len(saros_all),
            "n_values": n_excl,
            "value": n_excl / len(saros_all) if len(saros_all) else None,
        }
    )
    cols = [
        "metric",
        "population",
        "dataset",
        "scope",
        "subgroup_var",
        "subgroup_level",
        "n_cases",
        "n_values",
        "n_undefined",
        "value",
        "ci_lo",
        "ci_hi",
        "evidence",
        "note",
    ]
    return pd.DataFrame(out).reindex(columns=cols)
