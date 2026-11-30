"""Self-contained HTML report for one run (architecture §8-§11).

Everything is inline: CSS in the template, matplotlib PNGs base64-embedded, QC thumbnails
embedded. Reads only the run's ledger entries and the files they hash. Research use only.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from ctgate.eval.runner import NO_CENTRE_NOTE, SAT_NOTE

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEMPLATES = Path(__file__).parent / "templates"

# Reference palette (dataviz skill, light mode): slot 1 / slot 2, neutral grey, text inks.
RETAINED, ALL_SCANS, MUTED = "#257de0", "#f47230", "#b5b5b5"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

DATASET_LABELS = {
    "saros": "SAROS (reference)",
    "totalseg_test": "TotalSegmentator v2.0.1 test split",
    "any_with_height": "any case with height",
}


R4_CONFOUNDING_NOTE = (
    "By collection description, contrast phase is confounded with source collection: "
    "Pancreas-CT is portal-venous (~70 s after contrast) and non-cancer; C4KC-KiTS is "
    "arterial/corticomedullary and kidney cancer. A phase subgroup difference cannot be "
    "separated from collection, site or scanner."
)
PHASE_NOT_ASSESSED_NOTE = (
    "Contrast phase was not assessed: the NIfTI inputs carry no phase metadata and the phase "
    "estimator (TotalSegmentator totalseg_get_phase) gave no estimate, so R4 has no "
    "contrast-phase subgroup and no phase analysis was done. By collection description, "
    "Pancreas-CT is portal-venous (~70 s) and non-cancer and C4KC-KiTS is "
    "arterial/corticomedullary and kidney cancer, so a source-collection subgroup difference "
    "cannot be separated from phase, site or scanner."
)
PHASE_ESTIMATE_NOTE = (
    "Contrast phase is itself a model estimate, not ground truth. The NIfTI inputs carry no "
    "phase metadata, so the phase of every case without it comes from TotalSegmentator's "
    "totalseg_get_phase: it segments organs with the 'total --fast' model and predicts the "
    "time after contrast injection from their intensities (an xgboost regressor). Its labels "
    "arterial_early and arterial_late are counted as arterial; it never reports a late phase "
    "(at >= 100 s it says portal_venous with probability 0.3). Its probability is a fixed value "
    "per time band (0.3, 0.7 or 1.0), not a calibrated probability. Scans containing brain get "
    "no estimate (the head-neck model it would need is not installed). A wrong estimate moves a "
    "case between R4 phase subgroups."
)
# What the collection descriptions say (R4_CONFOUNDING_NOTE), checked against the estimates.
EXPECTED_PHASE_BY_COLLECTION = {"Pancreas-CT": "portal_venous", "C4KC-KiTS": "arterial"}


def phase_assessed(metrics: pd.DataFrame | None) -> bool | None:
    """False if the contrast-phase subgroup was not assessed, True if it was, None if no
    subgroup metrics exist yet."""
    if metrics is None or "subgroup_var" not in metrics:
        return None
    rows = metrics[metrics["subgroup_var"] == "contrast_phase"]
    if rows.empty:
        return None
    return not (rows["evidence"] == "NOT_ASSESSED").all()


def phase_crosstab(cases: pd.DataFrame | None) -> dict[str, Any] | None:
    """Contrast phase x source collection over all SAROS scans (counts). Pure."""
    if cases is None or not {"contrast_phase", "source_collection"} <= set(cases.columns):
        return None
    saros = cases[cases["dataset"] == "saros"]
    if saros.empty:
        return None
    phase = saros["contrast_phase"].fillna("unknown").replace("", "unknown")
    coll = saros["source_collection"].fillna("unknown")
    table = pd.crosstab(coll, phase)
    phases = [str(c) for c in table.columns]
    rows = [
        {
            "collection": str(c),
            "counts": {p: int(table.loc[c, p]) for p in phases},
            "n": int(table.loc[c].sum()),
        }
        for c in table.index
    ]
    return {"phases": phases, "rows": rows, "n": len(saros)}


def confound_check(xtab: Mapping[str, Any] | None) -> str | None:
    """Does the estimated phase per collection match the collection descriptions? Pure."""
    if not xtab:
        return None
    parts, all_match = [], True
    for row in xtab["rows"]:
        expected = EXPECTED_PHASE_BY_COLLECTION.get(row["collection"])
        if expected is None:
            continue
        k = row["counts"].get(expected, 0)
        others = {p: n for p, n in row["counts"].items() if p != expected and n}
        all_match &= not others
        other_txt = (
            "; the rest " + ", ".join(f"{p} {n}" for p, n in sorted(others.items()))
            if others
            else ""
        )
        parts.append(
            f"{row['collection']}: {k} of {row['n']} estimated {expected} "
            f"(the description says {expected}){other_txt}"
        )
    if not parts:
        return None
    verdict = (
        "The estimates agree with the description for every case, so phase and collection are "
        "the same split here: the R4 phase and collection subgroups test one difference, not two."
        if all_match
        else "The estimates do not agree with the description for every case (see the table): "
        "phase and collection overlap but are not the same split. Since phase is a model "
        "estimate, a disagreement may be an estimator error rather than a different protocol."
    )
    return (
        "Checked against the phase estimates (all SAROS scans): "
        + "; ".join(parts)
        + ". "
        + verdict
    )


def r4_note(metrics: pd.DataFrame | None, cases: pd.DataFrame | None = None) -> str:
    if not phase_assessed(metrics):
        return PHASE_NOT_ASSESSED_NOTE
    check = confound_check(phase_crosstab(cases))
    return " ".join(x for x in (R4_CONFOUNDING_NOTE, check) if x)


def phase_limitations(metrics: pd.DataFrame | None) -> list[str]:
    return [PHASE_ESTIMATE_NOTE] if phase_assessed(metrics) else [PHASE_NOT_ASSESSED_NOTE]


def phase_rows(qc: pd.DataFrame | None, cases: pd.DataFrame | None) -> list[dict[str, str]]:
    """Per SAROS case: phase, its source, the estimator's own label and probability. Pure."""
    if qc is None:
        return []
    q5 = deciding_qc_rows(qc)
    q5 = q5[(q5["flag"] == "Q5_contrast_phase") & (q5["dataset"] == "saros")]
    coll = {}
    if cases is not None and "source_collection" in cases.columns:
        coll = dict(zip(cases["case_id"], cases["source_collection"], strict=True))
    out = []
    for r in q5.sort_values("case_id").itertuples():
        ev = json.loads(r.evidence_json) if isinstance(r.evidence_json, str) else {}
        why = "; ".join(ev.get("tried", [])) if ev.get("source") == "none" else ""
        out.append(
            {
                "case": str(r.case_id),
                "source_collection": str(coll.get(r.case_id) or "—"),
                "contrast_phase": str(r.value_str),
                "source": str(ev.get("source", "—")),
                "estimator_label": str(ev.get("estimator_phase") or "—"),
                "probability": _fmt(ev.get("probability"), 1),
                "pi_time_s": _fmt(ev.get("pi_time_s"), 1),
                "note": why,
            }
        )
    return out


# Required data citations (TCIA Data Usage Policy; CC BY attribution). Text as on the TCIA
# collection pages, checked 2026-11-29.
DATA_CITATIONS = [
    "Koitka, S., Baldini, G., Kroll, L., van Landeghem, N., Haubold, J., Sung Kim, M., "
    "Kleesiek, J., Nensa, F., & Hosch, R. (2023). SAROS – A large, heterogeneous, and sparsely "  # noqa: RUF001 (verbatim citation)
    "annotated segmentation dataset on CT imaging data (SAROS) (Version 2) [Data set]. The "
    "Cancer Imaging Archive. https://doi.org/10.25737/SZ96-ZG60 (CC BY 4.0)",
    "Roth, H., Farag, A., Turkbey, E. B., Lu, L., Liu, J., & Summers, R. M. (2016). Data From "
    "Pancreas-CT (Version 2) [Data set]. The Cancer Imaging Archive. "
    "https://doi.org/10.7937/K9/TCIA.2016.tNB1kqBU (CC BY 3.0)",
    "Roth HR, Lu L, Farag A, Shin H-C, Liu J, Turkbey EB, Summers RM. DeepOrgan: Multi-level "
    "Deep Convolutional Networks for Automated Pancreas Segmentation. MICCAI 2015, Part I, "
    "LNCS 9349, pp. 556–564. https://doi.org/10.1007/978-3-319-24553-9_68",  # noqa: RUF001 (verbatim citation)
    "Heller, N., Sathianathen, N., Kalapara, A., Walczak, E., Moore, K., Kaluzniak, H., "
    "Rosenberg, J., Blake, P., Rengel, Z., Oestreich, M., Dean, J., Tradewell, M., Shah, A., "
    "Tejpaul, R., Edgerton, Z., Peterson, M., Raza, S., Regmi, S., Papanikolopoulos, N., "
    "Weight, C. (2019). Data from C4KC-KiTS [Data set]. The Cancer Imaging Archive. "
    "https://doi.org/10.7937/TCIA.2019.IX49E8NX (CC BY 3.0)",
    "Heller, N., Isensee, F., Maier-Hein, K. H., et al. (2021). The state of the art in kidney "
    "and kidney tumor segmentation in contrast-enhanced CT imaging: Results of the KiTS19 "
    "challenge. Medical Image Analysis, 67, 101821. https://doi.org/10.1016/j.media.2020.101821",
    "Wasserthal, J., Breit, H.-C., Meyer, M. T., et al. (2023). TotalSegmentator: Robust "
    "Segmentation of 104 Anatomic Structures in CT Images. Radiology: Artificial Intelligence, "
    "5(5), e230024. https://doi.org/10.1148/ryai.230024 (dataset CC BY 4.0)",
]


# Why a requirement is INSUFFICIENT_EVIDENCE: shown on its own line, so "training overlap"
# (the data cannot be used for this model) is never confused with "n < 10" (too little data).
def evidence_reason_text(reason: str, min_subgroup_n: int) -> str:
    return {
        "training_overlap": "training overlap: the model was trained on this dataset",
        "subgroup_n_below_min": f"too few cases: every subgroup has n < {min_subgroup_n}",
        "no_scorable_cases": "no scorable cases",
        "fewer_than_2_pairs": "too few cases: fewer than 2 SMA pairs",
        "infrastructure_failure": "evidence incomplete: cases lost to infrastructure "
        "failures (e.g. a failed prediction); the measured status is not established",
        "infrastructure_not_recorded": "evidence completeness not recorded (metrics from an "
        "older ctgate)",
    }.get(reason, reason)


LIMITATIONS = [
    "SAROS is a sparse reference: a 5 mm slice grid with every 5th slice annotated and all "
    "other slices set to the ignore label 255. Only annotated slices are scored; unannotated "
    "slices and ignore-label voxels are never treated as background. Models run on the "
    "native-resolution CT; their masks are resampled to the SAROS label grid (nearest "
    "neighbour) for scoring, and the native CT is sampled there for the HU windows. SAROS "
    "labels were drawn on 5 mm reconstructions, so partial-volume effects differ slightly.",
    "SAROS has no reference at the L3 centre slice. SMA (R3) and SAT are compared on the "
    "annotated slices that fall inside the model's L3 (usually one, sometimes two). That is "
    "not the same quantity as the readout's L3-slab mean or centre-slice SMA; both are shown "
    "side by side in the readout table.",
    "A single public reference standard (SAROS). It is a reference, not ground truth; "
    "a multi-rater reference would be needed for clinical claims. SAROS annotations were "
    "drafted by the authors' in-house segmentation models and then manually reviewed and "
    "corrected, so the reference is not independent of automated segmentation.",
    "Definitions differ: SAROS Muscle includes fascias and intermuscular fat; SAROS "
    "Subcutaneous Tissue includes the skin (cutis). This likely lowers Dice / raises HD95 for "
    "every model, and likely makes model SMA slightly low against SAROS (config/label_map.yaml "
    "known_differences). SAT agreement is reported, not gated; no fat-accuracy claim is made.",
    "SAROS has no vertebra labels, so its L3 range comes from the model's own 'total' output. "
    "L3 localisation is validated independently by R6 on the TotalSegmentator test split.",
    "R6 circularity: the TotalSegmentator dataset's reference labels were partly produced "
    "with earlier TotalSegmentator versions, so R6 is likely biased in favour of "
    "TotalSegmentator models. Comp2Comp's spine model (stanford_spine) was trained on "
    "TotalSegmentator data; its R6 result is shown but is not valid evidence and never "
    "counts toward the verdict.",
    "R4 subgroups are confounded: SAROS cases come from two collections only, each from its "
    "own site and contrast protocol. Subgroup differences by collection (or by phase, where "
    "assessed) cannot be separated from site, scanner and phase effects.",
    "Q2 (arms) cannot see an arm that touches the torso: the arm merges into the torso "
    "component and its muscle can enter the L3 readout unflagged (2 of 8 arms-down "
    "calibration cases). Future work: detect arms from TotalSegmentator 'total' humerus "
    "labels on the L3 slices.",
    "Input QC is routed on the TotalSegmentator L3 window (vertebral-body range from the "
    "primary scope's TotalSegmentator run), the same for every model; the readout's torso "
    "restriction (Q2) uses the same L3-window result, recomputed from each run's finished "
    "masks without new inference. Cases where that model found no L3 fall back to the "
    "provisional window (middle of the body z-extent).",
    "Pancreas-CT is a non-cancer population (healthy kidney donors and patients without major "
    "abdominal pathology); C4KC-KiTS are kidney-cancer patients. Neither represents a general "
    "oncology or sarcopenia population.",
    "TotalSegmentator 'tissue_types' weights are licensed for non-commercial use only.",
    "Height is absent from both datasets, so SMI and sarcopenia flags are generally not "
    "computable; continuous SMA/SMRA are reported instead.",
    "Research-use methods demonstration. Not a medical device; no clinical validity is claimed.",
]


# --------------------------------------------------------------------------- figures


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.yaxis.label.set_color(TEXT_2)
    ax.xaxis.label.set_color(TEXT_2)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _png(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def fig_bland_altman(cases: pd.DataFrame, loa: Mapping[str, float | None]) -> str | None:
    """Per-case SMA relative error vs mean SMA, with bias and 95% LoA lines."""
    need = {"model_sma_cm2", "ref_sma_cm2", "sma_rel_error_pct"}
    if not need <= set(cases):
        return None
    d = cases.dropna(subset=list(need))
    if len(d) < 2:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for route, color, label in (
        ("retain", RETAINED, "retained"),
        (None, ALL_SCANS, "review / exclude"),
    ):
        sel = d[d["route"] == "retain"] if route else d[d["route"] != "retain"]
        if sel.empty:
            continue
        mean = (sel["model_sma_cm2"] + sel["ref_sma_cm2"]) / 2
        ax.scatter(
            mean,
            sel["sma_rel_error_pct"],
            s=28,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            label=f"{label} (n={len(sel)})",
            zorder=3,
        )
    for key, style in (("bias", "-"), ("loa_low", "--"), ("loa_high", "--")):
        if loa.get(key) is not None:
            ax.axhline(loa[key], color=TEXT_2, linestyle=style, linewidth=1)
    if loa.get("bias") is not None:  # one caption instead of three labels that can collide
        ax.set_title(
            f"bias {loa['bias']:+.1f}%  ·  95% LoA [{loa['loa_low']:+.1f}%, "
            f"{loa['loa_high']:+.1f}%]  (solid = bias, dashed = LoA)",
            fontsize=8,
            color=TEXT_2,
            loc="left",
        )
    ax.axhline(0, color=GRID, linewidth=1)
    ax.set_xlabel("Mean SMA, model and reference (cm²)")
    ax.set_ylabel("SMA relative error (%)")
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    return _png(fig)


def fig_dice(
    slices: pd.DataFrame, cases: pd.DataFrame, thresholds: Mapping[str, float]
) -> str | None:
    """Per-slice L3 Dice for retained vs all scans, with median ticks and thresholds."""
    s = slices[(slices["scope"] == "l3")].dropna(subset=["dice"])
    if s.empty:
        return None
    s = s.merge(cases[["dataset", "case_id", "route"]], on=["dataset", "case_id"], how="left")
    groups = [("retained", s[s["route"] == "retain"], RETAINED), ("all scans", s, ALL_SCANS)]
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    rng = np.random.default_rng(0)  # jitter only; fixed so the report is reproducible
    for i, (_label, g, color) in enumerate(groups):
        y = i + rng.uniform(-0.15, 0.15, len(g))
        if len(g):
            ax.plot(
                [g["dice"].median()] * 2, [i - 0.3, i + 0.3], color=TEXT, linewidth=1.5, zorder=2
            )
        ax.scatter(g["dice"], y, s=12, color=color, alpha=0.8, linewidth=0, zorder=3)
    for name, x in thresholds.items():
        ax.axvline(x, color=TEXT_2, linestyle="--", linewidth=1)
        ax.annotate(name, (x, 1.45), fontsize=7, color=TEXT_2, ha="center")
    ax.set_yticks([0, 1], [f"{lbl} (n slices={len(g)})" for lbl, g, _ in groups])
    ax.set_xlabel("Dice per annotated L3 slice (black tick = median)")
    ax.set_ylim(-0.6, 1.7)
    _style(ax)
    return _png(fig)


def fig_subgroups(metrics: pd.DataFrame, overall: float | None, max_drop: float) -> str | None:
    """Median L3 Dice per subgroup level; insufficient-evidence levels greyed and labelled."""
    sub = metrics[
        (metrics["metric"] == "dice_median_subgroup") & (metrics["population"] == "retained")
    ].dropna(subset=["value"])
    if sub.empty:
        return None
    sub = sub.sort_values(["subgroup_var", "subgroup_level"])
    labels = [
        f"{v}: {lv}" for v, lv in zip(sub["subgroup_var"], sub["subgroup_level"], strict=False)
    ]
    ok = sub["evidence"] == "sufficient"
    fig, ax = plt.subplots(figsize=(5.2, 0.35 * len(sub) + 0.9))
    y = np.arange(len(sub))
    ax.barh(y, sub["value"], height=0.6, color=[RETAINED if k else MUTED for k in ok])
    for yi, (v, n, k) in enumerate(zip(sub["value"], sub["n_cases"], ok, strict=False)):
        tag = f"{v:.3f}  n={int(n)}" + ("" if k else "  insufficient evidence")
        ax.annotate(
            tag,
            (v, yi),
            xytext=(3, 0),
            textcoords="offset points",
            fontsize=7,
            color=TEXT if k else TEXT_2,
            va="center",
        )
    if overall is not None:
        ax.axvline(overall, color=TEXT, linewidth=1)
        ax.axvline(overall - max_drop, color=TEXT_2, linestyle="--", linewidth=1)
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlim(0, 1.25)
    ax.set_xlabel("Median Dice, retained (solid = overall, dashed = overall minus R4 margin)")
    _style(ax)
    return _png(fig)


def fig_cutoffs(readout: pd.DataFrame, cutoffs: Mapping[str, Any]) -> str | None:
    """SMI by sex with every declared cutoff (R7). None when no case has SMI."""
    d = readout.dropna(subset=["smi_cm2_m2"]) if "smi_cm2_m2" in readout else readout.iloc[0:0]
    d = d[d["sex"].isin(["male", "female"])]
    if d.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharex=True)
    for ax, sex in zip(axes, ("male", "female"), strict=False):
        g = d[d["sex"] == sex]
        ax.scatter(g["smi_cm2_m2"], np.zeros(len(g)), s=20, color=RETAINED)
        for name, c in cutoffs.items():
            bands = c[sex] if isinstance(c[sex], list) else [c[sex]]
            for b in bands:
                ax.axvline(b["smi_lt"], color=TEXT_2, linestyle="--", linewidth=1)
                ax.annotate(name, (b["smi_lt"], 0.5), rotation=90, fontsize=7, color=TEXT_2)
        ax.set_title(f"{sex} (n={len(g)})", fontsize=8, color=TEXT)
        ax.set_yticks([])
        ax.set_xlabel("SMI (cm²/m²)")
        _style(ax)
    return _png(fig)


# --------------------------------------------------------------------------- tables


def _fmt(v: object, digits: int = 3) -> str:
    if (
        v is None
        or (isinstance(v, float) and not np.isfinite(v))
        or (not isinstance(v, str) and pd.isna(v))
    ):
        return "—"
    return f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def gate_rows(
    results: Sequence[Mapping[str, Any]],
    descriptions: Mapping[str, str],
    min_subgroup_n: int = 10,
) -> list[dict[str, Any]]:
    rows = []
    for r in results:
        measured = (
            "; ".join(
                f"{k} {_fmt(v)}"
                + (
                    f" [{_fmt(r['ci'][k][0])}, {_fmt(r['ci'][k][1])}]"
                    if k in r.get("ci", {})
                    else ""
                )
                for k, v in r.get("measured", {}).items()
            )
            or "—"
        )
        rows.append(
            {
                "id": r["id"],
                "description": descriptions.get(r["id"], ""),
                "status": r["status"],
                "gated": r["gated"],
                "measured": measured,
                "threshold": "; ".join(f"{k} {v}" for k, v in r.get("threshold", {}).items())
                or "—",
                "margin": "; ".join(f"{k} {_fmt(v)}" for k, v in r.get("margin", {}).items())
                or "—",
                "detail": r.get("detail", ""),
                "test_function": r["test_function"],
                "dataset": DATASET_LABELS.get(r["dataset"], r["dataset"]),
                "evidence_note": r.get("evidence_note", ""),
                "evidence_reason": evidence_reason_text(r["evidence_reason"], min_subgroup_n)
                if r.get("evidence_reason")
                else "",
                "slice": f"{r['dataset']} / {r['population']}",
            }
        )
    return rows


def population_table(metrics: pd.DataFrame) -> list[dict[str, str]]:
    """Retained and all_scans side by side for every non-subgroup metric."""
    m = metrics[
        (metrics["metric"] != "dice_median_subgroup")
        & metrics["population"].isin(["retained", "all_scans"])
    ]
    rows = []
    keys = m[["metric", "dataset", "scope"]].drop_duplicates()
    for _, k in keys.iterrows():
        row = {
            "metric": k["metric"],
            "dataset": k["dataset"],
            "scope": "" if pd.isna(k["scope"]) else k["scope"],
        }
        for pop in ("retained", "all_scans"):
            hit = m[
                (m["metric"] == k["metric"])
                & (m["dataset"] == k["dataset"])
                & (m["population"] == pop)
                & ((m["scope"] == k["scope"]) | (m["scope"].isna() & pd.isna(k["scope"])))
            ]
            if hit.empty:
                row[pop] = "not reported"
                continue
            h = hit.iloc[0]
            ci = f" [{_fmt(h['ci_lo'])}, {_fmt(h['ci_hi'])}]" if not pd.isna(h["ci_lo"]) else ""
            row[pop] = (
                f"{_fmt(h['value'])}{ci}  (n={0 if pd.isna(h['n_cases']) else int(h['n_cases'])})"
            )
        rows.append(row)
    return rows


MATCHED_COLUMNS = {
    "n_l3_slices": "saros_annotated_l3_slices",
    "model_sma_cm2": "model_sma_on_annotated_l3_cm2",
    "ref_sma_cm2": "saros_reference_sma_cm2",
    "model_sat_cm2": "model_sat_on_annotated_l3_cm2",
    "ref_sat_cm2": "saros_reference_sat_cm2",
}


def readout_rows(readout: pd.DataFrame, cases: pd.DataFrame | None = None) -> list[dict[str, str]]:
    """Readout per case; for SAROS cases the slice-matched model and reference SMA/SAT
    (annotated slices inside the model's L3) are shown next to the readout values (D2)."""
    cols = [
        "dataset",
        "case_id",
        "status",
        "l3_status",
        "l3_z_lo",
        "l3_z_hi",
        "contrast_phase",
        "sma_mean_cm2",
        "sma_centre_cm2",
        *MATCHED_COLUMNS.values(),
        "smra_mean_hu",
        "sat_mean_cm2",
        "sex",
        "height_m",
        "smi_cm2_m2",
    ] + [c for c in readout.columns if c.startswith("sarcopenia_")]
    if cases is not None and set(MATCHED_COLUMNS) <= set(cases.columns):
        matched = cases[["dataset", "case_id", *MATCHED_COLUMNS]].rename(columns=MATCHED_COLUMNS)
        readout = readout.merge(matched, on=["dataset", "case_id"], how="left")
    out = []
    for _, r in readout.iterrows():
        row = {c: _fmt(r.get(c), 1) for c in cols if c in readout.columns}
        if pd.isna(r.get("smi_cm2_m2")):
            row["smi_cm2_m2"] = "not computable (no height)" if pd.isna(r.get("height_m")) else "—"
            for c in cols:
                if c.startswith("sarcopenia_"):
                    row[c] = "—"
        out.append(row)
    return out


DETAIL_FLAGS = ("rejected_at_conversion", "load_error")


WINDOW_TEXT = {
    "model": "decided on the TotalSegmentator L3 window",
    "provisional": "decided on the provisional window",
}


def deciding_qc_rows(qc: pd.DataFrame) -> pd.DataFrame:
    """Per case, the rows that decide its route: the L3-window rows where they exist, else
    the provisional ones (same rule as `ctgate evaluate`). Pure."""
    has_model = qc.groupby(["dataset", "case_id"])["l3_source"].transform(
        lambda s: (s == "model").any()
    )
    keep = (qc["l3_source"] == "model") | ~has_model
    return qc[keep]


def q3_fired(qc: pd.DataFrame) -> dict[str, Any]:
    """How many cases Q3 (metal) fired on: on the deciding window and on the provisional one."""

    def count(rows: pd.DataFrame) -> dict[str, int]:
        q = rows[rows["flag"] == "Q3_metal"]
        return {
            "soft": int(q[q["severity"] == "soft"]["case_id"].nunique()),
            "hard": int(q[q["severity"] == "hard"]["case_id"].nunique()),
            "assessed": int(q["case_id"].nunique()),
        }

    deciding = deciding_qc_rows(qc)
    has_model = bool((qc["l3_source"] == "model").any())
    return {
        "l3_window": count(deciding) if has_model else None,
        "provisional": count(qc[qc["l3_source"] == "provisional"]),
        "n_cases": int(qc[["dataset", "case_id"]].drop_duplicates().shape[0]),
    }


def q3_limitation(q3: Mapping[str, Any]) -> str:
    base = (
        "Q3 (metal volume near the spine) thresholds, 100 mm³ soft and 1000 mm³ hard, are "
        "not validated on real spinal hardware: the calibration sample (TotalSegmentator train "
        "split) had no spinal-hardware case, and the SAROS cohort likely has none either "
        "(docs/QC_VALUES_PROPOSAL.md). Q3 measures metal volume in a box near the spine, a "
        "proxy accepted for v1; it does not detect streak artefacts in the paraspinal muscles "
        "as the architecture describes (future work)."
    )
    p = q3.get("provisional")
    if p is None:
        return base + " QC has not run for this run."
    w = q3.get("l3_window")
    fired = (
        f" In this run Q3 fired on {w['soft'] + w['hard']} of {w['assessed']} assessed cases on "
        f"the L3 window ({w['soft']} soft, {w['hard']} hard)"
        if w
        else " In this run Q3 was assessed on the provisional window only"
    )
    return (
        f"{base}{fired}; on the provisional window it fired on {p['soft'] + p['hard']} of "
        f"{p['assessed']} ({p['soft']} soft, {p['hard']} hard)."
    )


def _case_detail(qc: pd.DataFrame, dataset: str, case_id: str) -> str | None:
    """The reason text of a rejection / load failure, for the QC/exclusion section."""
    rows = qc[
        (qc["dataset"] == dataset) & (qc["case_id"] == case_id) & qc["flag"].isin(DETAIL_FLAGS)
    ]
    if rows.empty:
        return None
    r = rows.iloc[0]
    return f"{str(r['flag']).replace('_', ' ')}: {r['value_str']}"


def _b64(path: Path) -> str | None:
    return base64.b64encode(path.read_bytes()).decode() if path.is_file() else None


# --------------------------------------------------------------------------- render


def build_context(
    run_id: str,
    entries: Sequence[Mapping[str, Any]],
    run_dir: Path,
    thresholds: Mapping[str, Any],
    cutoffs: Mapping[str, Any],
    scope: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect everything the template shows. Missing stages render as 'not yet run'.

    `scope`: the run's declared scope (ledger payload) plus "others" (status lines of the
    other scopes) and "sanity" ([{case, path}] overlay images to embed)."""
    mine = [e for e in entries if e.get("run_id") == run_id]

    def last(event: str) -> Mapping[str, Any] | None:
        return next((e for e in reversed(mine) if e["event"] == event), None)

    started, gate = last("run_started"), last("gate_evaluated")
    declared, locked, qc_e = (
        last("thresholds_declared"),
        last("manifest_locked"),
        last("qc_completed"),
    )
    read = lambda name: pd.read_parquet(run_dir / name) if (run_dir / name).is_file() else None  # noqa: E731
    metrics, cases, slices = (
        read("metrics.parquet"),
        read("metrics_cases.parquet"),
        read("metrics_slices.parquet"),
    )
    readout = read("readout_l3window.parquet")
    readout_window = readout is not None
    if readout is None:
        readout = read("readout.parquet")
    qc = read("qc_l3window.parquet")
    if qc is None:
        qc = read("qc.parquet")
    reqs = {r["id"]: r for r in thresholds["requirements"]}

    def metric(name: str, pop: str = "retained", scope: str | None = "l3") -> float | None:
        if metrics is None:
            return None
        h = metrics[(metrics["metric"] == name) & (metrics["population"] == pop)]
        if scope:
            h = h[h["scope"] == scope]
        return None if h.empty or pd.isna(h.iloc[0]["value"]) else float(h.iloc[0]["value"])

    qc_cases = []
    q3 = {"l3_window": None, "provisional": None, "n_cases": 0}
    if qc is not None:
        per = deciding_qc_rows(qc)
        for _, r in per.groupby(["dataset", "case_id"]).first().reset_index().iterrows():
            if r["route"] == "retain":
                continue
            thumb = r.get("thumbnail")
            qc_cases.append(
                {
                    "case": f"{r['dataset']}/{r['case_id']}",
                    "route": r["route"],
                    "reasons": r["route_reasons"],
                    "window": WINDOW_TEXT[str(r["l3_source"])],
                    "detail": _case_detail(qc, r["dataset"], r["case_id"]),
                    "img": _b64(run_dir / "qc_thumbs" / thumb) if isinstance(thumb, str) else None,
                }
            )
        q3 = q3_fired(qc)
    gate_payload = gate["payload"] if gate else {}
    return {
        "run_id": run_id,
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "verdict": gate_payload.get("verdict", "NOT EVALUATED"),
        "gate_seq": gate["seq"] if gate else None,
        "failed": gate_payload.get("failed", []),
        "not_passed": gate_payload.get("not_passed", {}),
        "blocked_reasons": gate_payload.get("blocked_reasons", []),
        "incomplete_reasons": gate_payload.get("incomplete_reasons", []),
        "version_info": json.dumps(started["payload"].get("version_info", {}), indent=2)
        if started
        else None,
        "model": started["model"] if started else None,
        "manifest_sha": locked["data_manifest_sha256"] if locked else None,
        "manifest_seq": locked["seq"] if locked else None,
        "thresholds_sha": declared["thresholds_sha256"] if declared else None,
        "declared_seq": declared["seq"] if declared else None,
        "declared_files": declared["payload"].get("files", {}) if declared else {},
        "gate_rows": gate_rows(
            gate_payload.get("results", []),
            {k: v["description"] for k, v in reqs.items()},
            int(reqs["R4"]["thresholds"]["min_subgroup_n"]),
        ),
        "population_rows": population_table(metrics) if metrics is not None else [],
        "routes": (qc_e or {}).get("payload", {}).get("routes", {}),
        "routes_provisional": (qc_e or {}).get("payload", {}).get("routes_provisional"),
        "l3_window": (qc_e or {}).get("payload", {}).get("l3_window"),
        "no_l3_window": (qc_e or {})
        .get("payload", {})
        .get("no_l3_window_routed_on_provisional", []),
        "qc_cases": qc_cases,
        "fig_ba": fig_bland_altman(
            cases,
            {
                "bias": metric("sma_rel_error_bias_pct"),
                "loa_low": metric("sma_rel_error_loa_low_pct"),
                "loa_high": metric("sma_rel_error_loa_high_pct"),
            },
        )
        if cases is not None
        else None,
        "fig_dice": fig_dice(
            slices,
            cases,
            {
                "R1 median": reqs["R1"]["thresholds"]["median_dice_min"],
                "R1 p5": reqs["R1"]["thresholds"]["p5_dice_min"],
            },
        )
        if slices is not None and cases is not None
        else None,
        "fig_subgroups": fig_subgroups(
            metrics, metric("dice_median"), reqs["R4"]["thresholds"]["max_dice_drop"]
        )
        if metrics is not None
        else None,
        "fig_cutoffs": fig_cutoffs(readout, cutoffs["cutoffs"]) if readout is not None else None,
        "readout_rows": readout_rows(readout, cases) if readout is not None else [],
        "no_centre_note": NO_CENTRE_NOTE,
        "citations": DATA_CITATIONS,
        "sat_note": SAT_NOTE,
        "cutoffs": cutoffs["cutoffs"],
        "limitations": [
            *LIMITATIONS,
            q3_limitation(q3),
            *phase_limitations(metrics),
            *model_limitations(started),
        ],
        "r4_note": r4_note(metrics, cases),
        "phase_assessed": bool(phase_assessed(metrics)),
        "phase_xtab": phase_crosstab(cases),
        "phase_rows": phase_rows(qc, cases),
        "phase_estimator": ((qc_e or {}).get("payload", {}) or {}).get("phase_estimator"),
        "readout_restriction": readout_restriction(readout) if readout_window else None,
        "circularity": (gate_payload or {}).get("circularity_note"),
        "scope": _scope_context(scope),
        "reuses_predictions_of": (started or {}).get("payload", {}).get("reuses_predictions_of"),
    }


def readout_restriction(readout: pd.DataFrame) -> dict[str, Any]:
    """How the readout's torso restriction was decided: cases on the L3-window Q2, cases on the
    provisional fallback, and cases whose readout changed from the predict-time one. Pure."""
    win = readout.get("torso_restriction_window", pd.Series(dtype=object))
    before = readout.get("torso_restricted_at_predict", pd.Series(dtype=object))
    after = readout.get("torso_restricted", pd.Series(dtype=object))
    ids = readout["dataset"] + "/" + readout["case_id"]
    changed = [
        str(i)
        for i, a, b in zip(ids, before, after, strict=True)
        if not (pd.isna(a) or pd.isna(b)) and bool(a) != bool(b)
    ]
    return {
        "l3_window": int((win == "l3_window").sum()),
        "fallback": sorted(
            str(i) for i, w in zip(ids, win, strict=True) if w == "provisional_fallback"
        ),
        "changed": sorted(changed),
        "restricted": int(after.fillna(False).astype(bool).sum()),
    }


def _scope_context(scope: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if scope is None:
        return None
    sanity = [{"case": c["case"], "img": _b64(Path(c["path"]))} for c in scope.get("sanity", [])]
    return {
        "reuses_predictions": {},
        "device": {},
        "others": [],
        **dict(scope),
        "sanity": sanity,
    }


def model_limitations(started: Mapping[str, Any] | None) -> list[str]:
    """Limitations the evaluated model's adapter declares (also through wrappers)."""
    info = (started or {}).get("payload", {}).get("version_info", {}) or {}
    out: list[str] = []
    while isinstance(info, dict):
        out += [str(x) for x in info.get("report_limitations", []) if str(x) not in out]
        info = info.get("inner")
    return out


def render_report(context: Mapping[str, Any]) -> str:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html", "j2"])
    )
    return env.get_template("report.html.j2").render(**context)
