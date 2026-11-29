"""Requirement declarations R1-R7 (architecture §7).

This prompt: schema validation for thresholds.yaml and qc.yaml, used by
`ctgate gate declare` so a malformed or half-filled file is never locked into the ledger.
Requirement check functions (named in thresholds.yaml `test_function`) come later.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError

from ctgate.data.harmonise import saros_label_ints
from ctgate.qc.flags import QCConfig
from ctgate.readout.bodycomp import ReadoutConfig
from ctgate.readout.sarcopenia import CutoffsConfig

REQUIREMENT_IDS: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5", "R6", "R7")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Requirement(_Strict):
    id: str
    description: str
    test: str
    test_function: str
    dataset: str
    population: Literal["retained", "all_scans", "both"]
    gated: bool
    thresholds: dict[str, Any]
    subgroups: list[str] | None = None
    slice_thickness_bins_mm: list[float] | None = None
    notes: str | None = None


class Decision(_Strict):
    releasable_requires: list[str]
    r4_must_not_fail: bool
    statistic: Literal["point_estimate", "ci_bound"]


class Bootstrap(_Strict):
    n_resamples: int
    ci_level: float
    seed: int


class ThresholdsConfig(_Strict):
    schema_version: int
    decision: Decision
    bootstrap: Bootstrap
    requirements: list[Requirement]


def null_paths(data: object, prefix: str = "") -> list[str]:
    """Dotted paths of every null value in a parsed YAML tree (undeclared placeholders)."""
    if data is None:
        return [prefix or "<root>"]
    if isinstance(data, dict):
        return [
            p for k, v in data.items() for p in null_paths(v, f"{prefix}.{k}" if prefix else str(k))
        ]
    if isinstance(data, list):
        return [p for i, v in enumerate(data) for p in null_paths(v, f"{prefix}[{i}]")]
    return []


def thresholds_problems(data: object) -> list[str]:
    """Reasons the parsed thresholds.yaml cannot be declared (empty list = OK)."""
    try:
        cfg = ThresholdsConfig.model_validate(data)
    except ValidationError as exc:
        return [f"thresholds.yaml: {e['loc']}: {e['msg']}" for e in exc.errors()]
    problems: list[str] = []
    ids = [r.id for r in cfg.requirements]
    if sorted(ids) != sorted(REQUIREMENT_IDS) or len(set(ids)) != len(ids):
        problems.append(f"thresholds.yaml: requirement ids must be exactly {list(REQUIREMENT_IDS)}")
    gated = {r.id for r in cfg.requirements if r.gated}
    unknown = [r for r in cfg.decision.releasable_requires if r not in gated]
    if unknown:
        problems.append(f"thresholds.yaml: releasable_requires lists non-gated ids {unknown}")
    problems += [f"thresholds.yaml: {p} is null" for p in null_paths(data)]
    return problems


def qc_problems(data: object) -> list[str]:
    """Reasons the parsed qc.yaml cannot be declared (empty list = OK)."""
    nulls = [f"qc.yaml: {p} is null (declare a value first)" for p in null_paths(data)]
    try:
        QCConfig.model_validate(data)
    except ValidationError as exc:
        schema = [
            f"qc.yaml: {'.'.join(str(x) for x in e['loc'])}: {e['msg']}"
            for e in exc.errors()
            if e["type"] not in {"float_type", "int_type"} or e["input"] is not None
        ]
        return nulls + schema
    return nulls


def _schema_problems(name: str, data: object, model: type[BaseModel]) -> list[str]:
    nulls = [f"{name}: {p} is null" for p in null_paths(data)]
    try:
        model.model_validate(data)
    except ValidationError as exc:
        return nulls + [
            f"{name}: {'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()
        ]
    return nulls


def label_map_problems(data: object) -> list[str]:
    """Reasons the parsed label_map.yaml cannot be declared (SAROS integers must be set)."""
    try:
        saros_label_ints(data)  # type: ignore[arg-type]
    except (ValueError, KeyError, TypeError) as exc:
        return [f"label_map.yaml: {exc}"]
    return []


def declaration_problems(parsed: dict[str, object]) -> list[str]:
    """Everything that blocks `ctgate gate declare`, across all declared files."""
    return (
        thresholds_problems(parsed["thresholds.yaml"])
        + qc_problems(parsed["qc.yaml"])
        + _schema_problems("readout.yaml", parsed["readout.yaml"], ReadoutConfig)
        + _schema_problems("cutoffs.yaml", parsed["cutoffs.yaml"], CutoffsConfig)
        + label_map_problems(parsed["label_map.yaml"])
    )


# --------------------------------------------------------------------------- R1-R7 checks
# Each check reads metrics.parquet (see ctgate.eval.runner.summarise) and returns a
# RequirementResult. Names match `test_function` in thresholds.yaml (traceability).

Status = Literal["PASS", "FAIL", "INSUFFICIENT_EVIDENCE", "REPORTED"]
Statistic = Literal["point_estimate", "ci_bound"]


@dataclass(frozen=True)
class RequirementResult:
    id: str
    status: Status
    gated: bool
    test_function: str
    dataset: str
    population: str
    measured: dict[str, float | None] = field(default_factory=dict)
    ci: dict[str, list[float | None]] = field(default_factory=dict)
    threshold: dict[str, Any] = field(default_factory=dict)
    margin: dict[str, float | None] = field(default_factory=dict)  # >= 0 passes, < 0 fails by
    detail: str = ""
    evidence_note: str = ""  # e.g. "not valid evidence: training overlap with ..."
    # Why a result is INSUFFICIENT_EVIDENCE, as a category the report shows on its own line:
    # "training_overlap" | "subgroup_n_below_min" | "no_scorable_cases" | "fewer_than_2_pairs"
    evidence_reason: str = ""


def _row(
    m: pd.DataFrame, metric: str, population: str, dataset: str, scope: str | None = None
) -> pd.Series | None:
    sel = (m["metric"] == metric) & (m["population"] == population) & (m["dataset"] == dataset)
    if scope is not None:
        sel &= m["scope"] == scope
    hit = m[sel]
    if hit.empty or pd.isna(hit.iloc[0]["value"]) or not hit.iloc[0]["n_cases"]:
        return None
    return hit.iloc[0]


def _f(x: object) -> float | None:
    return None if x is None or pd.isna(x) else float(x)  # type: ignore[arg-type]


def _at_least(row: pd.Series, thr: float, stat: Statistic) -> tuple[float, float]:
    """(compared value, margin) for a 'value >= thr' requirement."""
    v = float(row["ci_lo"]) if stat == "ci_bound" else float(row["value"])
    return v, v - thr


def _at_most(row: pd.Series, thr: float, stat: Statistic) -> tuple[float, float]:
    """(compared value, margin) for a 'value <= thr' requirement."""
    v = float(row["ci_hi"]) if stat == "ci_bound" else float(row["value"])
    return v, thr - v


def _result(req: Requirement, status: Status, **kw: object) -> RequirementResult:
    return RequirementResult(
        req.id,
        status,
        req.gated,
        req.test_function,
        req.dataset,
        req.population,
        threshold=dict(req.thresholds),
        **kw,
    )


def _ci(row: pd.Series) -> list[float | None]:
    return [_f(row["ci_lo"]), _f(row["ci_hi"])]


def _compare(
    req: Requirement,
    rows: dict[str, pd.Series | None],
    specs: dict[str, tuple[str, str, float]],
    stat: Statistic,
) -> RequirementResult:
    """specs: name -> (metric key in rows, 'min'|'max', threshold)."""
    if any(rows[k] is None for k, _, _ in specs.values()):
        return _result(
            req,
            "INSUFFICIENT_EVIDENCE",
            detail="no scorable cases",
            evidence_reason="no_scorable_cases",
        )
    measured, ci, margin = {}, {}, {}
    for name, (key, kind, thr) in specs.items():
        row = rows[key]
        assert row is not None
        _, mg = (_at_least if kind == "min" else _at_most)(row, thr, stat)
        measured[name], ci[name], margin[name] = _f(row["value"]), _ci(row), mg
    status: Status = "PASS" if all(v >= 0 for v in margin.values()) else "FAIL"
    return _result(req, status, measured=measured, ci=ci, margin=margin)


def check_r1_l3_muscle_dice(
    m: pd.DataFrame, req: Requirement, stat: Statistic
) -> RequirementResult:
    t, pop = req.thresholds, req.population
    rows = {k: _row(m, k, pop, "saros", "l3") for k in ("dice_median", "dice_p5")}
    return _compare(
        req,
        rows,
        {
            "median_dice": ("dice_median", "min", t["median_dice_min"]),
            "p5_dice": ("dice_p5", "min", t["p5_dice_min"]),
        },
        stat,
    )


def check_r2_boundary_hd95(m: pd.DataFrame, req: Requirement, stat: Statistic) -> RequirementResult:
    rows = {"hd95_median_mm": _row(m, "hd95_median_mm", req.population, "saros", "l3")}
    spec = {"median_hd95_mm": ("hd95_median_mm", "max", req.thresholds["median_hd95_mm_max"])}
    return _compare(req, rows, spec, stat)


def check_r3_sma_agreement(m: pd.DataFrame, req: Requirement, stat: Statistic) -> RequirementResult:
    pop, t = req.population, req.thresholds
    keys = ("sma_rel_error_bias_pct", "sma_rel_error_loa_low_pct", "sma_rel_error_loa_high_pct")
    rows = {k: _row(m, k, pop, "saros", "l3") for k in keys}
    if any(r is None for r in rows.values()):
        return _result(
            req,
            "INSUFFICIENT_EVIDENCE",
            detail="fewer than 2 SMA pairs",
            evidence_reason="fewer_than_2_pairs",
        )
    bias, lo, hi = (rows[k] for k in keys)
    assert bias is not None and lo is not None and hi is not None
    b = (
        max(abs(_f(bias["ci_lo"]) or 0), abs(_f(bias["ci_hi"]) or 0))
        if stat == "ci_bound"
        else abs(float(bias["value"]))
    )
    lo_v = float(lo["ci_lo"]) if stat == "ci_bound" else float(lo["value"])
    hi_v = float(hi["ci_hi"]) if stat == "ci_bound" else float(hi["value"])
    margin = {
        "abs_bias_pct": t["abs_bias_pct_max"] - b,
        "loa_low_pct": lo_v + t["loa_pct_bound"],
        "loa_high_pct": t["loa_pct_bound"] - hi_v,
    }
    return _result(
        req,
        "PASS" if all(v >= 0 for v in margin.values()) else "FAIL",
        measured={
            "bias_pct": _f(bias["value"]),
            "loa_low_pct": _f(lo["value"]),
            "loa_high_pct": _f(hi["value"]),
        },
        ci={"bias_pct": _ci(bias), "loa_low_pct": _ci(lo), "loa_high_pct": _ci(hi)},
        margin=margin,
    )


def check_r4_subgroups(m: pd.DataFrame, req: Requirement, stat: Statistic) -> RequirementResult:
    """FAIL if any sufficiently large subgroup's median Dice is > max_dice_drop below overall.

    Point estimates only (subgroup CIs are wide by construction); insufficient levels are
    listed as known gaps, never PASS.
    """
    overall = _row(m, "dice_median", req.population, "saros", "l3")
    sub = m[(m["metric"] == "dice_median_subgroup") & (m["population"] == req.population)]
    if overall is None or sub.empty:
        return _result(
            req,
            "INSUFFICIENT_EVIDENCE",
            detail="no subgroup data",
            evidence_reason="no_scorable_cases",
        )
    drop_max = float(req.thresholds["max_dice_drop"])
    measured, margin, gaps, not_assessed = {}, {}, [], []
    for _, g in sub.iterrows():
        name = f"{g['subgroup_var']}={g['subgroup_level']}"
        if g["evidence"] == "NOT_ASSESSED":
            not_assessed.append(str(g["subgroup_var"]))
            continue
        if g["evidence"] != "sufficient" or pd.isna(g["value"]):
            gaps.append(f"{name} (n={int(g['n_cases'])})")
            continue
        measured[name] = float(g["value"])
        margin[name] = drop_max - (float(overall["value"]) - float(g["value"]))
    parts = [f"insufficient evidence: {', '.join(gaps)}"] if gaps else []
    parts += [f"not assessed: {', '.join(sorted(set(not_assessed)))}"] if not_assessed else []
    detail = "; ".join(parts)
    if not measured:
        return _result(
            req, "INSUFFICIENT_EVIDENCE", detail=detail, evidence_reason="subgroup_n_below_min"
        )
    status: Status = "PASS" if all(v >= 0 for v in margin.values()) else "FAIL"
    measured["overall"] = float(overall["value"])
    return _result(req, status, measured=measured, margin=margin, detail=detail)


def check_r5_qc_routing(m: pd.DataFrame, req: Requirement, stat: Statistic) -> RequirementResult:
    # "reported" = a row exists for each population (its value may be empty if n = 0)
    reported = m[(m["metric"] == "dice_median") & (m["dataset"] == "saros")]
    both = {"retained", "all_scans"} <= set(reported["population"])
    excl = _row(m, "excluded_fraction", "all_scans", "saros")
    if excl is None:
        return _result(
            req,
            "INSUFFICIENT_EVIDENCE",
            detail="no SAROS cases",
            evidence_reason="no_scorable_cases",
        )
    margin = {
        "excluded_fraction": float(req.thresholds["excluded_fraction_max"]) - float(excl["value"]),
        "both_populations_reported": 0.0 if both else -1.0,
    }
    return _result(
        req,
        "PASS" if all(v >= 0 for v in margin.values()) else "FAIL",
        measured={
            "excluded_fraction": float(excl["value"]),
            "both_populations_reported": float(both),
        },
        margin=margin,
        detail=f"{int(excl['n_values'])} of {int(excl['n_cases'])} excluded",
    )


def check_r6_l3_localisation(
    m: pd.DataFrame, req: Requirement, stat: Statistic
) -> RequirementResult:
    """Gated: fraction of cases whose predicted L3 is within `max_vertebral_offset` LEVELS of
    the reference L3 (audit 2026-11-29, D1). Exact-level accuracy is shown, not gated."""
    rows = {"w": _row(m, "l3_within_fraction", req.population, "totalseg")}
    spec = {"fraction_within": ("w", "min", req.thresholds["min_fraction_within"])}
    res = _compare(req, rows, spec, stat)
    exact = _row(m, "l3_exact_level_fraction", req.population, "totalseg")
    if exact is None:
        return res
    key = "exact_level_fraction (not gated)"
    return replace(
        res,
        measured={**res.measured, key: _f(exact["value"])},
        ci={**res.ci, key: _ci(exact)},
    )


def report_r7_flag_stability(
    m: pd.DataFrame, req: Requirement, stat: Statistic
) -> RequirementResult:
    row = _row(m, "sarcopenia_flag_agreement_prado_martin", "all_scans", "all")
    if row is None:
        return _result(req, "REPORTED", detail="no case has height: SMI null, flags not computed")
    return _result(
        req,
        "REPORTED",
        measured={"agreement": float(row["value"])},
        detail=f"n={int(row['n_cases'])}",
    )


CHECKS = {
    f"ctgate.gate.requirements.{f.__name__}": f
    for f in (
        check_r1_l3_muscle_dice,
        check_r2_boundary_hd95,
        check_r3_sma_agreement,
        check_r4_subgroups,
        check_r5_qc_routing,
        check_r6_l3_localisation,
        report_r7_flag_stability,
    )
}


def evaluate_requirements(metrics: pd.DataFrame, cfg: ThresholdsConfig) -> list[RequirementResult]:
    """Run every declared requirement's test_function against metrics.parquet."""
    return [CHECKS[r.test_function](metrics, r, cfg.decision.statistic) for r in cfg.requirements]
