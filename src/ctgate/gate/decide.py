"""Release verdict from R1-R7 (architecture §7).

BLOCKED        the evidence cannot be trusted: ledger does not verify for this run, the
               thresholds or manifest were declared/locked after run_started, run_started
               recorded different hashes, or a declared file / the manifest changed since.
RELEASABLE     every requirement in decision.releasable_requires PASSes, R4 does not FAIL and
               the run is complete (no prediction failed, no case lost to infrastructure).
NOT_RELEASABLE otherwise; the failed requirements and margins are named, and an incomplete
               run lists why (`incomplete_reasons`). There is no fourth verdict: the
               architecture defines three; an incomplete run is NOT_RELEASABLE.

A RELEASABLE verdict is not a release: a named human must log `approval` first.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd

from ctgate.gate.requirements import (
    INFRASTRUCTURE_METRIC,
    PREDICTION_FAILED,
    RequirementResult,
    ThresholdsConfig,
)
from ctgate.ledger.ledger import Event, Verdict, VerifyResult


@dataclass(frozen=True)
class GateDecision:
    verdict: Verdict
    failed: list[str] = field(default_factory=list)
    not_passed: dict[str, str] = field(default_factory=dict)  # id -> status, for gated reqs
    blocked_reasons: list[str] = field(default_factory=list)
    incomplete_reasons: list[str] = field(default_factory=list)


def incomplete_reasons(
    run_completed: Mapping[str, Any] | None, metrics: pd.DataFrame | None = None
) -> list[str]:
    """Why a run's evidence is incomplete (empty = complete). Pure.

    Two independent sources, so neither can hide the other: the ledger's run_completed
    readout_status (hash-chained, written by predict) and metrics.parquet's
    `infrastructure_failures` rows (written by evaluate)."""
    reasons = []
    if run_completed is not None:
        status = run_completed.get("payload", {}).get("readout_status", {}) or {}
        n = int(status.get(PREDICTION_FAILED, 0))
        if n:
            reasons.append(
                f"{n} of {run_completed['payload'].get('n_cases', '?')} predictions failed "
                f"(run_completed seq {run_completed.get('seq')})"
            )
    if metrics is not None:
        rows = metrics[
            (metrics["metric"] == INFRASTRUCTURE_METRIC) & (metrics["population"] == "all_scans")
        ]
        if rows.empty:
            reasons.append("metrics.parquet has no infrastructure-failure count (re-run evaluate)")
        for r in rows.itertuples():
            if r.n_values and int(r.n_values) > 0:
                reasons.append(
                    f"{r.dataset}: {int(r.n_values)} of {int(r.n_cases)} cases have no evidence "
                    "(infrastructure failure)"
                )
    return reasons


def blocking_reasons(
    entries: Sequence[Mapping[str, Any]],
    verify_result: VerifyResult,
    run_id: str,
    current_file_hashes: Mapping[str, str | None],
    current_manifest_sha: str | None,
) -> list[str]:
    """Every reason the gate must return BLOCKED for this run (empty = not blocked)."""
    reasons = [
        f"ledger: {v}"
        for v in verify_result.violations
        if not verify_result.chain_ok or v.run_id == run_id
    ]
    mine = [e for e in entries if e.get("run_id") == run_id]
    started = next((e for e in mine if e["event"] == Event.RUN_STARTED), None)
    if started is None:
        return [*reasons, "no run_started for this run"]
    before = [e for e in mine if e["seq"] < started["seq"]]
    after = [e for e in mine if e["seq"] > started["seq"]]
    declared = next((e for e in reversed(before) if e["event"] == Event.THRESHOLDS_DECLARED), None)
    locked = next((e for e in reversed(before) if e["event"] == Event.MANIFEST_LOCKED), None)
    for e in after:
        if e["event"] in (Event.THRESHOLDS_DECLARED, Event.MANIFEST_LOCKED):
            reasons.append(f"{e['event']} (seq {e['seq']}) logged after run_started")
    if declared is None:
        return [*reasons, "thresholds not declared before run_started"]
    if locked is None:
        return [*reasons, "manifest not locked before run_started"]
    if started["thresholds_sha256"] != declared["thresholds_sha256"]:
        reasons.append("run_started thresholds hash differs from the declared hash")
    if started["data_manifest_sha256"] != locked["data_manifest_sha256"]:
        reasons.append("run_started manifest hash differs from the locked hash")
    for name, sha in declared["payload"].get("files", {}).items():
        if current_file_hashes.get(name) != sha:
            reasons.append(f"config/{name} changed since thresholds_declared")
    if current_manifest_sha != locked["data_manifest_sha256"]:
        reasons.append("manifest changed since manifest_locked")
    return reasons


def apply_training_overlap(
    results: Sequence[RequirementResult], overlap: Mapping[str, str]
) -> list[RequirementResult]:
    """Results on a dataset the model was (or may have been) trained on never count.

    `overlap` maps a requirement dataset id (e.g. "totalseg_test") to the note to show
    (recorded by the adapter's version_info at run_started). Such a result keeps its measured
    value for the report but becomes INSUFFICIENT_EVIDENCE, so it can never be a PASS. Pure."""
    out = []
    for r in results:
        note = overlap.get(r.dataset)
        if note and r.status in ("PASS", "FAIL", "INSUFFICIENT_EVIDENCE"):
            r = replace(
                r,
                status="INSUFFICIENT_EVIDENCE",
                evidence_note=note,
                evidence_reason="training_overlap",
                detail=f"{note} (measured status would have been {r.status})",
            )
        out.append(r)
    return out


def decide(
    results: Sequence[RequirementResult],
    cfg: ThresholdsConfig,
    blocked: Sequence[str] = (),
    incomplete: Sequence[str] = (),
) -> GateDecision:
    """`incomplete`: incomplete_reasons(...). Any reason makes the run NOT_RELEASABLE, even if
    no gated requirement's own evidence was touched."""
    if blocked:
        return GateDecision(Verdict.BLOCKED, blocked_reasons=list(blocked))
    by_id = {r.id: r for r in results}
    not_passed = {
        rid: by_id[rid].status
        for rid in cfg.decision.releasable_requires
        if rid not in by_id or by_id[rid].status != "PASS"
    }
    r4_failed = cfg.decision.r4_must_not_fail and by_id.get("R4") and by_id["R4"].status == "FAIL"
    if r4_failed:
        not_passed["R4"] = "FAIL"
    failed = sorted(rid for rid, s in not_passed.items() if s == "FAIL")
    verdict = Verdict.NOT_RELEASABLE if not_passed or incomplete else Verdict.RELEASABLE
    return GateDecision(
        verdict, failed=failed, not_passed=not_passed, incomplete_reasons=list(incomplete)
    )
