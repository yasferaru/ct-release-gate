"""Shared fixtures. Tests use temporary ledgers and synthetic configs only."""

from __future__ import annotations

from pathlib import Path

import pytest

from ctgate.ledger import ledger as L

THR = "a" * 64
MAN = "b" * 64
MODEL = {"name": "totalseg-v2-tissue_types", "version": "2.18.0", "weights_sha256": "c" * 64}
TS = "2026-11-29T15:02:11Z"


@pytest.fixture
def ledger_path(tmp_path: Path) -> Path:
    return tmp_path / "ledger" / "ledger.jsonl"


def declare_and_lock(path: Path, run_id: str) -> None:
    L.append(path, event="thresholds_declared", actor="nina", run_id=run_id, thresholds_sha256=THR)
    L.append(path, event="manifest_locked", actor="nina", run_id=run_id, data_manifest_sha256=MAN)


def start_and_complete(path: Path, run_id: str) -> None:
    L.append(
        path,
        event="run_started",
        actor="ctgate",
        run_id=run_id,
        model=MODEL,
        thresholds_sha256=THR,
        data_manifest_sha256=MAN,
    )
    L.append(path, event="run_completed", actor="ctgate", run_id=run_id, model=MODEL)


def gate(path: Path, run_id: str, verdict: str) -> None:
    L.append(
        path, event="gate_evaluated", actor="ctgate", run_id=run_id, payload={"verdict": verdict}
    )


def full_release(path: Path, run_id: str) -> None:
    declare_and_lock(path, run_id)
    start_and_complete(path, run_id)
    gate(path, run_id, "RELEASABLE")
    L.append(path, event="approval", actor="dr.reviewer", run_id=run_id)
    L.append(path, event="release", actor="dr.reviewer", run_id=run_id, model=MODEL)
