"""Ledger: tamper detection, ordering rules, locking."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import MAN, MODEL, THR, declare_and_lock, full_release, gate, start_and_complete
from ctgate.hashing import canonical_json
from ctgate.ledger import ledger as L

# --------------------------------------------------------------------------- happy path


def test_full_lifecycle_verifies(ledger_path: Path) -> None:
    full_release(ledger_path, "run-1")
    result = L.verify(ledger_path)
    assert result.ok, result.violations
    assert result.n_entries == 7
    events = [e["event"] for e in map(json.loads, ledger_path.read_bytes().splitlines())]
    assert events[:2] == ["thresholds_declared", "manifest_locked"]
    assert events[-1] == "release"


def test_verify_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        L.verify(tmp_path / "nope.jsonl")


# --------------------------------------------------------------------------- tampering


def _flip_byte_in_line(path: Path, line_no: int, old: bytes, new: bytes) -> None:
    lines = path.read_bytes().splitlines(keepends=True)
    assert old in lines[line_no]
    lines[line_no] = lines[line_no].replace(old, new, 1)
    path.write_bytes(b"".join(lines))


def test_tamper_one_byte_of_old_entry_fails(ledger_path: Path) -> None:
    full_release(ledger_path, "run-1")
    _flip_byte_in_line(ledger_path, 0, b'"actor":"nina"', b'"actor":"nin4"')
    result = L.verify(ledger_path)
    assert not result.ok
    assert not result.chain_ok
    assert {"hash"} <= {v.rule for v in result.violations}
    assert result.blocks_run("run-1")
    assert result.blocks_run("any-other-run")  # a broken chain blocks everything


def test_tamper_payload_digit_fails(ledger_path: Path) -> None:
    full_release(ledger_path, "run-1")
    _flip_byte_in_line(ledger_path, 1, b'"seq":1', b'"seq":7')
    assert not L.verify(ledger_path).ok


def test_whitespace_only_edit_fails(ledger_path: Path) -> None:
    full_release(ledger_path, "run-1")
    _flip_byte_in_line(ledger_path, 0, b'"actor":', b'"actor": ')
    rules = {v.rule for v in L.verify(ledger_path).violations}
    assert "non_canonical_line" in rules


def test_deleted_line_fails(ledger_path: Path) -> None:
    full_release(ledger_path, "run-1")
    lines = ledger_path.read_bytes().splitlines(keepends=True)
    ledger_path.write_bytes(b"".join(lines[:2] + lines[3:]))
    rules = {v.rule for v in L.verify(ledger_path).violations}
    assert {"seq", "prev_hash"} <= rules


def test_truncated_line_fails(ledger_path: Path) -> None:
    full_release(ledger_path, "run-1")
    data = ledger_path.read_bytes()
    ledger_path.write_bytes(data[:-10])
    assert not L.verify(ledger_path).ok


def test_append_refuses_on_tampered_ledger(ledger_path: Path) -> None:
    declare_and_lock(ledger_path, "run-1")
    _flip_byte_in_line(ledger_path, 0, b'"actor":"nina"', b'"actor":"nin4"')
    with pytest.raises(L.LedgerIntegrityError):
        L.append(
            ledger_path, event="thresholds_declared", actor="x", run_id="r2", thresholds_sha256=THR
        )


def test_forged_chain_with_recomputed_hashes_still_fails_ordering(ledger_path: Path) -> None:
    """Someone rewrites the file with valid hashes but thresholds declared after run_started."""
    common = {"actor": "nina", "run_id": "run-1", "ts": "2026-11-29T15:02:11Z"}
    specs = [
        {"event": "manifest_locked", "data_manifest_sha256": MAN},
        {"event": "run_started", "model": MODEL},
        {"event": "thresholds_declared", "thresholds_sha256": THR},
    ]
    prev = None
    out = b""
    for spec in specs:
        prev = L.build_entry(prev=prev, **common, **spec)
        out += L.serialize_entry(prev)
    ledger_path.parent.mkdir(parents=True)
    ledger_path.write_bytes(out)

    result = L.verify(ledger_path)
    assert result.chain_ok  # hashes are internally consistent
    rules = {v.rule for v in result.violations}
    assert {"run_before_thresholds", "thresholds_after_run_started"} <= rules
    assert result.blocks_run("run-1")
    assert not result.blocks_run("run-2")


# --------------------------------------------------------------------------- ordering rules


def _rule_error(ledger_path: Path, **kwargs: object) -> set[str]:
    with pytest.raises(L.LedgerRuleError) as info:
        L.append(ledger_path, **kwargs)  # type: ignore[arg-type]
    return {v.rule for v in info.value.violations}


def _run_started(**over: object) -> dict[str, object]:
    base: dict[str, object] = {
        "event": "run_started",
        "actor": "ctgate",
        "run_id": "run-1",
        "model": MODEL,
        "thresholds_sha256": THR,
        "data_manifest_sha256": MAN,
    }
    return {**base, **over}


def test_run_started_before_thresholds_refused(ledger_path: Path) -> None:
    L.append(
        ledger_path, event="manifest_locked", actor="n", run_id="run-1", data_manifest_sha256=MAN
    )
    assert "run_before_thresholds" in _rule_error(ledger_path, **_run_started())


def test_run_started_before_manifest_refused(ledger_path: Path) -> None:
    L.append(
        ledger_path, event="thresholds_declared", actor="n", run_id="run-1", thresholds_sha256=THR
    )
    assert "run_before_manifest" in _rule_error(ledger_path, **_run_started())


def test_declarations_for_other_run_do_not_count(ledger_path: Path) -> None:
    declare_and_lock(ledger_path, "run-0")
    rules = _rule_error(ledger_path, **_run_started())
    assert {"run_before_thresholds", "run_before_manifest"} <= rules


def test_run_started_hash_mismatch_refused(ledger_path: Path) -> None:
    declare_and_lock(ledger_path, "run-1")
    rules = _rule_error(ledger_path, **_run_started(thresholds_sha256="d" * 64))
    assert "thresholds_hash_mismatch" in rules
    rules = _rule_error(ledger_path, **_run_started(data_manifest_sha256="e" * 64))
    assert "manifest_hash_mismatch" in rules


def test_thresholds_and_manifest_after_run_started_refused(ledger_path: Path) -> None:
    declare_and_lock(ledger_path, "run-1")
    start_and_complete(ledger_path, "run-1")
    assert "thresholds_after_run_started" in _rule_error(
        ledger_path, event="thresholds_declared", actor="n", run_id="run-1", thresholds_sha256=THR
    )
    assert "manifest_after_run_started" in _rule_error(
        ledger_path, event="manifest_locked", actor="n", run_id="run-1", data_manifest_sha256=MAN
    )


def test_redeclare_before_run_uses_latest(ledger_path: Path) -> None:
    declare_and_lock(ledger_path, "run-1")
    new_thr = "f" * 64
    L.append(
        ledger_path,
        event="thresholds_declared",
        actor="n",
        run_id="run-1",
        thresholds_sha256=new_thr,
    )
    assert "thresholds_hash_mismatch" in _rule_error(ledger_path, **_run_started())
    L.append(ledger_path, **_run_started(thresholds_sha256=new_thr))  # type: ignore[arg-type]
    assert L.verify(ledger_path).ok


def _ready_for_signoff(ledger_path: Path, verdict: str = "RELEASABLE") -> None:
    declare_and_lock(ledger_path, "run-1")
    start_and_complete(ledger_path, "run-1")
    gate(ledger_path, "run-1", verdict)


def _release() -> dict[str, object]:
    return {"event": "release", "actor": "dr.reviewer", "run_id": "run-1", "model": MODEL}


def test_release_without_gate_refused(ledger_path: Path) -> None:
    declare_and_lock(ledger_path, "run-1")
    start_and_complete(ledger_path, "run-1")
    rules = _rule_error(ledger_path, **_release())
    assert {"release_without_releasable", "release_without_approval"} <= rules


def test_release_of_not_releasable_refused(ledger_path: Path) -> None:
    _ready_for_signoff(ledger_path, "NOT_RELEASABLE")
    L.append(ledger_path, event="approval", actor="dr.reviewer", run_id="run-1")
    assert "release_without_releasable" in _rule_error(ledger_path, **_release())


def test_release_without_approval_refused(ledger_path: Path) -> None:
    _ready_for_signoff(ledger_path)
    assert _rule_error(ledger_path, **_release()) == {"release_without_approval"}


def test_rejection_after_approval_blocks_release(ledger_path: Path) -> None:
    _ready_for_signoff(ledger_path)
    L.append(ledger_path, event="approval", actor="dr.a", run_id="run-1")
    L.append(ledger_path, event="rejection", actor="dr.b", run_id="run-1")
    assert "release_without_approval" in _rule_error(ledger_path, **_release())


def test_regate_after_approval_needs_new_approval(ledger_path: Path) -> None:
    _ready_for_signoff(ledger_path)
    L.append(ledger_path, event="approval", actor="dr.a", run_id="run-1")
    gate(ledger_path, "run-1", "RELEASABLE")
    assert "release_without_approval" in _rule_error(ledger_path, **_release())


def test_gate_before_run_completed_refused(ledger_path: Path) -> None:
    declare_and_lock(ledger_path, "run-1")
    assert "gate_before_run_completed" in _rule_error(
        ledger_path,
        event="gate_evaluated",
        actor="ctgate",
        run_id="run-1",
        payload={"verdict": "RELEASABLE"},
    )


def test_invalid_verdict_refused(ledger_path: Path) -> None:
    declare_and_lock(ledger_path, "run-1")
    start_and_complete(ledger_path, "run-1")
    assert "verdict_invalid" in _rule_error(
        ledger_path,
        event="gate_evaluated",
        actor="ctgate",
        run_id="run-1",
        payload={"verdict": "PASS"},
    )


def test_rollback_must_reference_released_version(ledger_path: Path) -> None:
    other = {**MODEL, "version": "9.9.9"}
    assert "rollback_target" in _rule_error(
        ledger_path,
        event="rollback",
        actor="dr.r",
        run_id=None,
        payload={"rollback_to": MODEL, "reason": "drift"},
    )
    full_release(ledger_path, "run-1")
    assert "rollback_target" in _rule_error(
        ledger_path,
        event="rollback",
        actor="dr.r",
        run_id=None,
        payload={"rollback_to": other, "reason": "drift"},
    )
    assert "rollback_reason" in _rule_error(
        ledger_path,
        event="rollback",
        actor="dr.r",
        run_id=None,
        payload={"rollback_to": MODEL, "reason": " "},
    )
    L.append(
        ledger_path,
        event="rollback",
        actor="dr.r",
        run_id=None,
        payload={"rollback_to": MODEL, "reason": "drift on new scanner"},
    )
    assert L.verify(ledger_path).ok


def test_unknown_event_and_empty_actor_refused(ledger_path: Path) -> None:
    with pytest.raises(ValueError):
        L.append(ledger_path, event="deploy", actor="n", run_id="run-1")
    assert "schema" in _rule_error(
        ledger_path, event="thresholds_declared", actor=" ", run_id="run-1", thresholds_sha256=THR
    )


def test_refused_append_writes_nothing(ledger_path: Path) -> None:
    declare_and_lock(ledger_path, "run-1")
    before = ledger_path.read_bytes()
    _rule_error(ledger_path, **_release())
    assert ledger_path.read_bytes() == before


# --------------------------------------------------------------------------- locking


_WRITER = """
import sys
from pathlib import Path
from ctgate.ledger import ledger as L
path, tag, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
for i in range(n):
    L.append(path, event="thresholds_declared", actor=tag, run_id=f"{tag}-{i}",
             thresholds_sha256="a" * 64)
"""


def test_concurrent_writers_do_not_interleave(ledger_path: Path) -> None:
    n = 40
    # PYTHONPATH: macOS on an iCloud-synced Desktop hides the editable-install .pth file
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    procs = [
        subprocess.Popen([sys.executable, "-c", _WRITER, str(ledger_path), tag, str(n)], env=env)
        for tag in ("p1", "p2", "p3")
    ]
    assert all(p.wait(timeout=120) == 0 for p in procs)
    result = L.verify(ledger_path)
    assert result.ok, result.violations[:3]
    assert result.n_entries == 3 * n


def test_lines_are_canonical_json(ledger_path: Path) -> None:
    declare_and_lock(ledger_path, "run-1")
    for raw in ledger_path.read_bytes().splitlines():
        assert raw == canonical_json(json.loads(raw))
