"""Append-only, hash-chained sign-off ledger (architecture §8).

One JSON object per line, written as canonical JSON. Each entry carries the hash of the
previous one, so any edit to an earlier line breaks the chain.

    hash = sha256(canonical_json(entry without "hash"))
    prev_hash of the first entry = 64 zeros

Two layers of protection:
- `append` refuses to write onto a ledger that does not verify, and refuses any entry
  that would break an ordering rule.
- `verify` recomputes the whole chain and re-checks every ordering rule, so a ledger
  edited by hand (even with recomputed hashes) is still caught.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from ctgate.hashing import canonical_json, sha256_bytes

GENESIS_HASH = "0" * 64

LedgerEntry = dict[str, Any]


class Event(StrEnum):
    MANIFEST_LOCKED = "manifest_locked"
    THRESHOLDS_DECLARED = "thresholds_declared"
    QC_COMPLETED = "qc_completed"
    RUN_STARTED = "run_started"
    RUN_COMPLETED = "run_completed"
    GATE_EVALUATED = "gate_evaluated"
    APPROVAL = "approval"
    REJECTION = "rejection"
    RELEASE = "release"
    ROLLBACK = "rollback"


class Verdict(StrEnum):
    RELEASABLE = "RELEASABLE"
    NOT_RELEASABLE = "NOT_RELEASABLE"
    BLOCKED = "BLOCKED"


ENTRY_KEYS: frozenset[str] = frozenset(
    {
        "seq",
        "ts",
        "event",
        "actor",
        "run_id",
        "model",
        "data_manifest_sha256",
        "thresholds_sha256",
        "payload",
        "prev_hash",
        "hash",
    }
)
MODEL_KEYS: tuple[str, ...] = ("name", "version", "weights_sha256")

# Violations of these rules break trust in the whole file, not just one run.
CHAIN_RULES: frozenset[str] = frozenset(
    {"not_json", "missing_newline", "non_canonical_line", "schema", "seq", "prev_hash", "hash"}
)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


# --------------------------------------------------------------------------- results


@dataclass(frozen=True)
class Violation:
    rule: str
    message: str
    seq: int | None = None
    run_id: str | None = None

    def __str__(self) -> str:
        where = f"seq {self.seq}" if self.seq is not None else "ledger"
        run = f" run {self.run_id}" if self.run_id else ""
        return f"[{self.rule}] {where}{run}: {self.message}"


@dataclass(frozen=True)
class VerifyResult:
    n_entries: int
    head_hash: str
    violations: tuple[Violation, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def chain_ok(self) -> bool:
        return not any(v.rule in CHAIN_RULES for v in self.violations)

    def blocks_run(self, run_id: str) -> bool:
        """True if the ledger cannot be trusted for this run (gate must return BLOCKED)."""
        return not self.chain_ok or any(v.run_id == run_id for v in self.violations)


class LedgerError(Exception):
    """Base class for ledger errors."""


class LedgerIntegrityError(LedgerError):
    """The existing ledger does not verify; nothing may be appended."""

    def __init__(self, violations: Sequence[Violation]) -> None:
        self.violations = tuple(violations)
        super().__init__("; ".join(str(v) for v in self.violations))


class LedgerRuleError(LedgerError):
    """The new entry would break a schema or ordering rule."""

    def __init__(self, violations: Sequence[Violation]) -> None:
        self.violations = tuple(violations)
        super().__init__("; ".join(str(v) for v in self.violations))


# --------------------------------------------------------------------------- building


def utc_now_iso() -> str:
    """Current UTC time as ISO-8601 with a Z suffix, second precision."""
    return datetime.now(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def entry_hash(entry: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of the entry without its "hash" key."""
    return sha256_bytes(canonical_json({k: v for k, v in entry.items() if k != "hash"}))


def build_entry(
    *,
    prev: Mapping[str, Any] | None,
    event: Event | str,
    actor: str,
    run_id: str | None,
    ts: str,
    model: Mapping[str, Any] | None = None,
    data_manifest_sha256: str | None = None,
    thresholds_sha256: str | None = None,
    payload: Mapping[str, Any] | None = None,
) -> LedgerEntry:
    """Build the next chained entry after `prev` (None for the genesis entry). Pure."""
    entry: LedgerEntry = {
        "seq": 0 if prev is None else int(prev["seq"]) + 1,
        "ts": ts,
        "event": str(Event(event)),
        "actor": actor,
        "run_id": run_id,
        "model": None if model is None else dict(model),
        "data_manifest_sha256": data_manifest_sha256,
        "thresholds_sha256": thresholds_sha256,
        "payload": {} if payload is None else dict(payload),
        "prev_hash": GENESIS_HASH if prev is None else str(prev["hash"]),
    }
    entry["hash"] = entry_hash(entry)
    return entry


def serialize_entry(entry: Mapping[str, Any]) -> bytes:
    """One ledger line: canonical JSON plus newline."""
    return canonical_json(dict(entry)) + b"\n"


# --------------------------------------------------------------------------- checks


def parse_lines(lines: Sequence[bytes]) -> tuple[list[LedgerEntry], list[Violation]]:
    """Parse raw ledger lines. Stops at the first unparseable line."""
    entries: list[LedgerEntry] = []
    violations: list[Violation] = []
    for i, raw in enumerate(lines):
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            violations.append(Violation("not_json", f"line {i + 1} is not valid JSON: {exc}", i))
            break
        if not isinstance(obj, dict):
            violations.append(Violation("not_json", f"line {i + 1} is not a JSON object", i))
            break
        entries.append(obj)
    return entries, violations


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def schema_violations(entry: Mapping[str, Any], seq: int) -> list[Violation]:
    """Field-level checks for one entry."""
    out: list[Violation] = []

    def bad(msg: str) -> None:
        out.append(Violation("schema", msg, seq, entry.get("run_id")))

    keys = set(entry)
    if keys != ENTRY_KEYS:
        missing, extra = sorted(ENTRY_KEYS - keys), sorted(keys - ENTRY_KEYS)
        bad(f"keys differ from schema (missing={missing}, extra={extra})")
        return out
    if type(entry["seq"]) is not int:
        bad("seq must be an integer")
    if not isinstance(entry["ts"], str) or not _TS.match(entry["ts"]):
        bad("ts must be UTC ISO-8601 like 2026-11-29T15:02:11Z")
    if entry["event"] not in set(Event):
        bad(f"unknown event {entry['event']!r}")
    if not isinstance(entry["actor"], str) or not entry["actor"].strip():
        bad("actor must be a non-empty name")
    run_id = entry["run_id"]
    if entry["event"] != Event.ROLLBACK and (not isinstance(run_id, str) or not run_id.strip()):
        bad("run_id must be a non-empty string")
    model = entry["model"]
    if model is not None and (
        not isinstance(model, dict) or any(not isinstance(model.get(k), str) for k in MODEL_KEYS)
    ):
        bad(f"model must be null or an object with string {list(MODEL_KEYS)}")
    for key in ("data_manifest_sha256", "thresholds_sha256"):
        if entry[key] is not None and not _is_hex64(entry[key]):
            bad(f"{key} must be null or 64 lower-case hex characters")
    if not isinstance(entry["payload"], dict):
        bad("payload must be an object")
    for key in ("prev_hash", "hash"):
        if not _is_hex64(entry[key]):
            bad(f"{key} must be 64 lower-case hex characters")
    return out


def chain_violations(
    entries: Sequence[Mapping[str, Any]], lines: Sequence[bytes]
) -> list[Violation]:
    """Line format, schema, sequence numbers and the hash chain."""
    out: list[Violation] = []
    expected_prev = GENESIS_HASH
    for i, (entry, raw) in enumerate(zip(entries, lines, strict=False)):
        run_id = entry.get("run_id")
        if not raw.endswith(b"\n"):
            out.append(Violation("missing_newline", "line does not end with a newline", i, run_id))
        schema = schema_violations(entry, i)
        out.extend(schema)
        if schema:
            expected_prev = str(entry.get("hash"))
            continue
        if raw.rstrip(b"\n") != canonical_json(dict(entry)):
            out.append(Violation("non_canonical_line", "line is not canonical JSON", i, run_id))
        if entry["seq"] != i:
            out.append(Violation("seq", f"expected seq {i}, found {entry['seq']}", i, run_id))
        if entry["prev_hash"] != expected_prev:
            out.append(Violation("prev_hash", "prev_hash does not match previous entry", i, run_id))
        if entry["hash"] != entry_hash(entry):
            out.append(Violation("hash", "stored hash does not match recomputed hash", i, run_id))
        expected_prev = entry["hash"]
    return out


@dataclass
class _RunState:
    thresholds_sha256: str | None = None
    manifest_sha256: str | None = None
    started: bool = False
    completed: bool = False
    last_verdict: str | None = None
    signoff_since_gate: str | None = None  # "approval" | "rejection" | None


def _model_key(model: object) -> tuple[str, ...] | None:
    if not isinstance(model, dict):
        return None
    return tuple(str(model.get(k)) for k in MODEL_KEYS)


def _entry_rule_violations(
    entry: Mapping[str, Any],
    runs: dict[str, _RunState],
    released: list[tuple[str, ...]],
) -> list[Violation]:
    """Ordering rules for one entry, given the state so far. Updates the state."""
    seq, run_id, event = entry.get("seq"), entry.get("run_id"), entry.get("event")
    out: list[Violation] = []

    def bad(rule: str, msg: str) -> None:
        out.append(Violation(rule, msg, seq, run_id))

    if event == Event.ROLLBACK:
        payload = entry.get("payload") or {}
        target = _model_key(payload.get("rollback_to"))
        if target is None or target not in released:
            bad("rollback_target", "rollback_to must name a previously released model version")
        if not str(payload.get("reason", "")).strip():
            bad("rollback_reason", "rollback must record a reason")
        return out

    if not isinstance(run_id, str):
        return out  # already reported by schema checks
    st = runs.setdefault(run_id, _RunState())

    if event == Event.MANIFEST_LOCKED:
        if entry.get("data_manifest_sha256") is None:
            bad("manifest_hash_missing", "manifest_locked needs data_manifest_sha256")
        elif st.started:
            bad("manifest_after_run_started", "manifest_locked after run_started for this run")
        else:
            st.manifest_sha256 = entry["data_manifest_sha256"]

    elif event == Event.THRESHOLDS_DECLARED:
        if entry.get("thresholds_sha256") is None:
            bad("thresholds_hash_missing", "thresholds_declared needs thresholds_sha256")
        elif st.started:
            bad("thresholds_after_run_started", "thresholds_declared after run_started")
        else:
            st.thresholds_sha256 = entry["thresholds_sha256"]

    elif event == Event.RUN_STARTED:
        if st.started:
            bad("duplicate_run_started", "run_started already logged for this run")
        if st.thresholds_sha256 is None:
            bad("run_before_thresholds", "run_started before thresholds_declared")
        elif entry.get("thresholds_sha256") != st.thresholds_sha256:
            bad("thresholds_hash_mismatch", "run_started thresholds hash != declared hash")
        if st.manifest_sha256 is None:
            bad("run_before_manifest", "run_started before manifest_locked")
        elif entry.get("data_manifest_sha256") != st.manifest_sha256:
            bad("manifest_hash_mismatch", "run_started manifest hash != locked hash")
        if entry.get("model") is None:
            bad("model_missing", "run_started must record the model")
        st.started = True

    elif event in (Event.QC_COMPLETED, Event.RUN_COMPLETED):
        if event == Event.RUN_COMPLETED:
            if not st.started:
                bad("completed_before_started", "run_completed before run_started")
            st.completed = True

    elif event == Event.GATE_EVALUATED:
        verdict = (entry.get("payload") or {}).get("verdict")
        if verdict not in set(Verdict):
            bad("verdict_invalid", f"payload.verdict must be one of {[str(v) for v in Verdict]}")
        if not st.completed:
            bad("gate_before_run_completed", "gate_evaluated before run_completed")
        st.last_verdict = verdict
        st.signoff_since_gate = None

    elif event in (Event.APPROVAL, Event.REJECTION):
        if st.last_verdict is None:
            bad("signoff_before_gate", f"{event} before any gate_evaluated for this run")
        st.signoff_since_gate = str(event)

    elif event == Event.RELEASE:
        if st.last_verdict != Verdict.RELEASABLE:
            bad("release_without_releasable", "latest gate_evaluated is not RELEASABLE")
        if st.signoff_since_gate != Event.APPROVAL:
            bad("release_without_approval", "no approval since the latest gate_evaluated")
        key = _model_key(entry.get("model"))
        if key is None:
            bad("model_missing", "release must record the model")
        elif not out:
            released.append(key)

    return out


def ordering_violations(entries: Sequence[Mapping[str, Any]]) -> list[Violation]:
    """Replay the ledger and check every ordering rule."""
    runs: dict[str, _RunState] = {}
    released: list[tuple[str, ...]] = []
    out: list[Violation] = []
    for entry in entries:
        out.extend(_entry_rule_violations(entry, runs, released))
    return out


def verify_lines(lines: Sequence[bytes]) -> tuple[list[LedgerEntry], VerifyResult]:
    """Verify raw ledger lines. Pure."""
    entries, parse_errors = parse_lines(lines)
    violations = [
        *parse_errors,
        *chain_violations(entries, lines),
        *ordering_violations(entries),
    ]
    head = str(entries[-1].get("hash")) if entries else GENESIS_HASH
    return entries, VerifyResult(len(entries), head, tuple(violations))


# --------------------------------------------------------------------------- I/O


def read_lines(path: Path) -> list[bytes]:
    """Raw ledger lines (newlines kept). Missing file => empty ledger."""
    if not path.exists():
        return []
    return path.read_bytes().splitlines(keepends=True)


def verify(path: Path) -> VerifyResult:
    """Recompute every hash and check every ordering rule. Raises if the file is absent."""
    if not path.exists():
        raise FileNotFoundError(f"ledger not found: {path}")
    _, result = verify_lines(read_lines(path))
    return result


def read_entries(path: Path) -> list[LedgerEntry]:
    """Parsed entries of a ledger that verifies. Raises LedgerIntegrityError otherwise."""
    entries, result = verify_lines(read_lines(path))
    if not result.ok:
        raise LedgerIntegrityError(result.violations)
    return entries


def latest_event(
    entries: Sequence[Mapping[str, Any]], run_id: str, event: Event | str
) -> Mapping[str, Any] | None:
    """Most recent entry of `event` for `run_id`, or None."""
    for entry in reversed(entries):
        if entry.get("run_id") == run_id and entry.get("event") == str(Event(event)):
            return entry
    return None


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    """Exclusive advisory lock on a sidecar file so concurrent writers serialise."""
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def append(
    path: Path,
    *,
    event: Event | str,
    actor: str,
    run_id: str | None,
    model: Mapping[str, Any] | None = None,
    data_manifest_sha256: str | None = None,
    thresholds_sha256: str | None = None,
    payload: Mapping[str, Any] | None = None,
    ts: str | None = None,
) -> LedgerEntry:
    """Verify the ledger, then append one entry under an exclusive lock.

    Raises LedgerIntegrityError if the existing ledger does not verify, and
    LedgerRuleError if the new entry would break a schema or ordering rule.
    """
    with _exclusive_lock(path):
        lines = read_lines(path)
        entries, result = verify_lines(lines)
        if not result.ok:
            raise LedgerIntegrityError(result.violations)

        entry = build_entry(
            prev=entries[-1] if entries else None,
            event=event,
            actor=actor,
            run_id=run_id,
            ts=ts or utc_now_iso(),
            model=model,
            data_manifest_sha256=data_manifest_sha256,
            thresholds_sha256=thresholds_sha256,
            payload=payload,
        )
        new_seq = entry["seq"]
        problems = schema_violations(entry, new_seq) or [
            v for v in ordering_violations([*entries, entry]) if v.seq == new_seq
        ]
        if problems:
            raise LedgerRuleError(problems)

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as fh:
            fh.write(serialize_entry(entry))
            fh.flush()
            os.fsync(fh.fileno())
        return entry
