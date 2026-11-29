"""Declaration scopes: which models run on which fixed case list (CLAUDE.md rule 1).

A scope file `config/scopes/<name>.yaml` fixes, before any model output exists:
the models evaluated together, the device, the selection seed and the explicit case lists.
`gate declare --scope` hashes the file into `thresholds_declared` with the other declared
files, so editing it afterwards BLOCKS every run of that scope. `manifest build --scope`
re-derives the SAROS list from the seed and the TotalSegmentator list from meta.csv and
refuses if the committed lists differ (they cannot be hand-edited to fit results).

Each scope is a separate declaration with its own evidence: one scope's results are never
pooled with another's. Pure functions only; reading files is left to the CLI.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

SCOPES_DIR = "scopes"


class ScopeError(ValueError):
    """The scope file is invalid or does not match the data it claims to select."""


class SarosSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int
    region: str = "abdomen"
    per_collection: dict[str, int]
    from_scope: str | None = None  # sample only among this scope's SAROS cases


class SarosPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selection: SarosSelection
    case_ids: list[str]


class TotalsegPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    split: str = "test"
    case_ids: list[str] = Field(default_factory=list)
    not_used_reason: str | None = None


class L3WindowSource(BaseModel):
    """Whose L3 range QC is re-evaluated on: the same window for every model (D-A)."""

    model_config = ConfigDict(extra="forbid")
    scope: str
    model: str


class Scope(BaseModel):
    """One declaration scope (config/scopes/<name>.yaml)."""

    model_config = ConfigDict(extra="forbid")
    schema_version: int
    scope: str
    description: str
    models: list[str]
    device: dict[str, str] = Field(default_factory=dict)  # model -> device
    device_evidence: str | None = None
    reuses_predictions: dict[str, str] = Field(default_factory=dict)  # model -> source model
    saros: SarosPart | None = None
    totalseg: TotalsegPart = Field(default_factory=TotalsegPart)
    comp2comp_sanity_dir: str | None = None  # runs-relative; shown until this scope has run
    qc_l3_window: L3WindowSource | None = None
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> Scope:
        problems = []
        if not self.models:
            problems.append("models is empty")
        for model, src in self.reuses_predictions.items():
            if model not in self.models or src not in self.models:
                problems.append(f"reuses_predictions {model} -> {src}: both must be in models")
            elif self.models.index(src) > self.models.index(model):
                problems.append(f"{src} must come before {model} in models (it runs first)")
        for model in self.device:
            if model not in self.models:
                problems.append(f"device given for {model}, which is not in models")
        if self.saros is not None:
            ids, sel = self.saros.case_ids, self.saros.selection
            if len(set(ids)) != len(ids):
                problems.append("saros.case_ids has duplicates")
            if len(ids) != sum(sel.per_collection.values()):
                problems.append(
                    f"saros.case_ids has {len(ids)} ids, selection asks for "
                    f"{sum(sel.per_collection.values())}"
                )
        if len(set(self.totalseg.case_ids)) != len(self.totalseg.case_ids):
            problems.append("totalseg.case_ids has duplicates")
        w = self.qc_l3_window
        if w is not None and w.scope == self.scope and w.model not in self.models:
            problems.append(f"qc_l3_window model {w.model} is not in this scope's models")
        if not self.totalseg.case_ids and not self.totalseg.not_used_reason:
            problems.append("totalseg.case_ids is empty: give totalseg.not_used_reason")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @property
    def datasets(self) -> list[str]:
        out = []
        if self.saros is not None and self.saros.case_ids:
            out.append("saros")
        if self.totalseg.case_ids:
            out.append("totalseg")
        return out


def scope_file(name: str) -> str:
    """Path of a scope file relative to the config dir (the key used in the ledger)."""
    if not name or "/" in name or name.startswith("."):
        raise ScopeError(f"invalid scope name {name!r}")
    return f"{SCOPES_DIR}/{name}.yaml"


def parse_scope(name: str, data: Mapping[str, Any]) -> Scope:
    try:
        scope = Scope.model_validate(data)
    except ValueError as exc:
        raise ScopeError(f"{scope_file(name)}: {exc}") from exc
    if scope.scope != name:
        raise ScopeError(f"{scope_file(name)} declares scope {scope.scope!r}, not {name!r}")
    return scope


def load_scope(config_dir: Path, name: str) -> Scope:
    path = config_dir / scope_file(name)
    if not path.is_file():
        raise ScopeError(f"{path} not found")
    return parse_scope(name, yaml.safe_load(path.read_text()) or {})


def available_scopes(config_dir: Path) -> list[str]:
    return sorted(p.stem for p in (config_dir / SCOPES_DIR).glob("*.yaml"))


def list_mismatch(what: str, listed: Sequence[str], derived: Sequence[str]) -> list[str]:
    """Problems if the committed list differs from the re-derived one. Pure."""
    extra, missing = sorted(set(listed) - set(derived)), sorted(set(derived) - set(listed))
    out = []
    if extra:
        out.append(f"{what}: listed but not re-derived: {extra}")
    if missing:
        out.append(f"{what}: re-derived but not listed: {missing}")
    return out


def totalseg_problems(scope: Scope, test_ids: Sequence[str]) -> list[str]:
    """Every listed TotalSegmentator case must be in the test split (rule 2). Pure."""
    bad = sorted(set(scope.totalseg.case_ids) - set(test_ids))
    return [f"totalseg.case_ids not in the test split: {bad}"] if bad else []


# --------------------------------------------------------------------------- ledger views


def declared_scope(entries: Sequence[Mapping[str, Any]], run_id: str) -> dict[str, Any] | None:
    """The scope recorded in the run's latest thresholds_declared, or None (unscoped run)."""
    for e in reversed(entries):
        if e.get("run_id") == run_id and e["event"] == "thresholds_declared":
            scope = e["payload"].get("scope")
            return dict(scope) if scope else None
    return None


def scope_runs(entries: Sequence[Mapping[str, Any]], scope_name: str) -> list[dict[str, Any]]:
    """One row per run declared under `scope_name`: run id, declared seq, model, status."""
    out: dict[str, dict[str, Any]] = {}
    for e in entries:
        run = e.get("run_id")
        if e["event"] == "thresholds_declared":
            sc = e["payload"].get("scope") or {}
            if sc.get("name") == scope_name:
                out[run] = {"run_id": run, "declared_seq": e["seq"], "status": "declared"}
        elif run in out:
            row = out[run]
            if e["event"] == "run_started":
                row["model"] = (e.get("model") or {}).get("name")
                row["status"] = "started"
            elif e["event"] == "run_completed":
                row["status"] = "completed"
            elif e["event"] == "gate_evaluated":
                row["verdict"] = e["payload"].get("verdict")
    return list(out.values())


def scope_status_line(name: str, runs: Sequence[Mapping[str, Any]]) -> str:
    """Report/CLI text for another scope's state. Pure."""
    done = [r for r in runs if r.get("status") == "completed"]
    if not done:
        declared = [r for r in runs if r.get("status") in ("declared", "started")]
        if declared:
            seqs = ", ".join(f"{r['run_id']} (seq {r['declared_seq']})" for r in declared)
            return f"{name}: declared separately ({seqs}), not yet run"
        return f"{name}: declared separately, not yet run"
    parts = [f"{r['run_id']}: {r.get('verdict', 'gate not evaluated')}" for r in done]
    return f"{name}: " + "; ".join(parts)
