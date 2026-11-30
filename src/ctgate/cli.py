"""ctgate command-line interface (architecture §9). Research use only."""

from __future__ import annotations

import errno
import importlib.util
import json
import sys
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Annotated, Any, TypeVar

import pandas as pd
import typer
import yaml
from pydantic import BaseModel, ValidationError

from ctgate.config import load_paths, resolve_data_path
from ctgate.data.ingest import HeaderTolerance, header_tolerance, load_image, read_sitk
from ctgate.data.manifest import BuildResult
from ctgate.gate.requirements import declaration_problems
from ctgate.gate.scope import Scope, ScopeError, declared_scope, load_scope, scope_file
from ctgate.hashing import sha256_bytes, sha256_file
from ctgate.ledger import ledger as ledger_mod
from ctgate.models.base import AdapterSetupError, SegmentationAdapter, ledger_model
from ctgate.qc.flags import PhaseEstimator, QCConfig
from ctgate.qc.routing import (
    REJECTED_FLAG,
    CaseQC,
    q5_results,
    qc_table,
    rejected_case,
    route_counts,
    run_qc,
    with_q5,
)
from ctgate.readout.bodycomp import ReadoutConfig
from ctgate.readout.sarcopenia import CutoffsConfig
from ctgate.readout.table import (
    case_readout,
    readout_row,
    readout_table,
    torso_restriction_plan,
)

app = typer.Typer(no_args_is_help=True, help="CT segmentation release gate (research use only).")
gate_app = typer.Typer(no_args_is_help=True, help="Declare and check release requirements.")
ledger_app = typer.Typer(no_args_is_help=True, help="Sign-off ledger.")
manifest_app = typer.Typer(no_args_is_help=True, help="Build and lock data manifests.")
app.add_typer(gate_app, name="gate")
app.add_typer(ledger_app, name="ledger")
app.add_typer(manifest_app, name="manifest")

LedgerOpt = Annotated[Path, typer.Option("--ledger", help="Ledger JSONL path.")]
ConfigOpt = Annotated[Path, typer.Option("--config-dir")]
RunsOpt = Annotated[Path, typer.Option("--runs-dir")]
ScopeOpt = Annotated[
    str | None,
    typer.Option("--scope", help="Declaration scope: config/scopes/<name>.yaml (e.g. primary)."),
]
DEFAULT_LEDGER = Path("ledger/ledger.jsonl")
M = TypeVar("M", bound=BaseModel)

# Every config file that changes a result is hashed into `thresholds_declared` (rule 1).
# label_map.yaml is included: its SAROS integers decide what R1-R4 compare (audit 2026-11-29).
DECLARED_FILES: tuple[str, ...] = (
    "thresholds.yaml",
    "qc.yaml",
    "readout.yaml",
    "cutoffs.yaml",
    "label_map.yaml",
)
RECORDED_PACKAGES: tuple[str, ...] = (
    "ctgate",
    "numpy",
    "nibabel",
    "SimpleITK",
    "scipy",
    "scikit-image",
    "pandas",
    "pyarrow",
    "pydantic",
    "totalsegmentator",
    "torch",
    "nnunetv2",
)


# Exit codes of `ctgate predict` beyond 0 / 1 / 2 (run_full_evaluation.py relies on them).
EXIT_PREDICTIONS_FAILED = 4  # run_completed logged, but some cases have status prediction_failed
EXIT_ENVIRONMENT = 5  # stopped before run_completed: the machine ran out of a resource; resumable
# OS errors that say the machine, not the case, is broken: every later case would fail too
# (2026-11-30: EMFILE from case 73 of 128 on). predict stops instead of recording them per case.
ENVIRONMENT_ERRNOS: frozenset[int] = frozenset(
    {errno.EMFILE, errno.ENFILE, errno.ENOSPC, errno.ENOMEM}
)


def open_file_limit() -> int:
    """This process's soft limit on open file descriptors (RLIMIT_NOFILE)."""
    import resource

    return int(resource.getrlimit(resource.RLIMIT_NOFILE)[0])


def environment_error(exc: BaseException) -> BaseException | None:
    """The resource-exhaustion error in `exc` or its cause/context chain, else None. Pure."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, MemoryError) or (
            isinstance(cur, OSError) and cur.errno in ENVIRONMENT_ERRNOS
        ):
            return cur
        cur = cur.__cause__ or cur.__context__
    return None


def _fail(msg: str, code: int = 1) -> typer.Exit:
    typer.echo(f"Refusing: {msg}", err=True)
    return typer.Exit(code=code)


def package_versions() -> dict[str, str | None]:
    """Installed versions of the packages that affect results (rule 8)."""
    out: dict[str, str | None] = {"python": sys.version.split()[0]}
    for name in RECORDED_PACKAGES:
        try:
            out[name] = pkg_version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


# --------------------------------------------------------------------------- gate / ledger


@gate_app.command("declare")
def gate_declare(
    run_id: Annotated[str, typer.Option("--run-id", help="Run this declaration is for.")],
    actor: Annotated[str, typer.Option("--actor", help="Named person declaring.")],
    scope: ScopeOpt = None,
    config_dir: ConfigOpt = Path("config"),
    ledger: LedgerOpt = DEFAULT_LEDGER,
) -> None:
    """Hash the declared config files (and the scope file) and log `thresholds_declared`."""
    raw = {name: (config_dir / name).read_bytes() for name in DECLARED_FILES}
    problems = declaration_problems({n: yaml.safe_load(b) for n, b in raw.items()})
    scope_payload = None
    if scope is not None:
        try:
            sc = load_scope(config_dir, scope)
        except ScopeError as exc:
            problems.append(str(exc))
        else:
            raw[scope_file(scope)] = (config_dir / scope_file(scope)).read_bytes()
            scope_payload = _scope_payload(sc, sha256_bytes(raw[scope_file(scope)]))
    if problems:
        typer.echo("Refusing to declare:", err=True)
        for p in problems:
            typer.echo(f"  - {p}", err=True)
        raise typer.Exit(code=2)

    hashes = {name: sha256_bytes(b) for name, b in raw.items()}
    payload: dict[str, Any] = {"files": hashes}
    if scope_payload is not None:
        payload["scope"] = scope_payload
    try:
        entry = ledger_mod.append(
            ledger,
            event=ledger_mod.Event.THRESHOLDS_DECLARED,
            actor=actor,
            run_id=run_id,
            thresholds_sha256=hashes["thresholds.yaml"],
            payload=payload,
        )
    except ledger_mod.LedgerError as exc:
        typer.echo(f"Refusing to declare: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"thresholds_declared  run={run_id}  seq={entry['seq']}  scope={scope or '-'}")
    for name, h in hashes.items():
        typer.echo(f"  {name:<22}{h}")
    if scope_payload is not None:
        typer.echo(f"  models {scope_payload['models']}  device {scope_payload['device']}")


def _scope_payload(sc: Scope, sha: str) -> dict[str, Any]:
    """What the ledger records about a scope (thresholds_declared, manifest_locked, ...)."""
    return {
        "name": sc.scope,
        "file": scope_file(sc.scope),
        "sha256": sha,
        "models": list(sc.models),
        "device": dict(sc.device),
        "device_evidence": sc.device_evidence,
        "reuses_predictions": dict(sc.reuses_predictions),
        "n_saros": len(sc.saros.case_ids) if sc.saros else 0,
        "n_totalseg": len(sc.totalseg.case_ids),
        "qc_l3_window": sc.qc_l3_window.model_dump() if sc.qc_l3_window else None,
    }


@ledger_app.command("verify")
def ledger_verify(ledger: LedgerOpt = DEFAULT_LEDGER) -> None:
    """Recompute the hash chain and check ordering rules. Exit 1 on any violation."""
    try:
        result = ledger_mod.verify(ledger)
    except FileNotFoundError as exc:
        typer.echo(f"FAIL: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if result.ok:
        typer.echo(f"OK: {result.n_entries} entries, head {result.head_hash}")
        return
    typer.echo(
        f"FAIL: {len(result.violations)} violation(s) in {result.n_entries} entries", err=True
    )
    for v in result.violations:
        typer.echo(f"  {v}", err=True)
    raise typer.Exit(code=1)


# --------------------------------------------------------------------------- manifest


@manifest_app.command("build")
def manifest_build(
    run: Annotated[str, typer.Option("--run", help="Run the manifest is locked for.")],
    dataset: Annotated[
        list[str] | None,
        typer.Option("--dataset", help="saros and/or totalseg (not with --scope)"),
    ] = None,
    scope: ScopeOpt = None,
    actor: Annotated[str, typer.Option("--actor")] = "ctgate",
    max_cases: Annotated[int | None, typer.Option("--max-cases")] = None,
    saros_cases: Annotated[int, typer.Option("--saros-cases")] = 40,
    seed: Annotated[int, typer.Option("--seed")] = 20261129,
    out: Annotated[Path | None, typer.Option("--out")] = None,
    config_dir: ConfigOpt = Path("config"),
    ledger: LedgerOpt = DEFAULT_LEDGER,
) -> None:
    """Build, licence-check and hash the manifest, then log `manifest_locked`.

    With --scope, the case lists come from config/scopes/<scope>.yaml; both are re-derived
    (SAROS from the scope's seed, TotalSegmentator from meta.csv) and must match."""
    import csv as _csv

    from ctgate.data import manifest as mf
    from ctgate.gate.scope import totalseg_problems

    sc = None
    if scope is not None:
        if dataset or max_cases is not None:
            raise _fail("--scope fixes the datasets and cases; drop --dataset/--max-cases", 2)
        try:
            sc = load_scope(config_dir, scope)
        except ScopeError as exc:
            raise _fail(str(exc), code=2) from exc
        dataset = sc.datasets
    if not dataset:
        raise _fail("give --dataset or --scope", code=2)
    unknown = sorted(set(dataset) - {"saros", "totalseg"})
    if unknown:
        raise _fail(f"unknown dataset(s) {unknown}", code=2)
    paths = load_paths(config_dir)
    ds = paths["datasets"]
    rows, rejected = [], []
    # Selected cases rejected afterwards (no usable CT): they stay in every denominator as
    # QC exclusions with their reason (rule 4), unlike cases that were never selected.
    after_selection: list[dict[str, str]] = []
    try:
        if "totalseg" in dataset:
            meta = mf.read_totalseg_meta(resolve_data_path(paths, ds["totalseg"]["meta_csv"]))
            if sc is not None:
                test_ids = [m["image_id"] for m in meta if m["split"] == "test"]
                problems = totalseg_problems(sc, test_ids)
                if problems:
                    raise mf.LeakageError("; ".join(problems))
            res = mf.build_totalseg_manifest(
                ds["totalseg"]["root"],
                meta,
                resolve=lambda rel: resolve_data_path(paths, rel),
                max_cases=max_cases,
                case_ids=sc.totalseg.case_ids if sc is not None else None,
            )
            rows += res.rows
            rejected += [{"dataset": "totalseg", **r} for r in res.rejected]
        if "saros" in dataset:
            info_path = resolve_data_path(paths, ds["saros"]["info_csv"])
            with info_path.open(newline="") as fh:
                info = list(_csv.DictReader(fh))
            lic = yaml.safe_load((config_dir / "saros_collection_licences.yaml").read_text())
            if sc is not None and sc.saros is not None:
                sel = _scope_saros_selection(sc, info, lic, config_dir)
                seed = sc.saros.selection.seed
            else:
                sel = mf.select_saros_cases(info, lic, max_cases=saros_cases, seed=seed)
            rejected += [{"dataset": "saros", **r} for r in sel.rejected]
            typer.echo(f"SAROS: {len(sel.rows)} selected; rejections: {sel.rejection_summary()}")
            native = ds["saros"].get("native_nifti")
            native_dir = resolve_data_path(paths, native) if native else None
            index = mf.read_native_index(native_dir) if native_dir and native_dir.is_dir() else None
            lm = yaml.safe_load((config_dir / "label_map.yaml").read_text())
            bound = mf.bind_saros_images(
                sel.rows,
                index,
                native_rel=str(native),
                segmentations_rel=ds["saros"]["segmentations"],
                label_file=lm["saros"]["label_file"],
                licences=lic,
                resolve=lambda rel: resolve_data_path(paths, rel),
            )
            missing = [
                r["case_id"]
                for r in bound.rejected
                if r["reason"] == mf.NOT_CONVERTED or "(not downloaded)" in r["reason"]
            ]
            if sc is not None and missing:
                raise mf.ManifestError(
                    f"{len(missing)} case(s) of scope {sc.scope} have no converted CT yet "
                    f"{missing}: finish the download and scripts/convert_saros_dicom.py first "
                    "(a scope's case list is fixed; it is not locked short)"
                )
            rows += bound.rows
            rejected += [{"dataset": "saros", **r} for r in bound.rejected]
            collection = {r["id"]: r["tcia_collection"] for r in sel.rows}
            after_selection += [
                {
                    "dataset": "saros",
                    "case_id": r["case_id"],
                    "source_collection": collection.get(r["case_id"], ""),
                    "reason": r["reason"],
                }
                for r in bound.rejected
            ]
            typer.echo(f"SAROS: {len(bound.rows)} bound; {bound.rejection_summary()}")
    except (mf.ManifestError, ScopeError) as exc:
        raise _fail(str(exc), code=2) from exc

    path = out or Path("manifests") / f"{'+'.join(sorted(dataset))}.csv"
    tmp = path.with_suffix(".csv.new")
    mf.write_manifest(rows, tmp)
    new_sha = sha256_file(tmp)
    entries = ledger_mod.read_entries(ledger) if ledger.exists() else []
    locked_elsewhere = [
        e["run_id"]
        for e in entries
        if e["event"] == ledger_mod.Event.MANIFEST_LOCKED
        and e["payload"].get("manifest_path") == str(path)
        and e["data_manifest_sha256"] != new_sha
    ]
    if path.exists() and locked_elsewhere:
        tmp.unlink()
        raise _fail(
            f"{path} is locked by run(s) {sorted(set(locked_elsewhere))} with different "
            "content; overwriting it would BLOCK them. Use --out for a new file."
        )
    tmp.replace(path)

    counts: dict[str, int] = {}
    for r in rejected:
        counts[f"{r['dataset']}: {r['reason']}"] = (
            counts.get(f"{r['dataset']}: {r['reason']}", 0) + 1
        )
    try:
        entry = ledger_mod.append(
            ledger,
            event=ledger_mod.Event.MANIFEST_LOCKED,
            actor=actor,
            run_id=run,
            data_manifest_sha256=new_sha,
            payload={
                "dataset": "+".join(sorted(dataset)),
                "manifest_path": str(path),
                "n_rows": len(rows),
                "max_cases": max_cases,
                "seed": seed,
                "rejections": counts,
                "excluded_after_selection": after_selection,
                **(
                    {"scope": _scope_payload(sc, sha256_file(config_dir / scope_file(sc.scope)))}
                    if sc is not None
                    else {}
                ),
            },
        )
    except ledger_mod.LedgerError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(
        f"manifest_locked  run={run}  seq={entry['seq']}  rows={len(rows)}  "
        f"scope={scope or '-'}  {path}"
    )
    typer.echo(f"  sha256 {new_sha}")
    for reason, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        typer.echo(f"  rejected {n:>5}  {reason}")
    for r in after_selection:
        typer.echo(
            f"  selected but rejected (counted as excluded): {r['dataset']}/{r['case_id']} "
            f"{r['source_collection']}: {r['reason']}"
        )


def _scope_saros_selection(
    sc: Scope, info: list[dict[str, str]], licences: dict[str, Any], config_dir: Path
) -> BuildResult:
    """Re-derive the scope's SAROS selection from its seed; refuse if the list differs."""
    from ctgate.data import manifest as mf
    from ctgate.gate.scope import list_mismatch

    assert sc.saros is not None
    s = sc.saros.selection
    among = None
    if s.from_scope:
        parent = load_scope(config_dir, s.from_scope)
        among = set(parent.saros.case_ids) if parent.saros else set()
    sel = mf.select_saros_stratified(
        info, licences, per_collection=s.per_collection, seed=s.seed, region=s.region, among=among
    )
    problems = list_mismatch(
        f"{scope_file(sc.scope)} saros.case_ids", sc.saros.case_ids, [r["id"] for r in sel.rows]
    )
    if problems:
        raise mf.ManifestError(
            "the committed case list is not the seeded selection: " + "; ".join(problems)
        )
    return sel


# --------------------------------------------------------------------------- preflight


def _run_preflight(
    run: str, ledger: Path, config_dir: Path
) -> tuple[list[ledger_mod.LedgerEntry], Mapping[str, Any], Mapping[str, Any], Path]:
    """Rule 1: ledger verifies; declared config files unchanged; locked manifest unchanged.

    Returns (entries, thresholds_declared entry, manifest_locked entry, manifest path).
    """
    if not ledger.exists():
        raise _fail(f"ledger not found: {ledger}")
    entries, result = ledger_mod.verify_lines(ledger_mod.read_lines(ledger))
    if result.blocks_run(run):
        raise _fail("ledger does not verify for this run (run `ctgate ledger verify`)")
    declared = ledger_mod.latest_event(entries, run, ledger_mod.Event.THRESHOLDS_DECLARED)
    if declared is None:
        raise _fail(f"no thresholds_declared for run {run} (run `ctgate gate declare` first)")
    for name, declared_sha in declared["payload"].get("files", {}).items():
        current = config_dir / name
        if not current.is_file() or sha256_file(current) != declared_sha:
            raise _fail(f"config/{name} differs from the version declared for this run")
    locked = ledger_mod.latest_event(entries, run, ledger_mod.Event.MANIFEST_LOCKED)
    if locked is None:
        raise _fail(f"no manifest_locked for run {run} (run `ctgate manifest build` first)")
    manifest = Path(str(locked["payload"].get("manifest_path", "")))
    if not manifest.is_file():
        raise _fail(f"locked manifest not found: {manifest}")
    if sha256_file(manifest) != locked["data_manifest_sha256"]:
        raise _fail(f"manifest {manifest} changed since manifest_locked")
    return entries, declared, locked, manifest


def _excluded_after_selection(locked: Mapping[str, Any]) -> list[dict[str, str]]:
    """Selected cases with no usable CT, from manifest_locked (see manifest build)."""
    return sorted(
        (dict(r) for r in locked["payload"].get("excluded_after_selection", [])),
        key=lambda r: (r["dataset"], r["case_id"]),
    )


def _read_manifest(path: Path) -> list[dict[str, str]]:
    rows = pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    return sorted(rows, key=lambda r: (r["dataset"], r["case_id"]))


def _load_yaml_model(path: Path, model: type[M]) -> M:
    try:
        return model.model_validate(yaml.safe_load(path.read_text()))
    except ValidationError as exc:
        raise _fail(f"{path} is incomplete or invalid:\n{exc}", code=2) from exc


# --------------------------------------------------------------------------- qc


def _phase_estimator(
    config_dir: Path, scope: Mapping[str, Any] | None
) -> tuple[PhaseEstimator | None, str, dict[str, Any]]:
    """Q5 fallback after metadata: TotalSegmentator's totalseg_get_phase, offline, on the
    scope's TotalSegmentator device (else models.yaml). Returns (estimator or None, why not,
    what to record in qc_completed). Rule 5: TotalSegmentator is imported only in its adapter.
    """
    if importlib.util.find_spec("totalsegmentator") is None:
        reason = "TotalSegmentator not installed"
        return None, reason, {"available": False, "reason": reason}
    from ctgate.models.totalseg import TotalSegPhaseEstimator

    cfg = yaml.safe_load((config_dir / "models.yaml").read_text())["totalseg"]
    device = str(((scope or {}).get("device") or {}).get("totalseg") or cfg["device"])
    est = TotalSegPhaseEstimator(Path(str(load_paths(config_dir)["totalseg_home"])), device)
    try:
        info = est.version_info()
    except AdapterSetupError as exc:
        reason = f"not assessed: {exc}"
        return None, reason, {"available": False, "reason": reason}
    return est, "", {"available": True, **info}


def _phase_summary(cases: list[CaseQC]) -> dict[str, Any]:
    """Counts of Q5 phases and their source, for qc_completed."""
    phases: dict[str, int] = {}
    sources: dict[str, int] = {}
    for c in cases:
        for f in c.flags:
            if f.flag == "Q5_contrast_phase":
                phases[str(f.value)] = phases.get(str(f.value), 0) + 1
                src = str(f.evidence.get("source"))
                sources[src] = sources.get(src, 0) + 1
    return {"phases": dict(sorted(phases.items())), "sources": dict(sorted(sources.items()))}


def _write_tolerance_log(tol: HeaderTolerance, run_dir: Path, stage: str) -> int:
    """Write runs/<run>/header_tolerance_<stage>.csv and warn; returns how many images."""
    if not tol.accepted:
        return 0
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / f"header_tolerance_{stage}.csv"
    pd.DataFrame(tol.accepted).to_csv(out, index=False)
    for a in tol.accepted:
        typer.echo(
            f"WARNING header tolerance: {a['path']} read with direction deviation "
            f"{float(a['direction_deviation']):.2e} ({a['how']})",
            err=True,
        )
    typer.echo(f"  {len(tol.accepted)} image(s) read under the declared header tolerance: {out}")
    return len(tol.accepted)


@app.command("qc")
def qc(
    run: Annotated[str, typer.Option("--run", help="Run ID (must be declared and locked).")],
    l3_from: Annotated[
        str | None,
        typer.Option(
            "--l3-from-run",
            help="Re-run QC on the TotalSegmentator L3 vertebral-body range of this finished "
            "totalseg run (same window for every model; routing for metrics uses it).",
        ),
    ] = None,
    actor: Annotated[str, typer.Option("--actor")] = "ctgate",
    config_dir: ConfigOpt = Path("config"),
    ledger: LedgerOpt = DEFAULT_LEDGER,
    runs_dir: RunsOpt = Path("runs"),
) -> None:
    """Run input QC Q1-Q5 and log `qc_completed`: first on the provisional window, then
    (--l3-from-run) on the TotalSegmentator L3 window. Both results are kept."""
    cfg = _load_yaml_model(config_dir / "qc.yaml", QCConfig)
    entries, declared, locked, manifest = _run_preflight(run, ledger, config_dir)
    if l3_from is not None:
        _qc_l3_window(run, l3_from, entries, declared, locked, manifest, cfg, actor,
                      config_dir, ledger, runs_dir)  # fmt: skip
        return
    paths = load_paths(config_dir)
    estimator, reason, estimator_info = _phase_estimator(
        config_dir, declared["payload"].get("scope")
    )
    if estimator is None:
        typer.echo(f"WARNING Q5 contrast phase: estimator unavailable ({reason})", err=True)
    else:
        typer.echo(
            f"Q5 contrast phase: metadata, else totalseg_get_phase on {estimator_info['device']} "
            f"(task {estimator_info['task_id']} weights {estimator_info['weights_sha256'][:12]}…)"
        )
    run_dir = runs_dir / run
    with header_tolerance(cfg.ingest.max_direction_deviation) as tol:
        cases = run_qc(
            _read_manifest(manifest),
            cfg,
            resolve_image=lambda rel: resolve_data_path(paths, rel),
            load=load_image,
            thumbs_dir=run_dir / "qc_thumbs",
            phase_estimator=estimator,
            estimator_unavailable_reason=reason,
        )
    cases += [
        rejected_case(r["dataset"], r["case_id"], r["reason"])
        for r in _excluded_after_selection(locked)
    ]
    n_tol = _write_tolerance_log(tol, run_dir, "qc")
    out = run_dir / "qc.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    qc_table(run, cases).to_parquet(out, index=False)
    counts = route_counts(cases)
    entry = ledger_mod.append(
        ledger,
        event=ledger_mod.Event.QC_COMPLETED,
        actor=actor,
        run_id=run,
        payload={
            "l3_source": "provisional",
            "qc_parquet": str(out),
            "qc_parquet_sha256": sha256_file(out),
            "qc_yaml_sha256": sha256_file(config_dir / "qc.yaml"),
            "n_cases": len(cases),
            "routes": counts,
            "header_tolerance_accepted": n_tol,
            "phase_estimator": estimator_info,
            "contrast_phase": _phase_summary(cases),
        },
    )
    typer.echo(f"qc_completed  run={run}  seq={entry['seq']}  cases={len(cases)}  {counts}")
    typer.echo(f"  contrast phase (model estimate unless from metadata): {_phase_summary(cases)}")
    typer.echo(f"  {out}")


L3_WINDOW_BASIS = (
    "vertebral-body range (readout l3_z_lo..l3_z_hi) of TotalSegmentator's 'total' L3 output"
)


def _l3_window_source(
    entries: list[ledger_mod.LedgerEntry],
    run: str,
    source_run: str,
    rows: list[dict[str, str]],
    declared: Mapping[str, Any],
) -> tuple[dict[str, Any], Path, list[str]]:
    """Check `source_run` can supply the QC L3 window for `run`. Returns (ledger record,
    verified readout path, problems)."""
    problems: list[str] = []
    record: dict[str, Any] = {"from_run": source_run, "basis": L3_WINDOW_BASIS}
    started = ledger_mod.latest_event(entries, source_run, ledger_mod.Event.RUN_STARTED)
    done = ledger_mod.latest_event(entries, source_run, ledger_mod.Event.RUN_COMPLETED)
    if started is None or done is None:
        return record, Path(), [f"{source_run} has no run_completed"]
    choice = started["payload"].get("model_choice")
    src_scope = declared_scope(entries, source_run) or {}
    want = (declared["payload"].get("scope") or {}).get("qc_l3_window")
    if want is not None:
        if (src_scope.get("name"), choice) != (want["scope"], want["model"]):
            problems.append(
                f"the scope takes its L3 window from a {want['model']} run of scope "
                f"{want['scope']}; {source_run} is {choice} in scope {src_scope.get('name')}"
            )
    elif choice != "totalseg":
        problems.append(f"{source_run} is not a totalseg run")
    readout = Path(str(done["payload"]["readout_parquet"]))
    if not readout.is_file() or sha256_file(readout) != done["payload"]["readout_sha256"]:
        problems.append(f"{readout} is missing or changed since run_completed")
    locked = ledger_mod.latest_event(entries, source_run, ledger_mod.Event.MANIFEST_LOCKED)
    src_manifest = Path(str((locked or {}).get("payload", {}).get("manifest_path", "")))
    if (
        locked is None
        or not src_manifest.is_file()
        or sha256_file(src_manifest) != locked["data_manifest_sha256"]
    ):
        problems.append(f"{source_run}'s locked manifest is missing or changed")
    else:
        src_sha = {
            (r["dataset"], r["case_id"]): r.get("sha256") for r in _read_manifest(src_manifest)
        }
        bad = [
            f"{r['dataset']}/{r['case_id']}"
            for r in rows
            if src_sha.get((r["dataset"], r["case_id"])) != r.get("sha256")
        ]
        if bad:
            problems.append(f"{source_run} did not run on the same image for {bad}")
    record |= {
        "model_choice": choice,
        "model": started["model"],
        "scope": src_scope.get("name"),
        "run_completed_seq": done["seq"],
        "readout_sha256": done["payload"].get("readout_sha256"),
    }
    return record, readout, problems


def _qc_l3_window(
    run: str,
    source_run: str,
    entries: list[ledger_mod.LedgerEntry],
    declared: Mapping[str, Any],
    locked: Mapping[str, Any],
    manifest: Path,
    cfg: QCConfig,
    actor: str,
    config_dir: Path,
    ledger: Path,
    runs_dir: Path,
) -> None:
    """QC on the TotalSegmentator L3 window; keeps the provisional rows (qc.yaml)."""
    prov_entry = next(
        (
            e
            for e in reversed(entries)
            if e.get("run_id") == run
            and e["event"] == ledger_mod.Event.QC_COMPLETED
            and e["payload"].get("l3_source") == "provisional"
        ),
        None,
    )
    if prov_entry is None:
        raise _fail(f"no provisional qc_completed for run {run} (run `ctgate qc --run {run}`)")
    if any(
        e.get("run_id") == run
        and e["event"] == ledger_mod.Event.QC_COMPLETED
        and e["payload"].get("l3_source") == "model"
        for e in entries
    ):
        raise _fail(f"run {run} already has its L3-window qc_completed")
    prov_path = Path(str(prov_entry["payload"]["qc_parquet"]))
    if (
        not prov_path.is_file()
        or sha256_file(prov_path) != prov_entry["payload"]["qc_parquet_sha256"]
    ):
        raise _fail(f"{prov_path} is missing or changed since qc_completed")
    rows = _read_manifest(manifest)
    record, readout_path, problems = _l3_window_source(entries, run, source_run, rows, declared)
    if problems:
        raise _fail("; ".join(problems), code=2)
    readout = pd.read_parquet(readout_path).set_index(["dataset", "case_id"])
    windows: dict[tuple[str, str], tuple[int, int]] = {}
    for r in rows:
        key = (r["dataset"], r["case_id"])
        if key in readout.index:
            lo, hi = readout.loc[key, "l3_z_lo"], readout.loc[key, "l3_z_hi"]
            if not (pd.isna(lo) or pd.isna(hi)):
                windows[key] = (int(lo), int(hi))
    no_window = sorted(
        f"{d}/{c}" for d, c in {(r["dataset"], r["case_id"]) for r in rows} - set(windows)
    )
    paths = load_paths(config_dir)
    run_dir = runs_dir / run
    prov_df = pd.read_parquet(prov_path)
    with header_tolerance(cfg.ingest.max_direction_deviation) as tol:
        cases = run_qc(
            rows,
            cfg,
            resolve_image=lambda rel: resolve_data_path(paths, rel),
            load=load_image,
            thumbs_dir=run_dir / "qc_thumbs",
            phase_estimator=None,
            estimator_unavailable_reason="taken from the provisional QC",
            l3_windows=windows,
        )
    # Phase does not depend on the window: reuse the provisional Q5 (no second estimator run).
    prov_q5 = q5_results(prov_df)
    note = f"provisional qc_completed seq {prov_entry['seq']}"
    cases = [with_q5(c, prov_q5.get((c.dataset, c.case_id)), note) for c in cases]
    n_tol = _write_tolerance_log(tol, run_dir, "qc_l3window")
    both = pd.concat([prov_df, qc_table(run, cases)], ignore_index=True)
    out = run_dir / "qc_l3window.parquet"
    both.to_parquet(out, index=False)
    lookup = _qc_lookup(both, prefer="model")
    counts = {k: 0 for k in ("retain", "review", "exclude")}
    for v in lookup.values():
        counts[v["route"]] += 1
    record["window_from_model_l3"] = len(windows)
    entry = ledger_mod.append(
        ledger,
        event=ledger_mod.Event.QC_COMPLETED,
        actor=actor,
        run_id=run,
        payload={
            "l3_source": "model",
            "l3_window": record,
            "qc_parquet": str(out),
            "qc_parquet_sha256": sha256_file(out),
            "provisional_qc_parquet_sha256": prov_entry["payload"]["qc_parquet_sha256"],
            "qc_yaml_sha256": sha256_file(config_dir / "qc.yaml"),
            "n_cases": len(lookup),
            "routes": counts,
            "routes_provisional": prov_entry["payload"].get("routes"),
            "no_l3_window_routed_on_provisional": no_window,
            "header_tolerance_accepted": n_tol,
        },
    )
    typer.echo(
        f"qc_completed (L3 window from {source_run})  run={run}  seq={entry['seq']}  "
        f"cases={len(lookup)}  {counts}  (provisional: {prov_entry['payload'].get('routes')})"
    )
    if no_window:
        typer.echo(f"  no TotalSegmentator L3, routed on the provisional window: {no_window}")
    typer.echo(f"  {out}")


# --------------------------------------------------------------------------- predict


def _make_totalseg(config_dir: Path) -> SegmentationAdapter:
    from ctgate.models.totalseg import TotalSegmentatorAdapter

    cfg = yaml.safe_load((config_dir / "models.yaml").read_text())["totalseg"]
    home = Path(str(load_paths(config_dir)["totalseg_home"]))
    seeds = {str(k): float(v) for k, v in (cfg.get("seed_seconds_per_megavoxel") or {}).items()}
    return TotalSegmentatorAdapter(home, cfg["device"], cfg["total_roi_subset"], seeds)


def _make_degraded(config_dir: Path) -> SegmentationAdapter:
    from ctgate.models.degraded import DegradedAdapter

    cfg = yaml.safe_load((config_dir / "models.yaml").read_text())["degraded"]
    return DegradedAdapter(ADAPTER_FACTORIES["totalseg"](config_dir), int(cfg["erosion_voxels"]))


def _make_comp2comp(config_dir: Path) -> SegmentationAdapter:
    from ctgate.models.comp2comp import Comp2CompAdapter

    cfg = yaml.safe_load((config_dir / "models.yaml").read_text())["comp2comp"]
    weights = yaml.safe_load((config_dir / "comp2comp_weights.yaml").read_text())
    max_dev = float(
        yaml.safe_load((config_dir / "qc.yaml").read_text())["ingest"]["max_direction_deviation"]
    )
    env = Path(str(load_paths(config_dir)["comp2comp_env"]))
    return Comp2CompAdapter(
        env,
        weights,
        config_dir.resolve().parent / cfg["runner"],  # repo-relative, like config/
        max_direction_deviation=max_dev,
        timeout_s=int(cfg["timeout_s"]),
        seed_s_per_megavoxel=float(cfg["seed_seconds_per_megavoxel"]),
    )


def _scoped_run_checks(
    scope: Mapping[str, Any], locked: Mapping[str, Any], model: str, config_dir: Path
) -> Scope:
    """A scoped run: manifest locked for the same scope file, model one of the scope's."""
    locked_scope = locked["payload"].get("scope") or {}
    if (locked_scope.get("name"), locked_scope.get("sha256")) != (
        scope["name"],
        scope["sha256"],
    ):
        raise _fail(
            f"the locked manifest was not built for scope {scope['name']} (same scope file); "
            f"run `ctgate manifest build --scope {scope['name']}`"
        )
    sc = load_scope(config_dir, str(scope["name"]))  # file unchanged: checked by preflight
    if model not in sc.models:
        raise _fail(f"model {model} is not in scope {sc.scope} (models: {sc.models})", code=2)
    return sc


def _info_device(info: Mapping[str, Any]) -> str | None:
    """Device recorded in version_info, looking through wrappers (degraded)."""
    while isinstance(info, Mapping):
        if "device" in info:
            return str(info["device"])
        info = info.get("inner")  # type: ignore[assignment]
    return None


def _device_problems(info: Mapping[str, Any], declared: str | None) -> list[str]:
    actual = _info_device(info)
    if declared is not None and actual != declared:
        return [f"model runs on {actual}, scope declares {declared}"]
    return []


def _reuse_source(
    entries: list[ledger_mod.LedgerEntry],
    source_run: str,
    scope: Mapping[str, Any],
    source_model: str,
    locked: Mapping[str, Any],
    case_ids: list[str],
    limit: int | None,
    info: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Checks that `source_run` is a finished run of `source_model` in the same scope, on the
    same locked manifest and cases, with the inner model this run wraps. Returns the
    run_started record and the problems (empty = usable)."""
    problems = []
    src_scope = declared_scope(entries, source_run) or {}
    if (src_scope.get("name"), src_scope.get("sha256")) != (scope["name"], scope["sha256"]):
        problems.append(f"{source_run} was not declared under the same scope file")
    src_locked = ledger_mod.latest_event(entries, source_run, ledger_mod.Event.MANIFEST_LOCKED)
    if src_locked is None or src_locked["data_manifest_sha256"] != locked["data_manifest_sha256"]:
        problems.append(f"{source_run} did not lock the same manifest")
    started = ledger_mod.latest_event(entries, source_run, ledger_mod.Event.RUN_STARTED)
    done = ledger_mod.latest_event(entries, source_run, ledger_mod.Event.RUN_COMPLETED)
    if started is None or done is None:
        problems.append(f"{source_run} has no run_completed: run {source_model} first")
        return {"run": source_run}, problems
    if started["payload"].get("model_choice") != source_model:
        problems.append(f"{source_run} is not a {source_model} run")
    if started["model"] != ledger_model(
        info.get("inner") or {"name": "", "version": "", "weights_sha256": ""}
    ):
        problems.append(f"{source_run} ran a different {source_model} model than the one wrapped")
    if started["payload"].get("case_ids") != case_ids or started["payload"].get("limit") != limit:
        problems.append(f"{source_run} ran a different case list")
    return {
        "run": source_run,
        "run_started_seq": started["seq"],
        "run_completed_seq": done["seq"],
    }, problems


ADAPTER_FACTORIES: dict[str, Callable[[Path], SegmentationAdapter]] = {
    "totalseg": _make_totalseg,
    "degraded": _make_degraded,
    "comp2comp": _make_comp2comp,
}


def _qc_lookup(qc_df: pd.DataFrame, prefer: str = "model") -> dict[tuple[str, str], dict[str, Any]]:
    """Per case: route, did Q2 fire, Q5 phase, and which window decided.

    prefer="model": the L3-window result where it exists, else the provisional one (cases
    with no TotalSegmentator L3). prefer="provisional": always the provisional result (used
    by predict, so every model's readout is restricted the same way)."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for (dataset, case_id), g in qc_df.groupby(["dataset", "case_id"]):
        use_model = prefer == "model" and (g["l3_source"] == "model").any()
        src = "model" if use_model else "provisional"
        g = g[g["l3_source"] == src]
        q2 = g[g["flag"] == "Q2_arms_in_field"]
        q5 = g[g["flag"] == "Q5_contrast_phase"]
        out[(str(dataset), str(case_id))] = {
            "route": str(g["route"].iloc[0]) if len(g) else "exclude",
            "q2_fired": bool((q2["severity"] != "none").any()),
            "phase": q5["value_str"].iloc[0] if len(q5) else None,
            "window": src,
            "has_q2": bool(len(q2)),
        }
    return out


@app.command("predict")
def predict(
    run: Annotated[str, typer.Option("--run", help="Run ID (declared, locked, QC'd).")],
    model: Annotated[
        str, typer.Option("--model", help="totalseg | degraded | comp2comp")
    ] = "totalseg",
    limit: Annotated[
        int | None, typer.Option("--limit", help="Only the first N cases (sorted ids).")
    ] = None,
    reuse_from: Annotated[
        str | None,
        typer.Option(
            "--reuse-predictions-from",
            help="Run whose finished predictions this model reuses (as its scope declares).",
        ),
    ] = None,
    actor: Annotated[str, typer.Option("--actor")] = "ctgate",
    config_dir: ConfigOpt = Path("config"),
    ledger: LedgerOpt = DEFAULT_LEDGER,
    runs_dir: RunsOpt = Path("runs"),
) -> None:
    """Run the model adapter, compute the L3 readout, log run_started / run_completed."""
    if model not in ADAPTER_FACTORIES:
        raise _fail(f"unknown model {model!r}; choose from {sorted(ADAPTER_FACTORIES)}", code=2)
    readout_cfg = _load_yaml_model(config_dir / "readout.yaml", ReadoutConfig)
    cutoffs = _load_yaml_model(config_dir / "cutoffs.yaml", CutoffsConfig)
    qc_cfg = _load_yaml_model(config_dir / "qc.yaml", QCConfig)
    entries, declared, locked, manifest = _run_preflight(run, ledger, config_dir)

    qc_entry = ledger_mod.latest_event(entries, run, ledger_mod.Event.QC_COMPLETED)
    if qc_entry is None:
        raise _fail(f"no qc_completed for run {run} (run `ctgate qc --run {run}` first)")
    qc_path = Path(str(qc_entry["payload"]["qc_parquet"]))
    if not qc_path.is_file() or sha256_file(qc_path) != qc_entry["payload"]["qc_parquet_sha256"]:
        raise _fail(f"{qc_path} is missing or changed since qc_completed")
    qc_info = _qc_lookup(pd.read_parquet(qc_path), prefer="provisional")

    rows = _read_manifest(manifest)
    if limit is not None:
        rows = rows[:limit]
    case_ids = [f"{r['dataset']}/{r['case_id']}" for r in rows]

    scope = declared["payload"].get("scope")
    reuse: dict[str, Any] | None = None
    try:
        if scope is None and reuse_from is not None:
            raise _fail("--reuse-predictions-from needs a run declared with --scope", 2)
        sc = None if scope is None else _scoped_run_checks(scope, locked, model, config_dir)
        adapter = ADAPTER_FACTORIES[model](config_dir)
        if sc is not None:
            source_model = sc.reuses_predictions.get(model)
            device = sc.device.get(model) or sc.device.get(source_model or "")
            if device is not None:
                if getattr(adapter, "with_device", None) is None:
                    raise _fail(f"scope {sc.scope} declares a device, {model} has none", 2)
                adapter = adapter.with_device(device)  # type: ignore[attr-defined]
            if source_model is None and reuse_from is not None:
                raise _fail(f"scope {sc.scope} does not declare that {model} reuses predictions")
            if source_model is not None:
                if reuse_from is None:
                    raise _fail(
                        f"scope {sc.scope} declares that {model} reuses the {source_model} "
                        f"run's predictions (no inference): pass --reuse-predictions-from "
                        f"<that run>",
                        code=2,
                    )
                if getattr(adapter, "reusing", None) is None:
                    raise _fail(f"{model} cannot reuse another run's predictions", 2)
                adapter = adapter.reusing(runs_dir / reuse_from / "predictions")  # type: ignore[attr-defined]
        info = adapter.version_info()
        if scope is not None:
            problems = _device_problems(info, device)
            if source_model is not None:
                reuse, more = _reuse_source(
                    entries, reuse_from or "", scope, source_model, locked, case_ids, limit, info
                )
                problems += more
            if problems:
                raise _fail("; ".join(problems), code=2)
    except (AdapterSetupError, ScopeError) as exc:
        raise _fail(str(exc), code=2) from exc
    if ledger_mod.latest_event(entries, run, ledger_mod.Event.RUN_COMPLETED) is not None:
        raise _fail(f"run {run} already completed (run_completed logged); nothing to resume")
    prior = ledger_mod.latest_event(entries, run, ledger_mod.Event.RUN_STARTED)
    if prior is not None:
        same = (
            prior["model"] == ledger_model(info)
            and prior["payload"].get("case_ids") == case_ids
            and prior["payload"].get("limit") == limit
            and prior["payload"].get("reuses_predictions_of") == reuse
        )
        if not same:
            raise _fail(
                f"run {run} was started (seq {prior['seq']}) with a different model or case "
                "list; use a new run id"
            )
        typer.echo(
            f"resuming run {run} (run_started seq {prior['seq']}; finished cases are "
            "skipped after their outputs are hash-verified)"
        )
    paths = load_paths(config_dir)
    run_dir = runs_dir / run
    estimate = getattr(adapter, "estimate_seconds", None)
    if estimate is not None:
        todo, secs = estimate(
            [
                (
                    resolve_data_path(paths, r["image_path"]),
                    run_dir / "predictions" / f"{r['dataset']}__{r['case_id']}",
                )
                for r in rows
            ]
        )
        when = "unknown (no timing history yet)" if secs is None else f"~{secs / 3600:.1f} h"
        typer.echo(f"{info['name']}: {todo} of {len(rows)} cases to run; estimated {when}")
    if prior is None:
        try:
            ledger_mod.append(
                ledger,
                event=ledger_mod.Event.RUN_STARTED,
                actor=actor,
                run_id=run,
                model=ledger_model(info),
                thresholds_sha256=declared["thresholds_sha256"],
                data_manifest_sha256=locked["data_manifest_sha256"],
                payload={
                    "model_choice": model,
                    "version_info": info,
                    "packages": package_versions(),
                    "limit": limit,
                    "case_ids": case_ids,
                    **({"scope": scope} if scope is not None else {}),
                    **({"reuses_predictions_of": reuse} if reuse is not None else {}),
                },
            )
        except ledger_mod.LedgerError as exc:
            raise _fail(str(exc)) from exc

    with header_tolerance(qc_cfg.ingest.max_direction_deviation) as tol:
        pred_rows, readout_rows = [], []
        for r in rows:
            dataset, case_id = r["dataset"], r["case_id"]
            q = qc_info.get((dataset, case_id), {"q2_fired": False, "phase": None})
            out_dir = run_dir / "predictions" / f"{dataset}__{case_id}"
            try:
                ct_path = resolve_data_path(paths, r["image_path"])
                masks = adapter.predict(ct_path, out_dir)
                ct = load_image(ct_path)
            except Exception as exc:  # recorded, never dropped (rule 4)
                err = f"{type(exc).__name__}: {exc}"
                env_exc = environment_error(exc)
                if env_exc is not None:
                    done = sum(1 for p in pred_rows if p["status"] == "ok")
                    typer.echo(
                        f"ERROR {dataset}/{case_id}: {type(env_exc).__name__}: {env_exc}\n"
                        f"ERROR predict stopped: the machine ran out of a resource, so every "
                        f"later case would fail the same way. run_completed NOT logged; "
                        f"{done} case(s) finished this session and are kept. Fix the cause "
                        f"(open-file limit now {open_file_limit()}), then re-run the same "
                        f"command to resume run {run}.",
                        err=True,
                    )
                    raise typer.Exit(code=EXIT_ENVIRONMENT) from exc
                typer.echo(f"ERROR {dataset}/{case_id}: prediction failed: {err}", err=True)
                pred_rows.append(
                    {
                        "dataset": dataset,
                        "case_id": case_id,
                        "status": "failed",
                        "error": err,
                        "masks_json": None,
                    }
                )
                readout_rows.append(
                    readout_row(
                        run,
                        dataset,
                        case_id,
                        cutoffs,
                        status="prediction_failed",
                        error=err,
                        subject=r,
                        contrast_phase=q["phase"],
                    )
                )
                continue
            pred_rows.append(
                {
                    "dataset": dataset,
                    "case_id": case_id,
                    "status": "ok",
                    "error": None,
                    "masks_json": json.dumps({k: str(v) for k, v in masks.items()}),
                }
            )
            readout_rows.append(
                case_readout(
                    run,
                    dataset,
                    case_id,
                    ct,
                    masks,
                    readout_cfg,
                    cutoffs,
                    restrict_to_torso=q["q2_fired"],
                    body_hu_threshold=qc_cfg.flags.Q1.body_hu_threshold,
                    subject=r,
                    contrast_phase=q["phase"],
                )
            )
            typer.echo(f"  {dataset}/{case_id}: {readout_rows[-1]['status']}")
            if readout_rows[-1]["status"] == "grid_mismatch":
                typer.echo(f"ERROR {dataset}/{case_id}: {readout_rows[-1]['error']}", err=True)

    for r in _excluded_after_selection(locked) if limit is None else []:
        pred_rows.append(
            {
                "dataset": r["dataset"],
                "case_id": r["case_id"],
                "status": "rejected",
                "error": r["reason"],
                "masks_json": None,
            }
        )
        readout_rows.append(
            readout_row(
                run,
                r["dataset"],
                r["case_id"],
                cutoffs,
                status=REJECTED_FLAG,
                error=r["reason"],
                subject=r,
            )
        )
        typer.echo(f"  {r['dataset']}/{r['case_id']}: {REJECTED_FLAG} ({r['reason']})")
    n_tol = _write_tolerance_log(tol, run_dir, "predict")
    pred_path, readout_path = run_dir / "predictions.parquet", run_dir / "readout.parquet"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pred_rows).to_parquet(pred_path, index=False)
    table = readout_table(readout_rows, cutoffs)
    table.to_parquet(readout_path, index=False)
    statuses = table["status"].value_counts().sort_index().to_dict()
    ledger_mod.append(
        ledger,
        event=ledger_mod.Event.RUN_COMPLETED,
        actor=actor,
        run_id=run,
        model=ledger_model(info),
        payload={
            "predictions_parquet": str(pred_path),
            "predictions_sha256": sha256_file(pred_path),
            "readout_parquet": str(readout_path),
            "readout_sha256": sha256_file(readout_path),
            "n_cases": len(rows),
            "readout_status": {str(k): int(v) for k, v in statuses.items()},
            "header_tolerance_accepted": n_tol,
        },
    )
    typer.echo(f"run_completed  run={run}  model={info['name']}  cases={len(rows)}  {statuses}")
    typer.echo(f"  {readout_path}")
    failed = [f"{p['dataset']}/{p['case_id']}" for p in pred_rows if p["status"] == "failed"]
    if failed:
        typer.echo(
            f"ERROR {len(failed)} of {len(rows)} predictions FAILED in run {run}: {failed}. "
            "The gate will not return RELEASABLE for this run (evidence incomplete).",
            err=True,
        )
        raise typer.Exit(code=EXIT_PREDICTIONS_FAILED)
    typer.echo(f"predictions: all {len(rows)} cases succeeded")


# --------------------------------------------------------------------------- evaluate


def _completed_outputs(entries: list[ledger_mod.LedgerEntry], run: str) -> dict[str, Path]:
    """Paths logged in run_completed, checked against their logged hashes."""
    done = ledger_mod.latest_event(entries, run, ledger_mod.Event.RUN_COMPLETED)
    if done is None:
        raise _fail(f"no run_completed for run {run} (run `ctgate predict` first)")
    out = {}
    for key in ("predictions", "readout"):
        path = Path(str(done["payload"][f"{key}_parquet"]))
        if not path.is_file() or sha256_file(path) != done["payload"][f"{key}_sha256"]:
            raise _fail(f"{path} is missing or changed since run_completed")
        out[key] = path
    return out


L3_READOUT = "readout_l3window.parquet"


def _l3_window_readout(
    run: str,
    readout: pd.DataFrame,
    qc_info: Mapping[tuple[str, str], Mapping[str, Any]],
    rows: list[dict[str, str]],
    masks: Mapping[tuple[str, str], Mapping[str, str]],
    config_dir: Path,
    qc_cfg: QCConfig,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """The readout with its torso restriction (Q2) taken from the L3-window QC, the same rule
    for every model; the provisional result only where TotalSegmentator found no L3.

    Post-processing only: recomputed from the run's finished masks and the CT, no inference.
    Cases whose restriction does not change keep their predict-time row unchanged."""
    readout_cfg = _load_yaml_model(config_dir / "readout.yaml", ReadoutConfig)
    cutoffs = _load_yaml_model(config_dir / "cutoffs.yaml", CutoffsConfig)
    wanted = {
        k: (bool(v["q2_fired"]), "l3_window" if v["window"] == "model" else "provisional_fallback")
        for k, v in qc_info.items()
    }
    plan = torso_restriction_plan(readout, wanted)
    paths = load_paths(config_dir)
    by_key = {(r["dataset"], r["case_id"]): r for r in rows}
    out_rows = []
    for rec in readout.to_dict("records"):
        key = (str(rec["dataset"]), str(rec["case_id"]))
        if key in plan:
            r = by_key[key]
            rec = case_readout(
                run,
                key[0],
                key[1],
                load_image(resolve_data_path(paths, r["image_path"])),
                {k: Path(v) for k, v in masks[key].items()},
                readout_cfg,
                cutoffs,
                restrict_to_torso=plan[key],
                body_hu_threshold=qc_cfg.flags.Q1.body_hu_threshold,
                subject=r,
                contrast_phase=rec["contrast_phase"],
            )
        out_rows.append(rec)
    final = readout_table(out_rows, cutoffs)
    keys = list(zip(final["dataset"], final["case_id"], strict=True))
    final["torso_restricted_at_predict"] = readout["torso_restricted"].to_numpy()
    final["torso_restriction_window"] = [wanted.get(k, (False, "no_qc"))[1] for k in keys]
    log = {
        "recomputed": sorted(f"{d}/{c}" for d, c in plan),
        "provisional_fallback": sorted(
            f"{d}/{c}" for (d, c), (_, w) in wanted.items() if w == "provisional_fallback"
        ),
    }
    return final, log


@app.command("evaluate")
def evaluate(
    run: Annotated[str, typer.Option("--run")],
    config_dir: ConfigOpt = Path("config"),
    ledger: LedgerOpt = DEFAULT_LEDGER,
    runs_dir: RunsOpt = Path("runs"),
) -> None:
    """Dice / HD95 / SMA agreement / L3 offset + subgroups + bootstrap CIs -> metrics.parquet."""
    from ctgate.data.harmonise import saros_label_ints
    from ctgate.eval.runner import (
        CIRCULARITY_NOTE,
        INFRASTRUCTURE_STATUSES,
        NO_CENTRE_NOTE,
        add_rejected_cases,
        evaluate_cases,
        summarise,
    )
    from ctgate.gate.requirements import ThresholdsConfig

    thr = _load_yaml_model(config_dir / "thresholds.yaml", ThresholdsConfig)
    readout_cfg = _load_yaml_model(config_dir / "readout.yaml", ReadoutConfig)
    qc_cfg = _load_yaml_model(config_dir / "qc.yaml", QCConfig)
    entries, _, locked, manifest = _run_preflight(run, ledger, config_dir)
    outputs = _completed_outputs(entries, run)
    qc_entry = ledger_mod.latest_event(entries, run, ledger_mod.Event.QC_COMPLETED)
    assert qc_entry is not None  # predict required it
    qc_path = Path(str(qc_entry["payload"]["qc_parquet"]))
    if not qc_path.is_file() or sha256_file(qc_path) != qc_entry["payload"]["qc_parquet_sha256"]:
        raise _fail(f"{qc_path} is missing or changed since qc_completed")
    qc_df = pd.read_parquet(qc_path)
    if qc_entry["payload"].get("l3_source") != "model" and (
        (declared_scope(entries, run) or {}).get("qc_l3_window")
    ):
        raise _fail(
            f"run {run}'s scope routes on the TotalSegmentator L3 window: run "
            f"`ctgate qc --run {run} --l3-from-run <totalseg run>` first"
        )
    qc_info = _qc_lookup(qc_df, prefer="model")
    routes = {k: v["route"] for k, v in qc_info.items()}
    preds = pd.read_parquet(outputs["predictions"])
    masks = {
        (r.dataset, r.case_id): json.loads(r.masks_json)
        for r in preds.itertuples()
        if r.status == "ok"
    }
    prediction_errors = {
        (r.dataset, r.case_id): str(r.error) for r in preds.itertuples() if r.status == "failed"
    }
    readout = pd.read_parquet(outputs["readout"])

    rows = _read_manifest(manifest)
    started = ledger_mod.latest_event(entries, run, ledger_mod.Event.RUN_STARTED)
    assert started is not None
    scored = set(started["payload"].get("case_ids", []))
    rows = [r for r in rows if f"{r['dataset']}/{r['case_id']}" in scored]
    run_dir = runs_dir / run
    if qc_entry["payload"].get("l3_source") == "model":
        with header_tolerance(qc_cfg.ingest.max_direction_deviation) as tol_ro:
            readout, ro_log = _l3_window_readout(
                run, readout, qc_info, rows, masks, config_dir, qc_cfg
            )
        _write_tolerance_log(tol_ro, run_dir, "readout_l3window")
        readout.to_parquet(run_dir / L3_READOUT, index=False)
        typer.echo(
            f"readout torso restriction (Q2) from the L3-window QC: {run_dir / L3_READOUT}; "
            f"recomputed from finished masks (no inference): {ro_log['recomputed'] or 'none'}"
        )
        if ro_log["provisional_fallback"]:
            typer.echo(
                "  no TotalSegmentator L3, torso restriction from the provisional Q2: "
                f"{ro_log['provisional_fallback']}"
            )
    try:
        label_ints, ignore = saros_label_ints(
            yaml.safe_load((config_dir / "label_map.yaml").read_text())
        )
    except ValueError as exc:
        label_ints, ignore = None, None
        if any(r["dataset"] == "saros" for r in rows):
            typer.echo(f"WARNING: {exc}; SAROS cases are reported as not_scored", err=True)

    paths = load_paths(config_dir)
    r4 = next(r for r in thr.requirements if r.id == "R4")
    with header_tolerance(qc_cfg.ingest.max_direction_deviation) as tol:
        slices, cases = evaluate_cases(
            rows,
            routes=routes,
            phases={k: v["phase"] for k, v in qc_info.items()},
            q2_fired={k: v["q2_fired"] for k, v in qc_info.items()},
            readout=readout,
            masks=masks,
            resolve=lambda rel: resolve_data_path(paths, rel),
            read_image=read_sitk,
            label_ints=label_ints,
            ignore_label=ignore,
            readout_cfg=readout_cfg,
            body_hu_threshold=qc_cfg.flags.Q1.body_hu_threshold,
            thickness_edges=r4.slice_thickness_bins_mm or [],
            prediction_errors=prediction_errors,
        )
    if started["payload"].get("limit") is None:
        cases = add_rejected_cases(cases, _excluded_after_selection(locked))
    _write_tolerance_log(tol, runs_dir / run, "evaluate")
    for c in cases[cases["status"] == "grid_mismatch"].itertuples():
        typer.echo(
            f"ERROR grid mismatch, not scored: {c.dataset}/{c.case_id}: {c.reason}", err=True
        )
    metrics = summarise(slices, cases, thr, readout).assign(run_id=run)
    slices.to_parquet(run_dir / "metrics_slices.parquet", index=False)
    cases.to_parquet(run_dir / "metrics_cases.parquet", index=False)
    metrics.to_parquet(run_dir / "metrics.parquet", index=False)
    typer.echo(f"metrics written: {run_dir / 'metrics.parquet'}")
    typer.echo(f"case status: {cases['status'].value_counts().to_dict()}")
    infra = cases[cases["status"].isin(INFRASTRUCTURE_STATUSES)]
    for c in infra.itertuples():
        typer.echo(f"ERROR no evidence: {c.dataset}/{c.case_id}: {c.status}: {c.reason}", err=True)
    if len(infra):
        typer.echo(
            f"ERROR {len(infra)} case(s) have no evidence for infrastructure reasons; every "
            "requirement on their dataset is INSUFFICIENT_EVIDENCE and the run cannot be "
            "RELEASABLE.",
            err=True,
        )
    typer.echo(f"NOTE: {CIRCULARITY_NOTE}")
    typer.echo(f"NOTE: {NO_CENTRE_NOTE}")


# --------------------------------------------------------------------------- gate check


@gate_app.command("check")
def gate_check(
    run: Annotated[str, typer.Option("--run")],
    actor: Annotated[str, typer.Option("--actor")] = "ctgate",
    config_dir: ConfigOpt = Path("config"),
    ledger: LedgerOpt = DEFAULT_LEDGER,
    runs_dir: RunsOpt = Path("runs"),
) -> None:
    """Apply R1-R7 and log `gate_evaluated` (RELEASABLE / NOT_RELEASABLE / BLOCKED)."""
    from dataclasses import asdict

    from ctgate.eval.runner import CIRCULARITY_NOTE
    from ctgate.gate.decide import (
        apply_training_overlap,
        blocking_reasons,
        decide,
        incomplete_reasons,
    )
    from ctgate.gate.requirements import ThresholdsConfig, evaluate_requirements
    from ctgate.models.base import training_overlap

    if not ledger.exists():
        raise _fail(f"ledger not found: {ledger}")
    entries, vres = ledger_mod.verify_lines(ledger_mod.read_lines(ledger))
    locked = ledger_mod.latest_event(entries, run, ledger_mod.Event.MANIFEST_LOCKED)
    manifest = Path(str(locked["payload"].get("manifest_path", ""))) if locked else None
    # Every file any declaration of this run hashed (incl. its scope file), plus the defaults.
    declared_names = {
        name
        for e in entries
        if e.get("run_id") == run and e["event"] == ledger_mod.Event.THRESHOLDS_DECLARED
        for name in e["payload"].get("files", {})
    }
    file_hashes = {
        name: sha256_file(config_dir / name) if (config_dir / name).is_file() else None
        for name in sorted(declared_names | set(DECLARED_FILES))
    }
    scope = declared_scope(entries, run)
    manifest_sha = sha256_file(manifest) if manifest and manifest.is_file() else None
    blocked = blocking_reasons(entries, vres, run, file_hashes, manifest_sha)

    results = []
    metrics_path = runs_dir / run / "metrics.parquet"
    if not blocked:
        if not metrics_path.is_file():
            raise _fail(f"{metrics_path} not found (run `ctgate evaluate --run {run}` first)")
        thr = _load_yaml_model(config_dir / "thresholds.yaml", ThresholdsConfig)
        metrics_df = pd.read_parquet(metrics_path)
        results = evaluate_requirements(metrics_df, thr)
        started = ledger_mod.latest_event(entries, run, ledger_mod.Event.RUN_STARTED)
        overlap = training_overlap((started or {}).get("payload", {}).get("version_info", {}))
        results = apply_training_overlap(results, overlap)
        completed = ledger_mod.latest_event(entries, run, ledger_mod.Event.RUN_COMPLETED)
        incomplete = incomplete_reasons(completed, metrics_df)
        if completed is None:
            incomplete = ["no run_completed for this run", *incomplete]
        decision = decide(results, thr, incomplete=incomplete)
    else:
        decision = decide([], ThresholdsConfig.model_construct(), blocked)

    typer.echo(f"VERDICT: {decision.verdict}")
    typer.echo(f"  scope={scope['name'] if scope else '-'}  run={run}")
    for b in decision.blocked_reasons:
        typer.echo(f"  blocked: {b}")
    for b in decision.incomplete_reasons:
        typer.echo(f"  RUN INCOMPLETE: {b}")
    for r in results:
        gate = "gated" if r.gated else "reported"
        typer.echo(
            f"  {r.id} {r.status:<22} ({gate}) dataset={r.dataset} measured={r.measured} "
            f"ci={r.ci} margin={r.margin} {r.detail}"
        )
    if decision.not_passed:
        typer.echo(f"  not passed: {decision.not_passed}")

    payload = {
        "verdict": str(decision.verdict),
        "failed": decision.failed,
        "not_passed": decision.not_passed,
        "blocked_reasons": decision.blocked_reasons,
        "incomplete_reasons": decision.incomplete_reasons,
        "results": [asdict(r) for r in results],
        "metrics_parquet": str(metrics_path) if results else None,
        "metrics_sha256": sha256_file(metrics_path) if results else None,
        **_final_readout_record(runs_dir / run),
        "circularity_note": CIRCULARITY_NOTE,
        **({"scope": scope} if scope is not None else {}),
    }
    try:
        entry = ledger_mod.append(
            ledger,
            event=ledger_mod.Event.GATE_EVALUATED,
            actor=actor,
            run_id=run,
            payload=json.loads(json.dumps(payload, default=str)),
        )
        typer.echo(f"gate_evaluated logged (seq {entry['seq']})")
    except ledger_mod.LedgerError as exc:
        typer.echo(f"gate_evaluated NOT logged: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if decision.verdict != ledger_mod.Verdict.RELEASABLE:
        raise typer.Exit(code=3)


def _final_readout_record(run_dir: Path) -> dict[str, str]:
    """The L3-window readout the report shows, hashed into gate_evaluated (if it exists)."""
    path = run_dir / L3_READOUT
    if not path.is_file():
        return {}
    return {"readout_l3window_parquet": str(path), "readout_l3window_sha256": sha256_file(path)}


# --------------------------------------------------------------------------- sign-off


ByOpt = Annotated[str, typer.Option("--by", help="Named person signing off.")]


def _signoff(
    event: ledger_mod.Event,
    run: str | None,
    by: str,
    ledger: Path,
    payload: dict[str, Any],
    model: dict[str, str] | None = None,
) -> None:
    if by.strip().lower() in {"", "ctgate", "system", "auto"}:
        raise _fail("sign-off needs a named person (--by)", code=2)
    try:
        entry = ledger_mod.append(
            ledger, event=event, actor=by, run_id=run, model=model, payload=payload
        )
    except ledger_mod.LedgerError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"{event} logged (seq {entry['seq']}) by {by}")


@app.command("approve")
def approve(
    run: Annotated[str, typer.Option("--run")],
    by: ByOpt,
    note: Annotated[str, typer.Option("--note")] = "",
    ledger: LedgerOpt = DEFAULT_LEDGER,
) -> None:
    """Named human approval of the latest gate_evaluated for RUN."""
    _signoff(ledger_mod.Event.APPROVAL, run, by, ledger, {"note": note})


@app.command("reject")
def reject(
    run: Annotated[str, typer.Option("--run")],
    by: ByOpt,
    note: Annotated[str, typer.Option("--note")] = "",
    ledger: LedgerOpt = DEFAULT_LEDGER,
) -> None:
    """Named human rejection."""
    _signoff(ledger_mod.Event.REJECTION, run, by, ledger, {"note": note})


@app.command("release")
def release(
    run: Annotated[str, typer.Option("--run")], by: ByOpt, ledger: LedgerOpt = DEFAULT_LEDGER
) -> None:
    """Release RUN's model. Refused unless gate RELEASABLE + approval since (ledger rules)."""
    entries = ledger_mod.read_entries(ledger)
    started = ledger_mod.latest_event(entries, run, ledger_mod.Event.RUN_STARTED)
    if started is None:
        raise _fail(f"no run_started for run {run}")
    _signoff(ledger_mod.Event.RELEASE, run, by, ledger, {}, model=started["model"])


@app.command("rollback")
def rollback(
    to: Annotated[
        str, typer.Option("--to", help="Released version: run id, name@version or version.")
    ],
    reason: Annotated[str, typer.Option("--reason")],
    by: ByOpt,
    ledger: LedgerOpt = DEFAULT_LEDGER,
) -> None:
    """Roll back to a previously released model version."""
    released = [
        e for e in ledger_mod.read_entries(ledger) if e["event"] == ledger_mod.Event.RELEASE
    ]
    hits = {
        json.dumps(e["model"], sort_keys=True): e
        for e in released
        if to
        in (e["run_id"], e["model"]["version"], f"{e['model']['name']}@{e['model']['version']}")
    }
    if not hits:
        raise _fail(f"{to!r} matches no released version")
    if len(hits) > 1:
        raise _fail(f"{to!r} is ambiguous; use name@version or the run id")
    target = next(iter(hits.values()))
    _signoff(
        ledger_mod.Event.ROLLBACK,
        None,
        by,
        ledger,
        {"rollback_to": target["model"], "reason": reason, "released_in_run": target["run_id"]},
    )


# --------------------------------------------------------------------------- report


SANITY_NOTE = (
    "Comp2Comp sanity overlays on TotalSegmentator TRAIN-split cases, reviewed by the owner. "
    "Not an evaluation and not evidence (its spine model was trained on TotalSegmentator data). "
    "Shown until the comparator scope has been run."
)


def _scope_report(
    entries: list[ledger_mod.LedgerEntry], run: str, config_dir: Path, runs_dir: Path
) -> dict[str, Any] | None:
    """The run's scope, the other scopes' status, and sanity overlays of scopes not yet run."""
    from ctgate.gate.scope import available_scopes, scope_runs, scope_status_line

    scope = declared_scope(entries, run)
    if scope is None:
        return None
    others, sanity = [], []
    for name in available_scopes(config_dir):
        if name == scope["name"]:
            continue
        runs = scope_runs(entries, name)
        others.append(scope_status_line(name, runs))
        if any(r["status"] == "completed" for r in runs):
            continue
        try:
            sanity_dir = load_scope(config_dir, name).comp2comp_sanity_dir
        except ScopeError as exc:
            others.append(f"{name}: scope file invalid ({exc})")
            continue
        if sanity_dir:
            sanity += [
                {"case": png.name.removesuffix("_overlay.png"), "path": str(png)}
                for png in sorted((runs_dir / sanity_dir).glob("*_overlay.png"))
            ]
    return {**scope, "others": others, "sanity": sanity, "sanity_note": SANITY_NOTE}


@app.command("report")
def report(
    run: Annotated[str, typer.Option("--run")],
    config_dir: ConfigOpt = Path("config"),
    ledger: LedgerOpt = DEFAULT_LEDGER,
    runs_dir: RunsOpt = Path("runs"),
) -> None:
    """Self-contained HTML report: runs/<run>/report.html."""
    from ctgate.report.render import build_context, render_report

    entries = ledger_mod.read_entries(ledger)
    thr = yaml.safe_load((config_dir / "thresholds.yaml").read_text())
    cutoffs = yaml.safe_load((config_dir / "cutoffs.yaml").read_text())
    ctx = build_context(
        run,
        entries,
        runs_dir / run,
        thr,
        cutoffs,
        _scope_report(entries, run, config_dir, runs_dir),
    )
    out = runs_dir / run / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(ctx), encoding="utf-8")
    typer.echo(f"report: {out}  (verdict {ctx['verdict']})")


# --------------------------------------------------------------------------- metric sensitivity


sensitivity_app = typer.Typer(
    no_args_is_help=True,
    help="Model-free metric sensitivity analyses. Illustrations; never part of the gate.",
)
app.add_typer(sensitivity_app, name="sensitivity")


@sensitivity_app.command("msd-colon")
def sensitivity_msd_colon(
    n_cases: Annotated[int, typer.Option("--n-cases")] = 10,
    small_ml: Annotated[float, typer.Option("--small-ml")] = 10.0,
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path("runs/metric-sensitivity-msd-colon"),
    config_dir: ConfigOpt = Path("config"),
) -> None:
    """Metric sensitivity analysis (model-free): Dice vs lesion size on MSD Colon reference
    lesions under controlled boundary errors. Writes no ledger events."""
    from ctgate.sensitivity.msd_colon import render_page, run, summary

    paths = load_paths(config_dir)
    labels = resolve_data_path(paths, paths["datasets"]["msd_colon"]["root"]) / "labelsTr"
    df = run(labels, n_cases)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "lesions.parquet", index=False)
    page = out_dir / "metric_sensitivity_msd_colon.html"
    page.write_text(render_page(df, small_ml), encoding="utf-8")
    typer.echo(summary(df, small_ml).to_string(index=False))
    typer.echo(f"Model-free; NOT part of the release gate. Page: {page}")


if __name__ == "__main__":
    app()
