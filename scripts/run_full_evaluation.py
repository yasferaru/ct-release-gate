"""Evaluate one declaration scope, all its models and cases, resumable. Safe to re-run.

    caffeinate -i .venv/bin/python -u scripts/run_full_evaluation.py --scope primary \\
        --tag 2026-11-30 --actor "Your Name" 2>&1 | tee -a runs/primary-2026-11-30.log

The scope file `config/scopes/<scope>.yaml` fixes the models (in run order), the device and
the case lists. Per model (run id `<scope>-<tag>-<model>`), in that order:
  manifest build --scope -> gate declare --scope -> qc (provisional) -> qc --l3-from-run ->
  predict -> evaluate -> gate check -> report.
QC on the L3 window uses the scope's `qc_l3_window` run (TotalSegmentator `total` L3
vertebral-body range from the primary totalseg run) for every model. The source run itself
does that step right after its own predict; the comparator needs --l3-window-run.
A model the scope marks as reusing another's predictions (the degraded control) runs no
inference: its predict reads the earlier run's finished, hash-verified masks.

Failures are loud: at start it prints the open-file limit (and warns below
RECOMMENDED_OPEN_FILES); at the end it lists every run with failed predictions or an incomplete
gate and exits non-zero if there is any. A predict that stops on resource exhaustion (exit 5,
no run_completed) stops the scope; re-run the same command to resume.

Resuming: each ledger-logged step is skipped if its event already exists for the run
(manifest_locked, thresholds_declared, qc_completed, run_completed, gate_evaluated after
run_completed). An interrupted `predict` continues under the same run_started; finished cases
are skipped after their outputs are hash-verified. `evaluate` and `report` are cheap,
deterministic and write no ledger events, so they simply re-run.

Before any long step it checks everything that would stop the run (declaration problems,
scope file, model setup and device, the Q5 phase estimator, every scope SAROS case downloaded
and converted) and prints a runtime estimate per model. `--plan-only` stops before writing
anything. `--declare-only` locks the manifest and writes the declarations (manifest_locked,
thresholds_declared with the config and scope hashes) for every run of the scope, then stops
before QC and inference; a later run with the same --tag resumes from there without
re-declaring. Writes nothing outside runs/, manifests/ and the ledger. Never commits.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

# Runs from a fresh clone as `.venv/bin/python scripts/<name>.py`, without relying on the
# editable install's .pth file (on macOS, iCloud-synced folders hide everything under .venv,
# and Python skips hidden .pth files). Always this checkout's src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctgate import cli
from ctgate.config import load_paths, resolve_data_path
from ctgate.data.manifest import NATIVE_INDEX
from ctgate.gate.requirements import declaration_problems
from ctgate.gate.scope import Scope, ScopeError, available_scopes, load_scope
from ctgate.ledger import ledger as L
from ctgate.models.base import AdapterSetupError, SegmentationAdapter

# Below this soft limit on open files, warn at start (macOS shells default to 256). The
# 2026-11-30 EMFILE incident was a descriptor leak (docs/AUDIT_2026-11-29.md), fixed in code;
# a higher limit is only a backstop.
RECOMMENDED_OPEN_FILES = 4096


def open_files_message(limit: int) -> tuple[str, bool]:
    """(line to print, is it a warning) for this process's open-file soft limit. Pure."""
    if limit < RECOMMENDED_OPEN_FILES:
        return (
            f"WARNING open-file limit is {limit} (< {RECOMMENDED_OPEN_FILES}). Raise it as a "
            f"backstop: `ulimit -n {RECOMMENDED_OPEN_FILES} && <this command>`",
            True,
        )
    return f"open-file limit: {limit}", False


def run_problems(ledger: Path, runs: list[str]) -> list[str]:
    """Every run with failed predictions (ledger run_completed) or an incomplete or missing
    gate. Read from the ledger, so steps done in an earlier session count too."""
    out = []
    for run in runs:
        done = has(ledger, run, L.Event.RUN_COMPLETED)
        if done is None:
            out.append(f"{run}: no run_completed")
            continue
        n_failed = int(done["payload"].get("readout_status", {}).get("prediction_failed", 0))
        if n_failed:
            out.append(
                f"{run}: {n_failed} of {done['payload'].get('n_cases')} predictions FAILED "
                f"(runs/{run}/predictions.parquet, column error)"
            )
        gate = has(ledger, run, L.Event.GATE_EVALUATED)
        if gate is None or gate["seq"] < done["seq"]:
            out.append(f"{run}: no gate_evaluated after run_completed")
        else:
            out += [
                f"{run}: run incomplete: {r}" for r in gate["payload"].get("incomplete_reasons", [])
            ]
    return out


def ctgate(*args: str) -> int:
    """Run one ctgate command in a fresh process, streaming its output."""
    cmd = [sys.executable, "-u", "-m", "ctgate.cli", *args]
    print(f"\n$ ctgate {' '.join(args)}", flush=True)
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
    }
    return subprocess.run(cmd, check=False, env=env).returncode


def has(ledger: Path, run: str, event: str) -> dict[str, Any] | None:
    if not ledger.exists():
        return None
    return L.latest_event(L.read_entries(ledger), run, event)  # type: ignore[return-value]


def run_id(scope: str, tag: str, model: str) -> str:
    return f"{scope}-{tag}-{model}"


def has_l3_qc(ledger: Path, run: str) -> bool:
    if not ledger.exists():
        return False
    return any(
        e.get("run_id") == run
        and e["event"] == L.Event.QC_COMPLETED
        and e["payload"].get("l3_source") == "model"
        for e in L.read_entries(ledger)
    )


def l3_window_run(
    sc: Scope, scope: str, tag: str, given: str | None, ledger: Path
) -> tuple[str | None, str | None]:
    """(run that supplies the QC L3 window, problem). Same scope: this tag's run of the
    window model. Another scope: must be given and already finished."""
    w = sc.qc_l3_window
    if w is None:
        return None, None
    if w.scope == scope:
        return given or run_id(scope, tag, w.model), None
    if not given:
        return None, (
            f"scope {scope} takes its QC L3 window from a {w.model} run of scope {w.scope}: "
            "pass --l3-window-run <that run>"
        )
    if not has(ledger, given, L.Event.RUN_COMPLETED):
        return given, f"--l3-window-run {given} has no run_completed yet"
    return given, None


def scoped_adapter(sc: Scope, model: str, config_dir: Path) -> SegmentationAdapter:
    """The adapter as the scope runs it (declared device)."""
    adapter = cli.ADAPTER_FACTORIES[model](config_dir)
    src = sc.reuses_predictions.get(model)
    device = sc.device.get(model) or sc.device.get(src or "")
    return adapter.with_device(device) if device else adapter  # type: ignore[attr-defined]


def saros_conversion_problems(sc: Scope, config_dir: Path) -> list[str]:
    """Every scope SAROS case must be in the conversion index; not-downloaded ones stop us."""
    if sc.saros is None or not sc.saros.case_ids:
        return []
    paths = load_paths(config_dir)
    native = paths["datasets"]["saros"].get("native_nifti")
    index_file = resolve_data_path(paths, native) / NATIVE_INDEX if native else None
    if index_file is None or not index_file.is_file():
        return [
            "SAROS CT not converted: download it with the trimmed .tcia manifest "
            f"(scripts/make_tcia_manifest.py --scope {sc.scope}), then run "
            f"scripts/convert_saros_dicom.py --scope {sc.scope}"
        ]
    with index_file.open(newline="") as fh:
        index = {r["case_id"]: r for r in csv.DictReader(fh)}
    missing = [
        c
        for c in sc.saros.case_ids
        if c not in index or "(not downloaded)" in index[c].get("reason", "")
    ]
    if missing:
        return [f"{len(missing)} scope SAROS case(s) not downloaded/converted: {missing}"]
    return []


def preflight(sc: Scope, config_dir: Path) -> list[str]:
    """Everything that would stop the run later, found now."""
    parsed = {n: yaml.safe_load((config_dir / n).read_text()) for n in cli.DECLARED_FILES}
    problems = declaration_problems(parsed)
    problems += saros_conversion_problems(sc, config_dir)
    for m in sc.models:
        if m not in cli.ADAPTER_FACTORIES:
            problems.append(f"model {m}: unknown")
            continue
        try:
            scoped_adapter(sc, m, config_dir).version_info()
        except (AdapterSetupError, KeyError, OSError) as exc:
            problems.append(f"model {m}: {exc}")
    problems += phase_estimator_problems(sc, config_dir)
    return problems


def phase_estimator_problems(sc: Scope, config_dir: Path) -> list[str]:
    """qc.yaml Q5 falls back to totalseg_get_phase; without it every phase would be unknown."""
    qc = yaml.safe_load((config_dir / "qc.yaml").read_text())
    if "totalseg_get_phase" not in qc["flags"]["Q5"]["phase_source_order"]:
        return []
    scope = {"device": dict(sc.device)}
    estimator, reason, _ = cli._phase_estimator(config_dir, scope)
    return [] if estimator is not None else [f"Q5 phase estimator: {reason}"]


def scope_images(sc: Scope, config_dir: Path) -> list[tuple[str, Path]]:
    """(manifest case dir name, CT path) for every scope case, without needing the manifest."""
    paths = load_paths(config_dir)
    ds = paths["datasets"]
    out = [
        (f"totalseg__{c}", resolve_data_path(paths, f"{ds['totalseg']['root']}/{c}/ct.nii.gz"))
        for c in sc.totalseg.case_ids
    ]
    if sc.saros is not None and sc.saros.case_ids:
        native = resolve_data_path(paths, ds["saros"]["native_nifti"])
        with (native / NATIVE_INDEX).open(newline="") as fh:
            index = {r["case_id"]: r for r in csv.DictReader(fh)}
        out += [
            (f"saros__{c}", native / index[c]["image"])
            for c in sc.saros.case_ids
            if index.get(c, {}).get("status") == "ok"
        ]
    return out


def estimate(sc: Scope, model: str, run: str, config_dir: Path, runs_dir: Path) -> str:
    if model in sc.reuses_predictions:
        src = sc.reuses_predictions[model]
        return f"reuses the {src} run's masks: no inference, erosion only (seconds per case)"
    est = getattr(scoped_adapter(sc, model, config_dir), "estimate_seconds", None)
    if est is None:
        return "unknown"
    images = scope_images(sc, config_dir)
    todo, secs = est([(ct, runs_dir / run / "predictions" / name) for name, ct in images])
    when = "unknown until the first case finishes" if secs is None else f"~{secs / 3600:.1f} h"
    return f"{todo} of {len(images)} cases to run, {when}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scope", required=True, help="config/scopes/<scope>.yaml, e.g. primary")
    ap.add_argument("--tag", required=True, help="fixed label, e.g. 2026-11-30 (same to resume)")
    ap.add_argument("--actor", required=True, help="named person declaring the run")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", help="check and estimate; write nothing")
    mode.add_argument(
        "--declare-only",
        action="store_true",
        help="lock the manifest and write the declarations to the ledger, then stop before QC "
        "and inference (resume later with the same --tag)",
    )
    ap.add_argument(
        "--l3-window-run",
        help="finished totalseg run of the scope that supplies the QC L3 window (needed when "
        "it is another scope's run, e.g. the comparator uses the primary totalseg run)",
    )
    ap.add_argument("--config-dir", type=Path, default=Path("config"))
    ap.add_argument("--ledger", type=Path, default=Path("ledger/ledger.jsonl"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    a = ap.parse_args()
    try:
        sc = load_scope(a.config_dir, a.scope)
    except ScopeError as exc:
        print(f"{exc} (scopes: {available_scopes(a.config_dir)})", file=sys.stderr)
        return 2
    msg, low = open_files_message(cli.open_file_limit())
    print(msg, file=sys.stderr if low else sys.stdout, flush=True)
    manifest = Path("manifests") / f"{a.scope}-{a.tag}.csv"
    led = ["--ledger", str(a.ledger)]
    cfg = ["--config-dir", str(a.config_dir)]
    runs = ["--runs-dir", str(a.runs_dir)]
    scope = ["--scope", a.scope]

    window_run, wproblem = l3_window_run(sc, a.scope, a.tag, a.l3_window_run, a.ledger)
    problems = preflight(sc, a.config_dir) + ([wproblem] if wproblem else [])
    if problems:
        print("Cannot start; fix these first:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2
    print(f"Scope {sc.scope}: models {sc.models}, device {sc.device or 'model default'}")
    if window_run:
        print(f"QC L3 window for every model: TotalSegmentator L3 of run {window_run}")
    if a.plan_only:
        for m in sc.models:
            run = run_id(a.scope, a.tag, m)
            print(f"  {run}: {estimate(sc, m, run, a.config_dir, a.runs_dir)}")
        print("--plan-only: nothing written.")
        return 0

    # Phase 1: lock and declare every run of the scope (fast, before any inference).
    for m in sc.models:
        run = run_id(a.scope, a.tag, m)
        if not has(a.ledger, run, L.Event.MANIFEST_LOCKED):
            rc = ctgate(
                "manifest", "build", *scope, "--run", run, "--actor", a.actor,
                "--out", str(manifest), *cfg, *led,
            )  # fmt: skip
            if rc:
                return rc
        declared = has(a.ledger, run, L.Event.THRESHOLDS_DECLARED)
        if not declared and (
            rc := ctgate("gate", "declare", "--run-id", run, "--actor", a.actor, *scope, *cfg, *led)
        ):
            return rc

    if a.declare_only:
        print(
            f"\n--declare-only: scope {a.scope} declared and locked; stopped before QC/inference."
        )
        for m in sc.models:
            run = run_id(a.scope, a.tag, m)
            lk = has(a.ledger, run, L.Event.MANIFEST_LOCKED)
            dc = has(a.ledger, run, L.Event.THRESHOLDS_DECLARED)
            print(
                f"  {run}: manifest_locked seq {lk and lk['seq']}  "
                f"thresholds_declared seq {dc and dc['seq']}"
            )
        print(f"Files to commit now: {a.ledger} {manifest}")
        print(f"Resume with the same command without --declare-only (same --tag {a.tag}).")
        return 0

    print("\nPlan (runtime estimates from this machine's timing history, else config seeds):")
    for m in sc.models:
        run = run_id(a.scope, a.tag, m)
        done = has(a.ledger, run, L.Event.RUN_COMPLETED)
        plan = "predict done" if done else estimate(sc, m, run, a.config_dir, a.runs_dir)
        print(f"  {run}: {plan}")

    failed: list[str] = []
    stop_all = False
    for m in sc.models:
        if stop_all:
            failed.append(f"{run_id(a.scope, a.tag, m)}: not started (an earlier run stopped)")
            continue
        run = run_id(a.scope, a.tag, m)
        steps = []
        if not has(a.ledger, run, L.Event.QC_COMPLETED):
            steps.append(("qc", "--run", run, *cfg, *led, *runs))
        # QC on the shared TotalSegmentator L3 window: before predict for every model except
        # the window's own source run, which needs its own predictions first.
        l3_step = None
        if window_run is not None and not has_l3_qc(a.ledger, run):
            l3_step = ("qc", "--run", run, "--l3-from-run", window_run, *cfg, *led, *runs)
        if l3_step and run != window_run:
            steps.append(l3_step)
        if not has(a.ledger, run, L.Event.RUN_COMPLETED):
            reuse = []
            if m in sc.reuses_predictions:
                reuse = [
                    "--reuse-predictions-from",
                    run_id(a.scope, a.tag, sc.reuses_predictions[m]),
                ]
            steps.append(("predict", "--run", run, "--model", m, *reuse, *cfg, *led, *runs))
        if l3_step and run == window_run:
            steps.append(l3_step)
        steps.append(("evaluate", "--run", run, *cfg, *led, *runs))
        for step in steps:
            rc = ctgate(*step)
            if step[0] == "predict" and rc == cli.EXIT_PREDICTIONS_FAILED:
                # run_completed is logged with the failed cases recorded: evaluate, gate and
                # report still run so the failures are on record; reported again below.
                failed.append(f"{run}: predict (some predictions failed)")
                continue
            if rc:
                failed.append(f"{run}: {step[0]}")
                if step[0] == "predict" and rc == cli.EXIT_ENVIRONMENT:
                    stop_all = True  # every later run would hit the same resource limit
                break
        else:
            completed = has(a.ledger, run, L.Event.RUN_COMPLETED)
            gate = has(a.ledger, run, L.Event.GATE_EVALUATED)
            if gate is None or (completed and gate["seq"] < completed["seq"]):
                rc = ctgate("gate", "check", "--run", run, *cfg, *led, *runs)
                if rc not in (0, 3):  # 3 = NOT_RELEASABLE or BLOCKED: a verdict, not a crash
                    failed.append(f"{run}: gate check")
            ctgate("report", "--run", run, *cfg, *led, *runs)
    print(f"\nSummary (scope {a.scope}):")
    for m in sc.models:
        run = run_id(a.scope, a.tag, m)
        g = has(a.ledger, run, L.Event.GATE_EVALUATED)
        verdict = g["payload"]["verdict"] if g else "not evaluated"
        print(f"  {run}: {verdict}  (report: {a.runs_dir}/{run}/report.html)")
    for f in failed:
        print(f"  FAILED {f} (re-run the same command to resume)")
    problems = run_problems(a.ledger, [run_id(a.scope, a.tag, m) for m in sc.models])
    for p in problems:
        print(f"  ERROR {p}", file=sys.stderr)
    if failed or problems:
        print(
            f"\nRUN NOT CLEAN: {len(failed)} failed step(s), {len(problems)} problem(s) above.",
            file=sys.stderr,
        )
        return 1
    print("\nAll runs complete: every prediction succeeded and every gate saw complete evidence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
