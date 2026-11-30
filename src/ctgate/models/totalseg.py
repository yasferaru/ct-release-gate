"""TotalSegmentator v2 adapter (architecture §3).

The ONLY file allowed to import `totalsegmentator` (CLAUDE.md rule 5); the import is lazy,
so the rest of the harness works without it installed.

Tasks:
- "total" with roi_subset ["vertebrae_L3"]: L3 localisation. Open weights.
- "tissue_types": skeletal_muscle, subcutaneous_fat, torso_fat. Non-commercial licence;
  the key is read ONLY from the TOTALSEG_LICENSE environment variable.

Also the Q5 contrast-phase estimator (`TotalSegPhaseEstimator`): TotalSegmentator's
totalseg_get_phase, which runs `total --fast` (task 297, open weights) and an xgboost regressor
shipped with the package. QC uses it; it is a model estimate, not a reference.

No network (rule 9). TotalSegmentator itself would (a) post usage statistics, (b) download
missing weights and (c) validate a new licence key online. `preflight()` refuses to run
unless all three are already settled by `scripts/setup_totalseg.py`, so none of them fires.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import numpy as np

from ctgate.hashing import canonical_json, sha256_bytes, tree_sha256
from ctgate.models.base import (
    AdapterSetupError,
    case_stamp,
    estimate_remaining_seconds,
    finished_outputs,
    mark_finished,
)
from ctgate.qc.flags import PhaseEstimate

LICENSE_ENV = "TOTALSEG_LICENSE"
LICENCE_TEXT = (
    "total: open weights (commercial use allowed); tissue_types: non-commercial only "
    "(academic licence)"
)
TISSUE_CLASSES: tuple[str, ...] = ("skeletal_muscle", "subcutaneous_fat", "torso_fat")
ROI_CROP_TASK_ID = 298  # 6 mm "total" model TotalSegmentator uses to crop when roi_subset is set
PHASE_TASK_ID = 297  # 3 mm "total --fast" model that totalseg_get_phase runs
HEADNECK_TASK_ID = 776  # headneck_bones_vessels: totalseg_get_phase runs it if brain is present
# totalseg_get_phase's own rule (TotalSegmentator 2.18.0, bin/totalseg_get_phase.py): the head-neck
# model runs when the `total --fast` brain volume exceeds 100 mm^3. Mirrored here only to refuse,
# before that call, a model that is not installed (it would otherwise be downloaded).
HEADNECK_BRAIN_MM3 = 100.0
PHASE_CLASSIFIER = "resources/contrast_phase_classifiers_2024_07_19.pkl"
TIMINGS = "timings.jsonl"


def _ts_config() -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    from totalsegmentator.map_tasks_config import TASK_CONFIGS, TASK_ID_WEIGHTS_CONFIGS

    return TASK_CONFIGS, TASK_ID_WEIGHTS_CONFIGS


def task_ids(task: str, roi_subset: bool) -> list[int]:
    """Weight task IDs TotalSegmentator loads for `task` (default, non-fast mode)."""
    configs, _ = _ts_config()
    raw = configs[task]
    ids = raw["sub_modes"]["default"]["task_id"] if "sub_modes" in raw else raw["task_id"]
    ids = list(ids) if isinstance(ids, list) else [ids]
    return [*ids, ROI_CROP_TASK_ID] if roi_subset else ids


def weight_dirs(weights_root: Path, ids: list[int]) -> list[Path]:
    _, weights_cfg = _ts_config()
    out = []
    for tid in ids:
        info = weights_cfg[tid]
        rel = Path(info.get("rel_path") or "") / info["foldername"]
        out.append(weights_root / rel)
    return out


def usage_stats_problem(home_dir: Path) -> str | None:
    """None if TotalSegmentator's config exists with usage statistics off, else why not."""
    cfg_file = home_dir / "config.json"
    if not cfg_file.is_file():
        return f"{cfg_file} not found. Run `python scripts/setup_totalseg.py` once first."
    if json.loads(cfg_file.read_text()).get("send_usage_stats") is not False:
        return f"usage statistics are enabled in {cfg_file}; run scripts/setup_totalseg.py"
    return None


@contextmanager
def totalseg_env(home_dir: Path) -> Iterator[None]:
    """Point TotalSegmentator at `home_dir` for the duration of a call."""
    keys = ("TOTALSEG_HOME_DIR", "TOTALSEG_WEIGHTS_PATH")
    old = {k: os.environ.get(k) for k in keys}
    os.environ["TOTALSEG_HOME_DIR"] = str(home_dir)
    os.environ["TOTALSEG_WEIGHTS_PATH"] = str(home_dir / "nnunet" / "results")
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------------------------- Q5 phase estimator
# Incident 2026-11-30 (docs/AUDIT_2026-11-29.md): run in one process, torch (its own libomp) and
# xgboost (Homebrew libomp; plus scikit-learn's libomp, pulled in by unpickling XGBRegressor)
# put two-three OpenMP runtimes in one process and `ctgate qc` segfaulted inside libomp. Fix:
# the two halves of totalseg_get_phase run in separate worker processes, each with exactly one
# OpenMP runtime, and the QC process imports neither library:
#   phase-segment   torch only (nnU-Net's training-only sklearn import stubbed): the
#                   `total --fast` organ statistics totalseg_get_phase uses
#   phase-classify  xgboost only (scikit-learn blocked): TotalSegmentator's own classifier,
#                   feature list and time->phase bands, read from its installed source
# A worker refuses to compute with more than one OpenMP runtime loaded. A worker crash becomes
# "no estimate" for that scan (Q5 unknown, with the reason), never a crashed QC run.

PHASE_SOURCE = "bin/totalseg_get_phase.py"
WORKER_TIMEOUT_S = 1800
# Incident 2026-11-30 (EMFILE): run in the predict process, every TotalSegmentator call left
# one Unix-domain socket open (measured on TotalSegmentator 2.18.0 / nnU-Net 2.8.1, both `total`
# and `tissue_types`, after the first call's one-off opens; consistent with the multiprocessing
# Manager nnU-Net creates per call and never shuts down). Two calls per case: after 72 cases
# `ctgate predict` reached the 256-file limit and every later case failed. Each segmentation
# task now runs in its own worker process (stage `segment`); the OS reclaims all of the
# worker's descriptors when it exits, so predict stays flat whatever the library leaves open.
SEGMENT_TIMEOUT_S = 7200


def openmp_runtimes() -> list[str]:
    """OpenMP runtime libraries loaded in THIS process (macOS dyld image list; Linux maps)."""
    import ctypes
    import sys

    names: list[str] = []
    if sys.platform == "darwin":
        dyld = ctypes.CDLL(None)
        dyld._dyld_image_count.restype = ctypes.c_uint32
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        names = [dyld._dyld_get_image_name(i).decode() for i in range(dyld._dyld_image_count())]
    elif Path("/proc/self/maps").is_file():
        names = [ln.split()[-1] for ln in Path("/proc/self/maps").read_text().splitlines()]
    return sorted({n for n in names if Path(n).name.startswith(("libomp", "libiomp", "libgomp"))})


def assert_single_openmp(stage: str) -> None:
    runtimes = openmp_runtimes()
    if len(runtimes) > 1:
        raise RuntimeError(
            f"{stage}: {len(runtimes)} OpenMP runtimes in one process {runtimes}; refusing to "
            "compute (two runtimes segfaulted `ctgate qc` on 2026-11-30)"
        )


def totalseg_package_dir() -> Path:
    """TotalSegmentator's installed package folder, found WITHOUT importing it (its config
    module imports torch)."""
    import importlib.util

    spec = importlib.util.find_spec("totalsegmentator")
    if spec is None or not spec.submodule_search_locations:
        raise AdapterSetupError("TotalSegmentator is not installed")
    return Path(next(iter(spec.submodule_search_locations)))


def phase_definitions(source: str) -> dict[str, Any]:
    """TotalSegmentator's own phase definitions, from the source of totalseg_get_phase.py,
    without executing the module: the feature organ lists (`organs`, `organs_hn` in
    get_ct_contrast_phase) and `pi_time_to_phase` (pure arithmetic, compiled on its own)."""
    import ast

    tree = ast.parse(source)
    lists: dict[str, list[str]] = {}
    func: ast.FunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "pi_time_to_phase":
            func = node
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name) and t.id in {"organs", "organs_hn"}:
                lists[t.id] = list(ast.literal_eval(node.value))
    if func is None or set(lists) != {"organs", "organs_hn"}:
        raise AdapterSetupError(f"{PHASE_SOURCE}: phase definitions not found (version change?)")
    func.returns = None
    for a in func.args.args:
        a.annotation = None
    namespace: dict[str, Any] = {}
    exec(compile(ast.Module([func], type_ignores=[]), PHASE_SOURCE, "exec"), {}, namespace)
    return {**lists, "pi_time_to_phase": namespace["pi_time_to_phase"]}


def classify_phase(
    stats: dict[str, Any], defs: dict[str, Any], classifiers: dict[Any, Any]
) -> dict[str, Any]:
    """The last step of TotalSegmentator 2.18.0 get_ct_contrast_phase, on given statistics:
    median organ HU features -> per-fold predicted pi time -> mean -> phase band. Same rounding.
    Head-neck features are 0.0 when no brain (the only case it is used for here)."""
    features = [stats[o]["intensity"] for o in defs["organs"]]
    features += [stats.get(o, {"intensity": 0.0})["intensity"] for o in defs["organs_hn"]]
    preds = np.array([clf.predict([features])[0] for clf in classifiers.values()])
    pi_time = round(float(np.mean(preds)), 2)
    phase, probability = defs["pi_time_to_phase"](pi_time)
    return {
        "pi_time": pi_time,
        "phase": phase,
        "probability": probability,
        "pi_time_min": round(float(preds.min()), 2),
        "pi_time_max": round(float(preds.max()), 2),
        "stddev": round(float(np.std(preds)), 4),
    }


def _load_classifiers() -> tuple[dict[Any, Any], bytes]:
    """Unpickle TotalSegmentator's xgboost regressors with scikit-learn blocked (its bundled
    libomp would be a second OpenMP runtime next to xgboost's). Never imports torch."""
    import pickle
    import sys

    sys.modules.setdefault("sklearn", None)  # type: ignore[arg-type]
    raw = (totalseg_package_dir() / PHASE_CLASSIFIER).read_bytes()
    return pickle.loads(raw), raw


def _stub_training_only_sklearn() -> None:
    """phase-segment: keep scikit-learn (and its bundled libomp) out of the torch worker.

    nnU-Net imports `sklearn.model_selection.KFold` with its trainer classes
    (nnunetv2/utilities/crossval_split.py); it is used only to make training folds, never for
    inference. The stub raises if anything calls it, and the single-runtime check after the
    TotalSegmentator call verifies that no other path loaded a second OpenMP runtime."""
    import sys
    import types

    if "sklearn" in sys.modules:
        return

    class KFold:
        def __init__(self, *_a: object, **_k: object) -> None:
            raise RuntimeError("sklearn KFold is training-only and blocked in phase-segment")

    from importlib.machinery import ModuleSpec

    pkg = types.ModuleType("sklearn")
    pkg.__path__ = []  # a package, so submodule imports resolve to the stubs below
    # A spec without origin: importlib.util.find_spec works on it (torch._dynamo calls it).
    pkg.__spec__ = ModuleSpec("sklearn", None, is_package=True)
    sub = types.ModuleType("sklearn.model_selection")
    sub.__spec__ = ModuleSpec("sklearn.model_selection", None)
    sub.KFold = KFold  # type: ignore[attr-defined]
    pkg.model_selection = sub  # type: ignore[attr-defined]
    sys.modules["sklearn"], sys.modules["sklearn.model_selection"] = pkg, sub


def _worker_main(argv: list[str]) -> int:
    """`python -m ctgate.models.totalseg phase-check | phase-segment | phase-classify ...`."""
    import argparse
    import sys

    ap = argparse.ArgumentParser(prog="ctgate.models.totalseg")
    ap.add_argument("stage", choices=["segment", "phase-check", "phase-segment", "phase-classify"])
    ap.add_argument("--ct", type=Path)
    ap.add_argument("--home", type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stats", type=Path)
    ap.add_argument("--task")
    ap.add_argument("--roi", nargs="*", default=None)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.stage == "segment":
        from totalsegmentator.python_api import totalsegmentator

        a.out_dir.mkdir(parents=True, exist_ok=True)
        with totalseg_env(a.home):
            totalsegmentator(
                a.ct,
                a.out_dir,
                task=a.task,
                roi_subset=a.roi or None,
                device=a.device,
                # the key reaches the worker only through its inherited environment
                license_number=os.environ.get(LICENSE_ENV) if a.task == "tissue_types" else None,
                quiet=True,
            )
        a.out.write_text(json.dumps({"task": a.task, "masks": sorted(
            p.name for p in a.out_dir.glob("*.nii.gz"))}))  # fmt: skip
        return 0
    if a.stage == "phase-segment":
        _stub_training_only_sklearn()
        import nibabel as nib
        from totalsegmentator.python_api import totalsegmentator  # torch side only

        assert_single_openmp("phase-segment (after importing torch)")
        with totalseg_env(a.home):
            _, stats = totalsegmentator(
                nib.load(str(a.ct)),
                None,
                ml=True,
                fast=True,
                save_lowres=True,
                statistics=True,
                roi_subset=None,
                statistics_exclude_masks_at_border=False,
                quiet=True,
                stats_aggregation="median",
                device=a.device,
            )
        assert_single_openmp("phase-segment")
        out: dict[str, Any] = {"stats": stats}
    else:
        classifiers, raw = _load_classifiers()
        assert_single_openmp(a.stage)
        if "torch" in sys.modules:
            raise RuntimeError(f"{a.stage}: torch was imported next to xgboost")
        if a.stage == "phase-check":
            out = {
                "xgboost": pkg_version("xgboost"),
                "classifier_sha256": sha256_bytes(raw),
                "openmp_runtimes": openmp_runtimes(),
                "torch_loaded": "torch" in sys.modules,
                "sklearn_loaded": bool(sys.modules.get("sklearn")),
            }
        else:
            defs = phase_definitions((totalseg_package_dir() / PHASE_SOURCE).read_text())
            stats = json.loads(a.stats.read_text())["stats"]
            out = classify_phase(stats, defs, classifiers)
            out["openmp_runtimes"] = openmp_runtimes()
    a.out.write_text(json.dumps(out, default=float))
    return 0


def _worker_cmd(stage: str, *args: str) -> list[str]:
    import sys

    return [sys.executable, "-u", "-m", "ctgate.models.totalseg", stage, *args]


def run_worker(cmd: list[str], out: Path, timeout_s: int = WORKER_TIMEOUT_S) -> dict[str, Any]:
    """Run one worker process; its result JSON, or RuntimeError with how it ended (a signal
    such as SIGSEGV included). Never brings down the caller."""
    import signal
    import subprocess
    import sys

    src = str(Path(__file__).resolve().parents[2])  # this checkout's src/, like scripts/ do
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
    }
    env.pop("KMP_DUPLICATE_LIB_OK", None)  # never mask a duplicate runtime
    res = subprocess.run(
        cmd, env=env, capture_output=True, text=True, timeout=timeout_s, check=False
    )
    if res.returncode != 0 or not out.is_file():
        how = (
            f"killed by {signal.Signals(-res.returncode).name}"
            if res.returncode < 0
            else f"exit code {res.returncode}"
        )
        tail = " | ".join(res.stderr.strip().splitlines()[-3:])
        stage = cmd[cmd.index("-m") + 2] if "-m" in cmd else cmd[0]
        print(f"WARNING worker {stage} {how}: {tail}", file=sys.stderr)
        msg = f"{stage} worker {how}" + (f": {tail}" if tail else "")
        if "Too many open files" in res.stderr:
            # the machine, not the case: lets `ctgate predict` stop instead of failing on
            raise OSError(errno.EMFILE, msg)
        raise RuntimeError(msg)
    return json.loads(out.read_text())


class TotalSegPhaseEstimator:
    """Q5 fallback: TotalSegmentator's totalseg_get_phase, offline, on a declared device.

    Returns a `PhaseEstimate` per scan (estimator label, its probability, pi time). The torch
    half and the xgboost half run in separate worker processes (see the note above). Never
    downloads: if the scan contains brain, totalseg_get_phase would run the head-neck model
    (task 776); unless that is installed the scan gets no estimate, with the reason."""

    def __init__(self, home_dir: Path, device: str) -> None:
        self.home_dir = home_dir.expanduser()
        self.weights_root = self.home_dir / "nnunet" / "results"
        self.device = device
        self._info: dict[str, Any] | None = None

    def preflight(self) -> dict[str, Any]:
        """Refuse unless stats are off, task 297 weights exist, and the classifier loads in a
        worker with one OpenMP runtime and no torch. Returns the worker's check record."""
        import tempfile

        problem = usage_stats_problem(self.home_dir)
        if problem:
            raise AdapterSetupError(problem)
        weights = weight_dirs(self.weights_root, [PHASE_TASK_ID])[0]
        if not weights.is_dir():
            raise AdapterSetupError(
                f"weights for task {PHASE_TASK_ID} ('total --fast') missing under "
                f"{self.weights_root}. Run scripts/setup_totalseg.py (no downloads at run time)."
            )
        with tempfile.TemporaryDirectory(prefix="ctgate_phase_") as tmp:
            out = Path(tmp) / "check.json"
            try:
                return run_worker(_worker_cmd("phase-check", "--out", str(out)), out, 300)
            except RuntimeError as exc:
                raise AdapterSetupError(
                    f"totalseg_get_phase's classifier does not load cleanly: {exc} "
                    "(xgboost needs the OpenMP runtime on macOS: `brew install libomp`)"
                ) from exc

    def _headneck_installed(self) -> bool:
        return weight_dirs(self.weights_root, [HEADNECK_TASK_ID])[0].is_dir()

    def version_info(self) -> dict[str, Any]:
        if self._info is None:
            check = self.preflight()
            self._info = {
                "name": "totalseg_get_phase",
                "totalsegmentator": pkg_version("totalsegmentator"),
                "xgboost": check["xgboost"],
                "torch": pkg_version("torch"),
                "task_id": PHASE_TASK_ID,
                "weights_sha256": tree_sha256(weight_dirs(self.weights_root, [PHASE_TASK_ID])),
                "classifier": PHASE_CLASSIFIER,
                "classifier_sha256": check["classifier_sha256"],
                "device": self.device,
                "headneck_task_installed": self._headneck_installed(),
                "process_isolation": "phase-segment (torch) and phase-classify (xgboost, no "
                "scikit-learn) in separate worker processes, one OpenMP runtime each",
                "classify_openmp_runtime": [
                    Path(p).parent.parent.name for p in check["openmp_runtimes"]
                ],
                "licence": "total --fast: open weights (TotalSegmentator, Apache-2.0)",
                "note": "model estimate of contrast phase, not a reference",
            }
        return self._info

    def __call__(self, ct: Path) -> PhaseEstimate:
        import tempfile

        self.version_info()
        with tempfile.TemporaryDirectory(prefix="ctgate_phase_") as tmp:
            stats_json = Path(tmp) / "stats.json"
            seg = _worker_cmd("phase-segment", "--ct", str(ct), "--home", str(self.home_dir),
                              "--device", self.device, "--out", str(stats_json))  # fmt: skip
            stats = run_worker(seg, stats_json)["stats"]
            brain_mm3 = float(stats["brain"]["volume"])
            if brain_mm3 > HEADNECK_BRAIN_MM3:
                return PhaseEstimate(
                    phase=None,
                    detail={"brain_volume_mm3": brain_mm3},
                    unavailable=(
                        f"scan contains brain ({brain_mm3:.0f} mm^3): totalseg_get_phase would "
                        f"run the headneck_bones_vessels model (task {HEADNECK_TASK_ID}), which "
                        "is not approved and not run here"
                    ),
                )
            result_json = Path(tmp) / "phase.json"
            cls = _worker_cmd("phase-classify", "--stats", str(stats_json),
                              "--out", str(result_json))  # fmt: skip
            result = run_worker(cls, result_json)
        return PhaseEstimate(
            phase=str(result["phase"]),
            probability=float(result["probability"]),
            detail={
                "pi_time_s": result.get("pi_time"),
                "pi_time_min_s": result.get("pi_time_min"),
                "pi_time_max_s": result.get("pi_time_max"),
                "pi_time_std_s": result.get("stddev"),
                "brain_volume_mm3": brain_mm3,
            },
        )


class TotalSegmentatorAdapter:
    name = "totalseg-v2"

    def __init__(
        self,
        home_dir: Path,
        device: str,
        roi_subset: list[str],
        seed_s_per_megavoxel: dict[str, float] | None = None,
    ) -> None:
        if device not in {"cpu", "mps", "gpu"} and not device.startswith("gpu:"):
            raise AdapterSetupError(f"device must be cpu, mps or gpu, got {device!r}")
        self.home_dir = home_dir.expanduser()
        self.weights_root = self.home_dir / "nnunet" / "results"
        self.device = device
        self.roi_subset = list(roi_subset)
        self.seed_s_per_megavoxel = dict(seed_s_per_megavoxel or {})
        self._info: dict[str, Any] | None = None

    def with_device(self, device: str) -> TotalSegmentatorAdapter:
        """Same adapter on another device (a declaration scope fixes the device)."""
        return TotalSegmentatorAdapter(
            self.home_dir, device, self.roi_subset, self.seed_s_per_megavoxel
        )

    # ------------------------------------------------------------------ preflight

    def licence_key(self) -> str:
        key = os.environ.get(LICENSE_ENV, "").strip()
        if not key:
            raise AdapterSetupError(
                f"tissue_types needs your TotalSegmentator academic licence key in the "
                f"{LICENSE_ENV} environment variable (e.g. `export {LICENSE_ENV}=...`). "
                "It is never read from files or hard-coded."
            )
        return key

    def preflight(self) -> None:
        """Refuse to run if anything would make TotalSegmentator go online."""
        key = self.licence_key()
        problem = usage_stats_problem(self.home_dir)
        if problem:
            raise AdapterSetupError(problem)
        cfg_file = self.home_dir / "config.json"
        cfg = json.loads(cfg_file.read_text())
        if cfg.get("license_number") != key:
            raise AdapterSetupError(
                f"the licence in {cfg_file} differs from ${LICENSE_ENV}; run "
                "scripts/setup_totalseg.py (validating a new key needs the network)"
            )
        missing = [
            d.name
            for task, roi in (("total", True), ("tissue_types", False))
            for d in weight_dirs(self.weights_root, task_ids(task, roi))
            if not d.is_dir()
        ]
        if missing:
            raise AdapterSetupError(
                f"weights missing under {self.weights_root}: {missing}. "
                "Run scripts/setup_totalseg.py (downloads are not allowed at run time)."
            )

    # ------------------------------------------------------------------ protocol

    def version_info(self) -> dict[str, Any]:
        if self._info is None:
            self.preflight()
            total_ids = task_ids("total", True)
            tissue_ids = task_ids("tissue_types", False)
            total_sha = tree_sha256(weight_dirs(self.weights_root, total_ids))
            tissue_sha = tree_sha256(weight_dirs(self.weights_root, tissue_ids))
            self._info = {
                "name": self.name,
                "version": pkg_version("totalsegmentator"),
                "weights_sha256": hashlib.sha256(
                    canonical_json({"total": total_sha, "tissue_types": tissue_sha})
                ).hexdigest(),
                "tasks": {
                    "total": {
                        "roi_subset": self.roi_subset,
                        "task_ids": total_ids,
                        "weights_sha256": total_sha,
                    },
                    "tissue_types": {"task_ids": tissue_ids, "weights_sha256": tissue_sha},
                },
                "licence": LICENCE_TEXT,
                "device": self.device,
                "torch": pkg_version("torch"),
            }
        return self._info

    def _run_task(self, ct: Path, out: Path, task: str, roi_subset: list[str] | None) -> None:
        """One TotalSegmentator task in its own worker process (incident 2026-11-30, EMFILE:
        see SEGMENT_TIMEOUT_S). The licence key reaches the worker only via its environment."""
        import tempfile

        if task == "tissue_types":
            self.licence_key()  # refuse here, with the clear message, if it is not set
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ctgate_seg_") as tmp:
            done = Path(tmp) / "done.json"
            cmd = _worker_cmd(
                "segment", "--ct", str(ct), "--out-dir", str(out), "--task", task,
                "--home", str(self.home_dir), "--device", self.device, "--out", str(done),
                *(["--roi", *roi_subset] if roi_subset else []),
            )  # fmt: skip
            run_worker(cmd, done, SEGMENT_TIMEOUT_S)

    def _expected(self, out_dir: Path) -> dict[str, Path]:
        return {
            "vertebrae_L3": out_dir / "total" / "vertebrae_L3.nii.gz",
            **{c: out_dir / "tissue_types" / f"{c}.nii.gz" for c in TISSUE_CLASSES},
        }

    def is_finished(self, ct: Path, out_dir: Path) -> bool:
        stamp = case_stamp(ct, self.version_info()["weights_sha256"])
        return finished_outputs(out_dir, stamp, self._expected(out_dir))

    def finished_masks(self, ct: Path, out_dir: Path) -> dict[str, Path] | None:
        """Masks of a finished, hash-verified earlier prediction; None if there is none.
        Never runs inference (used by the degraded control to reuse this run's outputs)."""
        return self._expected(out_dir) if self.is_finished(ct, out_dir) else None

    def estimate_seconds(self, cases: Sequence[tuple[Path, Path]]) -> tuple[int, float | None]:
        """(cases still to run, estimated seconds) from this machine's timing history on this
        device, else the configured seed for the device; None if neither exists."""
        import nibabel as nib

        todo = [ct for ct, out in cases if ct.is_file() and not self.is_finished(ct, out)]
        f = self.home_dir / TIMINGS
        history = (
            [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []
        )
        history = [h for h in history if h.get("device", self.device) == self.device]
        voxels = [int(np.prod(nib.load(str(ct)).shape[:3])) for ct in todo]
        seed = self.seed_s_per_megavoxel.get(self.device)
        return len(todo), estimate_remaining_seconds(voxels, history, seed)

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        """Run both tasks; skip if this case already finished with the same input and weights
        and every output still has the SHA-256 recorded when it was written."""
        import nibabel as nib

        info = self.version_info()
        expected = self._expected(out_dir)
        stamp = case_stamp(ct, info["weights_sha256"])
        if finished_outputs(out_dir, stamp, expected):
            return expected
        t0 = time.time()
        self._run_task(ct, out_dir / "total", "total", self.roi_subset)
        self._run_task(ct, out_dir / "tissue_types", "tissue_types", None)
        missing = [k for k, p in expected.items() if not p.is_file()]
        if missing:
            raise RuntimeError(f"TotalSegmentator produced no mask for {missing}")
        mark_finished(out_dir, stamp, expected)
        if ct.is_file():
            row = {
                "runtime_s": round(time.time() - t0, 1),
                "voxels": int(np.prod(nib.load(str(ct)).shape[:3])),
                "device": self.device,
            }
            with (self.home_dir / TIMINGS).open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        return expected


if __name__ == "__main__":
    raise SystemExit(_worker_main(__import__("sys").argv[1:]))
