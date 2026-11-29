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


class TotalSegPhaseEstimator:
    """Q5 fallback: TotalSegmentator's totalseg_get_phase, offline, on a declared device.

    Returns a `PhaseEstimate` per scan (estimator label, its probability, pi time). Never
    downloads: if the scan contains brain, totalseg_get_phase would run the head-neck model
    (task 776); unless that is installed the scan gets no estimate, with the reason."""

    def __init__(self, home_dir: Path, device: str) -> None:
        self.home_dir = home_dir.expanduser()
        self.weights_root = self.home_dir / "nnunet" / "results"
        self.device = device
        self._info: dict[str, Any] | None = None

    def preflight(self) -> None:
        """Refuse unless xgboost loads and the task 297 weights are installed, stats off."""
        problem = usage_stats_problem(self.home_dir)
        if problem:
            raise AdapterSetupError(problem)
        try:
            # Before torch (totalseg_get_phase's own order): on Apple Silicon, unpickling its
            # xgboost models after torch has loaded can segfault.
            import xgboost  # noqa: F401
        except Exception as exc:  # ImportError, or XGBoostError when libomp is missing
            raise AdapterSetupError(
                f"totalseg_get_phase needs xgboost (pinned in pyproject.toml), which does not "
                f"load: {type(exc).__name__}: {str(exc).strip().splitlines()[0]} "
                "(on macOS it needs the OpenMP runtime: `brew install libomp`)"
            ) from exc
        weights = weight_dirs(self.weights_root, [PHASE_TASK_ID])[0]
        if not weights.is_dir():
            raise AdapterSetupError(
                f"weights for task {PHASE_TASK_ID} ('total --fast') missing under "
                f"{self.weights_root}. Run scripts/setup_totalseg.py (no downloads at run time)."
            )

    def _headneck_installed(self) -> bool:
        return weight_dirs(self.weights_root, [HEADNECK_TASK_ID])[0].is_dir()

    def version_info(self) -> dict[str, Any]:
        if self._info is None:
            self.preflight()
            from importlib.resources import files

            classifier = (files("totalsegmentator") / PHASE_CLASSIFIER).read_bytes()
            self._info = {
                "name": "totalseg_get_phase",
                "totalsegmentator": pkg_version("totalsegmentator"),
                "xgboost": pkg_version("xgboost"),
                "torch": pkg_version("torch"),
                "task_id": PHASE_TASK_ID,
                "weights_sha256": tree_sha256(weight_dirs(self.weights_root, [PHASE_TASK_ID])),
                "classifier": PHASE_CLASSIFIER,
                "classifier_sha256": sha256_bytes(classifier),
                "device": self.device,
                "headneck_task_installed": self._headneck_installed(),
                "licence": "total --fast: open weights (TotalSegmentator, Apache-2.0)",
                "note": "model estimate of contrast phase, not a reference",
            }
        return self._info

    def __call__(self, ct: Path) -> PhaseEstimate:
        import nibabel as nib

        self.version_info()
        # Imports xgboost before python_api imports torch (see preflight).
        from totalsegmentator.bin.totalseg_get_phase import get_ct_contrast_phase
        from totalsegmentator.python_api import totalsegmentator

        img = nib.load(str(ct))
        with totalseg_env(self.home_dir):
            # Same call totalseg_get_phase makes, with the declared device.
            _, stats = totalsegmentator(
                img,
                None,
                ml=True,
                fast=True,
                save_lowres=True,
                statistics=True,
                roi_subset=None,
                statistics_exclude_masks_at_border=False,
                quiet=True,
                stats_aggregation="median",
                device=self.device,
            )
            brain_mm3 = float(stats["brain"]["volume"])
            if brain_mm3 > HEADNECK_BRAIN_MM3 and not self._headneck_installed():
                return PhaseEstimate(
                    phase=None,
                    detail={"brain_volume_mm3": brain_mm3},
                    unavailable=(
                        f"scan contains brain ({brain_mm3:.0f} mm^3): totalseg_get_phase would "
                        f"run the headneck_bones_vessels model (task {HEADNECK_TASK_ID}), which "
                        "is not installed"
                    ),
                )
            result: dict[str, Any] = {}
            for step in get_ct_contrast_phase(
                img, existing_stats=stats, quiet=True, device=self.device
            ):
                result = step.get("result", result)
        if not result:
            raise RuntimeError("totalseg_get_phase returned no result")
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
        from totalsegmentator.python_api import totalsegmentator

        out.mkdir(parents=True, exist_ok=True)
        with totalseg_env(self.home_dir):
            totalsegmentator(
                ct,
                out,
                task=task,
                roi_subset=roi_subset,
                device=self.device,
                license_number=self.licence_key() if task == "tissue_types" else None,
                quiet=True,
            )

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
