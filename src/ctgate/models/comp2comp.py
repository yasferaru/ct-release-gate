"""Comp2Comp adapter (architecture §3). Launcher only: no Comp2Comp import anywhere in ctgate.

CLAUDE.md rule 5: Comp2Comp, its nnU-Net v1 and its TotalSegmentator fork are imported ONLY by
`scripts/comp2comp_runner.py`, which runs inside Comp2Comp's own Python 3.9 environment
(`<comp2comp_env>/venv`) by subprocess. This adapter checks the environment and weights,
launches the runner, and reads the NIfTI masks and JSON summary it writes.

Licences: Comp2Comp code Apache-2.0; stanford_spine and multilevel_muscle_adipose_tissue
weights Apache-2.0 (config/comp2comp_weights.yaml). stanford_spine was trained on
TotalSegmentator data, so its R6 result is never valid evidence (version_info declares it).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ctgate.data.ingest import record_tolerated
from ctgate.hashing import canonical_json, sha256_file, tree_sha256
from ctgate.models.base import (
    AdapterSetupError,
    case_stamp,
    estimate_remaining_seconds,
    finished_outputs,
    mark_finished,
)

NAME = "comp2comp-stanford"
R6_NOTE = "not valid evidence: training overlap with TotalSegmentator dataset"
OUTPUT_CLASSES = ("vertebrae_L3", "skeletal_muscle", "subcutaneous_fat")
EXTRA_CLASSES = ("comp2comp_imat", "comp2comp_vat", "spine_seg")
TIMINGS = "timings.jsonl"
DEVIATIONS = (
    "spine weights: louisblankemeier/stanford_spine (Apache-2.0) instead of Comp2Comp's "
    "default spine_v1 (no licence); checkpoint model_best (training stopped before 'final')",
    "muscle/fat model applied to every axial slice, not only the T12-L5 centroid slices",
    "skeletal_muscle = Comp2Comp muscle + IMAT (SAROS and TotalSegmentator include "
    "intermuscular fat in muscle)",
    "run on CPU: nnU-Net v1 in Comp2Comp's environment has no MPS path",
)
# Shown in the report's limitations whenever this model is the one evaluated.
REPORT_LIMITATIONS = (
    "Comp2Comp's muscle/fat model is designed for one axial slice per vertebral level "
    "(T12-L5 centroids). Here it is applied to every slice and scored on every annotated SAROS "
    "slice, outside its intended use, so its SAROS scores (R1-R4) may understate it.",
    "Comp2Comp's R6 result is not valid evidence: its spine model (stanford_spine) was trained "
    "on TotalSegmentator data, so R6 never counts toward the verdict for this model.",
)


class Comp2CompAdapter:
    name = NAME

    def __init__(
        self,
        env_dir: Path,
        weights_cfg: dict[str, Any],
        runner: Path,
        *,
        max_direction_deviation: float,
        timeout_s: int = 7200,
        seed_s_per_megavoxel: float | None = None,
    ) -> None:
        self.env_dir = env_dir.expanduser()
        self.python = self.env_dir / "venv" / "bin" / "python"
        self.models_dir = self.env_dir / "models"
        self.weights_cfg = weights_cfg
        self.runner = runner.resolve()
        self.max_direction_deviation = max_direction_deviation
        self.timeout_s = timeout_s
        self.seed_s_per_megavoxel = seed_s_per_megavoxel
        self._info: dict[str, Any] | None = None

    def installed_dirs(self) -> dict[str, Path]:
        spine, mf = self.weights_cfg["spine"], self.weights_cfg["muscle_fat"]
        nn = spine["nnunet"]
        return {
            "spine": self.models_dir
            / f".{spine['model_name']}"
            / "nnunet/results/nnUNet/3d_fullres"
            / nn["task_dir"]
            / f"{nn['trainer']}__{nn['plans']}",
            "muscle_fat": self.models_dir / mf["install_dir"],
        }

    def preflight(self) -> dict[str, str]:
        """Refuse unless the env, the runner and the verified weights from
        setup_comp2comp.py are present and unchanged. Returns {component: folder SHA-256}."""
        if not self.python.is_file():
            raise AdapterSetupError(f"Comp2Comp environment not found: {self.python}")
        if not self.runner.is_file():
            raise AdapterSetupError(f"Comp2Comp runner script not found: {self.runner}")
        manifest = self.env_dir / "weights_manifest.json"
        if not manifest.is_file():
            raise AdapterSetupError(
                f"{manifest} not found. Run `python scripts/setup_comp2comp.py` once "
                "(downloads are not allowed at run time)."
            )
        recorded = json.loads(manifest.read_text())["installed_tree_sha256"]
        found = {}
        for key, folder in self.installed_dirs().items():
            if not folder.is_dir():
                raise AdapterSetupError(f"weights missing: {folder}; run setup_comp2comp.py")
            found[key] = tree_sha256([folder])
            if found[key] != recorded.get(key):
                raise AdapterSetupError(
                    f"{key} weights changed since setup_comp2comp.py verified them ({folder})"
                )
        return found

    def _package_version(self) -> str:
        src = self.env_dir / "src"
        pkg = "unknown"
        pkg_info = src / "comp2comp.egg-info" / "PKG-INFO"
        if pkg_info.is_file():
            for line in pkg_info.read_text().splitlines():
                if line.startswith("Version:"):
                    pkg = line.split(":", 1)[1].strip()
        try:
            commit = subprocess.run(
                ["git", "-C", str(src), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            commit = "unknown"
        return f"{pkg}+git.{commit}"

    def version_info(self) -> dict[str, Any]:
        if self._info is None:
            trees = self.preflight()
            spine, mf = self.weights_cfg["spine"], self.weights_cfg["muscle_fat"]
            runner_sha = sha256_file(self.runner)
            self._info = {
                "name": self.name,
                "version": self._package_version(),
                # installed weights + label mapping + runner code: everything that decides
                # what the masks are. A change to any of them invalidates cached predictions.
                "weights_sha256": hashlib.sha256(
                    canonical_json(
                        {"installed": trees, "spine_config": spine, "runner_sha256": runner_sha}
                    )
                ).hexdigest(),
                "weights": {
                    k: {
                        "repo": part["repo"],
                        "revision": part["revision"],
                        "licence": part["licence"],
                        "installed_tree_sha256": trees[k],
                    }
                    for k, part in (("spine", spine), ("muscle_fat", mf))
                },
                "runner_sha256": runner_sha,
                "licence": "Comp2Comp code Apache-2.0; spine and muscle/fat weights Apache-2.0",
                "device": "cpu",
                "deviations": list(DEVIATIONS),
                "report_limitations": list(REPORT_LIMITATIONS),
                # R6 is scored on the TotalSegmentator test split; stanford_spine was trained
                # on TotalSegmentator data (model card), so R6 never counts for this model.
                "training_overlap": {"totalseg_test": R6_NOTE},
            }
        return self._info

    # ------------------------------------------------------------------ resume + estimate

    def _expected(self, out_dir: Path) -> dict[str, Path]:
        return {c: out_dir / f"{c}.nii.gz" for c in (*OUTPUT_CLASSES, *EXTRA_CLASSES)}

    def is_finished(self, ct: Path, out_dir: Path) -> bool:
        stamp = case_stamp(ct, self.version_info()["weights_sha256"])
        return finished_outputs(out_dir, stamp, self._expected(out_dir))

    def _history(self) -> list[dict[str, float]]:
        f = self.env_dir / TIMINGS
        if not f.is_file():
            return []
        return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]

    def estimate_seconds(self, cases: Sequence[tuple[Path, Path]]) -> tuple[int, float | None]:
        """(cases still to run, estimated seconds) for [(ct, out_dir), ...]."""
        import nibabel as nib

        todo = [ct for ct, out in cases if ct.is_file() and not self.is_finished(ct, out)]
        voxels = [_prod(nib.load(str(ct)).shape[:3]) for ct in todo]
        return len(todo), estimate_remaining_seconds(
            voxels, self._history(), self.seed_s_per_megavoxel
        )

    # ------------------------------------------------------------------ predict

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        info = self.version_info()
        expected = self._expected(out_dir)
        stamp = case_stamp(ct, info["weights_sha256"])
        if finished_outputs(out_dir, stamp, expected):
            self._report_tolerance(ct, out_dir)
            return expected
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.python),
            "-I",  # isolated: no user site, script dir not on sys.path
            str(self.runner),
            "--ct",
            str(ct),
            "--out",
            str(out_dir),
            "--models",
            str(self.models_dir),
            "--spine",
            json.dumps(self.weights_cfg["spine"]),
            "--max-direction-deviation",
            repr(self.max_direction_deviation),
        ]
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.env_dir),
            "TF_CPP_MIN_LOG_LEVEL": "3",
            "HF_HUB_OFFLINE": "1",
            "PYTHONHASHSEED": "0",
        }
        log = out_dir / "comp2comp_runner.log"
        t0 = time.time()
        with log.open("w") as fh:
            res = subprocess.run(
                cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=self.timeout_s
            )
        if res.returncode != 0:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
            raise RuntimeError(
                f"Comp2Comp runner failed (exit {res.returncode}); see {log}\n{tail}"
            )
        missing = [k for k, p in expected.items() if not p.is_file()]
        if missing:
            raise RuntimeError(f"Comp2Comp runner produced no mask for {missing}; see {log}")
        mark_finished(out_dir, stamp, expected)
        self._record_timing(ct, time.time() - t0)
        self._report_tolerance(ct, out_dir)
        return expected

    def _record_timing(self, ct: Path, seconds: float) -> None:
        import nibabel as nib

        row = {"runtime_s": round(seconds, 1), "voxels": _prod(nib.load(str(ct)).shape[:3])}
        with (self.env_dir / TIMINGS).open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    def _report_tolerance(self, ct: Path, out_dir: Path) -> None:
        summary = out_dir / "comp2comp_summary.json"
        if summary.is_file():
            dev = float(json.loads(summary.read_text()).get("input_direction_deviation_removed", 0))
            if dev > 1e-6:
                record_tolerated(ct, dev, "comp2comp runner: nearest orthonormal rotation")


def _prod(shape: Sequence[int]) -> int:
    out = 1
    for s in shape:
        out *= int(s)
    return out
