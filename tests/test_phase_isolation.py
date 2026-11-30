"""Q5 phase estimator process isolation (regression for the 2026-11-30 incident).

`ctgate qc` segfaulted in libomp: torch, xgboost and scikit-learn each brought their own OpenMP
runtime into one process. The estimator now runs its torch half and its xgboost half in
separate worker processes with one runtime each; the QC process loads none. Synthetic inputs;
the two environment checks are skipped where TotalSegmentator / xgboost are not installed.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ctgate.models import totalseg as ts
from ctgate.models.base import AdapterSetupError

REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")
FAKE_PHASE_SOURCE = """
import xgboost
from totalsegmentator.python_api import totalsegmentator

def pi_time_to_phase(pi_time: float) -> str:
    if pi_time < 10:
        return "native", 1.0
    elif pi_time < 60:
        return "arterial_late", 0.7
    else:
        return "portal_venous", 1.0

def get_ct_contrast_phase(ct_img):
    organs = ["liver", "aorta"]
    organs_hn = ["internal_carotid_artery_right"]
"""


def _py(code: str, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "KMP_DUPLICATE_LIB_OK"}
    env["PYTHONPATH"] = REPO_SRC
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout
    )


def test_phase_definitions_read_from_source_without_executing_it() -> None:
    d = ts.phase_definitions(FAKE_PHASE_SOURCE)  # its imports are never executed
    assert d["organs"] == ["liver", "aorta"] and d["organs_hn"] == ["internal_carotid_artery_right"]
    assert d["pi_time_to_phase"](75.0) == ("portal_venous", 1.0)
    assert d["pi_time_to_phase"](30.0) == ("arterial_late", 0.7)
    with pytest.raises(AdapterSetupError, match="not found"):
        ts.phase_definitions("def something_else(): pass")


@pytest.mark.skipif(importlib.util.find_spec("totalsegmentator") is None, reason="not installed")
def test_phase_definitions_of_the_installed_totalsegmentator() -> None:
    src = (ts.totalseg_package_dir() / ts.PHASE_SOURCE).read_text()
    d = ts.phase_definitions(src)
    assert len(d["organs"]) == 16 and len(d["organs_hn"]) == 4  # 20 classifier features
    assert d["pi_time_to_phase"](74.75) == ("portal_venous", 1.0)
    assert d["pi_time_to_phase"](120.0) == ("portal_venous", 0.3)  # never "late"


def test_classify_phase_matches_totalsegmentator_aggregation() -> None:
    class Fold:
        def __init__(self, v: float) -> None:
            self.v = v

        def predict(self, x: list[list[float]]) -> list[float]:
            assert len(x[0]) == 3  # 2 organs + 1 head-neck feature (0.0 without brain)
            return [self.v]

    defs = ts.phase_definitions(FAKE_PHASE_SOURCE)
    stats = {"liver": {"intensity": 100.0}, "aorta": {"intensity": 150.0}}
    r = ts.classify_phase(stats, defs, {i: Fold(v) for i, v in enumerate([70.0, 80.0])})
    assert r == {"pi_time": 75.0, "phase": "portal_venous", "probability": 1.0,
                 "pi_time_min": 70.0, "pi_time_max": 80.0, "stddev": 5.0}  # fmt: skip


def test_single_openmp_guard_refuses_two_runtimes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ts, "openmp_runtimes", lambda: ["/a/torch/lib/libomp.dylib"])
    ts.assert_single_openmp("x")
    two = ["/a/torch/lib/libomp.dylib", "/opt/homebrew/lib/libomp.dylib"]
    monkeypatch.setattr(ts, "openmp_runtimes", lambda: two)
    with pytest.raises(RuntimeError, match="2 OpenMP runtimes"):
        ts.assert_single_openmp("phase-segment")


QC_PROCESS_CHECK = """
import json, sys
from pathlib import Path
import ctgate.cli, ctgate.qc.routing
from ctgate.models import totalseg as ts

home = Path(sys.argv[1])
(home / 'config.json').write_text(json.dumps({'send_usage_stats': False}))
for d in ts.weight_dirs(home / 'nnunet' / 'results', [ts.PHASE_TASK_ID]):
    d.mkdir(parents=True)

def fake_worker(cmd, out, timeout_s=0):
    stage = cmd[cmd.index('-m') + 2]
    return {
        'phase-check': {'xgboost': 'x', 'classifier_sha256': 'c',
                        'openmp_runtimes': ['/a/b/c/libomp.dylib']},
        'phase-segment': {'stats': {'brain': {'volume': 0.0}}},
        'phase-classify': {'phase': 'portal_venous', 'probability': 1.0, 'pi_time': 70.0},
    }[stage]

ts.run_worker = fake_worker
est = ts.TotalSegPhaseEstimator(home, 'mps')
est.version_info()                       # the pre-fix code imported xgboost here
assert 'xgboost' not in sys.modules and not ts.openmp_runtimes(), 'version_info loaded it'
r = est(home / 'ct.nii.gz')              # ... and torch + xgboost here
assert r.phase == 'portal_venous', r
bad = [m for m in ('torch', 'xgboost', 'sklearn') if m in sys.modules]
assert not bad and not ts.openmp_runtimes(), (bad, ts.openmp_runtimes())
print('ok')
"""


@pytest.mark.skipif(importlib.util.find_spec("totalsegmentator") is None, reason="not installed")
def test_qc_process_loads_no_torch_xgboost_or_openmp(tmp_path: Path) -> None:
    """The process that runs `ctgate qc` (version_info + one estimate, workers faked) must never
    import torch, xgboost or scikit-learn, nor hold any OpenMP runtime."""
    env = {k: v for k, v in os.environ.items() if k != "KMP_DUPLICATE_LIB_OK"}
    env["PYTHONPATH"] = REPO_SRC
    r = subprocess.run(
        [sys.executable, "-c", QC_PROCESS_CHECK, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]


def test_crashing_phase_worker_is_an_unknown_phase_not_a_crashed_qc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A worker killed by SIGSEGV (the 2026-11-30 failure mode) becomes Q5 'unknown' with the
    reason; the QC process survives and the case is not excluded."""
    from ctgate.qc.routing import qc_case
    from phantoms import clean, filled_qc_config

    segv = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGSEGV)"]
    monkeypatch.setattr(ts, "_worker_cmd", lambda *_a: segv)
    est = ts.TotalSegPhaseEstimator(tmp_path, "mps")
    est._info = {"name": "totalseg_get_phase"}  # skip the real preflight
    with pytest.raises(RuntimeError, match="SIGSEGV"):
        ts.run_worker(segv, tmp_path / "never.json")
    case = qc_case(clean(), filled_qc_config(), dataset="d", case_id="c",
                   phase_estimator=est, image_path=tmp_path / "ct.nii.gz")  # fmt: skip
    q5 = next(f for f in case.flags if f.flag == "Q5_contrast_phase")
    assert case.route == "retain" and q5.value == "unknown"
    assert "SIGSEGV" in " ".join(q5.evidence["tried"])


def _xgboost_loads() -> bool:
    if importlib.util.find_spec("xgboost") is None:
        return False
    return _py("import xgboost", timeout=120).returncode == 0


@pytest.mark.skipif(
    importlib.util.find_spec("totalsegmentator") is None or not _xgboost_loads(),
    reason="TotalSegmentator / xgboost (with libomp) not installed",
)
def test_classify_worker_has_exactly_one_openmp_runtime(tmp_path: Path) -> None:
    out = tmp_path / "check.json"
    info = ts.run_worker(ts._worker_cmd("phase-check", "--out", str(out)), out, 300)
    assert len(info["openmp_runtimes"]) == 1, info["openmp_runtimes"]
    assert not info["torch_loaded"] and not info["sklearn_loaded"]


@pytest.mark.skipif(
    importlib.util.find_spec("nnunetv2") is None or importlib.util.find_spec("torch") is None,
    reason="TotalSegmentator's inference stack not installed",
)
def test_segment_worker_imports_keep_one_openmp_runtime() -> None:
    """The torch side, with nnU-Net's inference imports (which pull in scikit-learn's KFold),
    holds only torch's OpenMP runtime once the training-only sklearn import is stubbed."""
    r = _py(
        "from ctgate.models.totalseg import _stub_training_only_sklearn, openmp_runtimes; "
        "_stub_training_only_sklearn(); "
        "import torch, nnunetv2.inference.predict_from_raw_data; "
        "import nnunetv2.utilities.crossval_split; "
        "from totalsegmentator.python_api import totalsegmentator; "
        "rt = openmp_runtimes(); assert len(rt) <= 1, rt; print('ok', rt)",
        timeout=600,
    )
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]
