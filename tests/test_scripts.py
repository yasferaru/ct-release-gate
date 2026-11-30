"""Fresh-clone check: every script in scripts/ imports when run the way the README says,
`.venv/bin/python scripts/<name>.py`, with no PYTHONPATH and from outside the repo.

This failed once (ModuleNotFoundError: ctgate) because the editable install's .pth file had the
macOS `hidden` flag, which Python 3.11 skips; `make check-install` fixes that. Only the module's
top level runs here (imports, constants); no script's main() is called, nothing goes online.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = sorted((Path(__file__).resolve().parents[1] / "scripts").glob("*.py"))
LOAD = (
    "import importlib.util, sys; p = sys.argv[1]; "
    "s = importlib.util.spec_from_file_location('script_under_test', p); "
    "m = importlib.util.module_from_spec(s); s.loader.exec_module(m)"
)


@pytest.mark.parametrize("script", SCRIPTS, ids=[s.name for s in SCRIPTS])
def test_script_imports_without_pythonpath(script: Path, tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TOTALSEG_LICENSE")}
    res = subprocess.run(
        [sys.executable, "-c", LOAD, str(script)],
        cwd=tmp_path,  # not the repo: nothing is importable by accident
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, (
        f"{script.name} does not import from a fresh shell; run `make check-install`.\n"
        f"{res.stderr[-1500:]}"
    )


def _load_full_evaluation() -> Any:
    import importlib.util

    path = next(s for s in SCRIPTS if s.name == "run_full_evaluation.py")
    spec = importlib.util.spec_from_file_location("run_full_evaluation", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_full_evaluation_warns_on_low_open_file_limit() -> None:
    mod = _load_full_evaluation()
    msg, low = mod.open_files_message(256)
    assert low and "WARNING open-file limit is 256" in msg and "ulimit -n 4096" in msg
    assert mod.open_files_message(4096) == ("open-file limit: 4096", False)


def test_full_evaluation_reports_failed_predictions_from_the_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_full_evaluation()
    status = {"ok": 72, "prediction_failed": 56}
    events = {
        ("r1", "run_completed"): {"seq": 5, "payload": {"n_cases": 128, "readout_status": status}},
        ("r1", "gate_evaluated"): {
            "seq": 6,
            "payload": {"verdict": "NOT_RELEASABLE", "incomplete_reasons": ["56 of 128 failed"]},
        },
    }
    monkeypatch.setattr(mod, "has", lambda _led, run, event: events.get((run, str(event))))
    problems = mod.run_problems(Path("unused"), ["r1", "r2"])
    assert problems[0].startswith("r1: 56 of 128 predictions FAILED")
    assert "r1: run incomplete: 56 of 128 failed" in problems
    assert "r2: no run_completed" in problems
