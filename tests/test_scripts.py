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
