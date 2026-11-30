"""File-descriptor regression for the 2026-11-30 EMFILE incident.

Run 2026-11-30: `ctgate predict` ran TotalSegmentator in its own process; every call left file
descriptors open (nnU-Net's per-call multiprocessing), and from case 73 of 128 every case
failed with `OSError: [Errno 24] Too many open files` (macOS default limit 256). Fixes tested
here, all with fake models on synthetic volumes (no TotalSegmentator, no data):

- each TotalSegmentator task runs in a worker process: a worker that leaks descriptors leaves
  the predict process flat (the probe is first shown to see a leak when there is one);
- `ctgate predict` over many cases keeps its own descriptor count flat;
- resource exhaustion stops predict before run_completed (resumable), instead of recording
  every remaining case as failed;
- a worker that hit EMFILE surfaces as OSError(EMFILE), so predict stops on it too.
"""

from __future__ import annotations

import errno
import json
import os
import sys
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
from typer.testing import CliRunner

from ctgate import cli
from ctgate.hashing import sha256_file
from ctgate.ledger import ledger as L
from ctgate.models import totalseg as ts
from phantoms import add_torso, blank, make_config_dir
from test_cli_predict import PhantomAdapter, _to_sitk

runner = CliRunner()
LEAK_PER_CALL = 20  # descriptors a fake "library" call leaves open
N_CASES = 12  # x 2 tasks x 20 = 480 leaked descriptors if run in-process: above macOS's 256
SLACK = 2  # flat = no growth beyond this after the first case (lazy one-off opens)


def open_fds() -> int:
    """Open file descriptors of this process (/dev/fd: macOS; a link to /proc/self/fd on Linux)."""
    return len(list(Path("/dev/fd").iterdir()))


# A stand-in for `python -m ctgate.models.totalseg segment ...`: leaks descriptors like the
# real library did, writes the masks TotalSegmentator would, then the result JSON.
FAKE_SEGMENT_WORKER = f"""
import argparse, json, os, sys
from pathlib import Path
import nibabel as nib, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("stage"); ap.add_argument("--ct"); ap.add_argument("--out-dir", type=Path)
ap.add_argument("--task"); ap.add_argument("--home"); ap.add_argument("--device")
ap.add_argument("--out", type=Path); ap.add_argument("--roi", nargs="*")
a = ap.parse_args()
leaked = [os.pipe() for _ in range({LEAK_PER_CALL // 2})]  # never closed
names = ["vertebrae_L3"] if a.task == "total" else ["skeletal_muscle", "subcutaneous_fat",
                                                     "torso_fat"]
a.out_dir.mkdir(parents=True, exist_ok=True)
for n in names:
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), np.eye(4)), a.out_dir / f"{{n}}.nii.gz")
a.out.write_text(json.dumps({{"task": a.task, "masks": names}}))
"""


def _fake_adapter(tmp_path: Path) -> ts.TotalSegmentatorAdapter:
    adapter = ts.TotalSegmentatorAdapter(tmp_path / "home", "cpu", ["vertebrae_L3"])
    adapter.home_dir.mkdir()
    adapter._info = {"name": adapter.name, "weights_sha256": "f" * 64}  # skip the real preflight
    return adapter


def _ct(path: Path, seed: int) -> Path:
    arr = np.random.default_rng(seed).integers(-100, 100, (8, 8, 8)).astype(np.int16)
    nib.save(nib.Nifti1Image(arr, np.eye(4)), path)
    return path


def test_probe_sees_a_leak_when_there_is_one() -> None:
    """The fd probe is sensitive: an in-process call that leaks is visible at once."""
    before = open_fds()
    leaked = [os.pipe() for _ in range(LEAK_PER_CALL // 2)]
    try:
        assert open_fds() - before == LEAK_PER_CALL
    finally:
        for r, w in leaked:
            os.close(r)
            os.close(w)
    assert open_fds() == before


def test_totalseg_tasks_in_worker_processes_keep_predict_flat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ts.LICENSE_ENV, "test-key")
    monkeypatch.setattr(
        ts, "_worker_cmd", lambda *args: [sys.executable, "-c", FAKE_SEGMENT_WORKER, *args]
    )
    adapter = _fake_adapter(tmp_path)
    counts = []
    for i in range(N_CASES):
        ct = _ct(tmp_path / f"ct{i}.nii.gz", i)
        masks = adapter.predict(ct, tmp_path / "pred" / f"c{i}")
        assert all(p.is_file() for p in masks.values())
        counts.append(open_fds())
    # Each case ran 2 worker processes that each leaked LEAK_PER_CALL descriptors.
    assert max(counts) - counts[0] <= SLACK, counts


def test_worker_that_hit_emfile_is_an_oserror(tmp_path: Path) -> None:
    """EMFILE inside a worker reaches predict as OSError(EMFILE): predict then stops instead
    of recording every later case as failed."""
    cmd = [sys.executable, "-c", "raise OSError(24, 'Too many open files')"]
    with pytest.raises(OSError) as exc:
        ts.run_worker(cmd, tmp_path / "never.json")
    assert exc.value.errno == errno.EMFILE
    assert cli.environment_error(RuntimeError("wrapped")) is None
    wrapped = RuntimeError("case failed")
    wrapped.__cause__ = exc.value
    assert cli.environment_error(wrapped) is exc.value


# --------------------------------------------------------------------------- ctgate predict

RUN = "run-fd"


class FdRecordingAdapter(PhantomAdapter):
    """Phantom model that records the predict process's open descriptors at every case, and
    can raise EMFILE from a given case on (like the 2026-11-30 run)."""

    def __init__(self, emfile_from: int | None = None) -> None:
        super().__init__()
        self.counts: list[int] = []
        self.emfile_from = emfile_from

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        self.counts.append(open_fds())
        if self.emfile_from is not None and len(self.counts) > self.emfile_from:
            raise OSError(errno.EMFILE, "Too many open files")
        return super().predict(ct, out_dir)


@pytest.fixture
def many(tmp_path: Path) -> dict[str, Any]:
    data = tmp_path / "data"
    (data / "imgs").mkdir(parents=True)
    rows = []
    for i in range(N_CASES * 2):
        hu = add_torso(blank())
        sitk.WriteImage(_to_sitk(hu.astype(np.int16)), str(data / "imgs" / f"c{i}.nii.gz"))
        rows.append({"dataset": "ph", "case_id": f"c{i:03d}", "image_path": f"imgs/c{i}.nii.gz"})
    cfg = make_config_dir(tmp_path, data)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    ledger, runs = tmp_path / "ledger.jsonl", tmp_path / "runs"
    common = ["--config-dir", str(cfg), "--ledger", str(ledger)]
    res = runner.invoke(cli.app, ["gate", "declare", "--run-id", RUN, "--actor", "nina", *common])
    assert res.exit_code == 0, res.output
    L.append(
        ledger,
        event="manifest_locked",
        actor="nina",
        run_id=RUN,
        data_manifest_sha256=sha256_file(manifest),
        payload={"dataset": "ph", "manifest_path": str(manifest)},
    )
    e = {"cfg": cfg, "ledger": ledger, "runs": runs}
    assert _invoke(e, "qc").exit_code == 0
    return e


def _invoke(e: dict[str, Any], *extra: str) -> Any:
    opts = ["--config-dir", str(e["cfg"]), "--ledger", str(e["ledger"])]
    return runner.invoke(cli.app, [*extra, "--run", RUN, *opts, "--runs-dir", str(e["runs"])])


def test_predict_over_many_cases_keeps_open_fds_flat(
    many: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = FdRecordingAdapter()
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: model)
    res = _invoke(many, "predict", "--model", "totalseg")
    assert res.exit_code == 0, res.output
    assert len(model.counts) == N_CASES * 2
    assert max(model.counts) - model.counts[0] <= SLACK, model.counts


def test_resource_exhaustion_stops_predict_resumably(
    many: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """EMFILE from case 4 on: predict stops (exit 5) with no run_completed and keeps the 3
    finished cases; once the cause is fixed, the same command resumes and completes."""
    broken = FdRecordingAdapter(emfile_from=3)
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: broken)
    res = _invoke(many, "predict", "--model", "totalseg")
    assert res.exit_code == cli.EXIT_ENVIRONMENT, res.output
    assert "predict stopped" in res.output and "re-run the same command" in res.output
    assert len(broken.counts) == 4  # stopped at the first EMFILE, did not fail 20 more cases
    events = [e["event"] for e in L.read_entries(many["ledger"])]
    assert "run_started" in events and "run_completed" not in events

    fixed = FdRecordingAdapter()
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: fixed)
    res = _invoke(many, "predict", "--model", "totalseg")
    assert res.exit_code == 0, res.output
    done = L.latest_event(L.read_entries(many["ledger"]), RUN, "run_completed")
    assert done is not None
    assert done["payload"]["readout_status"].get("prediction_failed", 0) == 0
    assert json.loads(json.dumps(done["payload"]))["n_cases"] == N_CASES * 2
