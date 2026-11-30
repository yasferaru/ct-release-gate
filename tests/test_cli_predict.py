"""`ctgate predict` end to end with a fake adapter on synthetic NIfTI phantoms."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
from typer.testing import CliRunner

from ctgate import cli
from ctgate.hashing import sha256_file
from ctgate.ledger import ledger as L
from ctgate.models.base import AdapterSetupError
from phantoms import MUSCLE, SPACING, add_torso, blank, make_config_dir

runner = CliRunner()
RUN = "run-pred-1"
L3_SLICES = (12, 16)


def _to_sitk(arr: np.ndarray, like: sitk.Image | None = None) -> sitk.Image:
    img = sitk.GetImageFromArray(np.transpose(arr, (2, 1, 0)))
    if like is not None:
        img.CopyInformation(like)
    else:
        img.SetSpacing(SPACING)
    return img


class PhantomAdapter:
    """'Segments' the phantom by HU: muscle ring, fat core, and a fixed L3 block."""

    name = "phantom-seg"

    def __init__(self, with_l3: bool = True) -> None:
        self.with_l3 = with_l3

    def version_info(self) -> dict[str, Any]:
        return {"name": self.name, "version": "0.1", "weights_sha256": "d" * 64, "licence": "test"}

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        img = sitk.ReadImage(str(ct))
        hu = np.transpose(sitk.GetArrayFromImage(img), (2, 1, 0))
        l3 = np.zeros(hu.shape, np.uint8)
        if self.with_l3 and "nol3" not in ct.name:
            l3[60:68, 30:38, L3_SLICES[0] : L3_SLICES[1] + 1] = 1
        masks = {
            "skeletal_muscle": (hu == MUSCLE).astype(np.uint8),
            "subcutaneous_fat": (hu == -100).astype(np.uint8),
            "torso_fat": np.zeros(hu.shape, np.uint8),
            "vertebrae_L3": l3,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        out = {}
        for cls, arr in masks.items():
            out[cls] = out_dir / f"{cls}.nii.gz"
            sitk.WriteImage(_to_sitk(arr, img), str(out[cls]))
        return out


@pytest.fixture
def s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    data = tmp_path / "data"
    (data / "imgs").mkdir(parents=True)
    for name, hu in {"a": add_torso(blank()), "b_nol3": add_torso(blank(), r=30)}.items():
        sitk.WriteImage(_to_sitk(hu.astype(np.int16)), str(data / "imgs" / f"{name}.nii.gz"))
    cfg = make_config_dir(tmp_path, data)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "dataset": "ph",
                "case_id": "a",
                "image_path": "imgs/a.nii.gz",
                "gender": "m",
                "height_m": "1.80",
            },
            {
                "dataset": "ph",
                "case_id": "b",
                "image_path": "imgs/b_nol3.nii.gz",
                "gender": "f",
                "height_m": "",
            },
            {
                "dataset": "ph",
                "case_id": "c",
                "image_path": "imgs/absent.nii.gz",
                "gender": "f",
                "height_m": "",
            },
        ]
    ).to_csv(manifest, index=False)
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _cfg: PhantomAdapter())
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
    return {"cfg": cfg, "ledger": ledger, "runs": runs, "manifest": manifest}


def _invoke(s: dict[str, Path], *extra: str) -> Any:
    return runner.invoke(
        cli.app,
        [
            *extra,
            "--run",
            RUN,
            "--config-dir",
            str(s["cfg"]),
            "--ledger",
            str(s["ledger"]),
            "--runs-dir",
            str(s["runs"]),
        ],
    )


def test_predict_requires_qc_first(s: dict[str, Path]) -> None:
    res = _invoke(s, "predict")
    assert res.exit_code == 1 and "no qc_completed" in res.output


def test_predict_end_to_end(s: dict[str, Path]) -> None:
    assert _invoke(s, "qc").exit_code == 0
    res = _invoke(s, "predict", "--model", "totalseg")
    # case c has no image: run_completed is logged, but predict fails loudly (exit 4)
    assert res.exit_code == cli.EXIT_PREDICTIONS_FAILED, res.output
    assert "ERROR ph/c: prediction failed" in res.output
    assert "ERROR 1 of 3 predictions FAILED" in res.output

    df = pd.read_parquet(s["runs"] / RUN / "readout.parquet").set_index("case_id")
    assert df.loc["a", "status"] == "ok"
    assert (df.loc["a", "l3_z_lo"], df.loc["a", "l3_z_hi"]) == L3_SLICES
    # muscle ring of the r=40 phantom: pixels with 28 < d <= 40, area at 1x1 mm
    x, y = np.mgrid[:128, :128]
    d = np.hypot(x - 64, y - 64)
    ring_cm2 = ((d <= 40) & (d > 28)).sum() / 100.0
    assert df.loc["a", "sma_mean_cm2"] == pytest.approx(ring_cm2)
    assert df.loc["a", "smi_cm2_m2"] == pytest.approx(ring_cm2 / 1.8**2)
    assert df.loc["a", "sarcopenia_prado"] in (True, False)
    assert df.loc["b", "status"] == "l3_missing"
    assert pd.isna(df.loc["b", "smi_cm2_m2"]) and pd.isna(df.loc["b", "sarcopenia_prado"])
    assert df.loc["c", "status"] == "prediction_failed"  # absent image: reported, not dropped

    entries = L.read_entries(s["ledger"])
    started = next(e for e in entries if e["event"] == "run_started")
    completed = entries[-1]
    assert started["model"] == {"name": "phantom-seg", "version": "0.1", "weights_sha256": "d" * 64}
    assert started["payload"]["packages"]["numpy"]
    assert completed["event"] == "run_completed"
    assert completed["payload"]["readout_sha256"] == sha256_file(
        s["runs"] / RUN / "readout.parquet"
    )


def test_predict_limit_is_deterministic(s: dict[str, Path]) -> None:
    _invoke(s, "qc")
    res = _invoke(s, "predict", "--limit", "2")
    assert res.exit_code == 0, res.output
    started = next(e for e in L.read_entries(s["ledger"]) if e["event"] == "run_started")
    assert started["payload"]["case_ids"] == ["ph/a", "ph/b"]


def test_degraded_model_shrinks_sma(s: dict[str, Path]) -> None:
    _invoke(s, "qc")
    assert _invoke(s, "predict", "--model", "degraded", "--limit", "1").exit_code == 0
    df = pd.read_parquet(s["runs"] / RUN / "readout.parquet")
    x, y = np.mgrid[:128, :128]
    d = np.hypot(x - 64, y - 64)
    assert df.loc[0, "sma_mean_cm2"] < ((d <= 40) & (d > 28)).sum() / 100.0
    started = next(e for e in L.read_entries(s["ledger"]) if e["event"] == "run_started")
    assert started["model"]["name"] == "degraded-erode2-phantom-seg"


def test_second_predict_on_same_run_refused(s: dict[str, Path]) -> None:
    _invoke(s, "qc")
    assert _invoke(s, "predict").exit_code == cli.EXIT_PREDICTIONS_FAILED  # case c: no image
    res = _invoke(s, "predict")
    assert res.exit_code == 1 and "already completed" in res.output
    started = [e for e in L.read_entries(s["ledger"]) if e["event"] == "run_started"]
    assert len(started) == 1


class InterruptingAdapter(PhantomAdapter):
    """Stops the whole process (like Ctrl-C or a power cut) on the 2nd case."""

    calls = 0

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        InterruptingAdapter.calls += 1
        if InterruptingAdapter.calls == 2:
            raise KeyboardInterrupt
        return super().predict(ct, out_dir)


def test_interrupted_predict_resumes_without_second_run_started(
    s: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _invoke(s, "qc")
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: InterruptingAdapter())
    first = _invoke(s, "predict")
    assert first.exit_code != 0  # interrupted
    events = [e["event"] for e in L.read_entries(s["ledger"])]
    assert events.count("run_started") == 1 and "run_completed" not in events
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: PhantomAdapter())
    again = _invoke(s, "predict")
    assert again.exit_code == cli.EXIT_PREDICTIONS_FAILED, again.output  # case c: no image
    assert "resuming run" in again.output
    events = [e["event"] for e in L.read_entries(s["ledger"])]
    assert events.count("run_started") == 1 and events.count("run_completed") == 1
    assert L.verify(s["ledger"]).ok


def test_resume_with_a_different_model_is_refused(
    s: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _invoke(s, "qc")
    InterruptingAdapter.calls = 0
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: InterruptingAdapter())
    _invoke(s, "predict")

    class Other(PhantomAdapter):
        def version_info(self) -> dict[str, Any]:
            return {**super().version_info(), "weights_sha256": "e" * 64}

    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: Other())
    res = _invoke(s, "predict")
    assert res.exit_code == 1 and "different model or case list" in res.output


def test_adapter_setup_error_stops_before_run_started(
    s: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_cfg: Path) -> Any:
        raise AdapterSetupError("tissue_types needs TOTALSEG_LICENSE")

    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", broken)
    _invoke(s, "qc")
    res = _invoke(s, "predict")
    assert res.exit_code == 2 and "TOTALSEG_LICENSE" in res.output
    assert not any(e["event"] == "run_started" for e in L.read_entries(s["ledger"]))


def test_predict_refuses_if_readout_yaml_changed(s: dict[str, Path]) -> None:
    _invoke(s, "qc")
    p = s["cfg"] / "readout.yaml"
    p.write_text(p.read_text().replace("[-29, 150]", "[-30, 150]"))
    res = _invoke(s, "predict")
    assert res.exit_code == 1 and "readout.yaml differs" in res.output
