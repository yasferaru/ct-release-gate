"""`ctgate qc --run RUN` end to end on synthetic NIfTI phantoms."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
from typer.testing import CliRunner

from ctgate.cli import app
from ctgate.hashing import sha256_file
from ctgate.ledger import ledger as L
from phantoms import REPO_CONFIG, SPACING, add_torso, blank, make_config_dir

runner = CliRunner()
RUN = "run-qc-1"


def _write_nifti(hu: np.ndarray, path: Path) -> None:
    img = sitk.GetImageFromArray(np.transpose(hu, (2, 1, 0)).astype(np.int16))
    img.SetSpacing(SPACING)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path))


@pytest.fixture
def setup(tmp_path: Path) -> dict[str, Path]:
    data_root = tmp_path / "data"
    _write_nifti(add_torso(blank()), data_root / "imgs" / "clean.nii.gz")
    _write_nifti(add_torso(blank(), r=75), data_root / "imgs" / "trunc.nii.gz")

    cfg = make_config_dir(tmp_path, data_root)

    manifest = tmp_path / "manifests" / "phantom.csv"
    manifest.parent.mkdir()
    pd.DataFrame(
        [
            {"dataset": "phantom", "case_id": "c1", "image_path": "imgs/clean.nii.gz"},
            {"dataset": "phantom", "case_id": "c2", "image_path": "imgs/trunc.nii.gz"},
            {"dataset": "phantom", "case_id": "c3", "image_path": "imgs/absent.nii.gz"},
        ]
    ).to_csv(manifest, index=False)
    return {
        "cfg": cfg,
        "manifest": manifest,
        "ledger": tmp_path / "ledger.jsonl",
        "runs": tmp_path / "runs",
    }


def _declare_and_lock(s: dict[str, Path]) -> None:
    res = runner.invoke(
        app,
        [
            "gate",
            "declare",
            "--run-id",
            RUN,
            "--actor",
            "nina",
            "--config-dir",
            str(s["cfg"]),
            "--ledger",
            str(s["ledger"]),
        ],
    )
    assert res.exit_code == 0, res.output
    L.append(
        s["ledger"],
        event="manifest_locked",
        actor="nina",
        run_id=RUN,
        data_manifest_sha256=sha256_file(s["manifest"]),
        payload={"dataset": "phantom", "manifest_path": str(s["manifest"])},
    )


def _qc(s: dict[str, Path]) -> object:
    return runner.invoke(
        app,
        [
            "qc",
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


def test_qc_cli_end_to_end(setup: dict[str, Path]) -> None:
    _declare_and_lock(setup)
    res = _qc(setup)
    assert res.exit_code == 0, res.output

    df = pd.read_parquet(setup["runs"] / RUN / "qc.parquet")
    routes = df.groupby("case_id")["route"].first().to_dict()
    assert routes == {"c1": "retain", "c2": "exclude", "c3": "exclude"}
    assert set(df["l3_source"]) == {"provisional"}
    q4 = df[(df.case_id == "c1") & (df.flag == "Q4_missing_slices")].iloc[0]
    assert json.loads(q4.evidence_json)["assessable"] is False  # NIfTI input
    q5 = df[(df.case_id == "c1") & (df.flag == "Q5_contrast_phase")].iloc[0]
    assert (q5.value_str, q5.severity) == ("unknown", "none")
    assert (setup["runs"] / RUN / "qc_thumbs" / "phantom__c2.png").is_file()
    assert not (setup["runs"] / RUN / "qc_thumbs" / "phantom__c1.png").exists()

    last = L.read_entries(setup["ledger"])[-1]
    assert last["event"] == "qc_completed"
    assert last["payload"]["routes"] == {"retain": 1, "review": 0, "exclude": 2}
    assert last["payload"]["qc_parquet_sha256"] == sha256_file(setup["runs"] / RUN / "qc.parquet")
    assert L.verify(setup["ledger"]).ok


def test_qc_refuses_if_qc_yaml_changed_after_declare(setup: dict[str, Path]) -> None:
    _declare_and_lock(setup)
    qc = setup["cfg"] / "qc.yaml"
    qc.write_text(qc.read_text().replace("window_fraction: 0.4", "window_fraction: 0.5"))
    res = _qc(setup)
    assert res.exit_code == 1
    assert "differs from the version declared" in res.output


def test_qc_refuses_if_manifest_changed_after_lock(setup: dict[str, Path]) -> None:
    _declare_and_lock(setup)
    with setup["manifest"].open("a") as fh:
        fh.write("phantom,c4,imgs/clean.nii.gz\n")
    res = _qc(setup)
    assert res.exit_code == 1
    assert "changed since manifest_locked" in res.output


def test_qc_refuses_without_declaration(setup: dict[str, Path]) -> None:
    L.append(
        setup["ledger"],
        event="manifest_locked",
        actor="nina",
        run_id=RUN,
        data_manifest_sha256=sha256_file(setup["manifest"]),
        payload={"manifest_path": str(setup["manifest"])},
    )
    res = _qc(setup)
    assert res.exit_code == 1
    assert "no thresholds_declared" in res.output


def test_qc_refuses_qc_yaml_with_nulls(setup: dict[str, Path]) -> None:
    import yaml

    qc = yaml.safe_load((REPO_CONFIG / "qc.yaml").read_text())
    qc["flags"]["Q3"]["metal_volume_hard_mm3"] = None
    (setup["cfg"] / "qc.yaml").write_text(yaml.safe_dump(qc))
    res = _qc(setup)
    assert res.exit_code == 2
    assert "incomplete or invalid" in res.output
