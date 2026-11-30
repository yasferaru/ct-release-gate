"""End to end on SYNTHETIC phantoms: declare -> lock -> qc -> predict -> evaluate -> gate check
-> approve -> release -> rollback, for a good model and the degraded negative control.

The phantom "reference" equals what the good model predicts, so this proves the plumbing
and the negative control, not any real model's accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import yaml
from typer.testing import CliRunner

from ctgate import cli
from ctgate.hashing import sha256_file
from ctgate.ledger import ledger as L
from phantoms import MUSCLE, add_torso, blank, make_config_dir
from test_cli_predict import PhantomAdapter, _to_sitk

runner = CliRunner()
ANNOTATED = (0, 5, 10, 15, 20, 25)
N_SAROS, N_TS = 4, 3
L3 = (8, 22)  # a realistic L3 height (~75 mm at 5 mm) covering annotated slices 10, 15, 20


class WideL3Adapter(PhantomAdapter):
    """PhantomAdapter with a taller L3 block, so eroding it still leaves annotated slices."""

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        out = super().predict(ct, out_dir)
        img = sitk.ReadImage(str(out["vertebrae_L3"]))
        l3 = np.zeros(np.transpose(sitk.GetArrayFromImage(img), (2, 1, 0)).shape, np.uint8)
        l3[60:68, 30:38, L3[0] : L3[1] + 1] = 1
        sitk.WriteImage(_to_sitk(l3, img), str(out["vertebrae_L3"]))
        return out


def _saros_labels(hu: np.ndarray) -> np.ndarray:
    lab = np.full(hu.shape, 255, np.int16)
    for z in ANNOTATED:
        lab[:, :, z] = 0
        lab[:, :, z][hu[:, :, z] == -100] = 1  # subcutaneous (label value for the test map)
        lab[:, :, z][hu[:, :, z] == MUSCLE] = 2
    return lab


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    data = tmp_path / "data"
    (data / "imgs").mkdir(parents=True)
    rows = []
    for i in range(N_SAROS):
        hu = add_torso(blank())
        sitk.WriteImage(_to_sitk(hu.astype(np.int16)), str(data / "imgs" / f"s{i}.nii.gz"))
        sitk.WriteImage(_to_sitk(_saros_labels(hu)), str(data / "imgs" / f"s{i}_ref.nii.gz"))
        rows.append(
            {
                "dataset": "saros",
                "case_id": f"case_{i:03d}",
                "image_path": f"imgs/s{i}.nii.gz",
                "label_paths": json.dumps({"reference": f"imgs/s{i}_ref.nii.gz"}),
                "source_collection": "Pancreas-CT",
                "manufacturer": "siemens",
            }
        )
    for i in range(N_TS):
        hu = add_torso(blank())
        sitk.WriteImage(_to_sitk(hu.astype(np.int16)), str(data / "imgs" / f"t{i}.nii.gz"))
        vdir = data / "imgs" / f"t{i}_vertebrae"
        vdir.mkdir()
        # reference vertebrae (TotalSeg layout): L4 below, L3 around the model's L3, L2 above
        for level, (lo, hi) in {"L4": (0, 6), "L3": (L3[0] + 1, L3[1] - 1), "L2": (24, 29)}.items():
            ref = np.zeros(hu.shape, np.uint8)
            ref[60:68, 30:38, lo : hi + 1] = 1
            sitk.WriteImage(_to_sitk(ref), str(vdir / f"vertebrae_{level}.nii.gz"))
        rows.append(
            {
                "dataset": "totalseg",
                "case_id": f"s{i:04d}",
                "image_path": f"imgs/t{i}.nii.gz",
                "label_paths": json.dumps({"vertebrae_dir": f"imgs/t{i}_vertebrae"}),
                "source_collection": "",
                "manufacturer": "ge",
            }
        )

    cfg = make_config_dir(tmp_path, data)
    lm = yaml.safe_load(
        (cli.Path(__file__).resolve().parents[1] / "config" / "label_map.yaml").read_text()
    )
    lm["saros"]["ignore_label"] = 255
    lm["classes"][0]["saros"]["label"] = 2
    lm["classes"][1]["saros"]["label"] = 1
    (cfg / "label_map.yaml").write_text(yaml.safe_dump(lm))
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: WideL3Adapter())
    return {
        "cfg": cfg,
        "manifest": manifest,
        "ledger": tmp_path / "ledger.jsonl",
        "runs": tmp_path / "runs",
    }


def _cli(e: dict[str, Any], *args: str) -> Any:
    opts = [
        "--config-dir",
        str(e["cfg"]),
        "--ledger",
        str(e["ledger"]),
        "--runs-dir",
        str(e["runs"]),
    ]
    return runner.invoke(cli.app, [*args, *opts])


def _pipeline(e: dict[str, Any], run: str, model: str) -> Any:
    r = runner.invoke(
        cli.app,
        [
            "gate",
            "declare",
            "--run-id",
            run,
            "--actor",
            "nina",
            "--config-dir",
            str(e["cfg"]),
            "--ledger",
            str(e["ledger"]),
        ],
    )
    assert r.exit_code == 0, r.output
    L.append(
        e["ledger"],
        event="manifest_locked",
        actor="nina",
        run_id=run,
        data_manifest_sha256=sha256_file(e["manifest"]),
        payload={"dataset": "mixed", "manifest_path": str(e["manifest"])},
    )
    for step in (
        ["qc", "--run", run],
        ["predict", "--run", run, "--model", model],
        ["evaluate", "--run", run],
    ):
        r = _cli(e, *step)
        assert r.exit_code == 0, f"{step}: {r.output}"
    assert "R6 on the TotalSegmentator test split" in r.output  # circularity stated
    return _cli(e, "gate", "check", "--run", run)


def _gate_entry(e: dict[str, Any], run: str) -> dict[str, Any]:
    return L.latest_event(L.read_entries(e["ledger"]), run, "gate_evaluated")  # type: ignore[return-value]


def test_good_releasable_and_degraded_not_releasable(env: dict[str, Any]) -> None:
    good = _pipeline(env, "run-good", "totalseg")
    assert good.exit_code == 0, good.output
    assert "VERDICT: RELEASABLE" in good.output
    g = _gate_entry(env, "run-good")["payload"]
    assert g["verdict"] == "RELEASABLE"
    res = {r["id"]: r for r in g["results"]}
    assert res["R1"]["measured"]["median_dice"] == pytest.approx(1.0)
    assert res["R4"]["status"] == "INSUFFICIENT_EVIDENCE"  # n=4 < 10: never PASS

    bad = _pipeline(env, "run-degraded", "degraded")
    assert bad.exit_code == 3
    assert "VERDICT: NOT_RELEASABLE" in bad.output
    b = _gate_entry(env, "run-degraded")["payload"]
    assert b["verdict"] == "NOT_RELEASABLE"
    assert "R1" in b["failed"] and "R3" in b["failed"]
    assert L.verify(env["ledger"]).ok

    metrics = pd.read_parquet(env["runs"] / "run-good" / "metrics.parquet")
    assert set(metrics["population"]) == {"retained", "all_scans"}


def test_signoff_release_and_rollback(env: dict[str, Any]) -> None:
    _pipeline(env, "run-good", "totalseg")
    _pipeline(env, "run-degraded", "degraded")
    led = ["--ledger", str(env["ledger"])]

    r = runner.invoke(cli.app, ["release", "--run", "run-good", "--by", "dr.a", *led])
    assert r.exit_code == 1 and "release_without_approval" in r.output
    r = runner.invoke(cli.app, ["approve", "--run", "run-good", "--by", "ctgate", *led])
    assert r.exit_code == 2  # machine actor refused
    r = runner.invoke(
        cli.app, ["approve", "--run", "run-good", "--by", "dr.a", "--note", "ok", *led]
    )
    assert r.exit_code == 0, r.output
    r = runner.invoke(cli.app, ["release", "--run", "run-good", "--by", "dr.a", *led])
    assert r.exit_code == 0, r.output

    runner.invoke(cli.app, ["approve", "--run", "run-degraded", "--by", "dr.a", *led])
    r = runner.invoke(cli.app, ["release", "--run", "run-degraded", "--by", "dr.a", *led])
    assert r.exit_code == 1 and "release_without_releasable" in r.output

    r = runner.invoke(
        cli.app, ["rollback", "--to", "run-good", "--reason", "drift", "--by", "dr.b", *led]
    )
    assert r.exit_code == 0, r.output
    r = runner.invoke(cli.app, ["rollback", "--to", "9.9", "--reason", "x", "--by", "dr.b", *led])
    assert r.exit_code == 1
    assert L.verify(env["ledger"]).ok


def _declared_and_evaluated(env: dict[str, Any], run: str) -> None:
    r = _cli_declare(env, run)
    assert r.exit_code == 0, r.output
    L.append(
        env["ledger"],
        event="manifest_locked",
        actor="nina",
        run_id=run,
        data_manifest_sha256=sha256_file(env["manifest"]),
        payload={"manifest_path": str(env["manifest"])},
    )
    for step in (["qc", "--run", run], ["predict", "--run", run], ["evaluate", "--run", run]):
        assert _cli(env, *step).exit_code == 0


def _cli_declare(env: dict[str, Any], run: str) -> Any:
    return runner.invoke(
        cli.app,
        [
            "gate",
            "declare",
            "--run-id",
            run,
            "--actor",
            "nina",
            "--config-dir",
            str(env["cfg"]),
            "--ledger",
            str(env["ledger"]),
        ],
    )


def test_gate_blocked_if_label_map_edited_after_declaration(env: dict[str, Any]) -> None:
    """Audit 2026-11-29: label_map.yaml decides what R1-R4 compare, so it is declared."""
    run = "run-lm"
    _declared_and_evaluated(env, run)
    lm_file = env["cfg"] / "label_map.yaml"
    lm = yaml.safe_load(lm_file.read_text())
    lm["classes"][0]["saros"]["label"] = 3  # e.g. someone "fixes" the muscle integer
    lm_file.write_text(yaml.safe_dump(lm))
    r = _cli(env, "gate", "check", "--run", run)
    assert r.exit_code == 3 and "VERDICT: BLOCKED" in r.output
    assert _gate_entry(env, run)["payload"]["blocked_reasons"] == [
        "config/label_map.yaml changed since thresholds_declared"
    ]


def test_gate_output_names_dataset_per_requirement(env: dict[str, Any]) -> None:
    good = _pipeline(env, "run-good", "totalseg")
    assert "R1 PASS" in " ".join(good.output.split())
    assert "dataset=saros" in good.output and "dataset=totalseg_test" in good.output


def test_gate_blocked_if_thresholds_edited_after_run(env: dict[str, Any]) -> None:
    run = "run-good"
    r = runner.invoke(
        cli.app,
        [
            "gate",
            "declare",
            "--run-id",
            run,
            "--actor",
            "nina",
            "--config-dir",
            str(env["cfg"]),
            "--ledger",
            str(env["ledger"]),
        ],
    )
    L.append(
        env["ledger"],
        event="manifest_locked",
        actor="nina",
        run_id=run,
        data_manifest_sha256=sha256_file(env["manifest"]),
        payload={"manifest_path": str(env["manifest"])},
    )
    for step in (["qc", "--run", run], ["predict", "--run", run], ["evaluate", "--run", run]):
        assert _cli(env, *step).exit_code == 0
    thr = env["cfg"] / "thresholds.yaml"
    thr.write_text(thr.read_text().replace("median_dice_min: 0.90", "median_dice_min: 0.50"))
    r = _cli(env, "gate", "check", "--run", run)
    assert r.exit_code == 3 and "VERDICT: BLOCKED" in r.output
    assert _gate_entry(env, run)["payload"]["blocked_reasons"] == [
        "config/thresholds.yaml changed since thresholds_declared"
    ]


def test_report_renders_self_contained(env: dict[str, Any]) -> None:
    _pipeline(env, "run-degraded", "degraded")
    r = _cli(env, "report", "--run", "run-degraded")
    assert r.exit_code == 0, r.output
    html = (env["runs"] / "run-degraded" / "report.html").read_text()
    for needle in (
        "NOT RELEASABLE",
        "Traceability matrix",
        "check_r1_l3_muscle_dice",
        "Retained vs all scans",
        "Limitations",
        "non-commercial",
        "validated independently by R6",
        "data:image/png;base64,",
        "Research use only",
        "Evaluated on",  # dataset column in the main gate table
        "SAROS (reference)",
        "TotalSegmentator v2.0.1 test split",
        "SAROS has no reference at the L3 centre slice",
        "model_sma_on_annotated_l3_cm2",
        "includes the skin",
        "in-house segmentation models and then manually reviewed",
        "partly produced with earlier TotalSegmentator versions",
        "Data citations",
        "10.7937/K9/TCIA.2016.tNB1kqBU",
        "10.7937/TCIA.2019.IX49E8NX",
        "10.25737/SZ96-ZG60",
        "Contrast phase was not assessed",  # no metadata, no estimator: no phase analysis
        "cannot be separated from phase, site or scanner",
        "cannot see an arm that touches the torso",
        "not validated on real spinal hardware",
        "metal volume near the spine",
        "non-cancer population",
    ):
        assert needle in html, needle
    assert "ground truth" not in html.replace("not ground truth", "")  # rule 6
    assert "contrast_phase=unknown" not in html  # never a whole-cohort "unknown" subgroup
    assert "<link" not in html and 'src="http' not in html  # self-contained


class FailingOnOneAdapter(WideL3Adapter):
    """Prediction fails (like EMFILE did, but not a resource error) on one TotalSeg case."""

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        if ct.name == "t1.nii.gz":
            raise RuntimeError("worker crashed")
        return super().predict(ct, out_dir)


def test_failed_prediction_never_releasable_and_r6_insufficient(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Incident 2026-11-30 end to end: one of 3 TotalSeg predictions fails. Before the fix R6
    PASSed on the other 2 and the run was RELEASABLE; now R6 is INSUFFICIENT_EVIDENCE, the
    failed case is in the denominator as prediction_failed, and the run is incomplete."""
    monkeypatch.setitem(cli.ADAPTER_FACTORIES, "totalseg", lambda _c: FailingOnOneAdapter())
    run = "run-partial"
    r = runner.invoke(
        cli.app,
        ["gate", "declare", "--run-id", run, "--actor", "nina",
         "--config-dir", str(env["cfg"]), "--ledger", str(env["ledger"])],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    L.append(
        env["ledger"],
        event="manifest_locked",
        actor="nina",
        run_id=run,
        data_manifest_sha256=sha256_file(env["manifest"]),
        payload={"dataset": "mixed", "manifest_path": str(env["manifest"])},
    )
    assert _cli(env, "qc", "--run", run).exit_code == 0
    pred = _cli(env, "predict", "--run", run, "--model", "totalseg")
    assert pred.exit_code == cli.EXIT_PREDICTIONS_FAILED, pred.output
    assert "ERROR totalseg/s0001: prediction failed" in pred.output
    ev = _cli(env, "evaluate", "--run", run)
    assert ev.exit_code == 0, ev.output
    assert "ERROR no evidence: totalseg/s0001: prediction_failed" in ev.output

    cases = pd.read_parquet(env["runs"] / run / "metrics_cases.parquet").set_index("case_id")
    assert cases.loc["s0001", "status"] == "prediction_failed"
    assert "worker crashed" in cases.loc["s0001", "reason"]
    m = pd.read_parquet(env["runs"] / run / "metrics.parquet")
    infra = m[(m["metric"] == "infrastructure_failures") & (m["population"] == "all_scans")]
    assert infra.set_index("dataset").loc["totalseg", "n_values"] == 1
    assert infra.set_index("dataset").loc["saros", "n_values"] == 0

    gate = _cli(env, "gate", "check", "--run", run)
    assert gate.exit_code == 3, gate.output
    assert "RUN INCOMPLETE" in gate.output
    g = _gate_entry(env, run)["payload"]
    assert g["verdict"] == "NOT_RELEASABLE"
    res = {x["id"]: x for x in g["results"]}
    assert res["R6"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert res["R6"]["evidence_reason"] == "infrastructure_failure"
    assert res["R1"]["status"] == "PASS"  # SAROS evidence complete, unaffected
    assert any("1 of 7 predictions failed" in x for x in g["incomplete_reasons"])
    rep = _cli(env, "report", "--run", run)
    assert rep.exit_code == 0, rep.output
    assert "Run incomplete" in (env["runs"] / run / "report.html").read_text()
