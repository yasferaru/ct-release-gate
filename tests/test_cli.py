"""CLI: `ctgate gate declare` and `ctgate ledger verify`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ctgate.cli import app
from ctgate.hashing import sha256_file
from phantoms import make_config_dir

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config"
runner = CliRunner()


@pytest.fixture
def filled_config(tmp_path: Path) -> Path:
    """Copy of the repo config with TODO nulls in qc.yaml replaced by test values."""
    return make_config_dir(tmp_path)


def _declare(cfg: Path, ledger: Path, run_id: str = "run-1") -> object:
    return runner.invoke(
        app,
        [
            "gate",
            "declare",
            "--run-id",
            run_id,
            "--actor",
            "nina",
            "--config-dir",
            str(cfg),
            "--ledger",
            str(ledger),
        ],
    )


def test_declare_refuses_config_with_a_null_value(tmp_path: Path) -> None:
    import shutil

    import yaml

    cfg = tmp_path / "config"
    shutil.copytree(REPO_CONFIG, cfg, ignore=shutil.ignore_patterns("paths.local.yaml"))
    qc = yaml.safe_load((cfg / "qc.yaml").read_text())
    qc["flags"]["Q2"]["min_component_area_cm2"] = None
    (cfg / "qc.yaml").write_text(yaml.safe_dump(qc))
    ledger = tmp_path / "ledger.jsonl"
    result = _declare(cfg, ledger)
    assert result.exit_code == 2
    assert "min_component_area_cm2 is null" in result.output
    assert not ledger.exists()


def test_repo_config_has_no_nulls_left() -> None:
    """The approved QC values (2026-11-29) filled the last nulls; declaration is possible."""
    import yaml

    from ctgate.cli import DECLARED_FILES
    from ctgate.gate.requirements import declaration_problems

    parsed = {n: yaml.safe_load((REPO_CONFIG / n).read_text()) for n in DECLARED_FILES}
    assert declaration_problems(parsed) == []


def test_declare_logs_hashes_then_verify_ok(filled_config: Path, tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    result = _declare(filled_config, ledger)
    assert result.exit_code == 0, result.output

    entry = json.loads(ledger.read_bytes().splitlines()[0])
    assert entry["event"] == "thresholds_declared"
    assert entry["thresholds_sha256"] == sha256_file(filled_config / "thresholds.yaml")
    files = entry["payload"]["files"]
    assert sorted(files) == [
        "cutoffs.yaml",
        "label_map.yaml",
        "qc.yaml",
        "readout.yaml",
        "thresholds.yaml",
    ]
    for name, sha in files.items():
        assert sha == sha256_file(filled_config / name)

    verify = runner.invoke(app, ["ledger", "verify", "--ledger", str(ledger)])
    assert verify.exit_code == 0
    assert "OK: 1 entries" in verify.output


def test_declare_refuses_malformed_thresholds(filled_config: Path, tmp_path: Path) -> None:
    thr = filled_config / "thresholds.yaml"
    thr.write_text(thr.read_text().replace("- id: R7", "- id: R8"))
    result = _declare(filled_config, tmp_path / "ledger.jsonl")
    assert result.exit_code == 2
    assert "requirement ids" in result.output


def test_verify_fails_on_tampered_ledger(filled_config: Path, tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    _declare(filled_config, ledger, "run-1")
    _declare(filled_config, ledger, "run-2")
    ledger.write_bytes(ledger.read_bytes().replace(b'"run-1"', b'"run-X"', 1))
    result = runner.invoke(app, ["ledger", "verify", "--ledger", str(ledger)])
    assert result.exit_code == 1
    assert "FAIL" in result.output


def test_verify_missing_ledger_fails(tmp_path: Path) -> None:
    result = runner.invoke(app, ["ledger", "verify", "--ledger", str(tmp_path / "none.jsonl")])
    assert result.exit_code == 1
