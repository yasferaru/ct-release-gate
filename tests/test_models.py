"""Adapters: protocol, degraded negative control, TotalSegmentator offline preflight, rule 5."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
import yaml

from ctgate.models.base import AdapterSetupError, SegmentationAdapter, ledger_model
from ctgate.models.degraded import DegradedAdapter, erode_mask

SRC = Path(__file__).resolve().parents[1] / "src" / "ctgate"


class CubeAdapter:
    """Writes one 10x10x10 cube mask per class."""

    name = "cube"

    def version_info(self) -> dict[str, Any]:
        return {"name": self.name, "version": "1.0", "weights_sha256": "c" * 64}

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        m = np.zeros((20, 20, 20), np.uint8)
        m[5:15, 5:15, 5:15] = 1
        out = {}
        for cls in ("skeletal_muscle", "vertebrae_L3"):
            p = out_dir / f"{cls}.nii.gz"
            nib.save(nib.Nifti1Image(m, np.diag([0.8, 0.8, 3.0, 1.0])), p)
            out[cls] = p
        return out


def test_adapters_satisfy_protocol() -> None:
    assert isinstance(CubeAdapter(), SegmentationAdapter)
    assert isinstance(DegradedAdapter(CubeAdapter()), SegmentationAdapter)


def test_erode_known_size() -> None:
    m = np.zeros((20, 20, 20), bool)
    m[5:15, 5:15, 5:15] = True
    assert erode_mask(m, 2).sum() == 6**3
    assert erode_mask(m, 0).sum() == 10**3


def test_degraded_erodes_every_mask_and_keeps_geometry(tmp_path: Path) -> None:
    adapter = DegradedAdapter(CubeAdapter(), erosion_voxels=2)
    masks = adapter.predict(Path("ct.nii.gz"), tmp_path)
    assert set(masks) == {"skeletal_muscle", "vertebrae_L3"}
    for p in masks.values():
        img = nib.load(p)
        assert int(np.asarray(img.dataobj).sum()) == 6**3
        assert np.allclose(img.affine, np.diag([0.8, 0.8, 3.0, 1.0]))
    info = adapter.version_info()
    assert info["name"] == "degraded-erode2-cube"
    assert info["degradation"] == {"type": "binary_erosion", "voxels": 2}
    assert ledger_model(info) == {
        "name": "degraded-erode2-cube",
        "version": "1.0",
        "weights_sha256": "c" * 64,
    }


# --------------------------------------------------------------------------- TotalSegmentator


ts = pytest.importorskip("ctgate.models.totalseg")
pytest.importorskip("totalsegmentator")


def _home(
    tmp_path: Path, *, stats: bool = False, licence: str = "KEY123", weights: bool = True
) -> Path:
    home = tmp_path / "ts_home"
    home.mkdir()
    (home / "config.json").write_text(
        json.dumps(
            {
                "totalseg_id": "x",
                "send_usage_stats": stats,
                "prediction_counter": 0,
                "license_number": licence,
            }
        )
    )
    if weights:
        root = home / "nnunet" / "results"
        ids = ts.task_ids("total", True) + ts.task_ids("tissue_types", False)
        for d in ts.weight_dirs(root, ids):
            d.mkdir(parents=True)
            (d / "fold_0.pth").write_bytes(d.name.encode())
    return home


def test_totalseg_requires_licence_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ts.LICENSE_ENV, raising=False)
    a = ts.TotalSegmentatorAdapter(_home(tmp_path), "cpu", ["vertebrae_L3"])
    with pytest.raises(AdapterSetupError, match="TOTALSEG_LICENSE"):
        a.preflight()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"stats": True}, "usage statistics"),
        ({"licence": "OTHER"}, "differs"),
        ({"weights": False}, "weights missing"),
    ],
)
def test_totalseg_refuses_anything_that_would_go_online(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], message: str
) -> None:
    monkeypatch.setenv(ts.LICENSE_ENV, "KEY123")
    a = ts.TotalSegmentatorAdapter(_home(tmp_path, **kwargs), "cpu", ["vertebrae_L3"])
    with pytest.raises(AdapterSetupError, match=message):
        a.preflight()


def test_totalseg_version_info_hashes_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ts.LICENSE_ENV, "KEY123")
    home = _home(tmp_path)
    info = ts.TotalSegmentatorAdapter(home, "mps", ["vertebrae_L3"]).version_info()
    assert info["version"] == "2.18.0"
    assert re.fullmatch(r"[0-9a-f]{64}", info["weights_sha256"])
    assert "non-commercial" in info["licence"]
    assert info["tasks"]["total"]["roi_subset"] == ["vertebrae_L3"]
    # any change to a weight file changes the checksum
    next((home / "nnunet" / "results").rglob("fold_0.pth")).write_bytes(b"tampered")
    info2 = ts.TotalSegmentatorAdapter(home, "mps", ["vertebrae_L3"]).version_info()
    assert info2["weights_sha256"] != info["weights_sha256"]


def test_totalseg_rejects_unknown_device(tmp_path: Path) -> None:
    with pytest.raises(AdapterSetupError):
        ts.TotalSegmentatorAdapter(tmp_path, "tpu", [])


# --------------------------------------------------------------------------- rule 5


MODEL_LIBS = {
    "totalsegmentator": "models/totalseg.py",
    "comp2comp": "models/comp2comp.py",
    "torch": None,
    "nnunetv2": None,
}


def test_model_libraries_only_imported_in_their_adapter() -> None:
    offenders = []
    for py in SRC.rglob("*.py"):
        rel = str(py.relative_to(SRC))
        for line in py.read_text().splitlines():
            m = re.match(r"\s*(?:from|import)\s+(\w+)", line)
            if m and m.group(1) in MODEL_LIBS and MODEL_LIBS[m.group(1)] != rel:
                offenders.append(f"{rel}: {line.strip()}")
    assert not offenders, offenders


# --------------------------------------------------------------------------- Comp2Comp adapter

from ctgate.hashing import tree_sha256  # noqa: E402
from ctgate.models.base import training_overlap  # noqa: E402
from ctgate.models.comp2comp import R6_NOTE, Comp2CompAdapter  # noqa: E402

WEIGHTS_CFG = yaml.safe_load((SRC.parents[1] / "config" / "comp2comp_weights.yaml").read_text())
RUNNER = SRC.parents[1] / "scripts" / "comp2comp_runner.py"


def test_comp2comp_runner_lives_outside_src_and_adapter_only_launches_it() -> None:
    """Rule 5 by design: only scripts/comp2comp_runner.py (run in Comp2Comp's own env)
    imports Comp2Comp and its nnU-Net / TotalSegmentator fork."""
    runner = RUNNER.read_text()
    assert "from comp2comp." in runner and "from totalsegmentator.nnunet" in runner
    adapter = (SRC / "models" / "comp2comp.py").read_text()
    for lib in ("comp2comp", "nnunet", "totalsegmentator", "tensorflow", "keras"):
        assert not re.search(rf"^\s*(from|import)\s+{lib}\b", adapter, re.M), lib


def _fake_c2c_env(tmp_path: Path) -> Comp2CompAdapter:
    env = tmp_path / "c2c"
    (env / "venv" / "bin").mkdir(parents=True)
    (env / "venv" / "bin" / "python").write_text("")
    a = Comp2CompAdapter(env, WEIGHTS_CFG, RUNNER, max_direction_deviation=1e-3)
    trees = {}
    for key, folder in a.installed_dirs().items():
        folder.mkdir(parents=True)
        (folder / "w.model").write_bytes(key.encode())
        trees[key] = tree_sha256([folder])
    (env / "weights_manifest.json").write_text(json.dumps({"installed_tree_sha256": trees}))
    return a


def test_comp2comp_refuses_without_setup(tmp_path: Path) -> None:
    with pytest.raises(AdapterSetupError, match="environment not found"):
        Comp2CompAdapter(
            tmp_path / "none", WEIGHTS_CFG, RUNNER, max_direction_deviation=1e-3
        ).preflight()
    a = _fake_c2c_env(tmp_path)
    (a.env_dir / "weights_manifest.json").unlink()
    with pytest.raises(AdapterSetupError, match="setup_comp2comp"):
        a.preflight()


def test_comp2comp_version_info_declares_overlap_and_detects_tampering(tmp_path: Path) -> None:
    a = _fake_c2c_env(tmp_path)
    info = a.version_info()
    assert isinstance(a, SegmentationAdapter)
    assert info["weights"]["spine"]["repo"] == "louisblankemeier/stanford_spine"
    assert info["weights"]["spine"]["licence"] == "Apache-2.0"
    assert training_overlap(info) == {"totalseg_test": R6_NOTE}
    assert re.fullmatch(r"[0-9a-f]{64}", ledger_model(info)["weights_sha256"])
    next(a.installed_dirs()["spine"].rglob("w.model")).write_bytes(b"tampered")
    with pytest.raises(AdapterSetupError, match="changed since"):
        Comp2CompAdapter(a.env_dir, WEIGHTS_CFG, RUNNER, max_direction_deviation=1e-3).preflight()


def test_comp2comp_spine_points_at_licensed_repo() -> None:
    """Audit D3: never the unlicensed spine_v1; revisions pinned to commits."""
    for part in (WEIGHTS_CFG["spine"], WEIGHTS_CFG["muscle_fat"]):
        assert "spine_v1" not in part["repo"]
        assert re.fullmatch(r"[0-9a-f]{40}", part["revision"])
        assert part["licence"] == "Apache-2.0"


def test_totalseg_licence_never_leaves_its_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key lives only in <totalseg_home>/config.json and the env var: version_info (which
    goes into the ledger and the report) never carries it, nor the stored config."""
    monkeypatch.setenv(ts.LICENSE_ENV, "KEY123")
    info = ts.TotalSegmentatorAdapter(_home(tmp_path), "mps", ["vertebrae_L3"]).version_info()
    text = json.dumps(info)
    assert "KEY123" not in text and "license_number" not in text and "totalseg_id" not in text


def test_totalseg_home_configured_outside_the_repo() -> None:
    import yaml

    repo = SRC.parents[1]
    paths = yaml.safe_load((repo / "config" / "paths.yaml").read_text())
    home = Path(str(paths["totalseg_home"])).expanduser().resolve()
    assert repo not in home.parents and home != Path.home() / ".totalsegmentator"
    assert "totalseg_home/" in (repo / ".gitignore").read_text()


def test_totalseg_with_device_and_finished_masks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ts.LICENSE_ENV, "KEY123")
    a = ts.TotalSegmentatorAdapter(_home(tmp_path), "cpu", ["vertebrae_L3"], {"mps": 1.5})
    b = a.with_device("mps")
    assert b.version_info()["device"] == "mps" and b.seed_s_per_megavoxel == {"mps": 1.5}
    ct = tmp_path / "ct.nii.gz"
    ct.write_bytes(b"ct")
    assert b.finished_masks(ct, tmp_path / "out") is None  # nothing finished: no inference
