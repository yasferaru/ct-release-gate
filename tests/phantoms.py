"""Synthetic CT phantoms and a filled QC config for tests. No real data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ctgate.data.ingest import Volume, ZSource
from ctgate.qc.flags import QCConfig

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config"

# Test-only values for the qc.yaml parameters that are still TODO (null) in the repo.
TEST_QC_VALUES: dict[str, dict[str, float]] = {
    "Q2": {"min_component_area_cm2": 1.0},
    "Q3": {
        "spine_box_half_width_mm": 15.0,
        "spine_box_depth_mm": 30.0,
        "min_metal_volume_mm3": 25.0,  # 5 phantom voxels (1 x 1 x 5 mm)
        "metal_volume_hard_mm3": 250.0,  # 50 phantom voxels
    },
}

AIR, FAT, MUSCLE = -1000.0, -100.0, 40.0
NX = NY = 128
NZ = 30
SPACING = (1.0, 1.0, 5.0)


def filled_qc_dict() -> dict[str, Any]:
    data = yaml.safe_load((REPO_CONFIG / "qc.yaml").read_text())
    for flag, values in TEST_QC_VALUES.items():
        data["flags"][flag].update(values)
    return data


def filled_qc_config() -> QCConfig:
    return QCConfig.model_validate(filled_qc_dict())


def blank(nz: int = NZ) -> np.ndarray:
    return np.full((NX, NY, nz), AIR, dtype=np.float32)


def add_torso(hu: np.ndarray, cx: float = 64, cy: float = 64, r: float = 40) -> np.ndarray:
    """Cylinder along z: muscle ring around a fat core."""
    x, y = np.mgrid[: hu.shape[0], : hu.shape[1]]
    d = np.hypot(x - cx, y - cy)
    hu[d <= r] = MUSCLE
    hu[d <= 0.7 * r] = FAT
    return hu


def volume(
    hu: np.ndarray,
    z_positions: list[float] | None = None,
    z_source: ZSource = "dicom",
) -> Volume:
    nz = hu.shape[2]
    z = z_positions if z_positions is not None else [k * SPACING[2] for k in range(nz)]
    return Volume(
        hu=hu,
        spacing=SPACING,
        origin=(0.0, 0.0, 0.0),
        direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        z_positions=tuple(z),
        z_source=z_source,
    )


def clean() -> Volume:
    return volume(add_torso(blank()))


DECLARED = ("thresholds.yaml", "qc.yaml", "readout.yaml", "cutoffs.yaml", "label_map.yaml")


def make_config_dir(tmp_path: Path, data_root: Path | None = None) -> Path:
    """A config dir with the repo's declared files, QC TODO values filled for tests."""
    cfg = tmp_path / "config"
    cfg.mkdir(exist_ok=True)
    for name in DECLARED:
        (cfg / name).write_bytes((REPO_CONFIG / name).read_bytes())
    (cfg / "qc.yaml").write_text(yaml.safe_dump(filled_qc_dict(), sort_keys=False))
    (cfg / "models.yaml").write_bytes((REPO_CONFIG / "models.yaml").read_bytes())
    root = data_root or tmp_path / "data"
    (cfg / "paths.yaml").write_text(
        yaml.safe_dump({"data_root": str(root), "totalseg_home": str(tmp_path / "ts_home")})
    )
    return cfg
