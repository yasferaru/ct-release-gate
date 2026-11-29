"""MSD metric sensitivity analysis logic on synthetic spheres (no data, no model)."""

from __future__ import annotations

import numpy as np
import pytest

from ctgate.sensitivity.msd_colon import lesions_in, score_lesion, select_cases, summary


def sphere(r: float, shape: tuple[int, int, int] = (64, 64, 64)) -> np.ndarray:
    x, y, z = np.mgrid[: shape[0], : shape[1], : shape[2]]
    c = np.array(shape) / 2
    return ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 <= r**2).astype(np.int16)


def _dice(rows: list[dict[str, object]], name: str) -> float:
    return float(next(r["dice"] for r in rows if r["perturbation"] == name))  # type: ignore[arg-type]


def test_same_error_costs_small_lesions_more() -> None:
    small = score_lesion(lesions_in("s", sphere(3), (1, 1, 1))[0])
    large = score_lesion(lesions_in("l", sphere(20), (1, 1, 1))[0])
    for name in ("shift 1 slice (z)", "erode 1 voxel in-plane", "shift 1 voxel in-plane"):
        assert _dice(small, name) < _dice(large, name) - 0.1, name


def test_tiny_lesion_can_vanish_and_count_as_missed() -> None:
    tiny = np.zeros((16, 16, 16), np.int16)
    tiny[8, 8, 8] = 1  # one voxel: in-plane erosion removes it
    rows = score_lesion(lesions_in("t", tiny, (1, 1, 5))[0])
    eroded = next(r for r in rows if r["perturbation"] == "erode 1 voxel in-plane")
    assert eroded["predicted_voxels"] == 0 and eroded["detected_any_overlap"] is False
    assert eroded["dice"] == 0.0


def test_components_and_volume() -> None:
    lab = sphere(5)
    lab[0:2, 0:2, 0:2] = 1  # separate fragment
    les = lesions_in("c", lab, (0.5, 0.5, 2.0))
    assert len(les) == 2
    frag = min(les, key=lambda lz: lz.volume_ml)
    assert frag.volume_ml == pytest.approx(8 * 0.5 * 0.5 * 2.0 / 1000)


def test_case_selection_deterministic_spread() -> None:
    vols = {f"c{i:03d}": float(i) for i in range(100)}
    pick = select_cases(vols, 10)
    assert pick == select_cases(dict(reversed(list(vols.items()))), 10)
    assert pick[0] == "c000" and pick[-1] == "c099" and len(pick) == 10


def test_summary_splits_by_size() -> None:
    rows = score_lesion(lesions_in("s", sphere(3), (1, 1, 1))[0]) + score_lesion(
        lesions_in("l", sphere(20), (1, 1, 1))[0]
    )
    import pandas as pd

    s = summary(pd.DataFrame(rows), small_ml=1.0)
    assert set(s["size"]) == {"< 1 mL", ">= 1 mL"}
