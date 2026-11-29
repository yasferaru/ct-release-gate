"""Metrics, agreement, bootstrap, subgroups, SAROS annotated-slice detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ctgate.data.harmonise import annotated_slices, saros_label_ints
from ctgate.eval.agreement import bland_altman, relative_error_pct
from ctgate.eval.bootstrap import bootstrap_ci, median, percentile
from ctgate.eval.metrics import dice_2d, hd95_2d
from ctgate.eval.subgroups import subgroup_medians, thickness_bin


def square(n: int, x0: int, y0: int, size: int) -> np.ndarray:
    m = np.zeros((n, n), bool)
    m[x0 : x0 + size, y0 : y0 + size] = True
    return m


# --------------------------------------------------------------------------- Dice / HD95


def test_identical_masks() -> None:
    m = square(64, 10, 10, 20)
    assert dice_2d(m, m) == 1.0
    assert hd95_2d(m, m, (0.7, 0.7)) == 0.0


def test_dice_known_overlap() -> None:
    a, b = square(64, 10, 10, 20), square(64, 20, 10, 20)  # half overlap: 200 of 400 each
    assert dice_2d(a, b) == pytest.approx(0.5)


def test_hd95_shift_in_mm_respects_spacing() -> None:
    a, b = square(64, 10, 10, 20), square(64, 13, 10, 20)  # shifted 3 px along x
    assert hd95_2d(a, b, (0.5, 0.5)) == pytest.approx(1.5)
    assert hd95_2d(a, b, (2.0, 0.5)) == pytest.approx(6.0)  # anisotropic: x spacing counts


def test_empty_conventions() -> None:
    e, m = np.zeros((10, 20), bool), square(20, 2, 2, 4)[:10]
    assert dice_2d(e, e) is None and hd95_2d(e, e, (1, 1)) is None
    assert dice_2d(e, m) == 0.0 and dice_2d(m, e) == 0.0
    diag = float(np.hypot(10 * 1.0, 20 * 2.0))
    assert hd95_2d(e, m, (1.0, 2.0)) == pytest.approx(diag)
    assert hd95_2d(m, e, (1.0, 2.0)) == pytest.approx(diag)


# --------------------------------------------------------------------------- agreement


def test_relative_error() -> None:
    assert relative_error_pct(110.0, 100.0) == pytest.approx(10.0)
    assert relative_error_pct(100.0, 0.0) is None
    assert relative_error_pct(None, 100.0) is None


def test_bland_altman_known() -> None:
    ba = bland_altman([1.0, 3.0, 5.0])
    assert ba is not None
    assert ba.bias == pytest.approx(3.0)
    assert ba.sd == pytest.approx(2.0)
    assert (ba.loa_low, ba.loa_high) == pytest.approx((3 - 3.92, 3 + 3.92))
    assert bland_altman([1.0]) is None


# --------------------------------------------------------------------------- bootstrap


def test_bootstrap_seeded_and_deterministic() -> None:
    rng = np.random.default_rng(0)
    groups = [rng.normal(0.9, 0.02, 5) for _ in range(30)]
    kw = {"n_resamples": 500, "ci_level": 0.95, "seed": 7}
    a = bootstrap_ci(groups, median, **kw)
    assert a == bootstrap_ci(groups, median, **kw)
    assert a is not None and a[0] < float(np.median(np.concatenate(groups))) < a[1]
    assert bootstrap_ci(groups, median, **{**kw, "seed": 8}) != a


def test_bootstrap_resamples_cases_not_slices() -> None:
    # one case with 100 identical slices + one case with 1 slice: a slice-level bootstrap
    # would almost never see 1.0 as the 5th percentile; a case-level one often does
    groups = [np.full(100, 0.5), np.array([1.0])]
    lo, hi = bootstrap_ci(groups, percentile(5), n_resamples=400, ci_level=0.95, seed=1)  # type: ignore[misc]
    assert (lo, hi) == (0.5, 1.0)


def test_bootstrap_empty() -> None:
    assert bootstrap_ci([], median, n_resamples=10, ci_level=0.95, seed=0) is None


# --------------------------------------------------------------------------- subgroups


def test_thickness_bins() -> None:
    e = [1.5, 3.0]
    assert [thickness_bin(t, e) for t in (1.0, 1.5, 2.0, 3.0, 3.1)] == [
        "<=1.5",
        "<=1.5",
        "(1.5,3]",
        "(1.5,3]",
        ">3",
    ]
    assert thickness_bin(None, e) == "unknown"


def test_subgroup_n_below_min_is_insufficient() -> None:
    cases = pd.DataFrame(
        {
            "dataset": "saros",
            "case_id": [f"c{i}" for i in range(12)],
            "manufacturer": ["ge"] * 10 + ["philips"] * 2,
        }
    )
    slices = pd.DataFrame({"dataset": "saros", "case_id": cases["case_id"], "dice": 0.9})
    out = subgroup_medians(slices, cases, "dice", ["vendor"], min_n=10).set_index("subgroup_level")
    assert out.loc["ge", "evidence"] == "sufficient"
    assert out.loc["philips", "evidence"] == "INSUFFICIENT_EVIDENCE"


# --------------------------------------------------------------------------- SAROS slices


def test_annotated_slice_detection_on_synthetic_volume() -> None:
    labels = np.full((16, 16, 30), 255, np.int32)
    for z in (0, 5, 10, 15, 20, 25, 28):  # irregular tail, as seen in real SAROS files
        labels[:, :, z] = 0
        labels[4:8, 4:8, z] = 2
    labels[:, :, 12] = 0  # annotated slice that is all background still counts
    assert annotated_slices(labels, 255) == [0, 5, 10, 12, 15, 20, 25, 28]


def test_saros_label_ints_refuse_todos() -> None:
    lm = {
        "saros": {"ignore_label": None},
        "classes": [{"name": "skeletal_muscle", "saros": {"label": None}}],
    }
    with pytest.raises(ValueError, match="TODO"):
        saros_label_ints(lm)
    lm["saros"]["ignore_label"] = 255
    lm["classes"][0]["saros"]["label"] = 2
    assert saros_label_ints(lm) == ({"skeletal_muscle": 2}, 255)


def test_subgroup_unknown_for_every_case_is_not_assessed() -> None:
    """Contrast phase without metadata or estimator: one 'not assessed' row, never an
    'unknown' subgroup that is the whole cohort (and would trivially pass R4)."""
    cases = pd.DataFrame(
        {"dataset": "saros", "case_id": [f"c{i}" for i in range(12)], "contrast_phase": None,
         "manufacturer": ["ge"] * 12}
    )  # fmt: skip
    slices = pd.DataFrame({"dataset": "saros", "case_id": cases["case_id"], "dice": 0.9})
    out = subgroup_medians(slices, cases, "dice", ["contrast_phase", "vendor"], min_n=10)
    phase = out[out["subgroup_var"] == "contrast_phase"]
    assert phase["subgroup_level"].tolist() == ["not assessed"]
    assert phase["evidence"].tolist() == ["NOT_ASSESSED"] and phase["median"].isna().all()
    assert out[out["subgroup_var"] == "vendor"]["evidence"].tolist() == ["sufficient"]
