"""L3 localisation, body composition and sarcopenia on synthetic masks with known areas."""

from __future__ import annotations

import math

import numpy as np
import pytest
import yaml

from ctgate.readout.bodycomp import ReadoutConfig, bodycomp, slice_comp
from ctgate.readout.l3 import L3Result, l3_from_mask
from ctgate.readout.sarcopenia import (
    CutoffsConfig,
    normalise_sex,
    sarcopenia_flag,
    sarcopenia_flags,
    smi,
)
from ctgate.readout.table import readout_row
from phantoms import REPO_CONFIG

RCFG = ReadoutConfig.model_validate(yaml.safe_load((REPO_CONFIG / "readout.yaml").read_text()))
CUT = CutoffsConfig.model_validate(yaml.safe_load((REPO_CONFIG / "cutoffs.yaml").read_text()))
SPACING = (0.8, 0.8, 3.0)
PX_CM2 = 0.8 * 0.8 / 100.0
FRAC = RCFG.vertebral_body.min_canal_fraction

# --------------------------------------------------------------------------- L3


def test_l3_missing() -> None:
    r = l3_from_mask(np.zeros((8, 8, 20), bool), FRAC)
    assert (r.status, r.range, r.centre) == ("missing", None, None)


def test_l3_single_component() -> None:
    m = np.zeros((8, 8, 20), bool)
    m[2:6, 2:6, 7:12] = True
    r = l3_from_mask(m, FRAC)
    assert (r.status, r.range, r.centre, r.n_components) == ("ok", (7, 11), 9, 1)
    assert r.centre_source == "whole_vertebra"  # a solid block has no spinal canal


def test_l3_fragmented_uses_largest_and_flags() -> None:
    m = np.zeros((8, 8, 30), bool)
    m[2:6, 2:6, 7:12] = True  # 80 voxels
    m[2:4, 2:4, 20:22] = True  # 8 voxels, separate fragment
    r = l3_from_mask(m, FRAC)
    assert (r.status, r.range, r.n_components) == ("fragmented", (7, 11), 2)
    assert r.largest_fraction == pytest.approx(80 / 88)


def _vertebra() -> np.ndarray:
    """Synthetic vertebra, array [x, y, z] with y = anterior: body anterior (z 20-35), a ring
    of pedicles/laminae around a spinal canal (z 22-33), and a spinous process sloping
    caudally (z 8-24), like a real lumbar vertebra."""
    v = np.zeros((40, 60, 45), bool)
    v[10:30, 36:52, 20:36] = True  # body: y 36..51, z 20..35
    for z in range(22, 34):  # ring around the canal, posterior to the body
        v[10:30, 20:36, z] = True
        v[15:25, 24:35, z] = False  # canal: y 24..34 (anterior edge 34)
    for z in range(8, 25):  # spinous process, posterior and caudal
        v[17:23, 6:20, z] = True
    return v


def test_l3_range_and_centre_are_vertebral_body_only() -> None:
    v = _vertebra()
    whole_z = np.nonzero(v)[2]
    r = l3_from_mask(v, FRAC)
    assert r.centre_source == "vertebral_body"
    assert r.range == (20, 35)  # body only; the whole vertebra spans 8..35
    assert (whole_z.min(), whole_z.max()) == (8, 35)
    assert r.centre == 28  # body centroid 27.5 -> 28; whole-vertebra centroid is lower
    assert round(float(whole_z.mean())) < r.centre
    assert r.evidence["canal_anterior_edge_y"] == 34


def test_l3_speck_makes_fragmented_but_not_the_centre() -> None:
    v = _vertebra()
    v[0, 0, 40] = True  # a 1-voxel speck, as seen in the Comp2Comp sanity cases
    r = l3_from_mask(v, FRAC)
    assert r.status == "fragmented" and r.evidence["component_sizes"][-1] == 1
    assert (r.range, r.centre) == ((20, 35), 28)


def test_reference_vertebra_extent_uses_body_too() -> None:
    from ctgate.readout.l3 import z_extent

    e = z_extent(_vertebra(), FRAC)
    assert e is not None and (e.lo, e.hi) == (20, 35)


# --------------------------------------------------------------------------- body composition


def test_slice_comp_known_areas_and_hu_windows() -> None:
    hu = np.full((20, 20), -1000.0)
    muscle_seg = np.zeros((20, 20), bool)
    muscle_seg[0:10, 0:10] = True  # 100 px labelled muscle ...
    hu[0:10, 0:10] = 50.0
    hu[0:10, 0:2] = 300.0  # ... of which 20 px are outside [-29, 150] (e.g. bone)
    sat_seg = np.zeros((20, 20), bool)
    sat_seg[10:20, 10:15] = True  # 50 px
    hu[10:20, 10:15] = -100.0
    s = slice_comp(0, hu, muscle_seg, sat_seg, PX_CM2, RCFG)
    assert s.sma_cm2 == pytest.approx(80 * PX_CM2)
    assert s.smra_hu == pytest.approx(50.0)
    assert s.sat_cm2 == pytest.approx(50 * PX_CM2)


def test_empty_muscle_slice_has_no_smra() -> None:
    z = np.zeros((5, 5), bool)
    s = slice_comp(0, np.zeros((5, 5)), z, z, PX_CM2, RCFG)
    assert (s.sma_cm2, s.smra_hu, s.sat_cm2) == (0.0, None, 0.0)


def _slab(areas: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Muscle of `areas[k]` pixels (HU 40) on slice k inside a body; SAT 30 px on each."""
    nz = len(areas)
    hu = np.full((40, 40, nz), -1000.0)
    hu[5:35, 5:35, :] = -100.0  # body (fat)
    muscle = np.zeros_like(hu, bool)
    sat = np.zeros_like(hu, bool)
    for k, a in enumerate(areas):
        muscle[10 : 10 + a // 10, 10:20, k] = True
        hu[10 : 10 + a // 10, 10:20, k] = 40.0
        sat[30:33, 25:35, k] = True  # clear of the muscle block (cols 10:20)
    return hu, muscle, sat


def test_bodycomp_primary_mean_and_secondary_centre() -> None:
    hu, muscle, sat = _slab([100, 100, 200, 300, 300, 100])
    l3 = L3Result("ok", z_lo=1, z_hi=4, centre=3)
    c = bodycomp(hu, muscle, sat, SPACING, l3, RCFG)
    assert len(c.slices) == 4
    assert c.sma_mean_cm2 == pytest.approx(np.mean([100, 200, 300, 300]) * PX_CM2)
    assert c.sma_centre_cm2 == pytest.approx(300 * PX_CM2)
    assert c.sat_mean_cm2 == pytest.approx(30 * PX_CM2)
    assert c.smra_mean_hu == pytest.approx(40.0)


def test_bodycomp_torso_restriction_removes_arm() -> None:
    hu, muscle, sat = _slab([100] * 3)
    hu[0:3, 0:3, :] = 40.0  # an "arm": muscle HU, disconnected from the torso
    muscle[0:3, 0:3, :] = True
    l3 = L3Result("ok", z_lo=0, z_hi=2, centre=1)
    full = bodycomp(hu, muscle, sat, SPACING, l3, RCFG)
    torso = bodycomp(hu, muscle, sat, SPACING, l3, RCFG, restrict_to_torso=True)
    assert full.sma_mean_cm2 == pytest.approx(109 * PX_CM2)
    assert torso.sma_mean_cm2 == pytest.approx(100 * PX_CM2)
    assert torso.torso_restricted


def test_bodycomp_needs_l3() -> None:
    hu, muscle, sat = _slab([100])
    with pytest.raises(ValueError):
        bodycomp(hu, muscle, sat, SPACING, L3Result("missing"), RCFG)


# --------------------------------------------------------------------------- sarcopenia


def test_smi_null_without_height_never_imputed() -> None:
    assert smi(150.0, None) is None
    assert smi(150.0, math.nan) is None
    assert smi(150.0, 0.0) is None
    assert smi(None, 1.7) is None
    assert smi(150.0, 2.0) == pytest.approx(37.5)


def test_flags_none_when_smi_or_sex_missing() -> None:
    assert sarcopenia_flags(None, "male", 24.0, CUT) == {
        "derstine": None,
        "martin": None,
        "prado": None,
    }
    assert sarcopenia_flags(40.0, None, 24.0, CUT)["prado"] is None


def test_prado_and_derstine_thresholds() -> None:
    p, d = CUT.cutoffs["prado"], CUT.cutoffs["derstine"]
    assert sarcopenia_flag(52.3, "male", None, p) is True
    assert sarcopenia_flag(52.4, "male", None, p) is False  # strict "<"
    assert sarcopenia_flag(38.4, "female", None, p) is True
    assert sarcopenia_flag(45.0, "male", None, d) is True
    assert sarcopenia_flag(34.5, "female", None, d) is False


def test_martin_is_bmi_dependent_for_men() -> None:
    m = CUT.cutoffs["martin"]
    assert sarcopenia_flag(45.0, "male", 24.0, m) is False  # BMI<25: cutoff 43
    assert sarcopenia_flag(45.0, "male", 26.0, m) is True  # BMI>=25: cutoff 53
    assert sarcopenia_flag(45.0, "male", None, m) is None  # BMI needed, not imputed
    assert sarcopenia_flag(40.0, "female", None, m) is True  # women: 41, no BMI needed


def test_sex_normalisation() -> None:
    assert normalise_sex("M") == "male"
    assert normalise_sex("female") == "female"
    assert normalise_sex("") is None
    assert normalise_sex(None) is None


def test_readout_row_continuous_first_and_null_smi() -> None:
    row = readout_row("r", "d", "c", CUT, status="ok", subject={"gender": "f"})
    keys = list(row)
    assert keys.index("sma_mean_cm2") < keys.index("smi_cm2_m2") < keys.index("sarcopenia_prado")
    assert row["smi_cm2_m2"] is None and row["sarcopenia_prado"] is None
    assert row["sex"] == "female"


# --------------------------------------------------------------------------- L3-window restriction


def test_torso_restriction_plan_recomputes_only_changed_cases_with_a_readout() -> None:
    import pandas as pd

    from ctgate.readout.table import torso_restriction_plan

    readout = pd.DataFrame(
        {
            "dataset": ["saros"] * 4,
            "case_id": ["a", "b", "c", "d"],
            "status": ["ok", "l3_fragmented", "ok", "l3_missing"],
            "torso_restricted": [False, True, False, None],
        }
    )
    wanted = {
        ("saros", "a"): (True, "l3_window"),  # Q2 fires only on the L3 window: recompute
        ("saros", "b"): (False, "l3_window"),  # fired only on the provisional window: recompute
        ("saros", "c"): (False, "provisional_fallback"),  # unchanged: keep the row
        ("saros", "d"): (True, "provisional_fallback"),  # no readout to restrict
    }
    assert torso_restriction_plan(readout, wanted) == {("saros", "a"): True, ("saros", "b"): False}


def test_phase_crosstab_and_confound_check() -> None:
    import pandas as pd

    from ctgate.report.render import confound_check, phase_crosstab

    def cases(kits: list[str | None], panc: list[str | None]) -> pd.DataFrame:
        rows = [("C4KC-KiTS", p) for p in kits] + [("Pancreas-CT", p) for p in panc]
        return pd.DataFrame(
            {
                "dataset": ["saros"] * len(rows) + ["totalseg"],
                "case_id": [f"c{i}" for i in range(len(rows) + 1)],
                "source_collection": [c for c, _ in rows] + [""],
                "contrast_phase": [p for _, p in rows] + ["native"],  # totalseg not counted
            }
        )

    x = phase_crosstab(cases(["arterial"] * 3, ["portal_venous"] * 2))
    assert x is not None and x["n"] == 5 and "native" not in x["phases"]
    text = confound_check(x)
    assert text is not None
    assert "C4KC-KiTS: 3 of 3 estimated arterial" in text
    assert "Pancreas-CT: 2 of 2 estimated portal_venous" in text
    assert "agree with the description for every case" in text

    text = confound_check(phase_crosstab(cases(["arterial", "portal_venous"], [None, "native"])))
    assert text is not None
    assert "C4KC-KiTS: 1 of 2 estimated arterial" in text and "the rest portal_venous 1" in text
    assert "Pancreas-CT: 0 of 2 estimated portal_venous" in text and "unknown 1" in text
    assert "do not agree" in text and "estimator error" in text
