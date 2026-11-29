"""QC flags Q1-Q5 and routing on synthetic phantoms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from pydantic import ValidationError

from ctgate.data.ingest import volume_from_sitk
from ctgate.qc.flags import (
    FlagResult,
    PhaseEstimate,
    QCConfig,
    edge_touch_fraction,
    evaluate_qc,
    provisional_l3_range,
    q1_truncated_fov,
    q2_arms_in_field,
    q3_metal,
    q4_missing_slices,
    q5_contrast_phase,
)
from ctgate.qc.routing import q5_results, qc_case, qc_table, route, run_qc, with_q5
from phantoms import (
    MUSCLE,
    NZ,
    SPACING,
    add_torso,
    blank,
    clean,
    filled_qc_config,
    filled_qc_dict,
    volume,
)

CFG = filled_qc_config()
F = CFG.flags
L3 = (9, 20)  # provisional window for a 30-slice phantom with body on every slice


def _sev(results: list[FlagResult]) -> dict[str, str]:
    return {r.flag: r.severity for r in results}


# --------------------------------------------------------------------------- config


def test_qc_yaml_with_a_null_is_rejected_and_repo_values_are_the_approved_ones() -> None:
    import yaml

    from phantoms import REPO_CONFIG

    data = yaml.safe_load((REPO_CONFIG / "qc.yaml").read_text())
    q2, q3 = data["flags"]["Q2"], data["flags"]["Q3"]
    approved = (
        q2["min_component_area_cm2"],
        q3["spine_box_half_width_mm"],
        q3["spine_box_depth_mm"],
        q3["min_metal_volume_mm3"],
        q3["metal_volume_hard_mm3"],
    )
    assert approved == (5, 40, 120, 100, 1000)  # approved 2026-11-29 (QC_VALUES_PROPOSAL.md)
    QCConfig.model_validate(data)
    q3["min_metal_volume_mm3"] = None
    with pytest.raises(ValidationError):
        QCConfig.model_validate(data)


def test_unknown_qc_key_is_rejected() -> None:
    data = filled_qc_dict()
    data["flags"]["Q1"]["edge_fraction_typo"] = 0.1
    with pytest.raises(ValidationError):
        QCConfig.model_validate(data)


# --------------------------------------------------------------------------- L3 window


def test_provisional_l3_is_middle_40_percent_of_body_extent() -> None:
    assert provisional_l3_range(clean().hu, CFG) == L3  # 30 slices -> 12 wide, starting at 9


def test_provisional_l3_follows_body_not_scan() -> None:
    hu = blank()
    hu[:, :, 10:20] = add_torso(blank(10))  # body only on slices 10..19
    assert provisional_l3_range(hu, CFG) == (13, 16)


def test_provisional_l3_none_without_body() -> None:
    assert provisional_l3_range(blank(), CFG) is None


# --------------------------------------------------------------------------- Q1


def test_clean_phantom_retained() -> None:
    results = evaluate_qc(clean(), L3, CFG)
    assert all(r.severity == "none" for r in results), results
    assert route(results) == ("retain", [])


def test_q1_cylinder_touching_edge_is_hard() -> None:
    vol = volume(add_torso(blank(), cx=64, cy=64, r=75))  # wider than the 128-pixel FOV
    r = q1_truncated_fov(vol, L3, F.Q1)
    assert r.severity == "hard"
    assert r.value is not None and r.value > F.Q1.edge_touch_fraction_exclude


def test_q1_small_touch_is_soft() -> None:
    vol = volume(add_torso(blank(), cx=64, cy=64, r=63.05))  # just reaches x = 127 and y = 127
    r = q1_truncated_fov(vol, L3, F.Q1)
    assert r.severity == "soft"
    assert 0 < float(r.value) <= F.Q1.edge_touch_fraction_exclude  # type: ignore[arg-type]


def test_edge_touch_fraction_bounds() -> None:
    m = np.zeros((10, 10), bool)
    m[3:6, 3:6] = True
    assert edge_touch_fraction(m) == 0.0
    assert edge_touch_fraction(np.ones((10, 10), bool)) == 1.0


# --------------------------------------------------------------------------- Q2


def _with_blob(x0: int, y0: int, size: int) -> np.ndarray:
    hu = add_torso(blank(), r=35)  # torso spans x 29..99
    hu[x0 : x0 + size, y0 : y0 + size, :] = MUSCLE
    return hu


def test_q2_blob_beside_torso_is_soft() -> None:
    vol = volume(_with_blob(8, 58, 12))  # 144 mm^2 = 1.44 cm^2 > 1.0
    r = q2_arms_in_field(vol, L3, F.Q1, F.Q2)
    assert r.severity == "soft"
    assert r.value == pytest.approx(1.44)
    assert route([r]) == ("review", ["soft:Q2_arms_in_field"])


def test_q2_small_blob_ignored() -> None:
    r = q2_arms_in_field(volume(_with_blob(8, 58, 5)), L3, F.Q1, F.Q2)  # 0.25 cm^2
    assert r.severity == "none"


def test_q2_blob_in_front_of_torso_not_lateral() -> None:
    r = q2_arms_in_field(volume(_with_blob(58, 110, 12)), L3, F.Q1, F.Q2)
    assert r.severity == "none"


def test_q2_blob_touching_torso_not_counted() -> None:
    r = q2_arms_in_field(volume(_with_blob(20, 58, 12)), L3, F.Q1, F.Q2)  # overlaps x=29 edge
    assert r.severity == "none"


# --------------------------------------------------------------------------- Q3


def _with_rod(x: int, y: int, slices: slice, hu_value: float = 3000.0) -> np.ndarray:
    hu = add_torso(blank())  # posterior edge y=24; spine box x 49..79, y 24..53
    hu[x : x + 3, y : y + 3, slices] = hu_value
    return hu


def test_q3_rod_through_spine_is_hard() -> None:
    r = q3_metal(volume(_with_rod(63, 30, slice(None))), L3, F.Q1, F.Q3)
    assert r.value == 9 * 12 * 5.0  # 3x3 voxels on 12 L3 slices, 5 mm^3 each
    assert r.evidence["metal_voxels"] == 9 * 12
    assert r.severity == "hard"


def test_q3_short_rod_is_soft() -> None:
    r = q3_metal(volume(_with_rod(63, 30, slice(15, 16))), L3, F.Q1, F.Q3)
    assert r.value == 45.0
    assert r.severity == "soft"


def test_q3_same_metal_same_decision_at_any_voxel_size() -> None:
    """The same physical rod (3 x 3 mm, 60 mm long) at 1 x 1 x 5 mm and 1 x 1 x 1 mm voxels:
    voxel counts differ 5-fold, the volume and the decision do not."""
    from ctgate.data.ingest import Volume

    thick = volume(_with_rod(63, 30, slice(9, 21)))  # 12 slices x 5 mm
    hu = np.repeat(_with_rod(63, 30, slice(9, 21)), 5, axis=2)  # 60 slices x 1 mm
    thin = Volume(hu=hu, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0),
                  direction=thick.direction, z_positions=tuple(float(k) for k in range(150)),
                  z_source="dicom")  # fmt: skip
    a = q3_metal(thick, L3, F.Q1, F.Q3)
    b = q3_metal(thin, (45, 104), F.Q1, F.Q3)  # the same 60 mm in z
    assert a.evidence["metal_voxels"] * 5 == b.evidence["metal_voxels"]
    assert a.value == b.value == 540.0 and a.severity == b.severity == "hard"


def test_q3_old_voxel_count_keys_refused() -> None:
    d = filled_qc_dict()
    d["flags"]["Q3"]["min_metal_voxels"] = 5
    with pytest.raises(ValidationError):
        QCConfig.model_validate(d)


def test_q3_metal_outside_spine_box_ignored() -> None:
    r = q3_metal(volume(_with_rod(30, 64, slice(None))), L3, F.Q1, F.Q3)
    assert r.severity == "none"


def test_q3_below_metal_threshold_ignored() -> None:
    r = q3_metal(volume(_with_rod(63, 30, slice(None), hu_value=2000.0)), L3, F.Q1, F.Q3)
    assert r.value == 0


# --------------------------------------------------------------------------- Q4


def _z_with_missing_slice(missing: int) -> list[float]:
    """31 nominal positions with one removed, so 30 slices remain."""
    return [k * SPACING[2] for k in range(NZ + 1) if k != missing]


def test_q4_missing_slice_in_l3_is_hard() -> None:
    vol = volume(add_torso(blank()), z_positions=_z_with_missing_slice(15))
    r = q4_missing_slices(vol, L3, F.Q4)
    assert r.severity == "hard"
    assert r.value == pytest.approx(2.0)
    assert r.evidence["gap_after_slices"] == [14]


def test_q4_missing_slice_outside_l3_is_soft() -> None:
    vol = volume(add_torso(blank()), z_positions=_z_with_missing_slice(3))
    assert q4_missing_slices(vol, L3, F.Q4).severity == "soft"


def test_q4_gap_bordering_l3_counts_as_overlap() -> None:
    vol = volume(add_torso(blank()), z_positions=_z_with_missing_slice(9))  # gap after slice 8
    assert q4_missing_slices(vol, L3, F.Q4).severity == "hard"


def test_q4_uniform_spacing_ok_and_nifti_not_assessable() -> None:
    assert q4_missing_slices(clean(), L3, F.Q4).severity == "none"
    nifti = volume(add_torso(blank()), z_source="nifti_affine")
    r = q4_missing_slices(nifti, L3, F.Q4)
    assert (r.severity, r.value, r.evidence["assessable"]) == ("none", None, False)


# --------------------------------------------------------------------------- Q5


def test_q5_metadata_first() -> None:
    r = q5_contrast_phase(F.Q5, "portal_venous", Path("x"), lambda _: "arterial")
    assert (r.value, r.severity, r.evidence["source"]) == ("portal_venous", "none", "metadata")


def test_q5_estimator_fallback() -> None:
    r = q5_contrast_phase(F.Q5, None, Path("x"), lambda _: "arterial")
    assert (r.value, r.severity, r.evidence["source"]) == ("arterial", "none", "totalseg_get_phase")


def test_q5_unknown_never_above_none() -> None:
    r = q5_contrast_phase(F.Q5, "venous-ish", None, None, "TotalSegmentator not installed")
    assert (r.value, r.severity) == ("unknown", "none")
    assert "TotalSegmentator not installed" in r.evidence["tried"][1]


def test_q5_estimator_label_mapped_and_probability_recorded() -> None:
    est = PhaseEstimate("arterial_late", 0.7, {"pi_time_s": 55.0})
    r = q5_contrast_phase(F.Q5, None, Path("x"), lambda _: est)  # no metadata: estimator used
    assert (r.value, r.severity) == ("arterial", "none")
    ev = r.evidence
    assert (ev["source"], ev["estimator_phase"], ev["probability"]) == (
        "totalseg_get_phase",
        "arterial_late",
        0.7,
    )
    assert ev["pi_time_s"] == 55.0


def test_q5_metadata_wins_and_estimator_not_called() -> None:
    def boom(_: Path) -> PhaseEstimate:
        raise AssertionError("estimator must not run when metadata has the phase")

    r = q5_contrast_phase(F.Q5, "native", Path("x"), boom)
    assert (r.value, r.evidence["source"]) == ("native", "metadata")


def test_q5_estimator_unavailable_for_a_scan_is_unknown_with_reason() -> None:
    est = PhaseEstimate(None, unavailable="scan contains brain (5000 mm^3): task 776 missing")
    r = q5_contrast_phase(F.Q5, None, Path("x"), lambda _: est)
    assert (r.value, r.severity) == ("unknown", "none")
    assert "contains brain" in r.evidence["tried"][1]


def test_q5_estimator_failure_never_excludes_a_scan() -> None:
    def broken(_: Path) -> PhaseEstimate:
        raise RuntimeError("nnU-Net crashed")

    case = qc_case(
        clean(), CFG, dataset="d", case_id="c", phase_estimator=broken, image_path=Path("x")
    )
    assert case.route == "retain"
    q5 = next(f for f in case.flags if f.flag == "Q5_contrast_phase")
    assert q5.value == "unknown" and "nnU-Net crashed" in q5.evidence["tried"][1]


def test_q5_phase_map_must_target_declared_phases() -> None:
    data = filled_qc_dict()
    data["flags"]["Q5"]["estimator_phase_map"]["arterial_late"] = "venous"
    with pytest.raises(ValidationError, match="undeclared phases"):
        QCConfig.model_validate(data)
    assert F.Q5.estimator_phase_map == {
        "native": "native",
        "arterial_early": "arterial",
        "arterial_late": "arterial",
        "portal_venous": "portal_venous",
    }


def test_l3_window_qc_reuses_the_provisional_phase() -> None:
    est = PhaseEstimate("portal_venous", 1.0)
    prov = qc_case(clean(), CFG, dataset="d", case_id="c", phase_estimator=lambda _: est,
                   image_path=Path("x"))  # fmt: skip
    q5 = q5_results(qc_table("r", [prov]))[("d", "c")]
    on_window = qc_case(clean(), CFG, dataset="d", case_id="c", l3=(5, 25))
    assert next(f.value for f in on_window.flags if f.flag == "Q5_contrast_phase") == "unknown"
    reused = with_q5(on_window, q5, "provisional qc_completed seq 3")
    f5 = next(f for f in reused.flags if f.flag == "Q5_contrast_phase")
    assert (f5.value, f5.evidence["probability"]) == ("portal_venous", 1.0)
    assert f5.evidence["reused_from"] == "provisional qc_completed seq 3"
    assert reused.route == on_window.route and reused.l3_source == "model"


# --------------------------------------------------------------------------- routing


def _flag(sev: str, name: str = "X") -> FlagResult:
    return FlagResult(name, 0.0, sev)  # type: ignore[arg-type]


def test_route_rules() -> None:
    assert route([_flag("none")])[0] == "retain"
    assert route([_flag("soft"), _flag("none")])[0] == "review"
    assert route([_flag("soft", "A"), _flag("hard", "B")]) == ("exclude", ["hard:B", "soft:A"])


def test_qc_case_records_provisional_and_model_ranges() -> None:
    vol = volume(_with_rod(63, 30, slice(0, 6)))  # 54 voxels = 270 mm^3 on slices 0..5 (> 250)
    provisional = qc_case(vol, CFG, dataset="d", case_id="c")
    model = qc_case(vol, CFG, dataset="d", case_id="c", l3=(0, 5))
    assert (provisional.l3_source, provisional.l3, provisional.route) == (
        "provisional",
        L3,
        "retain",
    )
    assert (model.l3_source, model.l3, model.route) == ("model", (0, 5), "exclude")
    table = qc_table("run-1", [provisional, model])
    assert set(table["l3_source"]) == {"provisional", "model"}
    assert len(table) == 10  # 5 flags x 2 evaluations


def test_run_qc_never_drops_cases_and_writes_thumbnails(tmp_path: Path) -> None:
    vols = {
        "a_clean": clean(),
        "b_trunc": volume(add_torso(blank(), r=75)),
        "c_arms": volume(_with_blob(8, 58, 12)),
    }

    def load(path: Path) -> object:
        if path.name == "missing":
            raise FileNotFoundError("no such image")
        return vols[path.name]

    rows = [{"dataset": "d", "case_id": k, "image_path": k} for k in [*vols, "missing"]]
    cases = run_qc(rows, CFG, resolve_image=Path, load=load, thumbs_dir=tmp_path)  # type: ignore[arg-type]
    routes = {c.case_id: c.route for c in cases}
    assert routes == {
        "a_clean": "retain",
        "b_trunc": "exclude",
        "c_arms": "review",
        "missing": "exclude",
    }
    missing = next(c for c in cases if c.case_id == "missing")
    assert missing.flags[0].flag == "load_error" and "no such image" in str(missing.flags[0].value)
    assert sorted(p.name for p in tmp_path.glob("*.png")) == ["d__b_trunc.png", "d__c_arms.png"]


# --------------------------------------------------------------------------- orientation


def test_volume_is_ras_left_right() -> None:
    """In LPS index space x increases toward patient Left; after loading it must point Right."""
    arr = np.zeros((2, 3, 4), np.int16)  # sitk array order (z, y, x)
    arr[:, :, 0] = 1  # x index 0 in LPS = patient's rightmost column
    img = sitk.GetImageFromArray(arr)  # identity direction = LPS
    vol = volume_from_sitk(img)
    assert vol.hu.shape == (4, 3, 2)
    assert vol.hu[-1, :, :].all() and not vol.hu[0, :, :].any()  # now at the Right end


def test_q1_ignores_internal_air() -> None:
    """Bowel gas / lungs inside the body must not dilute the edge-touch fraction."""
    solid = add_torso(blank(), r=63.05)
    holey = solid.copy()
    holey[44:84, 44:84, :] = -1000.0  # a large internal air pocket
    a = q1_truncated_fov(volume(solid), L3, F.Q1).value
    b = q1_truncated_fov(volume(holey), L3, F.Q1).value
    assert a == pytest.approx(b)


# --------------------------------------------------------------------------- L3 window (D-A)


def test_provisional_window_can_miss_l3_and_flags_fire_only_on_l3_window() -> None:
    """A long scan: the provisional window (middle 40 %) does not overlap L3 at all. Metal
    and an arm on the L3 slices are only seen when QC runs on the L3 window."""
    hu = add_torso(blank(nz=60), r=35)
    lo, hi = 2, 9  # L3 near the caudal end of the scan
    hu[63:66, 30:33, lo : hi + 1] = 3000.0  # 9 voxels x 8 slices x 5 mm^3 = 360 mm^3 (hard)
    hu[8:20, 58:70, lo : hi + 1] = MUSCLE  # arm beside the torso, L3 slices only
    vol = volume(hu)
    prov = qc_case(vol, CFG, dataset="d", case_id="c")
    assert prov.l3 is not None and (prov.l3[1] < lo or prov.l3[0] > hi)  # misses L3
    assert prov.route == "retain"
    l3 = qc_case(vol, CFG, dataset="d", case_id="c", l3=(lo, hi))
    assert l3.l3_source == "model" and l3.route == "exclude"
    assert {f.flag: f.severity for f in l3.flags}["Q3_metal"] == "hard"
    assert {f.flag: f.severity for f in l3.flags}["Q2_arms_in_field"] == "soft"


def test_run_qc_on_windows_only_qcs_cases_with_a_window(tmp_path: Path) -> None:
    rows = [{"dataset": "d", "case_id": c, "image_path": c} for c in ("a", "b")]
    out = run_qc(
        rows,
        CFG,
        resolve_image=lambda rel: Path(rel),
        load=lambda p: clean(),
        thumbs_dir=tmp_path,
        l3_windows={("d", "a"): (10, 14)},
    )
    assert [(c.case_id, c.l3_source, c.l3) for c in out] == [("a", "model", (10, 14))]
