"""Audit 2026-11-29 fixes: grid checks, SAROS scoring on the label grid, ignore label,
R6 by vertebral level, training-overlap evidence. Synthetic volumes only."""

from __future__ import annotations

import locale
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import yaml

from ctgate.data.ingest import (
    GridMismatchError,
    assert_inside,
    grid_differences,
    volume_from_sitk,
)
from ctgate.eval.runner import SarosGrid, saros_on_label_grid, score_saros_case, summarise
from ctgate.gate.decide import apply_training_overlap, decide
from ctgate.gate.requirements import (
    RequirementResult,
    ThresholdsConfig,
    check_r6_l3_localisation,
)
from ctgate.models.base import training_overlap
from ctgate.readout.bodycomp import ReadoutConfig
from ctgate.readout.l3 import ZExtent, level_offset
from ctgate.readout.table import load_mask
from phantoms import REPO_CONFIG

CFG = ReadoutConfig(
    schema_version=1,
    muscle_hu=(-29, 150),
    sat_hu=(-190, -30),
    vertebral_body={"min_canal_fraction": 0.25},
)
THR = ThresholdsConfig.model_validate(yaml.safe_load((REPO_CONFIG / "thresholds.yaml").read_text()))
R6 = next(r for r in THR.requirements if r.id == "R6")


def img(
    arr: np.ndarray,
    spacing: tuple[float, float, float],
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> sitk.Image:
    """arr[x, y, z] -> SimpleITK image with identity direction."""
    out = sitk.GetImageFromArray(np.transpose(arr, (2, 1, 0)))
    out.SetSpacing(spacing)
    out.SetOrigin(origin)
    return out


def ring(nx: int, nz: int, r: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """(muscle ring, fat core) over all slices, centred."""
    x, y = np.mgrid[:nx, :nx]
    d = np.hypot(x - nx / 2, y - nx / 2)
    muscle = np.repeat(((d <= r) & (d > 0.7 * r))[:, :, None], nz, axis=2)
    fat = np.repeat((d <= 0.7 * r)[:, :, None], nz, axis=2)
    return muscle, fat


# --------------------------------------------------------------------------- grid checks


def test_grid_differences_reports_each_field() -> None:
    a = volume_from_sitk(img(np.zeros((8, 8, 4), np.int16), (1.0, 1.0, 2.0)))
    assert grid_differences(a, a) == []
    moved = volume_from_sitk(img(np.zeros((8, 8, 4), np.int16), (1.0, 1.0, 2.0), (0, 0, 10.0)))
    thick = volume_from_sitk(img(np.zeros((8, 8, 4), np.int16), (1.0, 1.0, 5.0)))
    assert any("origin" in d for d in grid_differences(a, moved))
    assert any("spacing" in d for d in grid_differences(a, thick))


def test_same_shape_mask_on_another_grid_is_refused(tmp_path: Path) -> None:
    """The audit's silent-misalignment case: same matrix size, shifted z origin."""
    ct = volume_from_sitk(img(np.zeros((16, 16, 10), np.int16), (1.0, 1.0, 1.0)))
    p = tmp_path / "m.nii.gz"
    sitk.WriteImage(img(np.ones((16, 16, 10), np.uint8), (1.0, 1.0, 1.0), (0, 0, 7.0)), str(p))
    with pytest.raises(GridMismatchError, match="origin"):
        load_mask(p, ct)
    sitk.WriteImage(img(np.ones((16, 16, 10), np.uint8), (1.0, 1.0, 1.0)), str(p))
    assert load_mask(p, ct).all()


def test_reference_outside_ct_is_refused() -> None:
    ct = img(np.zeros((16, 16, 50), np.int16), (1.0, 1.0, 1.0))
    inside = img(np.zeros((16, 16, 10), np.uint8), (1.0, 1.0, 5.0))
    assert_inside(inside, ct, "ok")
    far = img(np.zeros((16, 16, 10), np.uint8), (1.0, 1.0, 5.0), (0, 0, 300.0))
    with pytest.raises(GridMismatchError, match="not inside"):
        assert_inside(far, ct, "SAROS reference vs CT")


# --------------------------------------------------------------------------- SAROS on label grid


def _native_case(nz_native: int = 100) -> tuple[sitk.Image, dict[str, sitk.Image], sitk.Image]:
    """Native CT at 1 mm z, SAROS-like label at 5 mm z over the same physical space."""
    n = 64
    muscle, fat = ring(n, nz_native)
    hu = np.full((n, n, nz_native), -1000, np.int16)
    hu[muscle], hu[fat] = 40, -100
    l3 = np.zeros_like(muscle)
    l3[30:34, 30:34, 40:70] = True  # z 40..69 mm
    ct = img(hu, (1.0, 1.0, 1.0))
    masks = {
        "skeletal_muscle": img(muscle.astype(np.uint8), (1.0, 1.0, 1.0)),
        "subcutaneous_fat": img(fat.astype(np.uint8), (1.0, 1.0, 1.0)),
        "vertebrae_L3": img(l3.astype(np.uint8), (1.0, 1.0, 1.0)),
    }
    nz_lab = nz_native // 5  # label slice k sits at z = 5k mm, i.e. native slice 5k
    lm, lf = ring(n, nz_lab)
    lab = np.full((n, n, nz_lab), 255, np.int16)
    for z in range(0, nz_lab, 5):  # every 5th 5 mm slice annotated
        lab[:, :, z] = 0
        lab[:, :, z][lf[:, :, z]] = 1
        lab[:, :, z][lm[:, :, z]] = 2
    return ct, masks, img(lab, (1.0, 1.0, 5.0))


def test_native_prediction_scored_on_label_grid() -> None:
    ct, masks, label = _native_case()
    g = saros_on_label_grid(ct, masks, label)
    assert g.labels.shape == g.muscle.shape == g.hu.shape == (64, 64, 20)
    assert g.spacing[2] == pytest.approx(5.0)
    s = score_saros_case(g, 2, 1, 255, CFG, restrict_to_torso=False, body_hu_threshold=-500)
    assert {r["z"] for r in s.slices} == {0, 5, 10, 15}  # annotated slices only
    assert all(r["dice"] == pytest.approx(1.0) for r in s.slices)
    # model L3 spans 40..69 mm -> label slices 8..13 -> only annotated slice 10 is inside
    assert s.status == "ok" and s.l3_annotated_z == [10] and s.n_l3_slices == 1
    assert s.model_sma_cm2 == pytest.approx(s.ref_sma_cm2)
    assert s.model_sat_cm2 == pytest.approx(s.ref_sat_cm2)


def test_mask_not_on_ct_grid_fails_loudly() -> None:
    ct, masks, label = _native_case()
    masks["skeletal_muscle"].SetOrigin((0.0, 0.0, 3.0))
    with pytest.raises(GridMismatchError, match="skeletal_muscle"):
        saros_on_label_grid(ct, masks, label)


def test_ignore_voxels_inside_annotated_slice_are_not_scored() -> None:
    muscle, fat = ring(32, 5, r=10)
    labels = np.full(muscle.shape, 255, np.int32)
    labels[:, :, 2] = 0
    labels[:, :, 2][muscle[:, :, 2]] = 2
    labels[:16, :, 2] = 255  # half of the annotated slice is ignore
    g = SarosGrid(
        hu=np.where(muscle, 40.0, -1000.0),
        muscle=muscle,  # model predicts the full ring, including the ignored half
        sat=fat,
        l3=np.zeros_like(muscle),
        labels=labels,
        spacing=(1.0, 1.0, 5.0),
    )
    s = score_saros_case(g, 2, 1, 255, CFG, restrict_to_torso=False, body_hu_threshold=-500)
    assert [r["dice"] for r in s.slices] == [pytest.approx(1.0)]
    assert s.status == "l3_missing"


# --------------------------------------------------------------------------- R6 by level

REF = {
    "L1": ZExtent(54, 63, 58.5),
    "L2": ZExtent(42, 51, 46.5),
    "L3": ZExtent(30, 39, 34.5),
    "L4": ZExtent(18, 27, 22.5),
}


@pytest.mark.parametrize(
    ("pred", "expected"),
    [
        (34.0, ("ok", 0, "L3")),
        (46.0, ("ok", -1, "L2")),  # one level cranial
        (22.0, ("ok", 1, "L4")),  # one level caudal
        (58.0, ("ok", -2, "L1")),  # two levels off
        (28.0, ("ok", 1, "L4")),  # disc gap: nearest centroid
        (80.0, ("outside_reference_coverage", None, None)),
        (None, ("l3_missing", None, None)),
    ],
)
def test_level_offset(pred: float | None, expected: tuple[object, ...]) -> None:
    assert level_offset(REF, pred) == expected


def test_no_reference_l3() -> None:
    assert level_offset({"L2": REF["L2"]}, 40.0) == ("no_reference_l3", None, None)


def test_r6_within_one_level_and_exact_reported() -> None:
    offsets = [0, 0, 1, -1, 2, 0, 0, 0, 0, 0]
    cases = pd.DataFrame(
        [
            {
                "dataset": "totalseg",
                "case_id": f"t{i}",
                "route": "retain",
                "status": "ok",
                "l3_level_offset": o,
            }
            for i, o in enumerate(offsets)
        ]
        + [
            {
                "dataset": "totalseg",
                "case_id": "tx",
                "route": "retain",
                "status": "outside_reference_coverage",
                "l3_level_offset": None,
            },
            {
                "dataset": "totalseg",
                "case_id": "ty",
                "route": "retain",
                "status": "no_reference_l3",
                "l3_level_offset": None,
            },
        ]
    )
    cases = cases.assign(
        contrast_phase=None, manufacturer=None, source_collection=None, thickness_bin=None
    )
    slices = pd.DataFrame(columns=["dataset", "case_id", "scope", "z", "dice", "hd95_mm"])
    m = summarise(slices, cases, THR)
    pick = lambda k: m[(m.metric == k) & (m.population == "retained")].iloc[0]  # noqa: E731
    assert pick("l3_within_fraction")["n_cases"] == 11  # no_reference_l3 not in denominator
    assert pick("l3_within_fraction")["value"] == pytest.approx(9 / 11)  # |2| and outside fail
    assert pick("l3_exact_level_fraction")["value"] == pytest.approx(7 / 11)
    res = check_r6_l3_localisation(m, R6, "point_estimate")
    assert res.status == "FAIL"
    assert res.measured["exact_level_fraction (not gated)"] == pytest.approx(7 / 11)
    assert set(res.margin) == {"fraction_within"}  # exact level is never gated


# --------------------------------------------------------------------------- training overlap


def _res(rid: str, status: str, dataset: str) -> RequirementResult:
    return RequirementResult(rid, status, True, "f", dataset, "retained")  # type: ignore[arg-type]


def test_training_overlap_never_counts_toward_verdict() -> None:
    results = [_res(r, "PASS", "saros") for r in ("R1", "R2", "R3", "R5")]
    results.append(_res("R6", "PASS", "totalseg_test"))
    assert decide(results, THR).verdict == "RELEASABLE"
    note = "not valid evidence: training overlap with TotalSegmentator dataset"
    info = {"name": "degraded-x", "inner": {"training_overlap": {"totalseg_test": note}}}
    marked = apply_training_overlap(results, training_overlap(info))
    r6 = next(r for r in marked if r.id == "R6")
    assert r6.status == "INSUFFICIENT_EVIDENCE" and r6.evidence_note == note
    d = decide(marked, THR)
    assert d.verdict == "NOT_RELEASABLE" and d.not_passed == {"R6": "INSUFFICIENT_EVIDENCE"}


# --------------------------------------------------------------------- SAROS DICOM -> native NIfTI


def _write_series(folder: Path, uid: str, z_positions: list[float]) -> None:
    """Minimal synthetic CT DICOM series (one file per slice) with the given z positions.

    GDCM's DICOM *writer* resets the process locale to "C" (ASCII default text encoding),
    which would break later UTF-8 reads in the same test session; restore it afterwards.
    (Reading DICOM, as the conversion script does, leaves the locale alone.)"""
    saved = locale.setlocale(locale.LC_ALL)
    try:
        _write_series_files(folder, uid, z_positions)
    finally:
        locale.setlocale(locale.LC_ALL, saved)


def _write_series_files(folder: Path, uid: str, z_positions: list[float]) -> None:
    folder.mkdir(parents=True)
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for i, z in enumerate(z_positions):
        sl = sitk.GetImageFromArray(np.full((1, 8, 8), 40 + i, np.int16))
        sl.SetSpacing((0.8, 0.8, 1.0))
        for tag, value in {
            "0008|0060": "CT",
            "0008|0070": "SIEMENS",
            "0018|0050": "1.0",
            "0020|000d": "1.2.3",
            "0020|000e": uid,
            "0020|0013": str(i + 1),
            "0020|0032": f"0\\0\\{z}",
            "0020|0037": "1\\0\\0\\0\\1\\0",
            "0008|0018": f"{uid}.{i + 1}",
        }.items():
            sl.SetMetaData(tag, value)
        writer.SetFileName(str(folder / f"{i:03d}.dcm"))
        writer.Execute(sl)


def test_dicom_index_and_native_conversion(tmp_path: Path) -> None:
    from ctgate.data.ingest import convert_series, index_dicom_series, uniform_spacing

    _write_series(tmp_path / "dl" / "a" / "deep", "1.2.3.4", [float(z) for z in range(10)])
    _write_series(tmp_path / "dl" / "b", "1.2.3.5", [0.0, 1.0, 2.0, 4.0, 5.0])  # one missing
    idx = index_dicom_series(tmp_path / "dl")
    assert set(idx) == {"1.2.3.4", "1.2.3.5"}
    info = convert_series(idx["1.2.3.4"], "1.2.3.4", tmp_path / "out" / "case_001.nii.gz")
    assert info["n_slices"] == 10 and info["manufacturer"] == "SIEMENS"
    img = sitk.ReadImage(str(tmp_path / "out" / "case_001.nii.gz"))
    assert img.GetSize() == (8, 8, 10)
    assert img.GetSpacing() == pytest.approx((0.8, 0.8, 1.0))  # native: not resampled
    with pytest.raises(ValueError, match="non-uniform"):
        convert_series(idx["1.2.3.5"], "1.2.3.5", tmp_path / "out" / "case_002.nii.gz")
    assert uniform_spacing([0.0, 1.0, 2.0]) == pytest.approx(1.0)
    assert uniform_spacing([0.0, 1.0, 3.0]) is None


def test_near_orthonormal_header_is_read_sheared_is_refused(tmp_path: Path) -> None:
    """16 of 89 TotalSeg test CTs have direction cosines off by ~1e-4 (header rounding)."""
    import nibabel as nib

    from ctgate.data.ingest import header_tolerance, read_image_file

    def write(eps: float) -> Path:
        a = np.diag([1.5, 1.5, 1.5, 1.0])
        a[0, 1] = 1.5 * eps  # tiny shear between the first two axes
        p = tmp_path / f"ct_{eps}.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros((6, 6, 4), np.int16), a), str(p))
        return p

    rounding = write(2e-4)
    with pytest.raises(RuntimeError, match="orthonormal"):
        sitk.ReadImage(str(rounding))  # what plain SimpleITK does
    with pytest.raises(GridMismatchError, match="no header tolerance is declared"):
        read_image_file(rounding)  # strict unless a tolerance is declared
    with header_tolerance(1e-3) as tol:
        img = read_image_file(rounding)
        assert read_image_file(rounding).GetDirection() == img.GetDirection()  # deterministic
        with pytest.raises(GridMismatchError, match="sheared"):
            read_image_file(write(5e-2))
    assert img.GetSize() == (6, 6, 4)
    # every image accepted under tolerance is logged once, with its deviation
    assert [a["path"] for a in tol.accepted] == [str(rounding)]
    assert 1e-4 < float(tol.accepted[0]["direction_deviation"]) < 1e-3
    with header_tolerance(1e-4), pytest.raises(GridMismatchError, match="declared"):
        read_image_file(rounding)  # the declared value, not a constant, decides


def test_repo_qc_yaml_declares_header_tolerance() -> None:
    qc = yaml.safe_load((REPO_CONFIG / "qc.yaml").read_text())
    assert qc["ingest"]["max_direction_deviation"] == pytest.approx(1e-3)


def test_report_separates_training_overlap_from_small_n() -> None:
    """Housekeeping item 7: 'training overlap' and 'n < 10' are different reasons."""
    from dataclasses import asdict

    from ctgate.gate.requirements import check_r4_subgroups
    from ctgate.report.render import gate_rows, model_limitations

    overlap = apply_training_overlap(
        [_res("R6", "PASS", "totalseg_test")], {"totalseg_test": "not valid evidence: x"}
    )[0]
    r4 = next(r for r in THR.requirements if r.id == "R4")
    m = pd.DataFrame(
        [
            {
                "metric": "dice_median",
                "population": "retained",
                "dataset": "saros",
                "scope": "l3",
                "n_cases": 4,
                "value": 0.9,
            },
            {
                "metric": "dice_median_subgroup",
                "population": "retained",
                "dataset": "saros",
                "scope": "l3",
                "subgroup_var": "contrast_phase",
                "subgroup_level": "arterial",
                "n_cases": 4,
                "value": 0.9,
                "evidence": "INSUFFICIENT_EVIDENCE",
            },
        ]
    )
    small = check_r4_subgroups(m, r4, "point_estimate")
    assert small.status == overlap.status == "INSUFFICIENT_EVIDENCE"
    rows = {r["id"]: r for r in gate_rows([asdict(overlap), asdict(small)], {}, 10)}
    assert rows["R6"]["evidence_reason"].startswith("training overlap")
    assert "n < 10" not in rows["R6"]["evidence_reason"]
    assert "n < 10" in rows["R4"]["evidence_reason"]
    assert "training overlap" not in rows["R4"]["evidence_reason"]
    # adapter-declared limitations reach the report, also through the degraded wrapper
    started = {"payload": {"version_info": {"inner": {"report_limitations": ["outside use"]}}}}
    assert model_limitations(started) == ["outside use"]


def test_oblique_rounded_header_matches_clean_mask_of_same_grid(tmp_path: Path) -> None:
    """TotalSeg s0295-like: oblique grid (~15 deg), sform rounded by ~2e-4, reference mask
    written with the clean rotation. Both must read as the SAME grid (ITK's permissive mode
    did not: it returned a direction up to 0.5 away)."""
    import nibabel as nib

    from ctgate.data.ingest import assert_same_grid, header_tolerance, read_image_file

    th = np.deg2rad(15.0)
    rot = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    clean = np.eye(4)
    clean[:3, :3] = rot * 1.5
    clean[:3, 3] = (-100.0, 20.0, 300.0)
    rounded = clean.copy()
    rounded[0, 1] += 1.5 * 2e-4  # header rounding: no longer orthonormal
    # As in the TotalSegmentator dataset: the reference mask carries the nearest orthonormal
    # rotation of the CT's rounded sform (checked on all 16 affected test cases: 1e-8).
    u, _s, vt = np.linalg.svd(rounded[:3, :3] / 1.5)
    clean[:3, :3] = (u @ vt) * 1.5
    ct_p, mask_p = tmp_path / "ct.nii.gz", tmp_path / "mask.nii.gz"
    for arr, aff, p in ((np.zeros((8, 8, 6), np.int16), rounded, ct_p),
                        (np.zeros((8, 8, 6), np.uint8), clean, mask_p)):  # fmt: skip
        img = nib.Nifti1Image(arr, aff)
        img.set_sform(aff, code=2)
        img.set_qform(None, code=0)
        nib.save(img, str(p))
    with header_tolerance(1e-3) as tol:
        ct = volume_from_sitk(read_image_file(ct_p))
    mask = volume_from_sitk(read_image_file(mask_p))
    assert_same_grid(mask, ct, "mask vs CT")  # raises if the CT orientation were wrong
    assert len(tol.accepted) == 1 and tol.accepted[0]["path"] == str(ct_p)


def test_dicom_index_skips_non_dicom_folders_quietly(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """NBIA layout: metadata.csv at the root and a LICENSE per collection folder. These are
    counted, not reported as raw ITK "No Series were found" warnings."""
    from ctgate.data.ingest import index_dicom_series

    root = tmp_path / "dl"
    _write_series(root / "Coll" / "P1" / "study" / "series", "1.2.3.4", [0.0, 1.0, 2.0])
    (root / "metadata.csv").write_text("a,b\n")
    (root / "Coll" / "LICENSE").write_text("CC BY 3.0\n")
    capfd.readouterr()
    skipped: list[Path] = []
    idx = index_dicom_series(root, skipped)
    err = capfd.readouterr().err
    assert set(idx) == {"1.2.3.4"}
    assert sorted(skipped) == sorted([root, root / "Coll"])
    assert "No Series were found" not in err
