"""Manifests: no leakage (rule 2), licence rejection at build time (rule 3), complete rows."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from ctgate.config import load_paths, resolve_data_path
from ctgate.data import manifest as mf
from ctgate.hashing import sha256_file
from phantoms import REPO_CONFIG

META = [
    {"image_id": "s0001", "split": "train", "manufacturer": "ge"},
    {"image_id": "s0002", "split": "val", "manufacturer": "ge"},
    {"image_id": "s0003", "split": "test", "manufacturer": "siemens"},
    {"image_id": "s0004", "split": "test", "manufacturer": ""},
]


def _ts_rows(tmp_path: Path, **kw: object) -> mf.BuildResult:
    for m in META:
        p = tmp_path / "TS" / m["image_id"] / "ct.nii.gz"
        p.parent.mkdir(parents=True)
        p.write_bytes(m["image_id"].encode())
    return mf.build_totalseg_manifest("TS", META, resolve=lambda rel: tmp_path / rel, **kw)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- rule 2


def test_totalseg_manifest_is_test_split_only(tmp_path: Path) -> None:
    res = _ts_rows(tmp_path)
    assert [r["case_id"] for r in res.rows] == ["s0003", "s0004"]
    assert {r["split"] for r in res.rows} == {"test"}
    assert res.rejection_summary() == {"split=train (not test)": 1, "split=val (not test)": 1}


def test_injected_train_id_fails_leakage_check(tmp_path: Path) -> None:
    rows = _ts_rows(tmp_path).rows
    mf.assert_no_leakage(rows, META)  # clean
    leaked = [*rows, {**rows[0], "case_id": "s0001"}]
    with pytest.raises(mf.LeakageError, match="s0001"):
        mf.assert_no_leakage(leaked, META)
    with pytest.raises(mf.LeakageError, match=r"not in meta\.csv"):
        mf.assert_no_leakage([{**rows[0], "case_id": "s9999"}], META)


def test_max_cases_deterministic_and_reported(tmp_path: Path) -> None:
    res = _ts_rows(tmp_path, max_cases=1)
    assert [r["case_id"] for r in res.rows] == ["s0003"]
    assert {"case_id": "s0004", "reason": "beyond max_cases=1"} in res.rejected


@pytest.mark.real_data
def test_committed_manifests_have_no_leakage() -> None:
    """Every manifests/*.csv in the repo, checked against the real meta.csv."""
    paths = load_paths(REPO_CONFIG)
    meta_csv = resolve_data_path(paths, paths["datasets"]["totalseg"]["meta_csv"])
    if not meta_csv.is_file():
        pytest.skip("TotalSegmentator meta.csv not available")
    meta = mf.read_totalseg_meta(meta_csv)
    for path in (REPO_CONFIG.parent / "manifests").glob("*.csv"):
        with path.open(newline="") as fh:
            mf.assert_no_leakage(list(csv.DictReader(fh)), meta)


# --------------------------------------------------------------------------- rule 3


INFO = [
    {"id": "case_000", "tcia_collection": "OpenA", "anatomic_region": "abdomen"},
    {"id": "case_001", "tcia_collection": "OpenB", "anatomic_region": "abdomen"},
    {"id": "case_002", "tcia_collection": "NonCommercial", "anatomic_region": "abdomen"},
    {"id": "case_003", "tcia_collection": "Unverified", "anatomic_region": "abdomen"},
    {"id": "case_004", "tcia_collection": "OpenA", "anatomic_region": "thorax"},
    {"id": "case_005", "tcia_collection": "Unlisted", "anatomic_region": "abdomen"},
] + [{"id": f"case_1{i:02d}", "tcia_collection": "OpenA", "anatomic_region": "abdomen"}
     for i in range(10)]  # fmt: skip
LIC = {
    "allowed": ["CC BY 3.0", "CC BY 4.0"],
    "collections": {
        "OpenA": {"licence": "CC BY 3.0"},
        "OpenB": {"licence": "CC BY 4.0"},
        "NonCommercial": {"licence": "CC BY-NC 3.0"},
        "Unverified": {"licence": None},
    },
}


def test_non_cc_by_rejected_with_reasons() -> None:
    res = mf.select_saros_cases(INFO, LIC, max_cases=100, seed=0)
    chosen = {r["id"] for r in res.rows}
    assert "case_002" not in chosen and "case_003" not in chosen and "case_005" not in chosen
    reasons = {r["case_id"]: r["reason"] for r in res.rejected}
    assert "CC BY-NC 3.0" in reasons["case_002"]
    assert "not verified" in reasons["case_003"]
    assert "missing from licence table" in reasons["case_005"]
    assert "region=thorax" in reasons["case_004"]


def test_repo_licence_table_only_the_two_verified_collections() -> None:
    """Owner verified Pancreas-CT and C4KC-KiTS (CC BY 3.0) on 2026-11-29; everything else is
    excluded with a reason; Pancreas-CT #25/#70 (removed in its Version 2) are rejected."""
    lic = yaml.safe_load((REPO_CONFIG / "saros_collection_licences.yaml").read_text())
    used = {k for k, v in lic["collections"].items() if not v.get("excluded")}
    assert used == {"Pancreas-CT", "C4KC-KiTS"}
    for name in used:
        entry = lic["collections"][name]
        assert entry["licence"] == "CC BY 3.0" and entry["verified_on"] and entry["source"]
    info = [
        {
            "id": "a",
            "tcia_collection": "Pancreas-CT",
            "tcia_case_id": "PANCREAS_0002",
            "anatomic_region": "abdomen",
        },
        {
            "id": "b",
            "tcia_collection": "C4KC-KiTS",
            "tcia_case_id": "KiTS-00001",
            "anatomic_region": "abdomen",
        },
        {
            "id": "c",
            "tcia_collection": "Pancreas-CT",
            "tcia_case_id": "PANCREAS_0025",
            "anatomic_region": "abdomen",
        },
        {
            "id": "d",
            "tcia_collection": "Pancreas-CT",
            "tcia_case_id": "PANCREAS_0070",
            "anatomic_region": "abdomen",
        },
        {
            "id": "e",
            "tcia_collection": "TCGA-LIHC",
            "tcia_case_id": "X",
            "anatomic_region": "abdomen",
        },
    ]
    res = mf.select_saros_cases(info, lic, max_cases=40, seed=1)
    assert [r["id"] for r in res.rows] == ["a", "b"]
    reasons = {r["case_id"]: r["reason"] for r in res.rejected}
    assert "removed in Pancreas-CT Version 2" in reasons["c"]
    assert "removed in Pancreas-CT Version 2" in reasons["d"]
    assert reasons["e"] == "collection 'TCGA-LIHC' excluded: not used in this study"


def test_saros_selection_capped_and_deterministic() -> None:
    a = mf.select_saros_cases(INFO, LIC, max_cases=5, seed=42)
    b = mf.select_saros_cases(INFO, LIC, max_cases=5, seed=42)
    assert [r["id"] for r in a.rows] == [r["id"] for r in b.rows]
    assert len(a.rows) == 5
    # the seed matters (adjacent seeds can coincide by chance, e.g. 42 and 43 here)
    subsets = {
        tuple(r["id"] for r in mf.select_saros_cases(INFO, LIC, max_cases=5, seed=s).rows)
        for s in range(42, 47)
    }
    assert len(subsets) > 1


BIND_KW: dict[str, object] = {
    "native_rel": "saros_native_nifti",
    "segmentations_rel": "saros_seg",
    "label_file": "body-regions.nii.gz",
    "licences": {"collections": {"Pancreas-CT": {"licence": "CC BY 4.0"}}},
}


def test_saros_images_refused_until_available(tmp_path: Path) -> None:
    with pytest.raises(mf.ManifestError, match="not available"):
        mf.bind_saros_images([], None, resolve=lambda r: tmp_path / r, **BIND_KW)  # type: ignore[arg-type]


def _saros_row(cid: str) -> dict[str, str]:
    return {
        "id": cid,
        "tcia_collection": "Pancreas-CT",
        "tcia_series_instance_uid": f"1.2.{cid[-1]}",
        "split": "fold-2",
        "gender": "female",
    }


def test_saros_binding_native_ct_and_honest_rejections(tmp_path: Path) -> None:
    """Audit D4: bound rows point at native NIfTI; missing/failed CTs are rejected with a reason."""
    native = tmp_path / "saros_native_nifti"
    native.mkdir()
    (native / "case_001.nii.gz").write_bytes(b"ct1")
    index = {
        "case_001": {
            "case_id": "case_001",
            "status": "ok",
            "image": "case_001.nii.gz",
            "sha256": sha256_file(native / "case_001.nii.gz"),
            "manufacturer": "siemens",
            "slice_thickness_mm": "1.0",
        },
        "case_002": {
            "case_id": "case_002",
            "status": "failed",
            "reason": "non-uniform slice spacing",
        },
    }
    res = mf.bind_saros_images(
        [_saros_row("case_001"), _saros_row("case_002"), _saros_row("case_003")],
        index,
        resolve=lambda r: tmp_path / r,
        **BIND_KW,  # type: ignore[arg-type]
    )
    (row,) = res.rows
    assert row["image_path"] == "saros_native_nifti/case_001.nii.gz"
    assert json.loads(row["label_paths"]) == {"reference": "saros_seg/case_001/body-regions.nii.gz"}
    assert row["split"] == "saros-fold-2"  # never confusable with TotalSegmentator's split
    assert row["licence"] == "CC BY 4.0" and row["manufacturer"] == "siemens"
    assert res.rejection_summary() == {
        "conversion: non-uniform slice spacing": 1,
        "CT not downloaded/converted": 1,
    }
    mf.write_manifest(res.rows, tmp_path / "m.csv")  # complete rows (rule 3)
    (native / "case_001.nii.gz").write_bytes(b"changed")
    with pytest.raises(mf.ManifestError, match="changed since conversion"):
        mf.bind_saros_images(
            [_saros_row("case_001")], index, resolve=lambda r: tmp_path / r, **BIND_KW
        )  # type: ignore[arg-type]


def test_rows_must_be_complete(tmp_path: Path) -> None:
    rows = _ts_rows(tmp_path).rows
    mf.write_manifest(rows, tmp_path / "ok.csv")
    with pytest.raises(mf.ManifestError, match="licence"):
        mf.write_manifest([{**rows[0], "licence": ""}], tmp_path / "bad.csv")
