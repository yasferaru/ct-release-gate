"""Data manifests with per-file licence and SHA-256 (architecture §2, stage 1).

Rules enforced here:
- D1 / rule 2: TotalSegmentator rows come ONLY from split == "test" in meta.csv, and
  `assert_no_leakage` raises if any train/val id reaches a manifest.
- D2 / rule 3: every row carries dataset, case_id, image_path, label_paths,
  source_collection, licence, access, split, sha256. SAROS rows whose collection licence is
  not CC BY 3.0 / 4.0 (including unverified) are REJECTED at build time, with reasons.
Paths in the manifest are relative to data_root (rule 9).
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ctgate.hashing import sha256_file

REQUIRED_COLUMNS: tuple[str, ...] = (
    "dataset",
    "case_id",
    "image_path",
    "label_paths",
    "source_collection",
    "licence",
    "access",
    "split",
    "sha256",
)
TOTALSEG_LICENCE = "CC BY 4.0"
TOTALSEG_META_COLUMNS: tuple[str, ...] = (
    "age",
    "gender",
    "institute",
    "study_type",
    "manufacturer",
    "scanner_model",
    "kvp",
    "pathology",
    "pathology_location",
)


class ManifestError(RuntimeError):
    """The manifest cannot be built as specified."""


class LeakageError(ManifestError):
    """A TotalSegmentator train/val case reached an evaluation manifest (rule 2)."""


@dataclass(frozen=True)
class BuildResult:
    rows: list[dict[str, str]]
    rejected: list[dict[str, str]] = field(default_factory=list)  # case_id, reason

    def rejection_summary(self) -> dict[str, int]:
        return dict(Counter(r["reason"] for r in self.rejected).most_common())


# --------------------------------------------------------------------------- TotalSegmentator


def read_totalseg_meta(meta_csv: Path) -> list[dict[str, str]]:
    """meta.csv is ';'-separated with a UTF-8 BOM on the first header."""
    with meta_csv.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def assert_no_leakage(rows: Sequence[dict[str, str]], meta: Sequence[dict[str, str]]) -> None:
    """Raise if any TotalSegmentator case in `rows` is not split == "test" in meta.csv."""
    split = {m["image_id"]: m["split"] for m in meta}
    bad = sorted(
        f"{r['case_id']} ({split.get(r['case_id'], 'not in meta.csv')})"
        for r in rows
        if r["dataset"] == "totalseg" and split.get(r["case_id"]) != "test"
    )
    if bad:
        raise LeakageError(f"non-test TotalSegmentator cases in eval manifest: {bad}")


def build_totalseg_manifest(
    root_rel: str,
    meta: Sequence[dict[str, str]],
    *,
    resolve: Callable[[str], Path],
    max_cases: int | None = None,
    case_ids: Collection[str] | None = None,
) -> BuildResult:
    """One row per test-split case (sorted ids; first `max_cases` if given; only `case_ids`
    if given, which must all be test-split cases)."""
    test = sorted((m for m in meta if m["split"] == "test"), key=lambda m: m["image_id"])
    non_test = [m for m in meta if m["split"] != "test"]
    rejected = [
        {"case_id": m["image_id"], "reason": f"split={m['split']} (not test)"} for m in non_test
    ]
    if case_ids is not None:
        outside = sorted(set(case_ids) - {m["image_id"] for m in test})
        if outside:
            raise LeakageError(f"listed TotalSegmentator cases not in the test split: {outside}")
        rejected += [
            {"case_id": m["image_id"], "reason": "not in the declared scope"}
            for m in test
            if m["image_id"] not in case_ids
        ]
        test = [m for m in test if m["image_id"] in case_ids]
    if max_cases is not None:
        rejected += [
            {"case_id": m["image_id"], "reason": f"beyond max_cases={max_cases}"}
            for m in test[max_cases:]
        ]
        test = test[:max_cases]
    rows = []
    for m in test:
        cid = m["image_id"]
        image = f"{root_rel}/{cid}/ct.nii.gz"
        # R6 is scored by vertebral level (audit D1): every reference vertebra is needed.
        vertebrae = f"{root_rel}/{cid}/segmentations"
        rows.append(
            {
                "dataset": "totalseg",
                "case_id": cid,
                "image_path": image,
                "label_paths": json.dumps({"vertebrae_dir": vertebrae}),
                "source_collection": "TotalSegmentator-v2.0.1",
                "licence": TOTALSEG_LICENCE,
                "access": "open (Zenodo)",
                "split": "test",
                "sha256": sha256_file(resolve(image)),
                **{k: m.get(k, "") for k in TOTALSEG_META_COLUMNS},
            }
        )
    assert_no_leakage(rows, meta)
    return BuildResult(rows, rejected)


# --------------------------------------------------------------------------- SAROS


def saros_licence_problems(
    info: Sequence[dict[str, str]], licences: dict[str, Any]
) -> dict[str, str]:
    """{case id: rejection reason} for every series that may not be used: collection not
    verified or not CC BY 3.0/4.0, collection excluded from the study, or the case itself
    excluded (e.g. removed from a later version of its collection)."""
    allowed = set(licences["allowed"])
    table = licences["collections"]
    out = {}
    for r in info:
        coll = r["tcia_collection"]
        entry = table.get(coll) or {}
        lic = entry.get("licence")
        excluded_case = (entry.get("excluded_cases") or {}).get(r.get("tcia_case_id", ""))
        if coll not in table:
            out[r["id"]] = f"collection {coll!r} missing from licence table"
        elif entry.get("excluded"):
            out[r["id"]] = f"collection {coll!r} excluded: {entry.get('reason', 'no reason given')}"
        elif excluded_case:
            out[r["id"]] = f"case {r['tcia_case_id']} excluded: {excluded_case}"
        elif lic is None:
            out[r["id"]] = f"licence of {coll!r} not verified (TODO)"
        elif lic not in allowed:
            out[r["id"]] = f"licence of {coll!r} is {lic!r}, not CC BY 3.0/4.0"
    return out


def select_saros_cases(
    info: Sequence[dict[str, str]],
    licences: dict[str, Any],
    *,
    max_cases: int,
    seed: int,
    region: str = "abdomen",
) -> BuildResult:
    """Reject non-CC-BY first, then pick `max_cases` of the eligible `region` series.

    Deterministic: eligible ids are sorted, then sampled with numpy's seeded Generator.
    Rows carry SAROS metadata only; image paths and hashes are bound separately.
    """
    problems = saros_licence_problems(info, licences)
    rejected = [{"case_id": cid, "reason": reason} for cid, reason in sorted(problems.items())]
    rejected += [
        {"case_id": r["id"], "reason": f"region={r['anatomic_region']} (not {region})"}
        for r in info
        if r["id"] not in problems and r["anatomic_region"] != region
    ]
    eligible = sorted(
        (r for r in info if r["id"] not in problems and r["anatomic_region"] == region),
        key=lambda r: r["id"],
    )
    if len(eligible) > max_cases:
        pick = sorted(np.random.default_rng(seed).choice(len(eligible), max_cases, replace=False))
        chosen = {eligible[i]["id"] for i in pick}
        rejected += [
            {"case_id": r["id"], "reason": f"not sampled (max_cases={max_cases})"}
            for r in eligible
            if r["id"] not in chosen
        ]
        eligible = [r for r in eligible if r["id"] in chosen]
    return BuildResult(list(eligible), rejected)


def select_saros_stratified(
    info: Sequence[dict[str, str]],
    licences: dict[str, Any],
    *,
    per_collection: Mapping[str, int],
    seed: int,
    region: str = "abdomen",
    among: Collection[str] | None = None,
) -> BuildResult:
    """Fixed number of series per source collection, for a declaration scope. Pure.

    Eligible = licence-cleared (rule 3), `region`, and (if given) in `among` (e.g. the parent
    scope's cases). Deterministic: one numpy Generator seeded with `seed` samples each
    collection in sorted collection order, from that collection's eligible ids sorted.
    Raises ManifestError if a collection has fewer eligible series than requested."""
    problems = saros_licence_problems(info, licences)
    rejected = [{"case_id": cid, "reason": reason} for cid, reason in sorted(problems.items())]
    pool: dict[str, list[dict[str, str]]] = {c: [] for c in per_collection}
    for r in sorted(info, key=lambda r: r["id"]):
        if r["id"] in problems:
            continue
        if r["anatomic_region"] != region:
            reason = f"region={r['anatomic_region']} (not {region})"
        elif among is not None and r["id"] not in among:
            reason = "not in the parent scope"
        elif r["tcia_collection"] not in per_collection:
            reason = f"collection {r['tcia_collection']!r} not sampled in this scope"
        else:
            pool[r["tcia_collection"]].append(r)
            continue
        rejected.append({"case_id": r["id"], "reason": reason})
    rng = np.random.default_rng(seed)
    chosen: list[dict[str, str]] = []
    for coll in sorted(per_collection):
        n, rows = per_collection[coll], pool[coll]
        if len(rows) < n:
            raise ManifestError(f"{coll}: {len(rows)} eligible series, scope asks for {n}")
        pick = set(rng.choice(len(rows), n, replace=False).tolist())
        chosen += [r for i, r in enumerate(rows) if i in pick]
        rejected += [
            {"case_id": r["id"], "reason": f"not sampled ({n} per collection, seed {seed})"}
            for i, r in enumerate(rows)
            if i not in pick
        ]
    return BuildResult(sorted(chosen, key=lambda r: r["id"]), rejected)


NATIVE_INDEX = "index.csv"  # written by scripts/convert_saros_dicom.py
NOT_CONVERTED = "CT not downloaded/converted"
SAROS_ACCESS = "TCIA (NBIA Data Retriever); segmentations CC BY 4.0"


def read_native_index(native_dir: Path) -> dict[str, dict[str, str]]:
    """{SAROS case id: index row} from the conversion index."""
    path = native_dir / NATIVE_INDEX
    if not path.is_file():
        raise ManifestError(
            f"{path} not found: convert the downloaded SAROS DICOM first "
            "(scripts/convert_saros_dicom.py)"
        )
    with path.open(newline="") as fh:
        return {r["case_id"]: r for r in csv.DictReader(fh)}


def bind_saros_images(
    selected: Sequence[dict[str, str]],
    index: dict[str, dict[str, str]] | None,
    *,
    native_rel: str,
    segmentations_rel: str,
    label_file: str,
    licences: dict[str, Any],
    resolve: Callable[[str], Path],
) -> BuildResult:
    """Bind each selected SAROS series to its native-resolution CT (audit D4).

    Cases whose CT is missing or failed conversion are REJECTED with the reason, never
    dropped silently. The image hash is recomputed and must match the conversion index."""
    if index is None:
        raise ManifestError(
            "SAROS CT images are not available: download them (trimmed .tcia manifest), run "
            "scripts/convert_saros_dicom.py, and set datasets.saros.native_nifti"
        )
    rows, rejected = [], []
    for r in selected:
        cid = r["id"]
        ix = index.get(cid)
        if ix is None:
            rejected.append({"case_id": cid, "reason": NOT_CONVERTED})
            continue
        if ix.get("status") != "ok":
            rejected.append({"case_id": cid, "reason": f"conversion: {ix.get('reason', '')}"})
            continue
        image = f"{native_rel}/{ix['image']}"
        sha = sha256_file(resolve(image))
        if sha != ix["sha256"]:
            raise ManifestError(f"{image} changed since conversion (sha256 differs from index)")
        rows.append(
            {
                "dataset": "saros",
                "case_id": cid,
                "image_path": image,
                "label_paths": json.dumps({"reference": f"{segmentations_rel}/{cid}/{label_file}"}),
                "source_collection": r["tcia_collection"],
                "licence": str(licences["collections"][r["tcia_collection"]]["licence"]),
                "access": SAROS_ACCESS,
                "split": f"saros-{r['split']}",  # SAROS's own folds, unrelated to TotalSeg
                "sha256": sha,
                "series_instance_uid": r["tcia_series_instance_uid"],
                "gender": r.get("gender", ""),
                "manufacturer": ix.get("manufacturer", ""),
                "slice_thickness_mm": ix.get("slice_thickness_mm", ""),
            }
        )
    return BuildResult(rows, rejected)


# --------------------------------------------------------------------------- output


def validate_rows(rows: Sequence[dict[str, str]]) -> None:
    """Every required column present and non-empty (rule 3)."""
    for r in rows:
        empty = [c for c in REQUIRED_COLUMNS if not str(r.get(c, "")).strip()]
        if empty:
            raise ManifestError(f"{r.get('dataset')}/{r.get('case_id')}: empty {empty}")


def write_manifest(rows: Sequence[dict[str, str]], path: Path) -> None:
    """Required columns first, then metadata columns (sorted), one row per case."""
    validate_rows(rows)
    extra = sorted({k for r in rows for k in r} - set(REQUIRED_COLUMNS))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[*REQUIRED_COLUMNS, *extra], lineterminator="\n")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["dataset"], r["case_id"])):
            w.writerow({k: r.get(k, "") for k in [*REQUIRED_COLUMNS, *extra]})
