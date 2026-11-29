"""Convert the downloaded SAROS source DICOM to native-resolution NIfTI (audit 2026-11-29, D4).

    .venv/bin/python scripts/convert_saros_dicom.py [--scope primary]

Offline. Inputs (config/paths.yaml + paths.local.yaml):
- `datasets.saros.images`: root of the NBIA Data Retriever download (any folder layout; series
  are found by SeriesInstanceUID);
- `datasets.saros.info_csv`: SAROS Segmentation-Info CSV (case id <-> series UID);
- `datasets.saros.tcia_manifest`: the source .tcia manifest: only these series are converted;
  with `--scope`, only that scope's SAROS cases (config/scopes/<scope>.yaml).

Output: `datasets.saros.native_nifti/` with `<case_id>.nii.gz` at the scanner's own resolution
(no resampling) and `index.csv`: one row per SAROS case in the .tcia manifest, status `ok` or
`failed` with the reason (e.g. not downloaded, non-uniform slice spacing). Nothing is dropped
silently; `ctgate manifest build --dataset saros` turns failures into logged rejections.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Runs from a fresh clone as `.venv/bin/python scripts/<name>.py`, without relying on the
# editable install's .pth file (on macOS, iCloud-synced folders hide everything under .venv,
# and Python skips hidden .pth files). Always this checkout's src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctgate.config import load_paths, resolve_data_path
from ctgate.data.ingest import convert_series, index_dicom_series
from ctgate.data.manifest import NATIVE_INDEX
from ctgate.gate.scope import load_scope
from ctgate.hashing import sha256_file

FIELDS = (
    "case_id",
    "series_uid",
    "status",
    "reason",
    "image",
    "sha256",
    "n_slices",
    "spacing_xyz_mm",
    "z_spacing_from_positions_mm",
    "manufacturer",
    "slice_thickness_mm",
    "source_dir",
)


def tcia_series(manifest: Path) -> list[str]:
    """Series UIDs listed after `ListOfSeriesToDownload=` in a .tcia manifest."""
    lines = manifest.read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("ListOfSeriesToDownload="))
    return [ln.strip() for ln in lines[start + 1 :] if ln.strip()]


def main(config_dir: Path = Path("config"), scope: str | None = None) -> int:
    paths = load_paths(config_dir)
    s = paths["datasets"]["saros"]
    if not s.get("images"):
        print("Set datasets.saros.images in config/paths.local.yaml first.", file=sys.stderr)
        return 1
    images = resolve_data_path(paths, s["images"])
    out_dir = resolve_data_path(paths, s["native_nifti"])
    wanted = set(tcia_series(resolve_data_path(paths, s["tcia_manifest"])))
    with resolve_data_path(paths, s["info_csv"]).open(newline="") as fh:
        cases = [r for r in csv.DictReader(fh) if r["tcia_series_instance_uid"] in wanted]
    if scope is not None:
        sc = load_scope(config_dir, scope)
        keep = set(sc.saros.case_ids) if sc.saros else set()
        cases = [r for r in cases if r["id"] in keep]
        if len(cases) != len(keep):
            print(f"scope {scope}: {len(keep) - len(cases)} case(s) not in the .tcia manifest")
            return 1
    print(f"{len(cases)} SAROS cases in the .tcia manifest; indexing DICOM under {images} ...")
    no_dicom: list[Path] = []
    found = index_dicom_series(images, no_dicom)
    if no_dicom:
        names = sorted({f for d in no_dicom for f in (p.name for p in d.iterdir() if p.is_file())})
        print(
            f"  {len(found)} DICOM series found; {len(no_dicom)} folder(s) with files but no "
            f"DICOM skipped (files: {', '.join(names)})"
        )
    rows = []
    for r in sorted(cases, key=lambda r: r["id"]):
        uid, cid = r["tcia_series_instance_uid"], r["id"]
        row = {"case_id": cid, "series_uid": uid, "status": "failed"}
        if uid not in found:
            row["reason"] = "series not found under the images root (not downloaded)"
        else:
            out = out_dir / f"{cid}.nii.gz"
            try:
                info = convert_series(found[uid], uid, out)
                row |= {
                    "status": "ok",
                    "image": out.name,
                    "sha256": sha256_file(out),
                    "source_dir": str(found[uid].relative_to(images)),
                    **{k: str(v) for k, v in info.items()},
                }
            except (ValueError, RuntimeError) as exc:
                row["reason"] = str(exc)
        rows.append(row)
        print(f"  {cid}: {row['status']} {row.get('reason', '')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / NATIVE_INDEX).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"{ok} converted, {len(rows) - ok} failed; index: {out_dir / NATIVE_INDEX}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scope", help="only this scope's SAROS cases")
    ap.add_argument("--config-dir", type=Path, default=Path("config"))
    a = ap.parse_args()
    sys.exit(main(a.config_dir, a.scope))
