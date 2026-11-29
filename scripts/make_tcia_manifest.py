"""Write a trimmed NBIA .tcia manifest with exactly one scope's SAROS series. Offline.

    .venv/bin/python scripts/make_tcia_manifest.py --scope primary

Reads (config/paths.yaml + paths.local.yaml): the SAROS Segmentation-Info CSV (case id ->
series UID) and the source CC BY 3.0 .tcia manifest (`datasets.saros.tcia_manifest`), whose
header lines are kept. Every scope case must be in the source manifest, else it refuses.
Writes `<data_root>/saros_<scope>.tcia` (outside the repo; *.tcia is gitignored anyway).
Open that file in NBIA Data Retriever and download into the folder `datasets.saros.images`
points at.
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

from ctgate.config import data_root, load_paths, resolve_data_path
from ctgate.gate.scope import load_scope

SERIES_KEY = "ListOfSeriesToDownload="


def trimmed_manifest(source_text: str, series_uids: list[str]) -> str:
    """Source header lines + only `series_uids` (in the given order). Pure."""
    lines = source_text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(SERIES_KEY))
    available = {ln.strip() for ln in lines[start + 1 :] if ln.strip()}
    missing = [u for u in series_uids if u not in available]
    if missing:
        raise ValueError(f"{len(missing)} series not in the source manifest: {missing}")
    return "\n".join([*lines[: start + 1], *series_uids]) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scope", required=True)
    ap.add_argument("--config-dir", type=Path, default=Path("config"))
    a = ap.parse_args()
    sc = load_scope(a.config_dir, a.scope)
    if sc.saros is None or not sc.saros.case_ids:
        print(f"scope {a.scope} has no SAROS cases", file=sys.stderr)
        return 1
    paths = load_paths(a.config_dir)
    s = paths["datasets"]["saros"]
    with resolve_data_path(paths, s["info_csv"]).open(newline="") as fh:
        uid = {r["id"]: r["tcia_series_instance_uid"] for r in csv.DictReader(fh)}
    unknown = [c for c in sc.saros.case_ids if c not in uid]
    if unknown:
        print(f"cases not in the SAROS CSV: {unknown}", file=sys.stderr)
        return 1
    source = resolve_data_path(paths, s["tcia_manifest"])
    text = trimmed_manifest(source.read_text(), [uid[c] for c in sc.saros.case_ids])
    out = data_root(paths) / f"saros_{a.scope}.tcia"
    out.write_text(text)
    print(f"{len(sc.saros.case_ids)} series -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
