"""One-off TotalSegmentator setup. Run manually; this is the ONLY step that uses the network.

    export TOTALSEG_LICENSE=...      # your academic licence key (tissue_types)
    .venv/bin/python scripts/setup_totalseg.py

1. Creates the TotalSegmentator home from config/paths.yaml (`totalseg_home`).
2. Disables TotalSegmentator's usage statistics (otherwise every run posts the licence
   number and machine details to stats.totalsegmentator.com).
3. Stores and validates the licence key (one online check).
4. Downloads the weights for "total" (+ roi_subset crop model), "tissue_types" and
   "total --fast" (task 297, for the Q5 contrast-phase estimator totalseg_get_phase; approved
   by Yasmyna Feraru 2026-11-29). Not the head-neck model (task 776) totalseg_get_phase also
   uses for scans containing brain: not approved, so those scans get phase "unknown".
5. Records the SHA-256 of every installed weights folder in <totalseg_home>/weights_sha256.json
   (also printed). Runs record their own hashes in the ledger.

After this, `ctgate predict` and `ctgate qc` run fully offline; both refuse to run otherwise.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Runs from a fresh clone as `.venv/bin/python scripts/<name>.py`, without relying on the
# editable install's .pth file (on macOS, iCloud-synced folders hide everything under .venv,
# and Python skips hidden .pth files). Always this checkout's src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctgate.config import load_paths
from ctgate.hashing import tree_sha256
from ctgate.models.totalseg import LICENSE_ENV, PHASE_TASK_ID, task_ids, weight_dirs


def main(config_dir: Path = Path("config")) -> int:
    key = os.environ.get(LICENSE_ENV, "").strip()
    if not key:
        print(f"Set {LICENSE_ENV} first.", file=sys.stderr)
        return 1
    home = Path(str(load_paths(config_dir)["totalseg_home"])).expanduser()
    os.environ["TOTALSEG_HOME_DIR"] = str(home)
    os.environ["TOTALSEG_WEIGHTS_PATH"] = str(home / "nnunet" / "results")

    from totalsegmentator.config import set_license_number, setup_totalseg
    from totalsegmentator.libs import download_pretrained_weights

    home.mkdir(parents=True, exist_ok=True)
    setup_totalseg()
    cfg_file = home / "config.json"
    cfg = json.loads(cfg_file.read_text())
    cfg["send_usage_stats"] = False
    cfg_file.write_text(json.dumps(cfg, indent=4))
    print(f"usage statistics disabled in {cfg_file}")

    set_license_number(key)  # validates online once
    if json.loads(cfg_file.read_text()).get("license_number") != key:
        print("Licence key was not accepted.", file=sys.stderr)
        return 1
    print("licence stored")

    tids = sorted({*task_ids("total", True), *task_ids("tissue_types", False), PHASE_TASK_ID})
    for tid in tids:
        print(f"weights for task {tid} ...")
        download_pretrained_weights(tid)

    # Re-assert after the downloads: TotalSegmentator must never post usage statistics.
    cfg = json.loads(cfg_file.read_text())
    if cfg.get("send_usage_stats") is not False:
        cfg["send_usage_stats"] = False
        cfg_file.write_text(json.dumps(cfg, indent=4))
    hashes = {
        str(tid): {"folder": d.name, "sha256": tree_sha256([d])}
        for tid, d in zip(tids, weight_dirs(home / "nnunet" / "results", tids), strict=True)
    }
    (home / "weights_sha256.json").write_text(json.dumps(hashes, indent=2, sort_keys=True))
    for tid, h in hashes.items():
        print(f"  task {tid:>4}  {h['sha256']}  {h['folder']}")
    print(f"weights hashes recorded in {home / 'weights_sha256.json'}")
    print("done; ctgate predict and ctgate qc now run offline (usage statistics off)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
