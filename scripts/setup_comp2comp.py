"""One-off Comp2Comp weights setup. Run manually; this is the ONLY online step for Comp2Comp.

    .venv/bin/python scripts/setup_comp2comp.py

Same rules as scripts/setup_totalseg.py:
1. Downloads exactly the files pinned in config/comp2comp_weights.yaml (Hugging Face repo +
   commit revision), into `<comp2comp_env>/downloads/` (config/paths.yaml).
2. Refuses any file whose size or SHA-256 differs from the pinned value.
3. Unpacks them into `<comp2comp_env>/models/` in the folder layout nnU-Net v1 expects:
   - spine (louisblankemeier/stanford_spine, Apache-2.0) under our own task/trainer folder,
     with `model_final_checkpoint.*` symlinked to the pinned checkpoint (`model_best.*`),
     because the nnU-Net v1 loader only accepts that checkpoint name;
   - muscle/fat (stanfordmimi/multilevel_muscle_adipose_tissue, Apache-2.0) where Comp2Comp
     looks for it, so Comp2Comp never tries to download it itself.
4. Writes `<comp2comp_env>/weights_manifest.json` (URLs, SHA-256, folder hashes, time).

Comp2Comp's own repository is not modified. After this, `ctgate predict --model comp2comp`
runs offline; the adapter refuses to run if anything here is missing or changed.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import yaml

# Runs from a fresh clone as `.venv/bin/python scripts/<name>.py`, without relying on the
# editable install's .pth file (on macOS, iCloud-synced folders hide everything under .venv,
# and Python skips hidden .pth files). Always this checkout's src/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctgate.config import load_paths
from ctgate.hashing import sha256_file, tree_sha256

HF = "https://huggingface.co"


def hf_url(repo: str, revision: str, filename: str) -> str:
    """Download URL pinned to a commit revision (never `main`)."""
    return f"{HF}/{repo}/resolve/{revision}/{filename}"


def parse_spec(spec: str) -> tuple[int, str]:
    """'size:sha256' -> (size, sha256)."""
    size, sha = spec.split(":")
    if len(sha) != 64:
        raise ValueError(f"bad SHA-256 in {spec!r}")
    return int(size), sha.lower()


def safe_extract(archive: Path, dest: Path) -> list[str]:
    """Extract a zip into `dest`, refusing absolute paths and '..' (zip slip)."""
    dest = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        for name in names:
            target = (dest / name).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"{archive.name}: member {name!r} escapes {dest}")
        zf.extractall(dest)
    return names


def download(url: str, out: Path, size: int, sha: str) -> None:
    """Stream `url` to `out`; delete it and raise if size or SHA-256 differ."""
    if out.is_file() and out.stat().st_size == size and sha256_file(out) == sha:
        print(f"  have {out.name} (verified)")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    digest, n = hashlib.sha256(), 0
    req = urllib.request.Request(url, headers={"User-Agent": "ctgate-setup"})
    with urllib.request.urlopen(req) as resp, out.open("wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
            digest.update(chunk)
            n += len(chunk)
    if n != size or digest.hexdigest() != sha:
        out.unlink()
        raise ValueError(f"{url}: got {n} bytes sha256 {digest.hexdigest()}, expected {size} {sha}")
    print(f"  downloaded {out.name} ({n / 1e6:.0f} MB, sha256 ok)")


def spine_dir(models: Path, spine: dict[str, Any]) -> Path:
    nn = spine["nnunet"]
    return (
        models
        / f".{spine['model_name']}"
        / "nnunet/results/nnUNet/3d_fullres"
        / nn["task_dir"]
        / f"{nn['trainer']}__{nn['plans']}"
    )


def install_spine(dl: Path, models: Path, spine: dict[str, Any]) -> Path:
    dest = spine_dir(models, spine)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    safe_extract(dl / "fold_0.zip", dest)
    shutil.copy2(dl / "plans.pkl", dest / "plans.pkl")
    fold = dest / "fold_0"
    chk = spine["checkpoint"]
    for suffix in (".model", ".model.pkl"):
        src = fold / f"{chk}{suffix}"
        if not src.is_file():
            raise FileNotFoundError(f"{src} not in fold_0.zip")
        link = fold / f"model_final_checkpoint{suffix}"
        if not link.exists():
            link.symlink_to(src.name)
    return dest


def install_muscle_fat(dl: Path, models: Path, mf: dict[str, Any]) -> Path:
    dest = models / mf["install_dir"]
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    safe_extract(dl / "all.zip", dest)
    shutil.copy2(dl / "plans.pkl", dest / "plans.pkl")
    if not (dest / "all" / "model_final_checkpoint.model").is_file():
        raise FileNotFoundError(f"{dest}/all/model_final_checkpoint.model missing after unzip")
    return dest


def main(config_dir: Path = Path("config")) -> int:
    env = Path(str(load_paths(config_dir)["comp2comp_env"])).expanduser()
    if not (env / "venv" / "bin" / "python").is_file():
        print(f"Comp2Comp environment not found at {env}/venv (see to-do.md).", file=sys.stderr)
        return 1
    cfg = yaml.safe_load((config_dir / "comp2comp_weights.yaml").read_text())
    models = env / "models"
    record: dict[str, Any] = {"created_utc": dt.datetime.now(dt.UTC).isoformat(), "files": []}
    installed: dict[str, Path] = {}
    for key, installer in (("spine", install_spine), ("muscle_fat", install_muscle_fat)):
        part = cfg[key]
        print(f"{key}: {part['repo']}@{part['revision'][:7]} ({part['licence']})")
        dl = env / "downloads" / key
        for fname, spec in part["files"].items():
            size, sha = parse_spec(spec)
            url = hf_url(part["repo"], part["revision"], fname)
            download(url, dl / fname, size, sha)
            record["files"].append({"component": key, "url": url, "size": size, "sha256": sha})
        installed[key] = installer(dl, models, part)
        print(f"  installed in {installed[key]}")
    record["installed_tree_sha256"] = {k: tree_sha256([p]) for k, p in installed.items()}
    (env / "weights_manifest.json").write_text(json.dumps(record, indent=2))
    print(f"wrote {env / 'weights_manifest.json'}; ctgate predict --model comp2comp is now offline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
