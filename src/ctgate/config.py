"""Load config/paths.yaml merged with the gitignored config/paths.local.yaml (rule 9)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a copy of `base`. Pure."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_paths(config_dir: Path) -> dict[str, Any]:
    """paths.yaml overridden by paths.local.yaml (if present)."""
    base = yaml.safe_load((config_dir / "paths.yaml").read_text()) or {}
    local_file = config_dir / "paths.local.yaml"
    local = yaml.safe_load(local_file.read_text()) if local_file.exists() else None
    return deep_merge(base, local or {})


def data_root(paths: dict[str, Any]) -> Path:
    """Absolute data root (with ~ expanded)."""
    return Path(str(paths["data_root"])).expanduser().resolve()


def resolve_data_path(paths: dict[str, Any], relative: str) -> Path:
    """Manifest paths are stored relative to data_root; absolute paths pass through."""
    p = Path(relative).expanduser()
    return p if p.is_absolute() else data_root(paths) / p
