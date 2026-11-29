"""Canonical JSON and SHA-256 helpers shared by the ledger, manifests and gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canonical_json(obj: object) -> bytes:
    """Serialise to canonical JSON: sorted keys, no whitespace, UTF-8, no NaN/Infinity."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Lower-case hex SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Lower-case hex SHA-256 of a file's bytes, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(dirs: list[Path]) -> str:
    """SHA-256 over (folder name, relative path, file SHA-256) of every file in `dirs`.

    Symlinks are hashed by their target's bytes; folders are visited in sorted order."""
    entries = []
    for d in sorted(dirs):
        for f in sorted(p for p in d.rglob("*") if p.is_file()):
            entries.append([d.name, str(f.relative_to(d)), sha256_file(f)])
    return hashlib.sha256(canonical_json(entries)).hexdigest()
