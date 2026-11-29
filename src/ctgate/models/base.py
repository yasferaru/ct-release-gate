"""SegmentationAdapter protocol (architecture §3).

The harness talks to models ONLY through this interface (CLAUDE.md rule 5).
A model library is imported only inside its own adapter file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class AdapterSetupError(RuntimeError):
    """The adapter cannot run (missing licence, weights or setup). Message says how to fix it."""


@runtime_checkable
class SegmentationAdapter(Protocol):
    name: str  # e.g. "totalseg-v2"

    def version_info(self) -> dict[str, Any]:
        """Package version, task(s), weights SHA-256, licence. Must include
        "name", "version" and "weights_sha256" as strings (recorded in the ledger)."""
        ...

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        """Segment `ct` (NIfTI file or DICOM folder) into `out_dir`.

        Returns {class_name: mask_path}, e.g. {"skeletal_muscle": ..., "vertebrae_L3": ...}.
        """
        ...


def ledger_model(info: dict[str, Any]) -> dict[str, str]:
    """The three fields the ledger records for a model."""
    return {k: str(info[k]) for k in ("name", "version", "weights_sha256")}


def training_overlap(info: dict[str, Any]) -> dict[str, str]:
    """{requirement dataset id: note} the model must not be scored on, from version_info.

    Adapters whose weights were trained on (part of) an evaluation dataset declare it under
    "training_overlap"; wrappers (e.g. the degraded control) keep the inner model's."""
    own = dict(info.get("training_overlap") or {})
    inner = info.get("inner")
    return {**training_overlap(inner), **own} if isinstance(inner, dict) else own


# --------------------------------------------------------------------------- resumable outputs
# A case is "finished" only if its marker records the same input (path + SHA-256), the same
# model identity, and every output file still has the SHA-256 recorded when it was written.

DONE_MARKER = ".ctgate_done.json"


def case_stamp(ct: Path, weights_sha256: str) -> dict[str, str]:
    from ctgate.hashing import sha256_file

    input_sha = sha256_file(ct) if ct.is_file() else "directory"
    return {"input": str(ct), "input_sha256": input_sha, "weights_sha256": weights_sha256}


def finished_outputs(out_dir: Path, stamp: dict[str, str], expected: dict[str, Path]) -> bool:
    """True if `out_dir` holds hash-verified outputs for exactly this input and model."""
    from ctgate.hashing import sha256_file

    marker = out_dir / DONE_MARKER
    if not marker.is_file():
        return False
    done = json.loads(marker.read_text())
    if done.get("stamp") != stamp or set(done.get("outputs", {})) != set(expected):
        return False
    return all(p.is_file() and sha256_file(p) == done["outputs"][k] for k, p in expected.items())


def mark_finished(out_dir: Path, stamp: dict[str, str], outputs: dict[str, Path]) -> None:
    from ctgate.hashing import sha256_file

    record = {"stamp": stamp, "outputs": {k: sha256_file(p) for k, p in outputs.items()}}
    (out_dir / DONE_MARKER).write_text(json.dumps(record, sort_keys=True, indent=1))


def estimate_remaining_seconds(
    todo_voxels: list[int], history: list[dict[str, float]], seed_s_per_megavoxel: float | None
) -> float | None:
    """Runtime estimate for the cases still to do: median seconds per megavoxel from this
    machine's history (falls back to the configured seed). None if neither exists. Pure."""
    rates = [h["runtime_s"] / (h["voxels"] / 1e6) for h in history if h.get("voxels")]
    rate = float(sorted(rates)[len(rates) // 2]) if rates else seed_s_per_megavoxel
    if rate is None:
        return None
    return rate * sum(todo_voxels) / 1e6
