"""Negative control: wraps any adapter and erodes every mask by k voxels (architecture §3).

A gate that has never said FAIL proves nothing. The gate must reject this adapter.

Reuse mode (`reusing(root)`): the inner model's masks are taken from another run's finished,
hash-verified predictions under `root/<case dir>` instead of running the inner model again.
In that mode this adapter never runs inference; a case without finished inner outputs fails.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from ctgate.models.base import AdapterSetupError, SegmentationAdapter


def erode_mask(mask: np.ndarray, voxels: int) -> np.ndarray:
    """3D binary erosion (6-connected) repeated `voxels` times. Pure."""
    if voxels <= 0:
        return mask.astype(bool)
    return ndimage.binary_erosion(mask.astype(bool), iterations=voxels)


class DegradedAdapter:
    def __init__(
        self, inner: SegmentationAdapter, erosion_voxels: int = 2, reuse_root: Path | None = None
    ) -> None:
        self.inner = inner
        self.erosion_voxels = erosion_voxels
        self.reuse_root = reuse_root
        self.name = f"degraded-erode{erosion_voxels}-{inner.name}"

    def with_device(self, device: str) -> DegradedAdapter:
        with_device = getattr(self.inner, "with_device", None)
        if with_device is None:
            raise AdapterSetupError(f"{self.inner.name} has no device setting")
        return DegradedAdapter(with_device(device), self.erosion_voxels, self.reuse_root)

    def reusing(self, root: Path) -> DegradedAdapter:
        """Same control, eroding the finished inner-model masks found under `root`."""
        if getattr(self.inner, "finished_masks", None) is None:
            raise AdapterSetupError(f"{self.inner.name} cannot hand over finished outputs")
        return DegradedAdapter(self.inner, self.erosion_voxels, root)

    def version_info(self) -> dict[str, Any]:
        inner = self.inner.version_info()
        return {
            "name": self.name,
            "version": str(inner["version"]),
            "weights_sha256": str(inner["weights_sha256"]),
            "degradation": {"type": "binary_erosion", "voxels": self.erosion_voxels},
            "inner": inner,
            "licence": inner.get("licence"),
            **(
                {"inner_predictions_reused_from": str(self.reuse_root)}
                if self.reuse_root is not None
                else {}
            ),
        }

    def estimate_seconds(self, cases: Sequence[tuple[Path, Path]]) -> tuple[int, float | None]:
        """The erosion is seconds; the inner model's inference is the cost (none if reused)."""
        if self.reuse_root is not None:
            return len(cases), 0.0
        inner = getattr(self.inner, "estimate_seconds", None)
        if inner is None:
            return len(cases), None
        return inner([(ct, out / "inner") for ct, out in cases])

    def _inner_masks(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        if self.reuse_root is None:
            return self.inner.predict(ct, out_dir / "inner")
        source = self.reuse_root / out_dir.name
        masks = self.inner.finished_masks(ct, source)  # type: ignore[attr-defined]
        if masks is None:
            raise RuntimeError(
                f"no finished, hash-verified {self.inner.name} outputs in {source}; "
                "the degraded control reuses them and never runs inference"
            )
        return dict(masks)

    def predict(self, ct: Path, out_dir: Path) -> dict[str, Path]:
        inner_masks = self._inner_masks(ct, out_dir)
        out: dict[str, Path] = {}
        for cls, path in sorted(inner_masks.items()):
            img = nib.load(path)
            eroded = erode_mask(np.asarray(img.dataobj) > 0, self.erosion_voxels)
            dest = out_dir / "degraded" / f"{cls}.nii.gz"
            dest.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(eroded.astype(np.uint8), img.affine, img.header), dest)
            out[cls] = dest
        return out
