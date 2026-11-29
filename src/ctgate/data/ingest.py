"""Load a DICOM series or NIfTI with SimpleITK and reorient to RAS (stage 2).

Canonical array layout: `hu[x, y, z]` with x increasing toward patient Right,
y toward Anterior, z toward Superior (nibabel "RAS").
Caching canonical NIfTI under the run folder comes with the manifest prompt.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import SimpleITK as sitk

from ctgate.data.metadata import dicom_z_positions, read_dicom_header

_log = logging.getLogger(__name__)

ZSource = Literal["dicom", "nifti_affine"]


class GridMismatchError(ValueError):
    """Two images that must share a voxel grid do not. Never scored silently."""


@dataclass(frozen=True)
class Volume:
    hu: np.ndarray  # float32, shape (X, Y, Z), RAS
    spacing: tuple[float, float, float]  # mm, (x, y, z)
    origin: tuple[float, float, float]
    direction: tuple[float, ...]
    z_positions: tuple[float, ...]  # mm, ascending (inferior -> superior)
    z_source: ZSource  # "dicom": real per-slice positions; "nifti_affine": uniform by construction


def to_ras(img: sitk.Image) -> sitk.Image:
    """Reorient so array index x->Right, y->Anterior, z->Superior."""
    return sitk.DICOMOrient(img, "RAS")


def volume_from_sitk(
    img: sitk.Image, z_positions: list[float] | None = None, z_source: ZSource = "nifti_affine"
) -> Volume:
    """Build a Volume from a SimpleITK image (reoriented to RAS here)."""
    ras = to_ras(img)
    hu = np.transpose(sitk.GetArrayFromImage(ras), (2, 1, 0)).astype(np.float32)
    if z_positions is None:
        z_positions = sorted(
            ras.TransformIndexToPhysicalPoint((0, 0, k))[2] for k in range(ras.GetSize()[2])
        )
    sx, sy, sz = ras.GetSpacing()
    ox, oy, oz = ras.GetOrigin()
    return Volume(
        hu=hu,
        spacing=(float(sx), float(sy), float(sz)),
        origin=(float(ox), float(oy), float(oz)),
        direction=tuple(float(d) for d in ras.GetDirection()),
        z_positions=tuple(float(z) for z in z_positions),
        z_source=z_source,
    )


@dataclass
class HeaderTolerance:
    """Declared tolerance for near-orthonormal NIfTI headers (config/qc.yaml `ingest`), and
    the log of every image accepted under it."""

    max_direction_deviation: float
    accepted: list[dict[str, object]] = field(default_factory=list)


_TOLERANCE: ContextVar[HeaderTolerance | None] = ContextVar("header_tolerance", default=None)


@contextmanager
def header_tolerance(max_direction_deviation: float) -> Iterator[HeaderTolerance]:
    """Within this block, read_image_file accepts headers off-orthonormal by at most the
    declared amount and logs each one. Outside any block the reader is strict."""
    tol = HeaderTolerance(float(max_direction_deviation))
    token = _TOLERANCE.set(tol)
    try:
        yield tol
    finally:
        _TOLERANCE.reset(token)


def record_tolerated(path: Path, deviation: float, how: str) -> None:
    """Log one image accepted under the declared tolerance (no-op outside a block)."""
    tol = _TOLERANCE.get()
    entry = {"path": str(path), "direction_deviation": float(deviation), "how": how}
    if tol is not None and entry not in tol.accepted:
        tol.accepted.append(entry)
    _log.warning("header tolerance: %s accepted, deviation %.2e (%s)", path, deviation, how)


def direction_deviation(path: Path) -> float:
    """max |R^T R - I| of a NIfTI's rotation (0 for a perfectly orthonormal header)."""
    import nibabel as nib

    a = nib.load(str(path)).affine[:3, :3]
    r = a / np.linalg.norm(a, axis=0)
    return float(np.abs(r.T @ r - np.eye(3)).max())


def read_image_file(path: Path) -> sitk.Image:
    """Read a NIfTI (or other single file) with SimpleITK.

    ITK refuses NIfTI headers whose direction cosines are not orthonormal to ~1e-6. 16 of the
    89 TotalSegmentator test-split CTs are off by 1e-4 to 5e-4 (header rounding), which would
    drop them from R6 for a reason unrelated to the model. Inside `header_tolerance(...)`
    (value declared in config/qc.yaml, hashed at declaration) such files are read from their
    sform with the rotation replaced by its nearest orthonormal matrix, if the measured
    deviation is within the declared tolerance, and every one is logged with its deviation.
    Larger deviations, or any deviation outside a declared tolerance, are refused. Every
    image of a case (CT, model and reference masks) goes through this function, so they stay
    comparable.
    """
    try:
        return sitk.ReadImage(str(path))
    except RuntimeError as exc:
        if "orthonormal" not in str(exc):
            raise
    dev = direction_deviation(path)
    tol = _TOLERANCE.get()
    if tol is None:
        raise GridMismatchError(
            f"{path.name}: direction cosines not orthonormal (deviation {dev:.1e}) and no "
            "header tolerance is declared (config/qc.yaml ingest.max_direction_deviation)"
        )
    if dev > tol.max_direction_deviation:
        raise GridMismatchError(
            f"{path.name}: direction cosines sheared (deviation {dev:.1e} > declared "
            f"{tol.max_direction_deviation:.1e})"
        )
    img = _orthonormalised_nifti(path)
    record_tolerated(path, dev, "nearest orthonormal rotation of the NIfTI sform")
    return img


def _orthonormalised_nifti(path: Path) -> sitk.Image:
    """The NIfTI as a SimpleITK image whose direction is the nearest orthonormal rotation of
    its sform (polar decomposition); voxels, spacing and origin unchanged.

    Not ITK's permissive mode: on TotalSegmentator's oblique CTs (qform_code 0, sform with
    1e-4 rounding) that mode returned directions up to 0.5 away from the sform, i.e. a
    different orientation from the reference masks written for the same grid."""
    import nibabel as nib

    nii = nib.load(str(path))
    a = nii.affine
    zooms = np.linalg.norm(a[:3, :3], axis=0)
    u, _s, vt = np.linalg.svd(a[:3, :3] / zooms)
    ras_to_lps = np.diag([-1.0, -1.0, 1.0])
    direction = ras_to_lps @ (u @ vt)
    origin = ras_to_lps @ a[:3, 3]
    data = np.asanyarray(nii.dataobj)
    img = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(data, (2, 1, 0))))
    img.SetSpacing(tuple(float(z) for z in zooms))
    img.SetOrigin(tuple(float(o) for o in origin))
    img.SetDirection(tuple(float(d) for d in direction.ravel()))
    return img


def load_dicom_series(directory: Path) -> Volume:
    """Load the single DICOM series in `directory`, with real per-slice z-positions."""
    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(directory))
    if len(series_ids) != 1:
        raise ValueError(
            f"expected exactly one DICOM series in {directory}, found {len(series_ids)}"
        )
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory), series_ids[0])
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    img = reader.Execute()
    z = dicom_z_positions([read_dicom_header(Path(f)) for f in files])
    return volume_from_sitk(img, z_positions=z, z_source="dicom")


def load_image(path: Path) -> Volume:
    """DICOM directory or NIfTI file -> RAS Volume."""
    if path.is_dir():
        return load_dicom_series(path)
    return volume_from_sitk(read_image_file(path))


# --------------------------------------------------------------------------- grids
# Numerical tolerances for "same grid" (float32 NIfTI headers round-trip), not evaluation
# thresholds: anything beyond them is a different grid and is refused loudly.
SPACING_ATOL_MM = 1e-3
ORIGIN_ATOL_MM = 1e-2
DIRECTION_ATOL = 1e-4


def grid_differences(a: Volume, b: Volume) -> list[str]:
    """Human-readable differences between two RAS grids (empty list = same grid). Pure."""
    out = []
    if a.hu.shape != b.hu.shape:
        out.append(f"shape {a.hu.shape} != {b.hu.shape}")
    if not np.allclose(a.spacing, b.spacing, rtol=0, atol=SPACING_ATOL_MM):
        out.append(f"spacing {a.spacing} != {b.spacing}")
    if not np.allclose(a.origin, b.origin, rtol=0, atol=ORIGIN_ATOL_MM):
        out.append(f"origin {a.origin} != {b.origin}")
    if not np.allclose(a.direction, b.direction, rtol=0, atol=DIRECTION_ATOL):
        out.append(f"direction {a.direction} != {b.direction}")
    return out


def assert_same_grid(a: Volume, b: Volume, what: str) -> None:
    diffs = grid_differences(a, b)
    if diffs:
        raise GridMismatchError(f"{what}: grids differ: {'; '.join(diffs)}")


def read_sitk(path: Path) -> sitk.Image:
    """NIfTI file or single-series DICOM folder as a SimpleITK image (no reorientation)."""
    if path.is_dir():
        series = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path))
        if len(series) != 1:
            raise ValueError(f"expected exactly one DICOM series in {path}, found {len(series)}")
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path), series[0]))
        return reader.Execute()
    return read_image_file(path)


def physical_bounds(img: sitk.Image) -> tuple[np.ndarray, np.ndarray]:
    """(min, max) physical corner coordinates (voxel centres) of an image, in mm."""
    size = img.GetSize()
    corners = [
        img.TransformIndexToPhysicalPoint((i, j, k))
        for i in (0, size[0] - 1)
        for j in (0, size[1] - 1)
        for k in (0, size[2] - 1)
    ]
    pts = np.array(corners, dtype=float)
    return pts.min(axis=0), pts.max(axis=0)


def assert_inside(inner: sitk.Image, outer: sitk.Image, what: str) -> None:
    """Refuse if `inner`'s voxel centres are not inside `outer`'s physical extent.

    Tolerance per axis: half of the larger voxel size of the two images (a reference grid
    may legitimately start half a voxel outside a finer CT)."""
    lo_i, hi_i = physical_bounds(inner)
    lo_o, hi_o = physical_bounds(outer)
    tol = np.maximum(np.abs(inner.GetSpacing()), np.abs(outer.GetSpacing())) / 2.0
    # spacing is per index axis; use the largest as an isotropic bound (orientation-agnostic)
    t = float(tol.max())
    if np.any(lo_i < lo_o - t) or np.any(hi_i > hi_o + t):
        raise GridMismatchError(
            f"{what}: extent {lo_i.round(1).tolist()}..{hi_i.round(1).tolist()} mm is not inside "
            f"{lo_o.round(1).tolist()}..{hi_o.round(1).tolist()} mm (different series or frame?)"
        )


def resample_like(
    img: sitk.Image, reference: sitk.Image, *, nearest: bool, default: float = 0.0
) -> sitk.Image:
    """Resample `img` onto `reference`'s grid in physical space (identity transform)."""
    interp = sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear
    return sitk.Resample(img, reference, sitk.Transform(), interp, default, img.GetPixelID())


# --------------------------------------------------------------------------- SAROS native CT
# Audit 2026-11-29, decision D4: models run on native-resolution CT converted from the TCIA
# DICOM series that SAROS annotated. The NBIA download layout is not assumed: series are found
# by their SeriesInstanceUID wherever they are under the images root.

Z_UNIFORM_TOL_MM = 0.01  # numerical tolerance for "uniform slice spacing", not a QC threshold


def index_dicom_series(root: Path, without_dicom: list[Path] | None = None) -> dict[str, Path]:
    """{SeriesInstanceUID: folder} for every DICOM series under `root` (one series per folder).

    Folders that hold files but no DICOM series (NBIA downloads put metadata.csv and a LICENSE
    next to the series) are appended to `without_dicom` when given, instead of letting ITK
    print a raw "No Series were found" warning for each. Raises ValueError if a series UID
    occurs in two folders (ambiguous download)."""
    out: dict[str, Path] = {}
    previous = sitk.ProcessObject_GetGlobalWarningDisplay()
    sitk.ProcessObject_SetGlobalWarningDisplay(False)
    try:
        for folder in sorted({p.parent for p in root.rglob("*") if p.is_file()}):
            uids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(folder))
            if not uids and without_dicom is not None:
                without_dicom.append(folder)
            for uid in uids:
                if uid in out and out[uid] != folder:
                    raise ValueError(f"series {uid} found in {out[uid]} and {folder}")
                out[uid] = folder
    finally:
        sitk.ProcessObject_SetGlobalWarningDisplay(previous)
    return out


def uniform_spacing(z_positions: list[float], tol: float = Z_UNIFORM_TOL_MM) -> float | None:
    """The slice spacing if positions are uniformly spaced (within tol), else None. Pure."""
    if len(z_positions) < 2:
        return None
    d = np.diff(np.asarray(sorted(z_positions), dtype=float))
    return float(d.mean()) if np.all(np.abs(d - d.mean()) <= tol) and d.mean() > 0 else None


def convert_series(folder: Path, series_uid: str, out_path: Path) -> dict[str, object]:
    """Write one DICOM series as NIfTI at its native resolution (no resampling).

    Refuses (ValueError) a series whose slices are not uniformly spaced: a NIfTI cannot
    represent gaps, and silently closing them would shift anatomy."""
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), series_uid)
    headers = [read_dicom_header(Path(f)) for f in files]
    z = dicom_z_positions(headers)
    dz = uniform_spacing(z)
    if dz is None:
        gaps = np.diff(sorted(z)) if len(z) > 1 else []
        raise ValueError(
            f"non-uniform slice spacing ({len(z)} slices; spacing "
            f"{np.round(np.min(gaps), 2) if len(gaps) else '-'}.."
            f"{np.round(np.max(gaps), 2) if len(gaps) else '-'} mm)"
        )
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    img = reader.Execute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(out_path))
    first = headers[0]
    return {
        "n_slices": len(files),
        "spacing_xyz_mm": "x".join(f"{s:.4f}" for s in img.GetSpacing()),
        "z_spacing_from_positions_mm": round(dz, 4),
        "manufacturer": first.get("manufacturer", ""),
        "slice_thickness_mm": first.get("slice_thickness", ""),
    }
