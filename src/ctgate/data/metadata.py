"""Scan metadata: manufacturer, slice thickness, kernel, contrast flag, z-positions (stage 2).

Only what QC needs so far. Full metadata extraction comes with the manifest prompt.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import SimpleITK as sitk

DICOM_TAGS: dict[str, str] = {
    "manufacturer": "0008|0070",
    "series_description": "0008|103e",
    "slice_thickness": "0018|0050",
    "kernel": "0018|1210",
    "contrast_agent": "0018|0010",
    "image_position": "0020|0032",
    "image_orientation": "0020|0037",
}
_NO_CONTRAST = {"none", "no", "n/a", "na"}


def read_dicom_header(path: Path) -> dict[str, str]:
    """Selected DICOM tags of one file (missing tags are omitted)."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return {
        name: reader.GetMetaData(tag).strip()
        for name, tag in DICOM_TAGS.items()
        if reader.HasMetaDataKey(tag)
    }


def _floats(value: str) -> list[float]:
    return [float(v) for v in value.split("\\") if v.strip()]


def slice_position(header: dict[str, str]) -> float:
    """Position of a slice along its normal (ImagePositionPatient . (row x col))."""
    iop = np.array(_floats(header["image_orientation"]))
    normal = np.cross(iop[:3], iop[3:])
    return float(np.dot(np.array(_floats(header["image_position"])), normal))


def dicom_z_positions(headers: Sequence[dict[str, str]]) -> list[float]:
    """Sorted slice positions (mm) for QC Q4."""
    return sorted(slice_position(h) for h in headers)


def contrast_flag(header: dict[str, str]) -> bool | None:
    """True if a contrast agent is named, False if explicitly none, None if unknown."""
    agent = header.get("contrast_agent", "").strip()
    if not agent:
        return None
    return agent.lower() not in _NO_CONTRAST


def series_metadata(header: dict[str, str]) -> dict[str, object]:
    """Subgroup-relevant fields from one representative header."""
    thickness = header.get("slice_thickness")
    return {
        "manufacturer": header.get("manufacturer") or None,
        "slice_thickness_mm": float(thickness) if thickness else None,
        "kernel": header.get("kernel") or None,
        "contrast_flag": contrast_flag(header),
    }
