"""SAROS label harmonisation via config/label_map.yaml (architecture §2, rule D4).

SAROS annotates a subset of axial slices; every other slice is filled with the ignore
label (255 in the files inspected). The annotated slices are found from the data, not
assumed to be every 5th: observed spacing is irregular (0,5,10,... then a gap of 3).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def annotated_slices(labels: np.ndarray, ignore_label: int) -> list[int]:
    """z indices where the slice is not entirely the ignore label. labels[x, y, z]."""
    is_ignored = (labels == ignore_label).all(axis=(0, 1))
    return [int(z) for z in np.nonzero(~is_ignored)[0]]


def saros_label_ints(label_map: dict[str, Any]) -> tuple[dict[str, int], int]:
    """{harmonised class: SAROS integer} and the ignore label. Raises while TODOs remain."""
    ignore = label_map["saros"].get("ignore_label")
    ints = {c["name"]: c["saros"].get("label") for c in label_map["classes"]}
    missing = [k for k, v in ints.items() if v is None] + (
        ["ignore_label"] if ignore is None else []
    )
    if missing:
        raise ValueError(
            f"config/label_map.yaml still has TODO values for {missing}; "
            "confirm them from the SAROS docs before scoring SAROS"
        )
    return {k: int(v) for k, v in ints.items()}, int(ignore)


def class_mask(labels: np.ndarray, label_int: int) -> np.ndarray:
    return labels == label_int
