"""Subgroups for R4 (architecture §6): contrast phase, manufacturer, slice-thickness bin,
SAROS source collection. A level with fewer than `min_n` CASES is INSUFFICIENT_EVIDENCE.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
import pandas as pd

NOT_ASSESSED = "not assessed"

SUBGROUP_COLUMNS: dict[str, str] = {
    "contrast_phase": "contrast_phase",
    "vendor": "manufacturer",
    "slice_thickness_bin": "thickness_bin",
    "source_collection": "source_collection",
}


def thickness_bin(thickness_mm: float | None, edges: Sequence[float]) -> str:
    """Bins from declared edges, e.g. [1.5, 3.0] -> '<=1.5', '(1.5,3]', '>3'."""
    if thickness_mm is None or not np.isfinite(thickness_mm):
        return "unknown"
    lo = edges[0]
    if thickness_mm <= lo:
        return f"<={lo:g}"
    for a, b in pairwise(edges):
        if a < thickness_mm <= b:
            return f"({a:g},{b:g}]"
    return f">{edges[-1]:g}"


def subgroup_medians(
    slices: pd.DataFrame, cases: pd.DataFrame, value: str, subgroups: Sequence[str], min_n: int
) -> pd.DataFrame:
    """Per subgroup level: n cases, pooled median of `value`, and evidence status.

    `slices` has columns dataset, case_id, `value`; `cases` has dataset, case_id and the
    subgroup columns. Missing levels are reported as 'unknown', never dropped; a variable
    unknown for every case is one 'not assessed' row (evidence NOT_ASSESSED).
    """
    merged = slices.merge(cases, on=["dataset", "case_id"], how="left")
    rows = []
    for var in subgroups:
        col = SUBGROUP_COLUMNS[var]
        levels = merged[col].fillna("unknown").replace("", "unknown")
        if len(levels) and (levels == "unknown").all():
            # Nothing known for any case (e.g. contrast phase without metadata or estimator):
            # "not assessed", never an "unknown" subgroup that equals the whole cohort.
            rows.append(
                {
                    "subgroup_var": var,
                    "subgroup_level": NOT_ASSESSED,
                    "n_cases": int(merged["case_id"].nunique()),
                    "median": None,
                    "evidence": "NOT_ASSESSED",
                }
            )
            continue
        for level, g in merged.groupby(levels):
            vals = g[value].dropna().to_numpy(float)
            n_cases = int(g["case_id"].nunique())
            rows.append(
                {
                    "subgroup_var": var,
                    "subgroup_level": str(level),
                    "n_cases": n_cases,
                    "median": float(np.median(vals)) if vals.size else None,
                    "evidence": "sufficient" if n_cases >= min_n else "INSUFFICIENT_EVIDENCE",
                }
            )
    return pd.DataFrame(rows)
