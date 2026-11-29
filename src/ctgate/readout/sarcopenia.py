"""SMI and cutoff-based sarcopenia flags (architecture §5, CLAUDE.md rule 7).

SMI = SMA / height^2 only when height is present. Height is never imputed.
Flags exist only when SMI exists; a flag is None when sex (or BMI for Martin men) is unknown.
These cutoffs are research context, not a diagnosis.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict

Sex = Literal["male", "female"]
_SEX = {"m": "male", "male": "male", "f": "female", "female": "female"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Band(_Strict):
    smi_lt: float
    bmi_lt: float | None = None
    bmi_ge: float | None = None


class Cutoff(_Strict):
    citation: str
    population: str
    needs_bmi: bool = False
    male: Band | list[Band]
    female: Band | list[Band]


class CutoffsConfig(_Strict):
    schema_version: int
    unit: str
    cutoffs: dict[str, Cutoff]


def normalise_sex(value: object) -> Sex | None:
    if not isinstance(value, str):
        return None
    return _SEX.get(value.strip().lower())  # type: ignore[return-value]


def _missing(x: float | None) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def smi(sma_cm2: float | None, height_m: float | None) -> float | None:
    """cm^2/m^2, or None when SMA or height is missing / non-positive. Never imputes."""
    if _missing(sma_cm2) or _missing(height_m) or height_m <= 0:  # type: ignore[operator]
        return None
    return float(sma_cm2) / float(height_m) ** 2  # type: ignore[arg-type]


def _band_for(bands: Band | list[Band], bmi: float | None) -> Band | None:
    if isinstance(bands, Band):
        return bands
    if _missing(bmi):
        return None
    for b in bands:
        if (b.bmi_lt is None or bmi < b.bmi_lt) and (b.bmi_ge is None or bmi >= b.bmi_ge):  # type: ignore[operator]
            return b
    return None


def sarcopenia_flag(
    smi_value: float | None, sex: Sex | None, bmi: float | None, cutoff: Cutoff
) -> bool | None:
    """True/False under one cutoff; None when SMI, sex or a needed BMI is missing."""
    if smi_value is None or sex is None:
        return None
    band = _band_for(cutoff.male if sex == "male" else cutoff.female, bmi)
    return None if band is None else smi_value < band.smi_lt


def sarcopenia_flags(
    smi_value: float | None, sex: Sex | None, bmi: float | None, cfg: CutoffsConfig
) -> dict[str, bool | None]:
    return {
        name: sarcopenia_flag(smi_value, sex, bmi, c) for name, c in sorted(cfg.cutoffs.items())
    }
