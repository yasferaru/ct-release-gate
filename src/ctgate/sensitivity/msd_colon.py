"""MSD Task10 Colon metric sensitivity analysis (model-free).

How Dice collapses on small structures (Metrics Reloaded).

NOT PART OF THE RELEASE GATE. No model is run: the same controlled boundary errors are
applied to every real reference lesion, so any difference in Dice between lesions comes
from lesion SIZE alone, not from a model. Lesion-wise detection is reported next to Dice to
show that the two metrics answer different questions.

Data: MSD Task10 Colon labelsTr (label 1 = colon cancer primary), CC BY-SA 4.0.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

# Each perturbation is a boundary error of fixed PHYSICAL meaning, applied to one lesion.
Perturbation = Callable[[np.ndarray], np.ndarray]


def _inplane_struct() -> np.ndarray:
    """3x3x3 structuring element that only connects within the axial plane."""
    s = np.zeros((3, 3, 3), bool)
    s[:, :, 1] = ndimage.generate_binary_structure(2, 1)
    return s


def _shift(mask: np.ndarray, axis: int, n: int) -> np.ndarray:
    out = np.zeros_like(mask)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    src[axis], dst[axis] = (
        (slice(0, -n), slice(n, None)) if n > 0 else (slice(-n, None), slice(0, n))
    )
    out[tuple(dst)] = mask[tuple(src)]
    return out


PERTURBATIONS: dict[str, Perturbation] = {
    "shift 1 voxel in-plane": lambda m: _shift(m, 0, 1),
    "shift 1 slice (z)": lambda m: _shift(m, 2, 1),
    "erode 1 voxel in-plane": lambda m: ndimage.binary_erosion(m, structure=_inplane_struct()),
    "dilate 1 voxel in-plane": lambda m: ndimage.binary_dilation(m, structure=_inplane_struct()),
}


@dataclass(frozen=True)
class Lesion:
    case_id: str
    lesion_id: int
    mask: np.ndarray  # bool, this lesion only
    voxel_ml: float

    @property
    def volume_ml(self) -> float:
        return float(self.mask.sum()) * self.voxel_ml


def lesions_in(case_id: str, labels: np.ndarray, zooms: Sequence[float]) -> list[Lesion]:
    """3D connected components (26-connected) of label 1."""
    comp, n = ndimage.label(labels == 1, structure=np.ones((3, 3, 3), bool))
    voxel_ml = float(np.prod(zooms[:3])) / 1000.0
    return [Lesion(case_id, i, comp == i, voxel_ml) for i in range(1, n + 1)]


def dice3d(a: np.ndarray, b: np.ndarray) -> float:
    total = int(a.sum()) + int(b.sum())
    return 2.0 * int((a & b).sum()) / total if total else float("nan")


def score_lesion(lesion: Lesion) -> list[dict[str, object]]:
    """Dice and detection of one reference lesion under every perturbation."""
    rows = []
    for name, perturb in PERTURBATIONS.items():
        pred = perturb(lesion.mask)
        overlap = int((pred & lesion.mask).sum())
        rows.append(
            {
                "case_id": lesion.case_id,
                "lesion_id": lesion.lesion_id,
                "volume_ml": lesion.volume_ml,
                "n_voxels": int(lesion.mask.sum()),
                "perturbation": name,
                "dice": dice3d(pred, lesion.mask),
                "detected_any_overlap": overlap > 0,
                "predicted_voxels": int(pred.sum()),
            }
        )
    return rows


def select_cases(volumes: dict[str, float], n: int) -> list[str]:
    """Deterministic spread over lesion burden: cases nearest to n evenly spaced quantiles."""
    ids = sorted(volumes, key=lambda c: (volumes[c], c))
    if len(ids) <= n:
        return ids
    picks = np.round(np.linspace(0, len(ids) - 1, n)).astype(int)
    return [ids[i] for i in sorted(set(picks.tolist()))]


def load_labels(path: Path) -> tuple[np.ndarray, tuple[float, ...]]:
    img = nib.load(path)
    return np.asarray(img.dataobj).astype(np.int16), tuple(float(z) for z in img.header.get_zooms())


def run(labels_dir: Path, n_cases: int) -> pd.DataFrame:
    """Score every lesion of `n_cases` cases selected across the range of lesion burden."""
    files = {p.name.removesuffix(".nii.gz"): p for p in sorted(labels_dir.glob("colon_*.nii.gz"))}
    loaded = {cid: load_labels(p) for cid, p in files.items()}
    burden = {
        cid: float((lab == 1).sum()) * np.prod(z[:3]) / 1000 for cid, (lab, z) in loaded.items()
    }
    rows: list[dict[str, object]] = []
    for cid in select_cases(burden, n_cases):
        labels, zooms = loaded[cid]
        for lesion in lesions_in(cid, labels, zooms):
            rows += score_lesion(lesion)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame, small_ml: float) -> pd.DataFrame:
    """Median Dice and detection rate per perturbation, small vs large lesions."""
    df = df.assign(
        size=np.where(df["volume_ml"] < small_ml, f"< {small_ml:g} mL", f">= {small_ml:g} mL")
    )
    return (
        df.groupby(["perturbation", "size"])
        .agg(
            n_lesions=("dice", "size"),
            median_dice=("dice", "median"),
            detected=("detected_any_overlap", "mean"),
        )
        .reset_index()
    )


# --------------------------------------------------------------------------- page

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")  # reference palette slots 1-4, fixed order


def figure_dice_vs_volume(df: pd.DataFrame) -> str:
    """Dice vs lesion volume (log x), one line per perturbation; legend (end labels collide)."""
    import base64
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for color, name in zip(SERIES, PERTURBATIONS, strict=False):
        d = df[df["perturbation"] == name].sort_values("volume_ml")
        ax.plot(
            d["volume_ml"],
            d["dice"],
            color=color,
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=name,
        )
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Reference lesion volume (mL, log scale)", color="#666666")
    ax.set_ylabel("Dice of perturbed vs reference", color="#666666")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.tick_params(colors="#666666", labelsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def render_page(df: pd.DataFrame, small_ml: float) -> str:
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    templates = Path(__file__).resolve().parents[1] / "report" / "templates"
    env = Environment(loader=FileSystemLoader(templates), autoescape=select_autoescape(["j2"]))
    lesions = (
        df.pivot_table(
            index=["case_id", "lesion_id", "volume_ml", "n_voxels"],
            columns="perturbation",
            values="dice",
        )
        .reset_index()
        .sort_values("volume_ml")
    )
    return env.get_template("metric_sensitivity_msd_colon.html.j2").render(
        fig=figure_dice_vs_volume(df),
        summary=summary(df, small_ml).to_dict("records"),
        lesions=lesions.to_dict("records"),
        perturbations=list(PERTURBATIONS),
        missed=df[~df["detected_any_overlap"]].to_dict("records"),
        n_cases=df["case_id"].nunique(),
        n_lesions=len(df.drop_duplicates(["case_id", "lesion_id"])),
        small_ml=small_ml,
    )
