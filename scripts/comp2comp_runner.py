"""Comp2Comp runner. Executed ONLY by Comp2Comp's own Python 3.9 environment, by subprocess.

    <comp2comp_env>/venv/bin/python -I scripts/comp2comp_runner.py --ct CT --out DIR ...

This file is deliberately outside `src/ctgate/` (CLAUDE.md rule 5): it is the only place that
imports Comp2Comp, its nnU-Net v1 and its bundled TotalSegmentator fork. ctgate's adapter
(`src/ctgate/models/comp2comp.py`) only launches this script and reads the files it writes.

Upstream `bin/C2C` cannot start (it imports a module missing from their repository), so this
calls their pieces directly and does not modify their repository:
- spine: the nnU-Net v1 predictor Comp2Comp uses, with the Apache-2.0 `stanford_spine` weights
  (audit 2026-11-29, D3), our trainer/checkpoint names, and Comp2Comp's "-17" label shift
  (verified on a TotalSegmentator train case);
- muscle/fat: Comp2Comp's `MuscleAdiposeTissueSegmentation` + `...PostProcessing` classes
  (`stanford_v0.0.2`) applied to EVERY axial slice, not only the T12-L5 centroid slices.
Network access is blocked; missing weights are an error, never a download.
Must stay Python 3.9-compatible and import nothing from ctgate.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

if TYPE_CHECKING:
    import nibabel as nib
    import numpy as np


def _block_network() -> None:
    """Make any outgoing internet connection fail inside the runner."""
    import socket

    def refuse(*_a: object, **_k: object) -> NoReturn:
        raise RuntimeError("network access is disabled in the ctgate Comp2Comp runner")

    orig_connect = socket.socket.connect

    def connect(self: socket.socket, address: object) -> None:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            refuse()
        return orig_connect(self, address)

    socket.socket.connect = connect  # type: ignore[method-assign]
    socket.create_connection = refuse  # type: ignore[assignment]
    try:
        import wget

        wget.download = refuse
    except ImportError:
        pass


def _alias_trainer(trainer: str) -> None:
    """nnU-Net v1 restores the trainer class named in the checkpoint. stanford_spine was saved
    by `nnUNetTrainerV2_ep16000_nomirror`, which only differs from the shipped
    `..._ep4000_nomirror` in max_num_epochs (training only), so map the name to it."""
    import nnunet.training.model_restore as mr
    from nnunet.training.network_training.nnUNetTrainerV2_ep4000_nomirror import (
        nnUNetTrainerV2_ep4000_nomirror,
    )

    orig = mr.recursive_find_python_class

    def find(folder: object, name: str, current_module: str) -> type:
        if name == trainer:
            return nnUNetTrainerV2_ep4000_nomirror
        return orig(folder, name, current_module)

    mr.recursive_find_python_class = find


def _save_like(arr: np.ndarray, ref: nib.Nifti1Image, path: Path) -> None:
    import nibabel as nib
    import numpy as np

    hdr = ref.header.copy()
    hdr.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(arr.astype(np.uint8), ref.affine, hdr), str(path))


def _orthonormal_input(ct: Path, work: Path, max_dev: float) -> tuple[Path, float]:
    """Path the models should read, and the direction deviation that was removed.

    Comp2Comp's SimpleITK refuses NIfTI headers whose direction cosines are not orthonormal
    to ~1e-6 (TotalSegmentator case s0004 is off by 2e-4: header rounding). Up to `max_dev`
    (declared in config/qc.yaml, passed in by the adapter) the voxels are kept and only the
    rotation is replaced by its nearest orthonormal matrix; larger deviations are refused.
    Masks are always saved with the ORIGINAL header, so they stay on the CT's own grid."""
    import nibabel as nib
    import numpy as np

    img = nib.load(str(ct))
    a = img.affine.copy()
    zooms = np.linalg.norm(a[:3, :3], axis=0)
    r = a[:3, :3] / zooms
    dev = float(np.abs(r.T @ r - np.eye(3)).max())
    if dev <= 1e-6:
        return ct, dev
    if dev > max_dev:
        raise RuntimeError(f"CT direction cosines are sheared (deviation {dev:.1e}); refusing")
    u, _s, vt = np.linalg.svd(r)
    a[:3, :3] = (u @ vt) * zooms
    work.mkdir(parents=True, exist_ok=True)
    fixed = work / "input_orthonormal.nii.gz"
    out = nib.Nifti1Image(np.asanyarray(img.dataobj), a, img.header)
    out.set_qform(a, code=1)
    out.set_sform(a, code=1)
    nib.save(out, str(fixed))
    return fixed, dev


def _run_spine(
    ct: Path, ref_ct: Path, out: Path, models: Path, spine: dict[str, Any]
) -> dict[str, Any]:
    import nibabel as nib
    import numpy as np

    _alias_trainer(spine["nnunet"]["trainer"])
    from totalsegmentator.nnunet import nnUNet_predict_image

    task_id = int(spine["nnunet"]["task_dir"][4:7])
    _img, seg = nnUNet_predict_image(
        str(ct),
        None,
        [task_id],
        model="3d_fullres",
        folds=[0],
        trainer=spine["nnunet"]["trainer"],
        tta=False,
        multilabel_image=True,
        resample=1.5,
        crop=None,
        crop_path=None,
        task_name="total",
        nora_tag="None",
        preview=False,
        nr_threads_resampling=1,
        nr_threads_saving=1,
        quiet=False,
        verbose=False,
        test=0,
    )
    ref = nib.load(str(ref_ct))
    raw = np.asanyarray(seg.dataobj).astype(np.int16)
    offset = int(spine["raw_label_offset"])  # as Comp2Comp: subtract 17 from non-zero labels
    data = np.where(raw > 0, raw - offset, 0).astype(np.int16)
    if data.shape != ref.shape[:3] or not np.allclose(seg.affine, ref.affine, atol=1e-2):
        raise RuntimeError(f"spine output grid {data.shape} differs from CT {ref.shape}")
    _save_like(data, ref, out / "spine_seg.nii.gz")
    _save_like(data == int(spine["labels"]["L3"]), ref, out / "vertebrae_L3.nii.gz")
    names = {int(v): k for k, v in spine["labels"].items()}
    present = sorted(int(v) for v in np.unique(data) if v > 0)
    return {
        "spine_labels_present": present,
        "levels_present": [names[v] for v in present if v in names],
        "level_labels": {k: int(v) for k, v in spine["labels"].items()},
    }


def _run_muscle_fat(ct: Path, ref_ct: Path, out: Path, models: Path) -> dict[str, Any]:
    import shutil
    import types

    import nibabel as nib
    import numpy as np
    from comp2comp.muscle_adipose_tissue.muscle_adipose_tissue import (
        MuscleAdiposeTissuePostProcessing,
        MuscleAdiposeTissueSegmentation,
    )

    work = out / "c2c_work"
    if work.exists():
        shutil.rmtree(work)  # nnU-Net would otherwise reuse a stale prediction file
    (work / "segmentations").mkdir(parents=True)
    ref = nib.load(str(ref_ct))
    # Comp2Comp reads this file and segments every slice in it; we give it every slice.
    shutil.copy2(str(ct), str(work / "segmentations" / "converted_dcm_multilevel.nii.gz"))
    pipe = types.SimpleNamespace(output_dir=str(work), model_dir=str(models))
    seg = MuscleAdiposeTissueSegmentation(16, "stanford_v0.0.2")(pipe)
    post = MuscleAdiposeTissuePostProcessing()(pipe, **seg)
    cats = list(pipe.muscle_adipose_tissue_model_type.categories)  # muscle, sat, vat, imat
    canon = nib.as_closest_canonical(ref)
    vol = np.zeros((*canon.shape[:3], len(cats)), np.uint8)
    for z, m in enumerate(post["masks"]):
        # Comp2Comp shows slice z as flip(flip(canonical, 0), 1).T; invert that
        vol[:, :, z, :] = np.flip(np.flip(np.transpose(m, (1, 0, 2)), 1), 0) > 0.5
    ornt = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(canon.affine), nib.orientations.io_orientation(ref.affine)
    )

    def back(a: np.ndarray) -> np.ndarray:  # canonical -> the CT's own orientation
        return nib.orientations.apply_orientation(a, ornt)

    ch = {c: back(vol[..., i]) for i, c in enumerate(cats)}
    _save_like(ch["muscle"] | ch["imat"], ref, out / "skeletal_muscle.nii.gz")
    _save_like(ch["sat"], ref, out / "subcutaneous_fat.nii.gz")
    _save_like(ch["imat"], ref, out / "comp2comp_imat.nii.gz")
    _save_like(ch["vat"], ref, out / "comp2comp_vat.nii.gz")
    shutil.rmtree(work)  # holds a full copy of the CT
    return {"muscle_fat_categories": cats}


def _runner_main(argv: list[str]) -> int:
    import argparse
    import multiprocessing

    p = argparse.ArgumentParser(description="ctgate Comp2Comp runner (Comp2Comp env only)")
    p.add_argument("--ct", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--spine", required=True, help="spine section of comp2comp_weights.yaml")
    p.add_argument("--max-direction-deviation", type=float, required=True)
    a = p.parse_args(argv)
    t0 = time.time()
    multiprocessing.set_start_method("fork", force=True)  # nnU-Net v1 workers can't spawn
    _block_network()
    spine = json.loads(a.spine)
    results = str(a.models / f".{spine['model_name']}" / "nnunet" / "results")
    for k in ("RESULTS_FOLDER", "nnUNet_raw_data_base", "nnUNet_preprocessed"):
        os.environ[k] = results  # read by nnU-Net v1 at import time
    # Must stay unset: the TotalSegmentator fork would relocate nnU-Net's results folder to it
    # and then predict nothing (its stdout is silenced, so the only symptom is a missing file).
    os.environ.pop("TOTALSEG_WEIGHTS_PATH", None)
    a.out.mkdir(parents=True, exist_ok=True)
    model_input, dev = _orthonormal_input(a.ct, a.out / "c2c_input", a.max_direction_deviation)
    summary = {
        "input_direction_deviation_removed": dev,
        **_run_spine(model_input, a.ct, a.out, a.models, spine),
        **_run_muscle_fat(model_input, a.ct, a.out, a.models),
    }
    if model_input != a.ct:
        model_input.unlink()  # a full copy of the CT
    summary["runtime_s"] = round(time.time() - t0, 1)
    (a.out / "comp2comp_summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_runner_main(sys.argv[1:]))
