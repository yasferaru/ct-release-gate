# Data

All data lives outside the repository (default `~/data/ct-release-gate/`, set in
`config/paths.local.yaml`). Nothing here is redistributed. Each manifest row records the
dataset, source collection, licence, access route, split and SHA-256 of the image file.

Licences below are as stated in the architecture document and the dataset pages; **check
the current licence on the source page before use** — they can change.

## SAROS — muscle reference (R1–R5); subcutaneous tissue reported only

| | |
|---|---|
| What | 900 CT series from 28 TCIA collections, with reference segmentations of body regions (incl. muscle and subcutaneous tissue) on a sparse subset of axial slices |
| Where | TCIA "SAROS" page: <https://www.cancerimagingarchive.net/analysis-result/saros/> (DOI 10.25737/SZ96-ZG60; the older `/collection/saros/` URL returns 404) · download script: <https://github.com/UMEssen/saros-dataset> |
| Licence | Segmentations CC BY 4.0. **Images keep the licence of their source TCIA collection.** |
| Access | Free TCIA account; images via NBIA Data Retriever using the `.tcia` manifest |
| Subset used | **Abdomen-region series from two collections only: Pancreas-CT and C4KC-KiTS** (licences verified by the owner, CC BY 3.0; 58 + 175 = 233 series in SAROS). All 26 other collections are excluded ("not used in this study"). The evaluation uses the fixed lists in `config/scopes/`: **primary** 40 series (20 per collection, seed 20261129), **comparator** a 20-series subset of those (10 per collection, seed 20261130) |
| Why | Real muscle reference masks the model under test did not train on, with acquisition metadata for subgroups. The subcutaneous-tissue label is used only for a non-gated SAT comparison (it includes skin, see below); no fat-accuracy claim is made. |

Steps:

1. Download `SAROS-Collection-NIfTI-files-v2_*.zip` (segmentations) and
   `Segmentation-Info_*.csv` from the TCIA page; unzip into the data root.
2. Make the trimmed download manifest for the scope's 40 series (offline):
   `.venv/bin/python scripts/make_tcia_manifest.py --scope primary` writes
   `<data_root>/saros_primary.tcia` from the CC BY 3.0 source manifest
   (`SAROS_SourceImages_CCby30_9-12-2023.tcia.txt`). Expected download: **4.11 GB**
   (7,815 DICOM files; C4KC-KiTS 1.60 GB, Pancreas-CT 2.52 GB; sizes from the NBIA API on
   2026-11-29). The comparator's 20 series are a subset: no extra download.
   Open it in NBIA Data Retriever; set `datasets.saros.images` in
   `config/paths.local.yaml` to the download folder (any layout).
3. Convert them to native-resolution NIfTI (offline, no resampling):
   `.venv/bin/python scripts/convert_saros_dicom.py --scope primary`. Series are matched by
   SeriesInstanceUID; series with non-uniform slice spacing or not downloaded are listed as
   `failed` in `<data_root>/saros_native_nifti/index.csv`. A selected case whose conversion
   failed stays in the scope as a logged exclusion: it is counted in the all-scans denominator
   and the R5 excluded fraction and named in the report. A case that is not downloaded stops
   `manifest build --scope`.

   **The converter is stricter than QC's Q4.** It refuses any series whose slice positions
   are not uniformly spaced (to a numerical tolerance of 0.01 mm), while Q4 only flags a gap
   larger than 1.5× the median spacing. Reason: a NIfTI stores one slice spacing, so writing a
   non-uniform series means either moving slices (no longer where the scanner put them) or
   resampling (D4: models run on the native CT, no resampling). Neither happens silently.
   Example, **case_187** (C4KC-KiTS): 41 slices, 39 gaps of 5.0 mm and one of 4.16 mm (an
   overlap). Q4 would not flag it (largest gap = 1.0× median), and forcing it onto a uniform
   grid would move slices by at most 0.82 mm. So the rule is a deliberate "no silent geometry
   change", not a guard against a large error in this case. The owner kept case_187 as a
   logged rejection rather than replacing it (2026-11-29).
4. Collection licences live in `config/saros_collection_licences.yaml`. Verified by the
   owner on 2026-11-29 from the TCIA collection pages:
   - **Pancreas-CT**: CC BY 3.0 (images + annotations), DOI 10.7937/K9/TCIA.2016.tNB1kqBU,
     <https://www.cancerimagingarchive.net/collection/pancreas-ct/>. Version 2 (2020-09-10)
     removed cases #25 and #70 (same scan as #2). Neither is in SAROS; both are listed as
     `excluded_cases` so they are rejected with that reason if they ever appear.
   - **C4KC-KiTS**: CC BY 3.0 (images, segmentations, clinical data), DOI
     10.7937/TCIA.2019.IX49E8NX, <https://www.cancerimagingarchive.net/collection/c4kc-kits/>.
   - Every other collection: `excluded: true`, reason "not used in this study" (logged as a
     rejection by the manifest builder, never dropped silently).

**Populations and contrast phase (limitation, unresolved).** Pancreas-CT: 80
contrast-enhanced CTs at ~70 s (portal-venous) from 17 healthy kidney donors and 65 patients
without major abdominal pathology or pancreatic cancer, i.e. a **non-cancer** population (TCIA
page). C4KC-KiTS: kidney-cancer patients before nephrectomy; the collection description says
the reference segmentations are on the **arterial** (corticomedullary) phase. Phase is not in
the NIfTI data. Q5 estimates it with TotalSegmentator's `totalseg_get_phase`, a model estimate,
not a reference. On the 2026-11-30 run (`runs/primary-2026-11-30-totalseg/qc.parquet`) it
labels the 19 converted KiTS scope cases **14 portal-venous, 5 arterial** (all five
`arterial_late`; estimated post-injection times 44-82 s; four portal-venous ones at 61-66 s,
just above the 60 s band edge, and three arterial ones at 54-59 s, a band TotalSegmentator's
source notes was "portal_venous" in a previous version), and the 20 Pancreas-CT cases 16 portal-venous, 4 arterial.
**What we know:** the description and the estimator disagree for KiTS, and nothing available
here settles which is right (no DICOM acquisition timing in the converted data; the estimator
has not been validated on this collection). Until it is resolved, R4's contrast-phase
subgroups are labelled by an unvalidated estimate, and phase stays confounded with collection,
site, scanner and population: a phase subgroup difference cannot be attributed to phase.
Scans without an estimate are `unknown` (flagged with the reason, never failed or excluded);
in run 2026-11-30 these are 21 TotalSegmentator test scans containing brain, none in SAROS.
Label integers (confirmed 2026-11-29, in `config/label_map.yaml` with sources): muscle = 2,
subcutaneous tissue = 1, ignore = 255 (`UMEssen/saros-dataset` `training/util.py`; TCIA page).

Known properties (all 900 local label files checked 2026-11-29): every file is on a 5.0 mm z
grid; "every fifth axial slice" is annotated (TCIA) and all other slices are 255; the first
gap is often 3 or 4 slices, so annotated slices are detected from the data; no file has 255
inside an annotated slice (the scorer excludes such voxels anyway).

How SAROS is scored (audit 2026-11-29, D4): models run on the native-resolution CT; their
masks are resampled to the SAROS label grid (nearest neighbour, the label's own geometry) for
scoring. Before that, every mask must be on the CT grid (shape, spacing, origin, direction)
and the label grid must lie inside the CT's physical extent; otherwise the case is
`grid_mismatch` and is listed, never scored. There is no reference at the L3 centre slice:
SMA/SAT are compared on the annotated slices inside the model's L3.

Definitions (TCIA, Version 2): **Muscle** includes fascias and intermuscular fat;
**Subcutaneous Tissue** includes the cutis (skin). Annotations were drafted by the authors'
in-house segmentation models and then manually reviewed/corrected (not independent of
automated segmentation). Version 2 (2024-03-07) fixed ribs mislabelled as muscle in 91 cases;
the local copy is Version 2.

## TotalSegmentator v2 dataset — L3 localisation reference (R6)

| | |
|---|---|
| What | 1,228 CTs, multi-vendor, multi-phase, with 117 structures incl. `vertebrae_L3`; `meta.csv` with a train/val/test split |
| Where | Zenodo, linked from the "Dataset" section of <https://github.com/wasserth/TotalSegmentator> (v2.0.1, ~22.6 GB) |
| Licence | CC BY 4.0 |
| Access | Open download |
| Subset used | **Only `split == test` in `meta.csv` (89 cases).** A test fails the build if any train/val id reaches an evaluation manifest. R6 uses every `segmentations/vertebrae_*.nii.gz` of a case: the predicted L3 is matched to the reference vertebra it falls in (scored by level) |
| Why | The model under test trained on the train/val cases; the test split is the only fair held-out set with per-vertebra labels |

**Circularity (limitation):** the TotalSegmentator dataset's labels were partly produced with
earlier TotalSegmentator versions, so R6 is likely biased in favour of TotalSegmentator models.

`meta.csv` is `;`-separated with a UTF-8 byte-order mark. It has no slice-thickness or
contrast-phase column; thickness comes from the image header, phase from QC (Q5).

## MSD Task10 Colon — optional metric sensitivity analysis (model-free)

| | |
|---|---|
| Where | <http://medicaldecathlon.com> |
| Licence | CC BY-SA 4.0 |
| Use | Stretch goal only: shows overlap metrics collapsing on small, lesion-shaped structures. Not part of the gate. |

## Freeman L3 set — not used

79 CTs with manual L3 muscle masks. **Licence not verified**; not used until it is.

## Required data citations

Attribution required by the TCIA Data Usage Policy and the CC BY licences (text as on the TCIA
pages, checked 2026-11-29). The report lists the same citations.

- Koitka, S., Baldini, G., Kroll, L., van Landeghem, N., Haubold, J., Sung Kim, M., Kleesiek, J.,
  Nensa, F., & Hosch, R. (2023). SAROS – A large, heterogeneous, and sparsely annotated
  segmentation dataset on CT imaging data (SAROS) (Version 2) [Data set]. The Cancer Imaging
  Archive. https://doi.org/10.25737/SZ96-ZG60
- Roth, H., Farag, A., Turkbey, E. B., Lu, L., Liu, J., & Summers, R. M. (2016). Data From
  Pancreas-CT (Version 2) [Data set]. The Cancer Imaging Archive.
  https://doi.org/10.7937/K9/TCIA.2016.tNB1kqBU
- Roth HR, Lu L, Farag A, Shin H-C, Liu J, Turkbey EB, Summers RM. DeepOrgan: Multi-level Deep
  Convolutional Networks for Automated Pancreas Segmentation. MICCAI 2015, Part I, LNCS 9349,
  pp. 556–564. https://doi.org/10.1007/978-3-319-24553-9_68
- Heller, N., Sathianathen, N., Kalapara, A., Walczak, E., Moore, K., Kaluzniak, H., Rosenberg, J.,
  Blake, P., Rengel, Z., Oestreich, M., Dean, J., Tradewell, M., Shah, A., Tejpaul, R., Edgerton, Z.,
  Peterson, M., Raza, S., Regmi, S., Papanikolopoulos, N., Weight, C. (2019). Data from C4KC-KiTS
  [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/TCIA.2019.IX49E8NX
- Heller, N., Isensee, F., Maier-Hein, K. H., et al. (2021). The state of the art in kidney and
  kidney tumor segmentation in contrast-enhanced CT imaging: Results of the KiTS19 challenge.
  Medical Image Analysis, 67, 101821. https://doi.org/10.1016/j.media.2020.101821
- Wasserthal, J., Breit, H.-C., Meyer, M. T., et al. (2023). TotalSegmentator: Robust
  Segmentation of 104 Anatomic Structures in CT Images. Radiology: Artificial Intelligence, 5(5),
  e230024. https://doi.org/10.1148/ryai.230024

## Third-party licences and notices

This repository's own code is Apache-2.0 (`LICENSE`). **No third-party data, model weights or
code are redistributed in it**: datasets live in `~/data/ct-release-gate/`, weights and the
Comp2Comp checkout live outside the repo, and `runs/` (all derived outputs) is gitignored.
Checked 2026-11-29:

| Third party | Licence | What it means here |
|---|---|---|
| SAROS segmentations; TotalSegmentator dataset | CC BY 4.0 | Cite (above). |
| Pancreas-CT, C4KC-KiTS images/annotations | CC BY 3.0 | Cite (above); TCIA Data Usage Policy applies. |
| MSD Task10 Colon | CC BY-SA 4.0 | Used only by the model-free metric sensitivity analysis; its outputs stay in `runs/` (share-alike would apply if redistributed). |
| TotalSegmentator code, `total` weights | Apache-2.0 / open | Used as a dependency, not redistributed. |
| TotalSegmentator `tissue_types` weights | Non-commercial (academic licence key) | Results that use them are for non-commercial research only; stated in every report. |
| Comp2Comp code (`StanfordMIMI/Comp2Comp`) | Apache-2.0 (no NOTICE file in the repo) | Called in its own environment, not modified or redistributed. If its code or weights are ever redistributed, keep their LICENSE. |
| `stanford_spine`, `multilevel_muscle_adipose_tissue` weights | Apache-2.0 | Downloaded by `scripts/setup_comp2comp.py`; not redistributed. |
| Python dependencies (`pyproject.toml`) | Their own licences | Installed, not redistributed. |

## Model weights (not data, but licensed)

| Model | Licence |
|---|---|
| TotalSegmentator `total` | Open weights (commercial use allowed) |
| TotalSegmentator `tissue_types` | **Non-commercial only**; free academic licence key required |
| Comp2Comp code (`StanfordMIMI/Comp2Comp`, commit `fa617e2`) | Apache-2.0 |
| Comp2Comp spine: `louisblankemeier/stanford_spine` @ `1357937` (used) | Apache-2.0 (model card) |
| Comp2Comp muscle/fat `stanford_v0.0.2`: `stanfordmimi/multilevel_muscle_adipose_tissue` @ `8263e67` (used) | Apache-2.0 |
| `louisblankemeier/spine_v1` (Comp2Comp's default spine weights; **not used**) | **No licence stated**, no model card |
| `stanfordmimi/stanford_abct_v0.0.1` (`abCT_v0.0.1`, `stanford_v0.0.1`; not used) | AGPL-3.0 |

## Comp2Comp — how it is run, and its deviations (audit 2026-11-29, D3)

Weights are pinned (repo + commit + size + SHA-256) in `config/comp2comp_weights.yaml` and
downloaded once by `scripts/setup_comp2comp.py` (the only online Comp2Comp step) into
`~/data/ct-release-gate/envs/comp2comp/models`; `weights_manifest.json` there records URLs
and hashes, and the adapter refuses to run if the installed files change. Comp2Comp runs in
its own Python 3.9 environment by subprocess: `scripts/comp2comp_runner.py` is the only code
that imports Comp2Comp (CLAUDE.md rule 5); `src/ctgate/models/comp2comp.py` only launches it
and reads its outputs. Their repository is not modified. Deviations from Comp2Comp's own `bin/C2C` pipeline (which cannot
start: it imports a module missing from their repository):

1. **Spine weights repointed** from `spine_v1` (no licence) to `stanford_spine` (Apache-2.0).
   They are a different training run (Task002_SpineV2, `nnUNetTrainerV2_ep16000_nomirror`)
   with the same 25 classes and patch size. Training stopped at epoch ~6,529 of 16,000, so
   there is no `model_final_checkpoint`; we use `model_best` (symlinked under the name the
   nnU-Net v1 loader requires) and alias the ep16000 trainer class to the shipped ep4000 one
   (differs only in epoch count).
2. **Spine labels**: the predictor returns model-card label + 17; Comp2Comp subtracts 17 for
   this model and so do we. Checked on TotalSegmentator TRAIN case s0322: raw 22..37 matched
   reference C5..L1 by position.
3. **Muscle/fat on every axial slice**, not only the T12–L5 centroid slices, so Comp2Comp is
   scored on the same SAROS slices as any other model. **This is outside the model's
   intended use** (one slice per vertebral level), so its SAROS scores (R1–R4) may
   understate it; the report states this whenever Comp2Comp is evaluated. `skeletal_muscle` = Comp2Comp
   muscle + IMAT (SAROS and TotalSegmentator include intermuscular fat in muscle).
4. **CPU only** (nnU-Net v1 in their environment has no MPS path); about 5 min per case for
   the spine alone.
5. Header noise: CT headers whose direction cosines are off-orthonormal by ≤ 1e-3 (e.g.
   TotalSegmentator s0004, 2e-4) are given to the model with the nearest orthonormal
   rotation (voxels unchanged); masks are saved with the original header.

**Training overlap — Comp2Comp's R6 is not valid evidence.** The `stanford_spine` model card
says it was trained on "1,578 CT volumes from VerSe and TotalSegmentator". *Our inference,
not the authors' statement:* 1,578 = 1,204 (the whole TotalSegmentator v1 dataset) + 374
(VerSe'19 + VerSe'20), which suggests every TotalSegmentator v1 subject was used, test split
included, so the v2.0.1 test split used for R6 very likely overlaps its training data. The
adapter declares this; the gate shows Comp2Comp's R6 value marked "not valid evidence:
training overlap with TotalSegmentator dataset" and counts it as INSUFFICIENT_EVIDENCE, so it
can never contribute a PASS. (The training data of `spine_v1` and of the muscle/fat model are
not documented.)
