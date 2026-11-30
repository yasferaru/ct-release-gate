# ct-release-gate — running to-do

Updated every prompt. Newest section at the bottom. `[x]` = closed.

---

## Prompt 0 — CLAUDE.md (2026-11-28)

### Owner decisions
- [ ] Review `CLAUDE.md` and confirm or edit the rules.
- [ ] Confirm the PDF file name: CLAUDE.md uses `docs/CT_Release_Gate_Architecture.pdf`;
      the PDF's own §9 layout says `docs/architecture.pdf`.

### Engineering
- [x] Move datasets to `~/data/ct-release-gate/` (done 2026-11-28).
- [x] `git init` the repo (done 2026-11-29, audit item 11; nothing committed yet).

---

## Prompt 1–2 — scaffold, configs, ledger (2026-11-28)

### Owner decisions (needed before the first real `ctgate gate declare`)
- [ ] **qc.yaml Q2** `min_component_area_cm2` is null. The PDF gives no number.
      `ctgate gate declare` refuses until it is set.
- [ ] **qc.yaml Q3** `spine_roi_radius_mm` ("near the spine") is null. Same.
- [ ] **qc.yaml Q3** threshold: 2500 HU is declared; 3000 is noted as the alternative. Pick one.
- [ ] **thresholds.yaml `decision.statistic`**: set to `point_estimate` (the median/p5 is
      compared with the threshold; CIs are reported alongside). Alternative: `ci_bound`
      (stricter). The PDF doesn't say, so this needs a decision before declaring.
- [ ] **Gating population**: R1 says "retained" in the PDF. I also set R2, R3, R4 and R6
      to `retained` (R5 and R7 use `both`). Confirm.
- [ ] **R4 statistic**: set to median Dice per subgroup vs overall median Dice. Confirm.
- [ ] **What gets declared**: `gate declare` hashes thresholds.yaml + qc.yaml (as specified).
      `label_map.yaml` also changes the metrics, and `cutoffs.yaml` changes R7.
      Should those two also be hashed into `thresholds_declared`?
- [ ] **label_map.yaml**: confirm SAROS label integers (muscle, subcutaneous_tissue,
      unannotated/ignore value) from the SAROS dataset docs; fill `known_differences`.
- [ ] **Approval actor**: ledger only checks that the actor is a non-empty name. Should
      approvals from machine actors (e.g. `ctgate`) be refused, or should approval and
      release need to come from different people?
- [ ] **Ledger in git**: `.gitignore` commits `ledger/ledger.jsonl` (it's the audit trail)
      and ignores only the `.lock` file. Confirm.

### Data
- [ ] **SAROS CT images are not downloaded.** `SAROS-Collection-NIfTI-files-v2_03-70-2024/`
      contains only `body-regions.nii.gz` (900) and `body-parts.nii.gz` (809), no CT.
      Download the source CTs with NBIA Data Retriever using
      `SAROS_SourceImages_CCby30_9-12-2023.tcia.txt` (632 series) into
      `~/data/ct-release-gate/`, then set `datasets.saros.images` in `config/paths.local.yaml`.
- [ ] Build the SAROS collection → licence table (28 collections in
      `Segmentation-Info_09-29-2023.csv`). The SAROS CSV has no licence column. Check
      whether the 632-series ".CCby30" manifest is exactly the CC BY subset.
- [ ] Request the TotalSegmentator `tissue_types` academic licence key.

### Engineering
- [ ] Install the `totalseg` extra (`totalsegmentator==2.18.0`; torch is large) and
      generate a lock file (`uv lock`) so transitive deps are pinned too.
- [ ] Config loader for `paths.yaml` + `paths.local.yaml` override (not yet written).
- [ ] Test: every `test_function` named in thresholds.yaml resolves to a real function
      (once the R1–R7 checks exist).
- [ ] Test enforcing CLAUDE.md rule 5: no `totalsegmentator`/`comp2comp` import outside
      its adapter file.
- [ ] `ctgate manifest build` must log `manifest_locked`; `ctgate predict` must log
      `run_started` with the declared hashes (the ledger already refuses anything else).
- [ ] The ledger lock uses `fcntl` (macOS/Linux only). Fine for now; note it in the README.
- [ ] Added `src/ctgate/hashing.py` (not in the §9 layout), shared by ledger, manifests
      and gate. Keep it or fold it in.

---

## Prompt 3 — manifests and ingest: inspection only so far (2026-11-28)

Stopped after the read-only inspection, before writing parsers, because the SAROS CT images
are not on disk. Nothing under `src/` changed in this prompt.

### Owner decisions
- [ ] **SAROS CT images are missing.** Searched `~/data/ct-release-gate`, `~/Downloads`,
      `~/Desktop`, `~/Documents`: no `.dcm` files and no NBIA download folder. The SAROS
      zip holds only `body-regions` (900) and `body-parts` (809), same as the extracted folder.
      Choose how to proceed (see the reply for options).
- [ ] **SAROS label integers** (body-regions): values seen are 0, 1, 2, 3, 4, 5, 7, 9, 11, 255.
      My unverified recollection of the SAROS paper is 1 subcutaneous tissue, 2 muscle,
      3 abdominal cavity, 4 thoracic cavity, 5 bones, 7 pericardium, 9 mediastinum,
      11 spinal cord. Confirm against the SAROS docs before it goes into label_map.yaml.
- [ ] **255 = unannotated.** Every non-annotated slice is filled with 255. Confirm this is
      the documented ignore value.
- [ ] **The .tcia manifest looks like the CC BY subset**: it covers 632 of 900 series,
      always whole collections (18 in, 10 out), and all 300 abdomen series are in it. This is
      evidence for the licence table, not proof. Each licence still needs checking by hand.

### Engineering (for when parsers are written)
- [ ] Annotated slices are **not** at a fixed `index % 5`: case_000 is 0,5,10,…, then a gap
      of 3; case_001 is 0,4,9,14,…. Detection must be data-driven (a slice counts as annotated
      when it isn't all 255).
- [ ] SAROS label volumes are on a 5 mm z grid (e.g. 512×512×45 at 0.94/0.94/5.0 mm).
      Once images exist, check that image and label grids match (shape, spacing, affine)
      before scoring. Mixed orientations: LPS (842) and LAI (58).
- [ ] TotalSegmentator `meta.csv` has **no slice-thickness or contrast-phase column**. Take
      slice thickness from the NIfTI header; phase from totalseg_get_phase later (Q5).
      Some test cases are head or neck CTs with no L3 (`study_type`); report them, don't drop them silently.
- [ ] TotalSegmentator test split: 89 cases, every meta.csv id has a folder and vice versa;
      each case has `ct.nii.gz` + `segmentations/` (117 files, incl. vertebrae_L1–L5).

---

## Prompt 4 — input QC Q1–Q5 + routing (2026-11-28)

Done: `qc/flags.py`, `qc/routing.py`, `ctgate qc --run RUN`, plus the parts of
`data/ingest.py` / `data/metadata.py` QC needs (RAS loading, DICOM z-positions) and
`src/ctgate/config.py` (paths.yaml + paths.local.yaml loader). 73 tests pass.

### Owner decisions
- [ ] **New qc.yaml values to declare** (all null; `gate declare` and `ctgate qc` refuse
      until set). Proposals, not decisions:
      Q2 `min_component_area_cm2` (proposal 10), Q3 `spine_box_half_width_mm` (40),
      `spine_box_depth_mm` (80), `min_metal_voxels` (10), `streak_voxel_count_hard` (200).
      Replaces the old `spine_roi_radius_mm`.
- [ ] **Q3 "streaks" is a proxy.** As specified, hard = metal-voxel count in the spine box
      above a second threshold. It does not detect streak artefacts in muscle directly.
      Accept for v1, or add a real streak measure later (e.g. very low/high HU inside
      paraspinal muscle).
- [ ] **Provisional L3 basis**: middle 40% of the *body z-extent* (slices with any
      HU > -500), because "abdominal z-range" can't be known before a model runs. For a
      chest-abdomen-pelvis scan this window is not the abdomen. That's fine because QC is
      re-evaluated on the model's L3, but confirm.
- [ ] **Q1 with no body on the L3 slices** is set to *hard* (excluded with reason). Confirm.
- [ ] **Q4 cutoff**: implemented as diff > 1.5 × median (as qc.yaml says). Your prompt's
      wording ("deviating > tolerance × median") could also mean |diff − median| > 1.5 × median.
      Overlapping/duplicate slices (diff ≈ 0) are not flagged. Confirm.
- [ ] **Q1/Q2/Q3 value = worst L3 slice** (max), not the mean. Confirm.

### Engineering
- [ ] **Q4 is not assessable on NIfTI inputs**, because a NIfTI affine forces uniform z.
      It is reported as `assessable: false`, severity none. This covers all of
      TotalSegmentator and the SAROS labels. Only DICOM inputs (SAROS images from TCIA) get a real Q4.
- [ ] **Q5 phase estimator not wired.** TotalSegmentator isn't installed, so Q5 is
      metadata → "unknown". To do: add `estimate_phase()` in `models/totalseg.py`
      (rule 5: the only place the import may live) and make sure it never downloads weights
      at runtime (rule 9: weights pre-installed).
- [ ] **Re-evaluate QC on the model L3** after `ctgate predict`. `qc_case(..., l3=...)`
      already supports it and writes `l3_source = "model"` rows; the CLI step that runs it
      and appends to qc.parquet comes with the predict prompt.
- [ ] **Contract for `ctgate manifest build`** (prompt 3, still open): `manifest_locked`
      payload must include `manifest_path` and `dataset`; manifest columns must include
      `dataset, case_id, image_path` (relative to `data_root`), optional `contrast_phase`.
      `ctgate qc` relies on this.
- [ ] Canonical-NIfTI cache under `runs/<run>/` (from prompt 3 spec) not written yet.
- [ ] Added `src/ctgate/config.py` (not in the §9 layout).

---

## Prompt 5 — model adapters + L3 readout (2026-11-28)

Done: `models/base.py`, `models/totalseg.py`, `models/degraded.py`, `readout/l3.py`,
`readout/bodycomp.py`, `readout/sarcopenia.py`, `readout/table.py` (new, per-case rows),
`ctgate predict --run RUN --model {totalseg,degraded} [--limit N]`, `scripts/setup_totalseg.py`,
`config/models.yaml`, `config/readout.yaml`. 104 tests pass. TotalSegmentator 2.18.0 + torch
2.15.0 installed in `.venv` (MPS available).

**The 3-real-case run has NOT happened.** All of these block it:

### Owner actions / decisions (blocking the real run)
- [ ] **Licence key**: `TOTALSEG_LICENSE` is not set. Set it in your shell
      (`export TOTALSEG_LICENSE=...`); it is never written to a file by ctgate.
- [ ] **Run `scripts/setup_totalseg.py` once** (the only step that goes online): disables
      TotalSegmentator's usage statistics, validates the licence once, downloads weights for
      task IDs 291–295 + 298 (total, roi_subset crop) and 481 (tissue_types) into
      `~/data/ct-release-gate/totalseg_home`. Several GB. Approve, or run it yourself.
- [ ] **Fill the 5 null qc.yaml values** (see Prompt 4). Without them `gate declare`
      refuses, and without a declaration rule 1 forbids any inference.
- [ ] **A real manifest is needed** (prompt 3 still open). Only TotalSegmentator test-split
      images exist locally (SAROS CTs are not downloaded). OK to write
      `build_totalseg_manifest()` now so the 3-case pilot runs on TotalSeg test cases?
      Note: TotalSeg has no muscle/fat reference, so the pilot shows readout values only.
- [ ] **Declaration now covers 4 files**: thresholds.yaml, qc.yaml, **readout.yaml,
      cutoffs.yaml** (HU windows change SMA, which R3 gates). Your spec said 2; I extended
      it because rule 1 is otherwise easy to get around. Confirm or revert.
- [ ] **TotalSegmentator sends usage stats by default** (licence number + platform to
      stats.totalsegmentator.com on every run). The setup script turns this off; the
      adapter refuses to run if it's on. Confirm that's what you want.

### Engineering
- [ ] Pilot vs full run: `run_started` is once per run_id, so the 3-case pilot is its own
      run (e.g. `pilot-2026-11-29`) and the full set is another. Both must be declared and locked.
- [ ] `predict` also computes the readout and writes readout.parquet (the PDF's
      `ctgate evaluate` will add metrics later). Re-running QC on the model's L3 is still to do.
- [ ] Readout SMRA mean is voxel-weighted over the L3 slab; reported per phase later (§5).
- [ ] No subject has height in TotalSeg or SAROS metadata → SMI null and no sarcopenia
      flags anywhere (rule 7). R7 will be SMA-only unless a dataset with height is added.
- [ ] Determinism: torch/nnU-Net seeds not set; MPS vs CPU can differ slightly. Device is
      recorded in version_info. Consider a CPU-vs-MPS check on the pilot cases.
- [ ] TotalSegmentator per-case cache: `.ctgate_done.json` stamp (input path + weights hash).
- [ ] New files outside the §9 layout: `readout/table.py`, `scripts/setup_totalseg.py`,
      `config/models.yaml`, `config/readout.yaml`.

---

## Prompt 6 — evaluation, gate, sign-off (2026-11-28)

Done: `eval/metrics.py`, `eval/agreement.py`, `eval/bootstrap.py`, `eval/subgroups.py`,
`eval/runner.py`, `data/harmonise.py` (annotated slices, from prompt 3), R1–R7 checks in
`gate/requirements.py`, `gate/decide.py`, CLI `evaluate`, `gate check`, `approve`, `reject`,
`release`, `rollback`. 138 tests pass.

**Step 8 (real end-to-end run for totalseg AND degraded) has NOT been done.** Same blockers
as Prompt 5, plus: R1–R5 need SAROS CT images and confirmed SAROS label integers. Verdicts
shown in the reply come from SYNTHETIC phantoms (good model → RELEASABLE; degraded →
NOT_RELEASABLE on R1 and R3).

### Owner decisions
- [ ] **Empty-mask conventions** (metrics.py docstring): both empty → Dice/HD95 undefined
      (excluded, counted as n_undefined); one empty → Dice 0, HD95 = image diagonal (mm).
- [ ] **HD95 definition**: max of the two directed 95th percentiles (MONAI-style). Alternative:
      95th percentile of the pooled distances (medpy-style). Pick one before declaring.
- [ ] **Dice compares raw masks** (model skeletal_muscle vs SAROS muscle, no HU window);
      SMA for R3 applies the HU window to BOTH model and reference. Confirm.
- [ ] **Bootstrap resamples cases, not slices** (cluster bootstrap). Confirm.
- [ ] **R4 uses point estimates**, not CIs, and compares subgroup median Dice with the overall
      median Dice of the same population.
- [ ] **R6 offset unit**: |pred centre − ref centre| / reference L3 height (both in mm).
      "≤ 1 vertebral body" is inclusive. Cases with no reference L3 (e.g. head CTs) are
      `no_reference_l3`, outside R6's denominator; cases where the model finds no L3 count as
      failures.
- [ ] **R5 denominator**: excluded / all SAROS cases in the run.
- [ ] **CLI additions**: `release` and `rollback` take `--by NAME` (your spec had none; a
      named actor is required). Sign-off refuses machine names (ctgate/system/auto).
      `rollback --to` accepts the run id, `name@version` or the bare version (refused if ambiguous).

### Risks found
- [ ] **The negative control can avoid FAIL by giving no evidence.** In the first phantom,
      eroding the L3 mask by 2 voxels left no annotated SAROS slice inside L3, so R1–R3 became
      INSUFFICIENT_EVIDENCE: still NOT_RELEASABLE, but for the wrong reason. Same risk on real
      data if L3 is short. Fixed in the test by a realistic L3 height; on real data, check
      that the degraded run FAILs R1/R3 rather than going INSUFFICIENT.
- [ ] **A BLOCKED verdict can't be logged when the ledger chain is broken** (append refuses
      on a broken ledger). `gate check` prints BLOCKED and exits non-zero; nothing is written.

### Engineering
- [ ] `evaluate` logs no ledger event (the PDF has none for it); `gate_evaluated` records
      the metrics.parquet hash instead.
- [ ] Outputs: `metrics.parquet` (summary), `metrics_cases.parquet` (every case incl.
      not_scored with reason), `metrics_slices.parquet`.
- [ ] SMRA per contrast phase (§5) not in metrics yet.
- [ ] Hidden `.pth` quirk: run the CLI as `PYTHONPATH=src .venv/bin/ctgate ...` (pytest
      sets pythonpath itself).
- [ ] The manifest contract now includes `label_paths` (JSON: `reference` for SAROS,
      `vertebrae_L3` for TotalSeg), `manufacturer` and `source_collection`; the manifest builder
      (prompt 3) must write these.

---

## Prompt 7 — report, docs, demo, fresh-clone test (2026-11-28)

Done: `report/render.py` + `report/templates/report.html.j2` (`ctgate report --run RUN`),
README rewritten as onboarding, `docs/DATA.md`, `docs/CLINICAL_USE_GAP.md`,
`docs/AI_USAGE.md` (template, for Nina to write), `docs/ONBOARDING.md` (points to README),
`Makefile` (`make demo`, `make test`, `make lint`). Also from prompt 3:
`data/manifest.py` + `ctgate manifest build` (TotalSeg complete; SAROS licence filter and
selection done, image binding refuses until images exist) and
`config/saros_collection_licences.yaml` (28 collections, all TODO). 149 tests pass.

### Fresh-clone results (follow-the-README test in /tmp)
- [x] **`.gitignore` excluded `src/ctgate/data/`** (pattern `data/`): a clone had no data
      package and 9 test modules failed to import. Fixed (anchored `/data/`); verified with
      `git check-ignore` and a second clone.
- [x] README step-by-step used bare `ctgate` without activating the venv → `command not
      found`. Added `source .venv/bin/activate`.
- [x] `paths.local.yaml.example` pointed SAROS images at a fake `/path/to/...`; now `null`.
- [ ] `scripts/setup_totalseg.py` stops: no `TOTALSEG_LICENSE` (owner).
- [ ] `make demo` stops at `gate declare`: 5 null QC values (owner). With clone-only test
      values it continued: manifest ✓, declare ✓, qc ✓ on 5 REAL TotalSeg scans
      (3 retain, 2 exclude, both Q1 truncated FOV), then `predict` stopped: licence (owner).
- [ ] `evaluate`, `gate check`, `report` were not reached on real data; they pass only in
      the synthetic end-to-end tests.
- [ ] README says `git clone <repository URL>`; the project is not a git repo and has no
      remote yet (owner: `git init` + remote).

### Found on real data
- [x] **Q1 bug**: torso mask did not fill internal holes, so bowel gas / lungs added
      "boundary" and diluted the edge-touch fraction (0.028 → 0.019 in a phantom). Fixed
      (`binary_fill_holes`), with a regression test checked to fail on the old code.
- [ ] **Q1 on TotalSeg excluded s0013 (33% of body edge on the border) and s0038 (19%)**.
      Thumbnails show the body really touching the lateral borders. Open question: is that the
      original field of view, or did the dataset authors crop the images? If it's cropping,
      Q1 will over-exclude TotalSeg cases. This only affects R6 (TotalSeg), not R1–R3.
- [ ] Provisional L3 on s0013 landed in the pelvis (iliac wings visible). Expected before
      the model runs; re-running QC on the model's L3 after predict is still to do (prompt 4).

### Owner decisions
- [ ] Report charts are static PNGs (light theme, reference palette): no hover/table toggle
      as in an interactive page. OK for a self-contained file?
- [ ] `make demo` writes to `ledger/demo.jsonl` (gitignored) and `manifests/demo5.csv`
      (gitignored), so demo runs never enter the real audit trail. Confirm.
- [ ] `/tmp/ctgate-clone2` (fresh clone with its own venv) kept for you to inspect; delete
      when done.

---

## Prompt 8 — stretch goals: research only so far (2026-11-28)

Nothing installed, no code changed. Waiting on the decisions below.

### Comp2Comp (from its repo code, master branch; read, not run)
- Pipeline `bin/C2C spine_muscle_adipose_tissue -i <DICOM folder>`. Segments the spine in 3D,
  then runs body composition on **one axial slice per level, T12–L5 (6 slices)**, at the
  vertebral-body centroid found by its own spine model.
- Classes: muscle, SAT, VAT, IMAT (IMAT = muscle pixels in −190..−30 HU). Masks saved only with
  `--save_segmentations`, as per-level `.h5` files (one 2D binary mask per class). Metrics CSV
  has `Level, Index` (z slice), area cm², mean HU per class.
- Input: DICOM only in practice (`.nii` path looks broken in the code; `.nii.gz` is copied).
- Weights download at first run from Hugging Face. **Spine weights (`louisblankemeier/spine_v1`)
  show NO licence**; muscle/fat weights Apache-2.0; the older L3-only abCT model AGPL-3.0.
- Dependencies **conflict with this repo**: `tensorflow==2.12`, `torch==2.5.1`,
  `numpy==1.23.5`, and Stanford forks of TotalSegmentator under the same package name. It needs
  its own environment, called by subprocess. TF 2.12 on Apple Silicon may not install.
- SAROS comparison: Comp2Comp's L3 slice and the nearest SAROS annotated slice can be up to
  ~12 mm apart (annotations every ~25 mm). Compared without interpolation, as asked; the
  distance is recorded per case.

### MSD Task10 Colon (on disk, inspected)
- 126 labelled training cases (`labelsTr`, label 1 = colon cancer primary); 64 test images
  have NO labels. Spacing 0.6–0.9 mm in-plane, 5–7.5 mm slices; first 4 lesions 3–48 mL.
- **No lesion model available locally**: TotalSegmentator has only `liver_lesions`, nothing
  for colon. Any public MSD colon model (e.g. nnU-Net) was trained on these same 126 cases, so
  scoring it on them is leakage. Illustration only, and it must say so.

### Owner decisions
- [ ] Comp2Comp: install route (see question in chat).
- [x] Comp2Comp spine weights have no stated licence: repointed to Apache-2.0 `stanford_spine` (audit D3).
- [ ] MSD stress test: model-free illustration vs downloading an MSD-trained model.

### Prompt 8 — results (2026-11-28)
- [x] **MSD Colon model-free stress test** done: `ctgate stress msd-colon` →
      `runs/stress-msd-colon/stress_msd_colon.html` + `lesions.parquet`. Writes no ledger
      events, has its own page and module (`src/ctgate/stress/`), banner "Not part of the release
      gate". 10 cases / 11 lesions (0.08–468 mL). Under a 1-slice z shift: median Dice 0.27 for
      lesions < 10 mL vs 0.67 for larger; the 25-voxel fragment is missed entirely; any-overlap
      detection stays 100% for the in-plane errors.
- [ ] Open question: colon_129 lesion 1 (25 voxels, 0.08 mL) may be an annotation fragment;
      kept as the reference defines it, and the page says so.
- [x] **Comp2Comp install attempted (approved) and failed before downloading anything**:
      `tensorflow==2.12.0` has no Apple Silicon wheel (only Linux, Windows, Intel macOS), and
      `torch==2.5.1` has no Intel-macOS wheel. No native env on this Mac satisfies both pins.
      Clone kept at `~/data/ct-release-gate/envs/comp2comp/src` (commit fa617e2, 2026-01-06),
      empty Python 3.9 venv beside it (69 MB total).
- [x] Comp2Comp route: decided (tensorflow-macos swap, below).
- [x] **Comp2Comp installed (tensorflow-macos route, approved)** in
      `~/data/ct-release-gate/envs/comp2comp/venv` (Python 3.9.6, 2.8 GB). Deviations from
      Comp2Comp's pinned environment, all recorded in `envs/comp2comp/overrides.txt`; full lock in
      `envs/comp2comp/resolved-env.txt`:
      1. `tensorflow==2.12.0` → `tensorflow-macos==2.12.0` (no Apple Silicon wheel for the pin)
      2. `python-gdcm` 3.2.6 → 3.0.26 (no py3.9 arm64 wheel; source build fails in CMake)
      3. `setuptools<81` added (the TotalSegmentatorV2 fork imports `pkg_resources`, undeclared)
      TF 2.12 / Keras 2.12 / torch 2.5.1 (MPS available) / numpy 1.23.5 load; the
      body-composition modules import.
- [x] (runner written 2026-11-29, see Audit section) **Upstream Comp2Comp bug: `bin/C2C` cannot start.** It imports
      `comp2comp.models.fda_models`, which their `.gitignore` (`**/models/`) kept out of the
      repository (not in git history at fa617e2). Workaround: our adapter calls the
      spine + muscle/fat pipeline through a small runner script that skips `bin/C2C`'s top-level
      FDA imports (Apache-2.0, attribute). Not written yet.
- [ ] **Before any Comp2Comp inference**: (a) the spine weights (`louisblankemeier/spine_v1`
      on Hugging Face) state NO licence. Need your call: ask the authors, or don't use them;
      (b) weights download from Hugging Face at first run (sizes unknown) and must be pulled once
      by a setup step, not by the adapter (rule 9); (c) Comp2Comp expects DICOM (NIfTI path
      looks fragile); (d) its `ts_spine` path hard-codes `device="gpu"` (no CUDA here; the
      default spine model may still work on CPU/MPS: unverified).
- [ ] Gate run + head-to-head report section for Comp2Comp: still blocked by SAROS images
      (R1–R5) and by the items above.

## Prompt 9 — summary of the whole chat (2026-11-29)

- [x] General summary given in chat. Fixed `docs/DATA.md`: the Comp2Comp licence row said
      only Apache-2.0; it now records that the spine weights state no licence.
- [ ] Everything open above still stands; nothing new added.

---

## Audit 2026-11-29 — Phase A (read-only) and Phase B (fixes)

Full record: `docs/AUDIT_2026-11-29.md`. Owner decisions D1–D4 applied. No R1–R7 threshold
value changed. 177 tests pass; ruff check + format clean.

### Done
- [x] Degraded "NOT RELEASABLE" traced to synthetic phantoms only; README now says so.
- [x] SAROS label integers filled (muscle 2, subcutaneous 1, ignore 255) with sources;
      `known_differences` documented (fascia + intermuscular fat in SAROS muscle; skin in SAROS
      subcutaneous tissue; SAROS drafted by models then corrected).
- [x] `label_map.yaml` is now hashed at declaration (5 declared files); edit after → BLOCKED.
- [x] Grid check = shape + spacing + origin + direction; `grid_mismatch` is loud and listed.
- [x] D4: models on native CT; masks resampled to the SAROS label grid (nearest) for scoring;
      voxel-level 255 excluded; `scripts/convert_saros_dicom.py` + manifest binding by UID.
- [x] D2: slice-matched model/reference SMA (and SAT) next to the readout values; report says
      SAROS has no reference at the L3 centre slice. SAT reported, never gated.
- [x] D1: R6 scored by vertebral level; exact-level accuracy reported, not gated.
- [x] Gate table has an "Evaluated on" (dataset) column; `gate check` prints `dataset=`.
- [x] D3: Comp2Comp on Apache-2.0 weights (`stanford_spine`, `multilevel_muscle_adipose_tissue`),
      pinned + verified (`scripts/setup_comp2comp.py`, downloaded), adapter + runner in
      `models/comp2comp.py`, R6 marked "not valid evidence" and never counted.
- [x] Sanity check script on 3 TotalSeg TRAIN cases (`scripts/sanity_comp2comp.py`), overlays
      in `runs/comp2comp-sanity/`.
- [x] MSD renamed "metric sensitivity analysis (model-free)"; `ctgate sensitivity msd-colon`.
- [x] `docs/AI_USAGE.md`: metrics.py + ledger hash chain by Claude Code, reviewed by owner.
- [x] `git init`; `.gitignore` covers data, runs, envs, venv, weights, licence keys.
- [x] Pre-existing bug fixed: `summarise` crashed on runs with no SAROS slices (`make demo`).
- [x] 16/89 TotalSeg test CTs unreadable by SimpleITK (near-orthonormal headers): tolerant
      reader (≤ 1e-3, else refused) at every NIfTI read site.

### Owner actions / decisions
- [x] Comp2Comp overlays reviewed by owner (s0004, s0010, s0011): anatomically correct.
- [ ] **Item 7 still blocked**: `TOTALSEG_LICENSE` + `scripts/setup_totalseg.py`; the null
      `qc.yaml` values; SAROS DICOM download (trimmed .tcia) + `convert_saros_dicom.py`; the
      28 SAROS collection licences. Then re-run totalseg AND degraded on real data and replace
      the README sentence with the real result.
- [ ] First commit: review `git add --dry-run .` (84 files; no data/weights/keys) and commit.
- [x] LICENSE: Apache-2.0, © 2026 Yasmyna Feraru (housekeeping).
- [ ] `docs/AI_USAGE.md` TODO: you may rewrite metrics.py / the ledger hash chain.

### Engineering / risks
- [ ] Comp2Comp runs on CPU only (~5 min/case for the spine; more for muscle/fat on every
      slice). 40 SAROS + 89 TotalSeg cases ≈ hours; plan a long run.
- [ ] SAROS labels were drawn on 5 mm reconstructions; we sample the native CT at the label
      slice centres (stated in limitations). If agreement looks off, compare against the
      SAROS-script 5 mm images (fallback: ask owner first).
- [ ] `assert_inside` only checks that the SAROS label grid lies inside the CT; the first real
      conversion should also be eyeballed (one overlay of SAROS labels on the native CT).
- [ ] TotalSeg circularity for R6 (labels partly from earlier TotalSegmentator) is stated, not
      quantified.

---

## Housekeeping before the first commit (2026-11-29)

No gate logic or threshold value changed. Record: `docs/AUDIT_2026-11-29.md` (last section).

### Done
- [x] Rule 5: widened test reverted; Comp2Comp imports only in `scripts/comp2comp_runner.py`.
- [x] AI_USAGE: rule-5 episode, five errors with who caught them, owner's overlay review.
- [x] LICENSE (Apache-2.0) + README licence line + DATA.md third-party notices.
- [x] L3 range/centre from the vertebral body only (was whole vertebra incl. posterior elements).
- [x] Comp2Comp outside-intended-use limitation (report + DATA.md).
- [x] Header tolerance declared in qc.yaml; every accepted image logged.
- [x] "training overlap" shown separately from "n < 10".
- [x] SAROS licences: Pancreas-CT + C4KC-KiTS verified (owner); all others excluded; #25/#70 rule.
- [x] Phase/collection confounding + non-cancer Pancreas-CT in R4 note and limitations.
- [x] Resumable predict + `scripts/run_full_evaluation.py` (plan + estimates, resumes).

### Owner actions
- [ ] Glance at the regenerated overlays (`runs/comp2comp-sanity/`): same masks expected; the
      L3 range in `summary.csv` is now body-only.
- [ ] Before the full run: `TOTALSEG_LICENSE` + `scripts/setup_totalseg.py`; the 5 null
      `qc.yaml` values; SAROS DICOM download + `scripts/convert_saros_dicom.py`.
      `run_full_evaluation.py --plan-only` lists anything still missing.
- [ ] Runtime: Comp2Comp is CPU-only, ~16 h for the 89 TotalSeg test cases and ~30–70 min per
      native SAROS CT (233 cases: days). Decide: run it over several nights (resumes), limit
      its SAROS cases, or run it on a CUDA machine.
- [ ] Decide how to commit the declaration record (proposal in the chat; not changed).
- [ ] First commit (yourself).

---

## Fresh clone + device timing (2026-11-29)

### Fresh-clone checklist (repeat on every fresh clone)
- [ ] `make install` → `make check-install` says whether `import ctgate` works from a fresh shell.
- [ ] `.venv/bin/python scripts/setup_totalseg.py` (and every other script) runs from any
      directory without PYTHONPATH: covered by `tests/test_scripts.py` (`make test`).
- [ ] `PYTHONPATH=src .venv/bin/ctgate --help` works (the plain `ctgate` command needs the
      editable install to be visible; see below).

### Found
- [x] `ModuleNotFoundError: ctgate` from scripts: the repo is on the iCloud-synced Desktop;
      iCloud marks everything in `.venv` hidden (258/258 site-packages entries) and Python 3.11
      skips hidden `.pth` files, so the editable install is invisible. Clearing the flag does
      not stick. Fix: scripts put this checkout's `src/` on their own path; the orchestrator
      passes PYTHONPATH=src to `ctgate`; README + `make check-install` explain it.
- [ ] Owner decision: keep the clone (or at least `.venv`) outside iCloud to make the plain
      `ctgate` command work without PYTHONPATH.

---

## Post-move repair + declaration scopes (2026-11-29)

Repo moved from `~/Desktop` (iCloud) to `~/code/ct-release-gate`. No threshold or verdict
logic changed (R1–R7 values and `decide()` untouched).

### Done
- [x] Old-path references: none in tracked files. Only `runs/timing/s0004_{cpu,mps}.log`
      (raw torch warnings, gitignored) still show the old path; left as historical records.
- [x] `.venv` recreated, `make install` + `make check-install` pass; plain `ctgate` works from
      any directory without PYTHONPATH. README/Makefile: "don't keep the repo in an
      iCloud-synced folder".
- [x] TotalSegmentator home confirmed at `~/data/ct-release-gate/totalseg_home` (config.json:
      licence stored, usage stats off); `~/.totalsegmentator` does not exist. Licence key found
      nowhere in the repo, `runs/` or the ledger. Tests: `version_info` never carries it;
      `totalseg_home` configured outside the repo and gitignored.
- [x] Declaration scopes `config/scopes/primary.yaml` + `comparator.yaml` (hashed at
      declaration; edit after → BLOCKED; lists re-derived at manifest build). Scope shown in
      ledger payloads, `gate check` output and the report.
- [x] Degraded reuses the totalseg run's hash-verified masks (`--reuse-predictions-from`),
      never runs inference; refused unless the source run is the same scope, manifest, cases
      and wrapped model, and has `run_completed`.
- [x] Trimmed `.tcia`: `scripts/make_tcia_manifest.py --scope primary` →
      `~/data/ct-release-gate/saros_primary.tcia` (40 series, 4.11 GB).
- [x] MPS memory check on train case s0287 (larger than any selected case): fits
      (`runs/timing/memory_test_s0287.md`).
- [x] `run_full_evaluation.py` is scope-driven; `--plan-only` writes nothing.

### Owner actions (in order)
- [ ] Set the 5 null `qc.yaml` values (Q2 min_component_area_cm2; Q3 spine box half width,
      depth, min_metal_voxels, streak_voxel_count_hard). Declaration refuses until then.
- [ ] Download `~/data/ct-release-gate/saros_primary.tcia` with NBIA Data Retriever; set
      `datasets.saros.images` in `config/paths.local.yaml`; run
      `.venv/bin/python scripts/convert_saros_dicom.py --scope primary`.
- [ ] Eyeball one SAROS reference overlay on its native CT (from the previous section).
- [ ] `--plan-only`, then run the primary scope (command in README).
- [ ] Comparator scope: run later (`--scope comparator`), CPU, ~3.5–10 h.
- [ ] Review `git add --dry-run .` and make the first commit.

### Open
- [ ] 668 s wall vs ~80 s task time in the memory test (probably one-time venv first load).
- [ ] Comp2Comp CPU memory on native SAROS (largest comparator case 85.5 Mvox native) is
      untested; sanity cases were ≤ 42 Mvox.

---

## SAROS conversion follow-up + QC value proposals (2026-11-29)

No threshold, gate or verdict logic changed. Nothing declared, qc.yaml values still null.

### Done
- [x] case_187 (C4KC-KiTS, non-uniform slice spacing, 41 slices, 4.16–5.0 mm) stays in the
      primary scope as a logged rejection, not replaced. `manifest build` records it in
      `manifest_locked.payload.excluded_after_selection`; `qc` routes it `exclude`
      (flag `rejected_at_conversion`); it is in the all-scans denominator and the R5 excluded
      fraction; the report's QC section names it with its reason. "Not downloaded" still
      refuses to lock. Tests in `tests/test_scope.py`.
- [x] ITK "No Series were found" ×3 = the three NBIA folders holding files but no DICOM
      (download root: metadata.csv; C4KC-KiTS/ and Pancreas-CT/: LICENSE). Indexing now
      prints one summary line instead.
- [x] Primary manifest preview (scratch ledger, not the real one): 128 rows = 89 TotalSeg
      test + 39 SAROS (C4KC-KiTS 19 + case_187 rejected; Pancreas-CT 20); 128/128 SHA-256
      match a fresh hash. Manifest sha256 `ece8ef1b…6349`; the real run should reproduce it.
- [x] Q3 metal thresholds are volumes now: `min_metal_volume_mm3`, `metal_volume_hard_mm3`
      (null). Proposal for all QC values: `docs/QC_VALUES_PROPOSAL.md`.

### Owner actions
- [ ] Decide the five QC values (proposal doc), then write qc.yaml yourself.
- [ ] Decide on the two QC gaps the proposal raises: QC is never re-run on the model's L3
      (qc.yaml says it is); Q3 "hard" is a metal-amount proxy, not a streak measure (PDF
      says streaks overlapping paraspinal muscle).

### Check on the first real case
- [ ] **Timing**: the s0287 memory test took 668 s wall clock for ~80 s of task time
      (15.5 s `total` + 64.5 s `tissue_types`). Compare the first real case's wall time with
      its logged runtime (`~/data/ct-release-gate/totalseg_home/timings.jsonl`) and the
      orchestrator estimate. If the gap repeats per process or per case, find it before the
      full run.

---

## QC decisions (2026-11-29)

No R1–R7 threshold or verdict-logic change.

### Done
- [x] qc.yaml Q2/Q3 values approved by Yasmyna Feraru (5 cm², 40 mm, 120 mm, 100 mm³,
      1000 mm³); rationale `docs/QC_VALUES_PROPOSAL.md`. Report limitation: Q3 thresholds not
      validated on real spinal hardware, plus how many cases Q3 fired on in that run.
- [x] D-A: `ctgate qc --l3-from-run` re-runs QC on TotalSegmentator's L3 vertebral-body range
      from the primary totalseg run, the same window for every model and scope. The window
      source is in the ledger. Provisional result kept; routing for metrics uses the L3 window.
- [x] D-B: report/qc.yaml say "metal volume near the spine"; streak detection is future work;
      deviation from the PDF in the audit doc.
- [x] D-C: limitation + future work (humerus labels).
- [x] Q5: phase "not assessed" in R4 and the confound note (estimator not set up offline).
- [x] Converter strictness vs Q4 documented (docs/DATA.md, case_187).

### Owner decision
- [ ] **Phase estimator downloads?** `totalseg_get_phase` needs `xgboost` (new pinned package)
      and the TotalSegmentator `total --fast` weights (task 297). Both are downloads; not done.

### Future work
- [ ] Q3 streak detection in the paraspinal muscles (PDF §4), instead of the metal-volume proxy.
- [ ] Q2 arms from TotalSegmentator `total` humerus labels on L3 slices (sees arms touching
      the torso).

---

## Contrast phase, L3-window readout, --declare-only (2026-11-30)

No R1–R7 threshold or verdict logic changed. Nothing declared, committed or run.

### Done
- [x] Q5 phase estimator wired (approved by Yasmyna Feraru, 2026-11-29): metadata first, else
      TotalSegmentator `totalseg_get_phase` (`models/totalseg.py::TotalSegPhaseEstimator`,
      offline, scope device mps). Per case: phase, estimator label, its probability, pi time
      (qc.parquet evidence). qc_completed records the estimator identity (task 297 weights
      SHA-256, classifier SHA-256, xgboost version, device) and phase counts. An estimator failure
      gives "unknown" with the reason, never an exclusion. The L3-window QC reuses the
      provisional phase (no second estimator run).
- [x] `xgboost==3.2.0` pinned (totalseg extra). Task 297 weights downloaded by
      `scripts/setup_totalseg.py` (usage stats off), hash `6562cfc68149e0ea8ae3f3cb6dff034e4a21c68f66ab0293a8f206cd2b14cace`; all weight hashes in
      `<totalseg_home>/weights_sha256.json`.
- [x] R4 builds a real contrast_phase subgroup; n < 10 stays INSUFFICIENT_EVIDENCE.
- [x] Report: "phase is a model estimate, not ground truth"; phase x collection cross-table
      (all SAROS scans); per-case phase/probability table; the confound note is checked
      against the estimates (agree / do not agree).
- [x] Readout torso restriction (Q2) from the L3-window QC for every model: `ctgate evaluate`
      recomputes it from the finished masks (no inference) → `readout_l3window.parquet`
      (columns `torso_restriction_window`, `torso_restricted_at_predict`), hash in
      gate_evaluated. Provisional fallback only where TotalSegmentator found no L3, logged.
- [x] `scripts/run_full_evaluation.py --declare-only`; resume with the same --tag; test.
- [x] `ledger/ledger.jsonl` and `manifests/<scope>-<tag>.csv` are not gitignored (test).

### Owner actions / decisions
- [ ] **`brew install libomp`** — xgboost's macOS wheel needs the OpenMP runtime; until then
      `--plan-only` refuses ("Q5 phase estimator: ... does not load").
- [ ] **Confirm `Q5.estimator_phase_map`** (qc.yaml, declared): arterial_early and arterial_late
      → arterial. The estimator never returns "late".
- [ ] **Scans containing brain** get phase "unknown" (totalseg_get_phase would need the
      head-neck model, task 776, not approved). Only TotalSegmentator test cases are affected
      (R4 uses SAROS abdomen scans). Approve task 776 if phase matters there.
- [ ] xgboost 3.2.0 loads the 2024 pickled classifier with a cross-version warning
      (predictions produced). Note in the record.
- [ ] Phase estimator runs in each run's provisional QC (totalseg and degraded runs each
      estimate all 128 cases). Smoke test 2026-11-30 on train cases, mps: s0004 portal_venous
      p 1.0 (8.3 s), s0245 portal_venous p 1.0 (5.6 s), s0326 (neck) refused: brain, task 776
      not installed (5.1 s). ~5-8 s/case => ~15 min per run's provisional QC.

---

## Incident: primary run crashed in QC (2026-11-30)

- [x] Cause: duplicate OpenMP runtimes (torch + xgboost/Homebrew + scikit-learn) in the QC
      process during Q5. Fixed in code only (`models/totalseg.py`, isolated phase workers); no
      config change; declaration of `primary-2026-11-30` stands. See audit, incident 2026-11-30.
- [x] Ledger verifies (seq 0–3); nothing else written; resume starts at `qc`.
- [ ] **Decide:** `ctgate predict` also holds torch's + scikit-learn's libomp in one process
      (no crash so far; xgboost never loaded there). Isolate later or accept.

---

## Incident: 56 TotalSeg predictions failed with EMFILE (2026-11-30), gate soundness fix

### Engineering (done)
- [x] Leak found and measured: 1 Unix-domain socket per in-process TotalSegmentator call
      (total and tissue_types), 2 per case; limit 256. Fix: each task in its own worker
      process (`models/totalseg.py` stage `segment`). Regression: `tests/test_fd_leak.py`.
- [x] predict: ERROR line per failed case + summary; exit 4 if run_completed has failures;
      resource exhaustion stops predict before run_completed (exit 5, resumable).
- [x] run_full_evaluation.py: open-file limit at start (warn < 4096); failures listed at the
      end from the ledger; exit 1 if any prediction failed or a gate saw incomplete evidence.
- [x] Gate: failed predictions are `prediction_failed` cases, counted per dataset x population
      (`infrastructure_failures`); affected requirements INSUFFICIENT_EVIDENCE; any failure ->
      run incomplete -> never RELEASABLE. Tests in test_gate.py / test_cli_gate.py.
- [x] docs: AUDIT (incident 2 + gate finding), DATA.md phase note, AI_USAGE.

### Owner decisions
- [ ] **Commit + push** the 2026-11-30 ledger entries (seq 4-13) before the code changes, then
      the code (two commits; see the session notes).
- [ ] **INCOMPLETE as a fourth verdict?** Implemented as NOT_RELEASABLE + `incomplete_reasons`
      because the architecture defines three verdicts. Decide whether the PDF should get one.
- [ ] **R5 scope:** declared on SAROS only, so it never sees TotalSeg routing or failures.
      Widening it is a thresholds.yaml change (new declaration). Not done.
- [ ] **KiTS phase unresolved:** collection says arterial, estimator says 14/19 portal-venous.
      Optional check needs aorta / portal-vein masks (`total` without roi_subset, or the phase
      worker keeping its organ statistics) — that is new inference, not done.
- [ ] The tag-2026-11-30 run's metrics.parquet has no infrastructure rows; re-gating it with
      the new code would give INSUFFICIENT_EVIDENCE (infrastructure_not_recorded) everywhere.
      It is superseded by 2026-11-30b; leave its ledger entries as they are.
- [ ] Earlier open item (predict holds torch + scikit-learn libomp in one process): now that
      process is the per-task worker, same libraries as before; risk class unchanged.
