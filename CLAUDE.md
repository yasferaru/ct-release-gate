# CLAUDE.md — ct-release-gate

Model-agnostic evaluation harness, input QC, regulatory-style release gate and L3
sarcopenia readout for CT body-composition segmentation.

**Source of truth for design:** `docs/CT_Release_Gate_Architecture.pdf`. Read the
relevant section before changing a stage. If code and the PDF disagree, stop and ask;
do not silently pick one.

This is **research-use software, not a medical device.**

---

## Non-negotiable rules

These override convenience, speed and "just for now". A change that breaks one of them
is a bug even if all tests pass. If a task seems to require breaking one, stop and ask.

### 1. Pre-declaration before evidence
- `config/thresholds.yaml` and `config/qc.yaml` are hashed (SHA-256) and written to the
  ledger as event `thresholds_declared`, and the data manifest is hashed and logged as
  `manifest_locked`, **before any inference** for that run.
- The gate returns **BLOCKED** (not FAIL, not a warning) if any of these is true:
  - `thresholds_declared` for the run comes after its `run_started`;
  - the manifest hash at gate time differs from the `manifest_locked` hash;
  - `ctgate ledger verify` fails (broken hash chain or ordering rule).
- Changing the manifest means a new run ID. Never edit thresholds to fit results.

### 2. No leakage
- TotalSegmentator v2 is only evaluated on cases with `split == "test"` in the
  TotalSegmentator dataset `meta.csv` (89 cases in v2.0.1). Note: that file is
  `;`-delimited with a UTF-8 BOM on the first header (`image_id`).
- A pytest test must fail if any `train` or `val` `image_id` appears in any eval
  manifest. This test is never skipped, xfailed or weakened.
- SAROS has its own unrelated `split` column (`fold-N` / `test`). Do not mix it up
  with TotalSegmentator's split.

### 3. Licence per file
- Every manifest row has: `dataset, case_id, path, source_collection, licence, access,
  split, sha256`. No row is written with any of these empty.
- Manifest building **rejects** any SAROS case whose source TCIA collection licence is
  not CC BY 3.0 or CC BY 4.0. It does not filter later and does not warn and continue.
  Rejections are logged with the reason.
- The SAROS CSV has no licence column. The collection → licence mapping is an explicit,
  committed, reviewed table, never guessed or fetched at runtime.
- Other datasets keep their own licence (TotalSegmentator dataset CC BY 4.0;
  MSD Task10 CC BY-SA 4.0) recorded per row.

### 4. Honest denominators
- Every metric is reported twice: `retained` and `all_scans`.
- No case is ever dropped silently. Every excluded or rejected case appears in the
  report with its reason (QC flag, licence, load failure, missing L3, etc.).
- QC flags route scans (`retain` / `review` / `exclude`). They never remove scans.
- Any subgroup with n < 10 is labelled `insufficient evidence`. It never shows as PASS.

### 5. Model-agnostic
- The harness talks to models only through the `SegmentationAdapter` protocol in
  `src/ctgate/models/base.py`.
- A model library (e.g. `totalsegmentator`, Comp2Comp) is imported **only** in its own
  adapter file (`models/totalseg.py`, `models/comp2comp.py`, …), never in eval, gate,
  readout, QC, ledger or report code.
- `version_info()` returns package version, task, weights SHA-256 and licence.
- Keep a deliberately degraded adapter (`models/degraded.py`) as a negative control.
  It must get a gate FAIL. A gate that has never failed proves nothing.

### 6. Reference is not truth
- In all user-facing text (reports, README, docs, CLI output, log messages, column
  names), SAROS masks are the **reference**, never "ground truth" or "GT".
- Use the same word for TotalSegmentator test-split vertebra labels in output text.

### 7. SMI is null when height is missing
- `SMI = SMA / height²`. If height is missing, SMI is `null`. Never impute, estimate
  or default height.
- Sarcopenia flags exist only when SMI exists. Report continuous values (SMA, SMRA,
  SAT) first, flags second, with the cutoff name (Prado / Martin / Derstine) attached.

### 8. Determinism
- Pin all dependency versions in `pyproject.toml` with exact `==` pins (plus a lock
  file if one is added).
- Every run records Python + package versions, model weight SHA-256, config hashes,
  manifest hash and seeds. Set seeds wherever randomness exists (e.g. bootstrap).
- One command must reproduce a run from its manifest.

### 9. No network, no hard-coded paths
- No network calls in library code (`src/ctgate/`). Downloads are a manual or
  separately scripted step outside the library.
- Data paths come only from `config/paths.yaml`. Local values go in
  `config/paths.local.yaml`, which is gitignored. No absolute paths in code or tests.
- Data lives outside the repo in `~/data/ct-release-gate/`. Never copy scans, masks or
  predictions into the repo. `runs/` is gitignored.

### 10. Research use only
- Never write text claiming clinical validity, diagnostic accuracy, regulatory
  compliance or clearance. Reference IEC 62304 / ISO 14971 / FDA PCCP only as "style",
  "modelled on" or "not a claim of compliance".
- `tissue_types` weights are non-commercial. Say so wherever they are used.
- Do not claim Nucleo's Soma protocol uses SAROS, and do not quote vendor marketing
  figures as benchmarks.

---

## Domain rules from the architecture (keep consistent)

- **Ledger:** append-only JSONL at `ledger/ledger.jsonl`. Each entry has `seq, ts, event,
  actor, model, data_manifest_sha256, thresholds_sha256, payload, prev_hash, hash`,
  with `hash = sha256(canonical_json(entry without "hash"))`. Events:
  `manifest_locked | thresholds_declared | qc_completed | run_started | run_completed |
  gate_evaluated | approval | rejection | release | rollback`. Never rewrite or delete
  entries. Tests include a tamper test.
- **Sign-off:** `release` requires a prior `gate_evaluated` with verdict RELEASABLE
  **and** an `approval` by a named human actor. `rollback` names a previously released
  version and a reason.
- **Verdicts:** `RELEASABLE` (R1, R2, R3, R5, R6 pass; no R4 subgroup FAIL),
  `NOT_RELEASABLE` (any gated requirement fails, report says which and by how much),
  `BLOCKED` (rule 1). R7 is reported, not gated. Per-requirement results are
  PASS / FAIL / INSUFFICIENT_EVIDENCE.
- **Separate evidence for separate claims:** L3 localisation (R6) is validated on the
  TotalSegmentator test split. Muscle/fat accuracy (R1–R3) is validated on SAROS.
  Neither result is used to claim the other. SAROS L3 ranges come from the model's
  own `total` output, and the report must state this circularity.
- **Label harmonisation:** `config/label_map.yaml` maps the classes explicitly.
  Definition mismatches are documented, never silently merged.
- Threshold numbers live **only** in `config/thresholds.yaml`, QC parameters only in
  `config/qc.yaml`, cutoffs only in `config/cutoffs.yaml`. Never hard-code or duplicate
  them in code or in this file.

---

## Engineering conventions

- **Python 3.11.** `src/` layout: package is `src/ctgate/`, CLI entry point `ctgate`.
- **Tooling:** `ruff` (lint + format) and `pytest`. Both must pass before a task is
  called done. Run them; don't assume.
- **Type hints everywhere**, including return types and test helpers.
- **Small pure functions.** Keep I/O (reading NIfTI, writing ledger or reports) at the
  edges. Computation (metrics, QC flags, readout, gate decisions) takes arrays or
  dataclasses and returns values, so it can be unit-tested without data on disk.
- **No notebook-only logic.** Notebooks, if any, only call library functions.
- Tests must not need the real datasets. Use small synthetic volumes and fixtures.
  Tests that do need real data are marked and skipped when `paths.local.yaml` is absent.
- Layout follows section 9 of the architecture PDF (`data/ qc/ models/ readout/ eval/
  gate/ ledger/ report/ cli.py`). Don't invent parallel structures.
- Never commit data, licence keys, `paths.local.yaml`, `runs/` or model weights.

## Local data (this machine)

`~/data/ct-release-gate/` contains:
- `Totalsegmentator_dataset_v201/` (incl. `meta.csv`)
- `SAROS-Collection-NIfTI-files-v2_03-70-2024/`, `Segmentation-Info_09-29-2023.csv`,
  `SAROS_SourceImages_CCby30_9-12-2023.tcia.txt`
- `Task10_Colon/` (optional metric sensitivity analysis, model-free)

Point `config/paths.local.yaml` here. Do not hard-code these names in code.
