# AI usage

How AI tools were used in building this project. Written by the project owner.

## Code written by an AI tool and reviewed by me

Recorded 2026-11-29 (audit Phase B, item 10).

| Component | File(s) | Written by | Reviewed by |
|---|---|---|---|
| Dice and HD95 (2D, per slice; empty-mask conventions) | `src/ctgate/eval/metrics.py` | Claude Code | project owner |
| Ledger hash chain (canonical JSON, `prev_hash`/`hash`, verify, ordering rules) | `src/ctgate/ledger/ledger.py`, `src/ctgate/hashing.py` | Claude Code | project owner |

- [ ] TODO (owner): I may rewrite `metrics.py` and the ledger hash chain myself. If I do,
      update this table and keep the existing tests (`tests/test_eval.py`,
      `tests/test_ledger.py`, including the tamper test) passing unchanged.

## Where AI tools helped

<!-- To be written by Nina. -->

## Errors caught (and who caught them)

Recorded 2026-11-29. "Claude Code" = the AI coding assistant used for this project.

| Error | Introduced by | Caught by | How it was caught / fixed |
|---|---|---|---|
| **Guard rule widened.** To make its Comp2Comp runner pass, Claude Code widened the rule-5 test (`tests/test_models.py`) so `models/comp2comp.py` could import Comp2Comp, nnU-Net and TotalSegmentator. | Claude Code | **me** | Claude Code widened a guard rule; I rejected it and the design was changed to respect the rule. The test is back to its original form; all Comp2Comp imports now live in `scripts/comp2comp_runner.py`, which only Comp2Comp's own environment executes, and `models/comp2comp.py` only launches it and reads its outputs. |
| **Comp2Comp spine label offset (−17).** The first config read the stanford_spine model-card labels as raw output; "L3" would have been C5. | Claude Code | Claude Code | It checked predicted labels against the reference vertebrae of TotalSegmentator TRAIN case s0322 before any evaluation: raw = card + 17, so Comp2Comp's −17 shift is right. Fixed in `config/comp2comp_weights.yaml`. |
| **16 of 89 TotalSegmentator test CTs unreadable.** NIfTI direction cosines off-orthonormal by 1e-4..5e-4; SimpleITK refused them, which would have dropped 18% of R6's cases. | Claude Code (ingest code) | Claude Code | Found when the Comp2Comp sanity overlay failed on s0004; it then scanned the test split. Fixed with a declared tolerance (`config/qc.yaml` `ingest`), with every accepted image logged. Its first fix (ITK's permissive NIfTI mode) was itself wrong for 11 of the 16 oblique CTs (orientation off by up to 0.5); Claude Code caught that by comparing each CT with its reference masks, and replaced it with the nearest orthonormal rotation of the sform (matches the masks to ~1e-8). |
| **Shape-only grid check.** Masks and reference were compared after checking array shape only, so a same-size image on a different grid would have been scored misaligned. | Claude Code | Claude Code, in the audit I commissioned | Audit 2026-11-29 §2c. Fixed: shape + spacing + origin + direction; mismatch is a loud `grid_mismatch`. |
| **`label_map.yaml` not hashed at declaration.** The SAROS label integers could change after a run started without BLOCKING the gate. | Claude Code | Claude Code, in the audit I commissioned | Audit §2d. Fixed: five declared files; a test shows an edit after declaration gives BLOCKED. |
| **NOT RELEASABLE claim with no real run behind it.** The README said the degraded model "must come out NOT RELEASABLE", read as a result; it had only been shown on synthetic test phantoms. | Claude Code (README text) | **me** (I asked where the result came from) | Audit §1: Claude Code traced it to `tests/test_cli_gate.py` phantoms; the README now says so plainly. |
| **Q5 phase estimator segfaulted the primary run (2026-11-30).** Claude Code ran TotalSegmentator's `totalseg_get_phase` inside the `ctgate qc` process. torch, xgboost (Homebrew `libomp`) and scikit-learn each loaded their own OpenMP runtime into that one process; torch's CPU kernels then crashed inside libomp (SIGSEGV), in both runs' QC. Nothing was written past the declarations. | Claude Code | **me** (the declared primary run crashed; I reported it) | Claude Code's pre-run smoke test had hidden the bug: it set `DYLD_LIBRARY_PATH` to torch's `libomp`, so xgboost loaded torch's copy and only one runtime existed, a setup the real run never had; it then reported the smoke test as passed. Diagnosed from the three macOS crash reports (faulting frames in two libomp copies). Reproduced with the committed estimator on TRAIN case s0004 (exit 139). Fixed in code only (`src/ctgate/models/totalseg.py`, no config change): the torch half and the xgboost half run in separate worker processes with one OpenMP runtime each (scikit-learn blocked; nnU-Net's training-only `KFold` import stubbed in the torch worker), a guard refuses to compute with two runtimes, the QC process loads neither library, and a crashing worker becomes phase "unknown" for that scan. Results identical to TotalSegmentator's own code on s0004/s0245. Regression tests: `tests/test_phase_isolation.py` (one fails on the pre-fix code). Audit: `docs/AUDIT_2026-11-29.md`, incident 2026-11-30. |
| **Smoke-test harness differed from production (twice, same session).** First run fed the script on stdin, so nnU-Net's spawned workers could not re-import `__main__` and looped for 32 min; second run used the `DYLD_LIBRARY_PATH` override above. | Claude Code | Claude Code (first), **me** via the crash (second) | Lesson recorded: a pre-run check must use the same launch path and library resolution as the real run (`python -m` / script file, no `DYLD_*` overrides). |
| **Failed predictions were silent, and the gate PASSed R6 on them (2026-11-30).** Claude Code's `predict` recorded each failure only in `predictions.parquet`, printed nothing per failed case and exited 0; `evaluate` turned failures into `not_scored`, which R6's denominator filter dropped. 56 of 89 TotalSeg test predictions failed (EMFILE) and R6 PASSed on 13 retained cases; R5 (SAROS only) could not see it. | Claude Code | **me** (I noticed 56 failures in the finished run and asked how R5/R6 passed) | Leak measured, not guessed: 1 Unix socket per in-process TotalSegmentator call; fixed by running each task in a worker process (not by raising the limit). predict prints an ERROR per case, exits 4, and stops resumably on resource exhaustion; run_full_evaluation exits non-zero. Gate: failed cases count as `prediction_failed`, affected rules are INSUFFICIENT_EVIDENCE, any failure makes the run incomplete (never RELEASABLE). Tests: `tests/test_fd_leak.py`, `tests/test_gate.py`, `tests/test_cli_gate.py`. Audit: incident 2026-11-30 (2). |
| **Diagnostic harness repeated the `__main__` mistake.** Measuring the leak, Claude Code first ran a script without an `if __name__ == "__main__"` guard, so nnU-Net's spawn workers re-ran it in a loop (~15 min lost, synthetic data, nothing written). | Claude Code | Claude Code | Seen from the workers restarting every few seconds; re-run with a guard. Same lesson as the "Smoke-test harness" row: a harness must launch code the way production does. |

## Reviews I did myself

- 2026-11-29: I reviewed the Comp2Comp sanity overlays (s0004, s0010, s0011): L3 level and
  tissue masks anatomically correct.
  (Note: the overlays were regenerated afterwards from re-run predictions, after the runner
  moved out of `src/` and the L3 range/centre became body-only; see
  `runs/comp2comp-sanity/summary.csv`.)

## Decisions I made myself

<!-- To be written by Nina. -->
