# ct-release-gate — evaluate a CT segmentation model, gate its release, track every sign-off

A model-agnostic harness that **evaluates a body-composition segmentation model on data it
never trained on**, routes every scan through input QC, produces an **L3 sarcopenia
readout**, and decides **RELEASABLE / NOT RELEASABLE / BLOCKED** against requirements that
were declared and hashed *before* the model ran. Every decision lands in a tamper-evident
sign-off ledger.

> **Research use only. Not a medical device.** No claim of clinical validity is made.
> See [docs/CLINICAL_USE_GAP.md](docs/CLINICAL_USE_GAP.md) for what would have to change.

## What it does, in five lines

1. Runs a segmentation model (TotalSegmentator v2 by default) behind one small adapter interface.
2. Checks every input scan first (truncated field of view, arms, metal, missing slices, contrast phase) and routes it to **retain**, **review** or **exclude**; nothing is dropped silently.
3. Measures skeletal muscle area, muscle density and subcutaneous fat area at the L3 vertebra (fat is measured and compared, not validated or gated); SMI and sarcopenia flags only where height exists.
4. Scores the model against a **reference** it did not train on (SAROS for muscle, TotalSegmentator's own test split for L3 level), for retained scans and for all scans, with 95% CIs and subgroups.
5. Applies seven pre-declared requirements (R1–R7) and writes each step — thresholds, data, run, verdict, approval, release, rollback — to a hash-chained ledger.

## Install

Needs Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository URL> ct-release-gate
cd ct-release-gate
make install                  # .venv + editable install of ctgate, then checks `import ctgate`
source .venv/bin/activate     # puts `ctgate` on your PATH for the commands below
make test                     # synthetic tests; no data or model needed
```

`make install` runs `uv venv --python 3.11 .venv` and `uv pip install -e ".[dev,totalseg]"`,
then `make check-install`, which tells you whether `import ctgate` works from a fresh shell.

**Don't keep the repo in an iCloud-synced folder** (e.g. a Mac Desktop or Documents synced
to iCloud). iCloud marks everything inside `.venv` as hidden, Python 3.11 skips hidden `.pth`
files, and the editable install becomes invisible (`ModuleNotFoundError: No module named
'ctgate'`). `make check-install` detects this. If you moved the clone, recreate the venv
(`rm -rf .venv && make install`): its scripts hold absolute paths. The scripts in `scripts/`
put this checkout's `src/` on their own path, so they work either way;
`tests/test_scripts.py` checks that every script imports from a fresh shell.

## Get the data

Data lives **outside** the repository. [docs/DATA.md](docs/DATA.md) lists every dataset,
its licence, how to download it, and which subset is used and why. Then point the tool at it:

```bash
cp config/paths.local.yaml.example config/paths.local.yaml   # edit data_root if needed
```

`make demo` needs only the TotalSegmentator dataset. SAROS (muscle reference, R1–R5) also
needs its CT images and hand-verified collection licences; until then SAROS requirements
come out INSUFFICIENT EVIDENCE and the verdict cannot be RELEASABLE.

## One-time setup (done by the person responsible for the evaluation)

1. **Model licence and weights.** The muscle/fat model (`tissue_types`) needs a free academic
   licence key from the TotalSegmentator README.
   ```bash
   export TOTALSEG_LICENSE=<your key>          # never written to a file by this tool
   .venv/bin/python scripts/setup_totalseg.py  # the ONLY step that goes online
   ```
   This downloads the weights and switches off TotalSegmentator's usage statistics; after it,
   every run is offline.
2. **Optional second model: Comp2Comp.** It needs its own Python 3.9 environment in
   `~/data/ct-release-gate/envs/comp2comp` (see [docs/DATA.md](docs/DATA.md)); then
   `.venv/bin/python scripts/setup_comp2comp.py` downloads its pinned,
   Apache-2.0 weights once. Run it with `ctgate predict --model comp2comp`.
3. **Declare the requirements.** Review `config/thresholds.yaml` (R1–R7) and `config/qc.yaml`.
   Any value still `null` must be chosen by a named person; the tool refuses to declare
   until none are left.

## Run it end to end

```bash
make demo          # 5 TotalSegmentator test-split scans, unscoped, separate demo ledger:
                   # manifest -> declare -> qc -> predict -> evaluate -> gate -> report
```

### Declaration scopes (the real evaluation)

A **declaration scope** (`config/scopes/<name>.yaml`) fixes, before any model output exists,
which models are evaluated together, on which device, and on exactly which cases (explicit
lists + the seed that selected them). The scope file is hashed into `thresholds_declared`
with the other declared files: editing it afterwards makes every run of that scope
**BLOCKED**. `ctgate manifest build --scope` re-derives the lists and refuses if they were
edited. The ledger, the gate output and the report name the scope of every result; scopes
are separate evidence and are never pooled.

| Scope | Models | Cases | Device |
|---|---|---|---|
| `primary` | TotalSegmentator v2, then the degraded control (reuses TotalSegmentator's masks, no inference of its own) | 40 SAROS (20 Pancreas-CT + 20 C4KC-KiTS, seed 20261129) + all 89 TotalSegmentator test-split cases | MPS (`runs/timing/device_test.md`) |
| `comparator` | Comp2Comp | 20 of the primary SAROS cases (10 per collection, seed 20261130); no TotalSegmentator cases (its spine model trained on them, so R6 would not be valid evidence) | CPU |

Run a whole scope (resumable: re-run the same command after any interruption):

```bash
caffeinate -i .venv/bin/python -u scripts/run_full_evaluation.py --scope primary \
    --tag 2026-11-30 --actor "Your Name" 2>&1 | tee -a runs/primary-2026-11-30.log
```

Failures are loud. The script prints the open-file limit at start and warns below 4096 (macOS
shells default to 256; `ulimit -n 4096 &&` in front of the command is a backstop, the
2026-11-30 descriptor leak itself is fixed in code). `ctgate predict` prints an `ERROR` line per
failed case and exits 4 if any prediction failed (run_completed is still logged); if the
machine runs out of a resource (too many open files, disk, memory) it stops before
run_completed with exit 5, and the same command resumes. A run with any failed prediction is
never RELEASABLE: the affected requirements are INSUFFICIENT_EVIDENCE and the gate lists the
run as incomplete. The script ends with every such problem and exits 1.

Add `--plan-only` first: it checks everything that would stop the run and prints a runtime
estimate, and writes nothing. `--declare-only` locks the manifest and writes the declarations
to the ledger for every run of the scope, then stops before QC and inference: commit
`ledger/ledger.jsonl` and the locked `manifests/<scope>-<tag>.csv` at that point, then run the
same command without `--declare-only` (same `--tag`) to resume. Run ids are
`<scope>-<tag>-<model>`. Input QC runs twice: on a
provisional window, then on the TotalSegmentator L3 window from the primary totalseg run
(`ctgate qc --run RUN --l3-from-run TOTALSEG_RUN`). That second result routes every model,
so all models are scored on the same retained set, and `ctgate evaluate` recomputes every
model's readout torso restriction (Q2) from it (from the finished masks, no new inference).
Contrast phase (Q5) comes from metadata, else from TotalSegmentator's `totalseg_get_phase`
(a model estimate, not a reference; needs `xgboost` and the `total --fast` weights from
`scripts/setup_totalseg.py`, and on macOS `brew install libomp`). The comparator scope runs later with
`--scope comparator --l3-window-run <primary totalseg run>`.

Or step by step for your own run id:

```bash
ctgate manifest build --scope primary --run RUN
ctgate gate declare   --scope primary --run-id RUN --actor "Your Name"
ctgate qc             --run RUN
ctgate predict        --run RUN --model totalseg
ctgate qc             --run RUN --l3-from-run RUN    # QC on TotalSegmentator's L3 window
ctgate evaluate       --run RUN
ctgate gate check     --run RUN
ctgate report         --run RUN       # -> runs/RUN/report.html
# degraded control in the same scope: its own run id, reusing RUN's finished masks
ctgate qc             --run RUN2 && ctgate qc --run RUN2 --l3-from-run RUN
ctgate predict        --run RUN2 --model degraded --reuse-predictions-from RUN
```

`ctgate sensitivity msd-colon` is a separate, model-free **metric sensitivity analysis**
(Dice vs lesion size on MSD Colon); it is not part of the gate and writes no ledger events.

If `ctgate` or a script says `No module named 'ctgate'`, run `make check-install`.

## How to read the report

Open `runs/<RUN>/report.html` in any browser (it is one self-contained file).

- **Verdict** at the top. RELEASABLE means every gated requirement passed; it is *not* a release.
- **Gate table** — each requirement with the dataset it was evaluated on, its measured
  value, 95% CI, threshold and margin (margin ≥ 0 passes; a negative margin is how far it
  missed). A value marked "not valid evidence" (e.g. Comp2Comp's R6: its spine model was
  trained on TotalSegmentator data) is shown but never counts toward the verdict.
- **Traceability matrix** — requirement → test function → data → value → threshold →
  result → ledger entry. This is the table a reviewer reads first.
- **Retained vs all scans** — the same metrics with and without QC-flagged scans. A big gap
  means QC is doing a lot of the work.
- **QC gallery** — every scan routed to review or exclude, with its reason.
- **L3 readout** — muscle area (cm²), muscle density (HU) and fat area per scan, and for
  SAROS cases the model and reference SMA on the annotated slices R3 compares (SAROS has no
  reference at the L3 centre slice). SMI and
  sarcopenia flags appear only where height is known; they depend on which published cutoff
  is used, which the cutoff panel makes visible.
- **Limitations** — read these before quoting any number.

## What a FAIL means

- **FAIL** — the requirement was measured and missed its pre-declared threshold. The report
  says by how much. Thresholds are never changed after a run to turn a FAIL into a PASS:
  declare new thresholds for a *new* run, with a reason.
- **INSUFFICIENT EVIDENCE** — not enough cases to judge (for subgroups: fewer than 10). It
  never counts as a pass.
- **NOT RELEASABLE** — at least one gated requirement did not pass.
- **BLOCKED** — the evidence cannot be trusted: thresholds were declared after the run
  started, the data manifest changed, or the ledger was edited. Nothing about model quality
  can be concluded; start a new, properly declared run.

The repository includes a deliberately degraded model (`--model degraded`, every mask eroded
by 2 voxels). It must come out NOT RELEASABLE; a gate that has never failed proves nothing.
It does: on real data (run 2026-11-30b, below) it fails R1, R2, R3 and R6. It also fails
R1 and R3 on the synthetic test phantoms (`pytest`, `tests/test_cli_gate.py`).

## Results (run 2026-11-30b)

TotalSegmentator v2 (2.18.0): 40 SAROS cases (R1–R5), 89 TotalSegmentator test scans (R6).
Thresholds declared before inference.

**Verdict: NOT RELEASABLE** (degraded control too).

| | Measured (retained) | Threshold | |
|---|---|---|---|
| R1 L3 muscle Dice, median | 0.855 | ≥ 0.90 | FAIL |
| R2 HD95, median | 7.3 mm | ≤ 5 mm | FAIL |
| R3 SMA bias | −14.9 % | within ±5 % | FAIL |
| R4 subgroups | 5 sufficient, 5 insufficient | | PASS |
| R5 SAROS excluded | 12.5 % | ≤ 20 % | PASS |
| R6 L3 within one level | 0.970 (CI 0.909–1.0) | ≥ 0.95 | PASS |
| R7 flag stability | not computed: no heights, SMI null | not gated | REPORTED |

Limitations ([post-hoc analysis](docs/ANALYSIS_2026-11-30b.md)):

- SMA underestimate is systematic (35/36 cases below −5 %). About 3 pp is reference
  muscle the model labels as fat (1 pp torso_fat, 2 pp subcutaneous_fat). Most (about
  13 pp) is SAROS-muscle tissue at −29..150 HU the model leaves unlabelled; definition
  difference or model error is unresolved.
- R6 passes on its point estimate, not its CI lower bound. All 7 misses have L3 only
  partly in the scan, which QC does not check.
- R5 covers SAROS only; 48 % of TotalSegmentator test scans were excluded.
- SAROS L3 slices come from the model's own L3 output (circular). SAROS is a reference,
  not ground truth.

Research use only.

## Approve, release, roll back

Only a named person can sign off, and the ledger enforces the order:

```bash
ctgate approve  --run RUN --by "Dr A. Reviewer" --note "Reviewed report and QC gallery"
ctgate reject   --run RUN --by "Dr A. Reviewer" --note "Subgroup gap too large"
ctgate release  --run RUN --by "Dr A. Reviewer"     # needs RELEASABLE + approval since
ctgate rollback --to RUN_OR_NAME@VERSION --reason "Drift on new scanner" --by "Dr A. Reviewer"
ctgate ledger verify                                # recomputes the whole hash chain
```

## Where things are

| Path | What |
|---|---|
| `config/` | thresholds (R1–R7), QC, readout, cutoffs, label map (all five hashed at declaration), model and weight pins, data paths |
| `config/scopes/` | declaration scopes: models, device and fixed case lists (hashed at declaration) |
| `manifests/` | one row per scan: licence, split, SHA-256 |
| `ledger/ledger.jsonl` | the append-only sign-off ledger |
| `runs/<RUN>/` | predictions, metrics, report (not committed) |
| `docs/` | [DATA](docs/DATA.md), [CLINICAL_USE_GAP](docs/CLINICAL_USE_GAP.md), [AI_USAGE](docs/AI_USAGE.md), architecture PDF |

## Licence

Code: [Apache-2.0](LICENSE), © 2026 Yasmyna Feraru. This covers this repository's code only.
Datasets and model weights keep their own licences (TotalSegmentator `tissue_types`:
non-commercial only); see [docs/DATA.md](docs/DATA.md#third-party-licences-and-notices).
Nothing third-party is redistributed here.
