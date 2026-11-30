# Analysis of run 2026-11-30b (descriptive, post hoc)

**Run:** `primary-2026-11-30b`, TotalSegmentator v2 (2.18.0), gate entry ledger seq 22
(degraded control: seq 27). **Verdict: NOT_RELEASABLE** (R1, R2, R3 FAIL; R4, R5, R6 PASS;
R7 reported). The degraded control is also NOT_RELEASABLE (R1, R2, R3, R6 FAIL).

**What this document is:** a description of the finished run, written after the verdict.
It changes nothing: no config, no gate logic and no ledger entry were touched, and no model
was rerun. Nothing here feeds the gate, and nothing here can turn a FAIL into a PASS. The
"proposed rules" below are inputs for the **next** declaration, not reinterpretations of this
one.

**How it was made:** `scripts/analysis_2026_11_30b.py` reads the run outputs
(`runs/primary-2026-11-30b-totalseg/`), the run manifest, the saved model masks, and the
SAROS and TotalSegmentator reference labels. Per-case tables are written to
`runs/analysis-2026-11-30b/` (gitignored, regenerable). As a reproduction check the script
recomputes model and reference SMA for all 36 SAROS cases with the evaluation code's own
functions. The maximum difference from `metrics_cases.parquet` is 0.00 cm².

SAROS masks and TotalSegmentator test-split vertebra labels are the **reference**, not
ground truth. Research use only: nothing here is a claim of clinical validity.

---

## 1. R3: is the −15 % SMA bias systematic?

**Yes. It is a consistent shift across almost every case, not the effect of a few outliers.**

Case counts: 40 SAROS cases in scope → 1 rejected at conversion → 39 predicted → **36 with
an SMA value**. Three cases (case_186, case_208, case_244) have no annotated SAROS slice
inside the model's L3, so no SMA comparison is possible for them; they are listed in the
report and are not dropped. R3 is gated on the 29 retained cases.

| | all scans (n=36) | retained (n=29, gated) |
|---|---|---|
| Mean (= Bland–Altman bias) | −15.3 % | −14.9 % |
| Median | −15.5 % | −15.2 % |
| IQR | −18.1 to −13.5 % | −16.7 to −13.5 % |
| Range | −21.6 to −2.5 % | −21.6 to −2.5 % |
| SD | 4.0 pp | 4.0 pp |
| Cases below −10 % | 33 / 36 | 26 / 29 |
| Cases within ±5 pp of the median | 28 / 36 | 23 / 29 |
| Mean without the 5 largest errors | −14.3 % | −13.8 % |
| 10 % trimmed mean | −15.5 % | −15.2 % |

All but one case (35/36) underestimate by more than 5 %. Removing the five largest errors
moves the mean by only about 1 pp. The single smallest error (case_267, −2.5 %) is the
exception, not the rule.

**Five largest absolute errors**

| all scans | | | retained | | |
|---|---|---|---|---|---|
| case_207 | Pancreas-CT | −21.6 % | case_207 | Pancreas-CT | −21.6 % |
| case_263 | KiTS | −21.4 % | case_263 | KiTS | −21.4 % |
| case_111 | Pancreas-CT | −21.3 % | case_111 | Pancreas-CT | −21.3 % |
| case_066 (review) | KiTS | −20.7 % | case_169 | Pancreas-CT | −18.5 % |
| case_160 (review) | KiTS | −19.6 % | case_224 | KiTS | −18.2 % |

**By collection**

| | n (all / retained) | median, all scans | IQR, all scans | median, retained |
|---|---|---|---|---|
| Pancreas-CT | 18 / 18 | −14.3 % | −16.0 to −12.2 % | −14.3 % |
| C4KC-KiTS | 18 / 11 | −16.7 % | −18.5 to −15.5 % | −16.0 % |

KiTS runs about 2 pp more negative than Pancreas-CT. Both collections sit far outside the
±5 % bias limit, so the FAIL does not depend on collection. The KiTS/Pancreas-CT difference
is confounded with slice thickness (every Pancreas-CT case here is 1 mm; KiTS is 1–5 mm),
and n = 18 per group, so it is not interpreted further.

QC exclusion barely flatters R3. The retained bias (−14.9 %) and the all-scans bias
(−15.3 %) differ by 0.3 pp.

![Per-case SMA error by collection](figures/a30b_r3_sma_error_by_collection.png)

---

## 2. Label-definition check (SAROS "muscle" vs TotalSegmentator `tissue_types`)

**Question:** inside SAROS's muscle label on the annotated L3 slices, what does
TotalSegmentator call those voxels? And how much of the SMA bias does that explain?

Two views, both on the 36 SAROS cases with an SMA value, on the SAROS label grid, using the
same resampling and the same annotated L3 slices as the evaluation.

**(a) Raw labels.** This is what the Dice in R1 sees: SAROS muscle voxels, no HU window.
Mean per case, all scans (retained cases within 1 pp of these):

| TotalSegmentator label | share of SAROS muscle voxels |
|---|---|
| skeletal_muscle | 75.4 % |
| subcutaneous_fat | 9.1 % |
| torso_fat | 3.2 % |
| none of the three `tissue_types` classes | 12.4 % |

**(b) SMA-counted voxels.** This is what R3 sees: the −29..150 HU window applied to both
masks, as the evaluation does. The window already removes most intermuscular fat from the
reference, as `config/label_map.yaml` anticipated. Below, the model-minus-reference SMA
difference is split into its parts, as a % of reference SMA (mean over 36 cases):

| Component | all scans | retained |
|---|---|---|
| Missed: reference muscle the model labels **torso_fat** | −1.0 | −1.0 |
| Missed: reference muscle the model labels **subcutaneous_fat** | −2.1 | −2.0 |
| Missed: reference muscle the model gives **no tissue label** | −13.4 | −13.2 |
| Added: model muscle outside the reference muscle | +1.2 | +1.2 |
| **Net (= SMA error)** | **−15.3** | **−14.9** |

![Decomposition of the SMA difference](figures/a30b_sma_difference_decomposition.png)

**Where the missed voxels are and what they look like** (all scans, % of reference SMA):

- **Location.** 5.7 pp lie in a 2-voxel (about 1.4–1.8 mm) rim along the edge of the
  reference muscle, consistent with fascia and boundary placement. 10.7 pp are interior,
  away from that rim. Of the unlabelled part, 5.3 pp lie within 50 mm of the model's L3
  vertebra and 8.1 pp farther out.
- **Density** (all missed voxels, every model label). 7.3 pp have 30–150 HU, 4.8 pp
  0–30 HU, and 4.3 pp −29 to 0 HU (fat-adjacent partial volume). Of the 9.5 pp that are both
  unlabelled and interior, 5.7 pp have 30–150 HU and 3.9 pp have −29 to 30 HU.
- **Visual review of three cases** (case_207, case_053, case_263; scratch images, not
  committed). The largest unlabelled regions are bilateral blocks in the posterior abdominal
  wall lateral to psoas (where quadratus lumborum lies), thin bands along the inner, posterior
  part of the lateral abdominal wall, and a rim around psoas.

**How much of the bias the "fat" mismatch explains: about 3 pp of 15.** Reference muscle
that the model labels as fat accounts for about 3.1 pp: 1.0 pp torso_fat (the intermuscular
/ torso fat hypothesis) and 2.1 pp subcutaneous_fat. Both are upper-bound counterfactuals:
if every SMA-counted reference-muscle voxel that the model labels torso_fat were counted as
muscle, the mean error would move from −15.3 % to −14.3 % (retained: −14.9 → −14.0 %).
Adding back every missed voxel in the 2-voxel edge rim instead would move it to −9.6 %
(retained −9.2 %). That would still FAIL the ±5 % limit. The largest single part is
**interior tissue inside SAROS's muscle label that the model's `tissue_types` output leaves
unlabelled: 9.5 pp, all within the −29..150 HU SMA window.** Of that, 5.7 pp is at 30–150 HU
and 3.9 pp at −29 to 30 HU. Per case, the error correlates
moderately with the torso_fat share (r = −0.43) and not with the edge share (r = −0.09).

SAT agrees well in the same cases (bias +1.1 %, R3-style limits −4.6 to +6.9 %, reported and
not gated). This argues against a gross alignment problem between model masks and reference.

**R1 Dice, same lens** (median per-slice L3 Dice, retained, 41 slices; gate value 0.855):

| Variant | median Dice |
|---|---|
| As gated (raw masks) | 0.855 |
| Both masks restricted to −29..150 HU | 0.903 |
| Oracle: reference-muscle voxels the model calls torso_fat counted as muscle | 0.877 |

Low-HU voxels in the SAROS label (intermuscular fat and fascia, both documented in
`label_map.yaml`) account for much of the gap between 0.855 and the 0.90 threshold. **These
variants are not the declared R1 metric.** The 0.903 figure is not a pass and must not be
quoted as one. Whether R1 should use HU-windowed masks is a decision for a future
declaration, made before seeing data, and this analysis has now seen the data.

**What this can and can't show**

- It **can** show where, by location and HU, the model and the reference disagree, and that
  the hypothesised "intermuscular / torso fat" relabelling is a small part of the SMA bias.
- It **cannot** say which mask is right. The reference is not truth, and neither mask is
  ground truth for the disputed voxels.
- It **cannot** separate "definition difference" from "model error" for the 13 pp of
  unlabelled tissue (−29..150 HU). It could be a class-scope difference (which muscles
  `tissue_types` `skeletal_muscle` covers at L3) or a segmentation miss. Naming the muscles
  would need TotalSegmentator's `total` muscle classes, which this run did not save; getting
  them would mean new inference, which is out of scope here. The quadratus lumborum
  observation comes from three cases viewed by eye and is a hypothesis.
- The counterfactuals are **oracle upper bounds**: they use the reference to pick which
  voxels to add back.
- Rim width (2 voxels) and the paravertebral distance (50 mm) were chosen by the analyst.
  They were not pre-declared.

![Per-case error vs torso_fat relabelling](figures/a30b_error_vs_torso_fat.png)

---

## 3. R6: the 26 TotalSeg test scans in "all scans" but not "retained"

R6 denominators: 59 of the 89 test scans have a reference L3 the model could be scored
against (status `ok` or `l3_missing`). 30 have no reference L3 at all (L3 not in the scan)
and are outside R6's denominator. Of the 59, 33 are retained and **26 are not: 19 `exclude`
and 7 `review`**. Routing uses QC on the model's L3 window where the model found an L3, and
on the provisional (middle-of-body) window otherwise.

**Q1 checks in-plane truncation** (body touching the image edge on the L3 slices). It does
not check cranio-caudal coverage. "Was L3 in the field of view" is answered here from the
reference `vertebrae_L3` label: its z-extent against the scan's z-extent, and its size
against the 52 cases the model localised. Those 52 have ≥ 27 slices and a median of 36.

| Case | Route | Rule | QC window | Q1 value | R6 result | Reference L3 z-coverage |
|---|---|---|---|---|---|---|
| s0013 | exclude | hard Q1 | model L3 | 0.35 | L3 exact | complete |
| s0291 | exclude | hard Q1 | model L3 | 0.06 | L3 exact | complete |
| s0308 | exclude | hard Q1 | model L3 | 0.11 | L3 exact | complete |
| s0311 | exclude | hard Q1 | model L3 | 0.07 | L3 exact | complete |
| s0450 | exclude | hard Q1 | model L3 | 0.28 | L3 exact | complete |
| s0505 | exclude | hard Q1 | model L3 | 0.07 | L3 exact | complete |
| s0543 | exclude | hard Q1 | model L3 | 0.10 | L3 exact | complete |
| s0561 | exclude | hard Q1 | model L3 | 0.05 | L3 exact | complete |
| s0994 | exclude | hard Q1 | model L3 | 0.48 | L3 exact | complete |
| s1174 | exclude | hard Q1 | model L3 | 0.08 | L3 exact | complete |
| s1276 | exclude | hard Q1 | model L3 | 0.39 | L3 exact | complete |
| s1418 | exclude | hard Q1 | model L3 | 0.35 | L3 exact | complete |
| s1422 | exclude | hard Q1 | model L3 | 0.18 | L3 exact | complete |
| s1423 | exclude | hard Q1 | model L3 | 0.07 | L2 (−1, within) | complete |
| s1424 | exclude | hard Q1 + soft Q2 | model L3 | 0.06 | L3 exact | complete |
| **s0735** | exclude | hard Q1 | provisional | 0.22 | **no L3 predicted** | **partial**: 14 slices, L4 not in scan |
| **s0907** | exclude | hard Q1 | provisional | 0.13 | **no L3 predicted** | **partial**: 12 slices, cut by scan edge (pelvis CT) |
| **s0951** | exclude | hard Q1 | provisional | 0.27 | **no L3 predicted** | **essentially absent**: 9 voxels on the edge slice (pelvis CT) |
| **s1357** | exclude | hard Q1 | provisional | 0.19 | **no L3 predicted** | **partial**: 22 slices, cut by scan edge (hip CT) |
| s0235 | review | soft Q1 | model L3 | 0.04 | L3 exact | complete |
| s1212 | review | soft Q1 | model L3 | 0.02 | L2 (−1, within) | complete |
| s1248 | review | soft Q1 | model L3 | 0.04 | L2 (−1, within) | complete |
| s1377 | review | soft Q2 | model L3 | 0.00 | L3 exact | complete |
| s1413 | review | soft Q1 + soft Q2 | model L3 | 0.02 | L3 exact | complete |
| **s1057** | review | soft Q1 | provisional | 0.05 | **no L3 predicted** | **essentially absent**: 8 voxels, 1 slice from the edge (pelvis CT) |
| **s1420** | review | soft Q1 | provisional | 0.01 | **no L3 predicted** | **partial**: 23 slices, cut by scan edge |

For comparison, the single R6 error among **retained** scans is the same kind of case:
**s1176**, no L3 predicted, reference L3 26 slices and cut by the scan edge. It was retained
because Q1 on the provisional window found nothing.

**The 7 R6 errors among all scans.** Every one is "model output no L3", and 6 of them are in
non-retained scans (4 exclude, 2 review). No scan with a model L3 was more than one level
off: 46 exact, 6 off by one, all within the rule. In all 7 error cases, **including the
retained one, the reference L3 is incomplete in z**: 6 touch or abut the scan's z-edge, and
the seventh (s0735) has 14 slices with L4 outside the scan. Every scan with a complete
reference L3 was localised within one level (52/52).

**Why they were excluded.** All 19 TotalSeg exclusions among the 59, and every TotalSeg
exclusion overall, are hard Q1 (in-plane truncation). For the 4 excluded error cases, Q1 was
measured on the **provisional** window, because there was no model L3 to measure on. In
pelvis and hip scans that window is not at L3, so the recorded reason ("truncated FOV at
L3") is not the actual reason L3 can't be assessed (L3 is not fully in the scan).

**Plainly:** QC is **not** hiding localisation mistakes. The model never put L3 at the
wrong level by more than one when L3 was in the scan. But QC is not removing these scans
for the right reason either:

- The 15 excluded scans with a model L3 were all localised correctly (14 exact, 1 within
  one). They were removed for lateral truncation, which matters for SMA but not for finding
  L3. R6's retained population is therefore smaller than it needs to be.
- The 6 non-retained error cases are scans where L3 is partly or entirely outside the
  scan. Most cannot legitimately be assessed. They were caught incidentally, by an in-plane
  rule on a guessed window.
- The same failure type slipped into the retained set (s1176), so QC does not reliably catch
  it.
- Two cases (s1420, 23 slices; s1176, 26 slices) still contain most of L3 and the model
  output nothing. That is a real model failure mode at the edge of coverage, not only an
  unassessable scan.

---

## 4. R5 scope

**Confirmed: R5 counts SAROS only.** `excluded_fraction` is computed over
`dataset == "saros"` (`src/ctgate/eval/runner.py:538`), and `check_r5_qc_routing` reads only
that SAROS row (`src/ctgate/gate/requirements.py:338`). It counts `exclude`, not `review`.
Result: 5 of 40 = 12.5 % ≤ 20 %, PASS.

**Limitation: the TotalSeg test population is excluded far more often, and R5 does not see
it.**

| TotalSeg test split (n = 89) | n | % |
|---|---|---|
| exclude | 43 | 48.3 % |
| review | 10 | 11.2 % |
| retain | 36 | 40.4 % |
| Among the 59 R6-evaluable scans: exclude | 19 | 32.2 % |

All 43 TotalSeg exclusions are hard Q1, 4 of them also with a Q3 metal flag. 24 of the 43
have no reference L3 at all. If R5's 20 % limit applied to TotalSeg it would not be met.
That limit was declared for SAROS, so this is reported as a limitation and the rule is
unchanged. The TotalSeg test split mixes many scan types (neck-to-pelvis, pelvis-only, hip),
so a high exclusion rate partly reflects that mix.

---

## 5. R6 margin

R6 passes on its point estimate: **0.970 within one level** (32/33 retained), against a
threshold of 0.95, a margin of +0.020. Its 95 % bootstrap CI is **0.909 to 1.000**. The
lower bound is below 0.95. The declared decision statistic is the point estimate
(`thresholds.yaml`, `decision.statistic: point_estimate`), so the PASS stands as declared.
With n = 33, one more miss (31/33 = 0.939) would have failed. All scans: 0.881 (52/59),
CI 0.797 to 0.966.

- **Limitation:** the R6 PASS is not robust at this sample size.
- **Proposed rule for the next declaration:** gate R6, and the other proportion and median
  requirements, on the **lower bound of the 95 % CI** (`decision.statistic: ci_bound`,
  already listed as the alternative in `to-do.md`). Declare it before the next run. At
  n = 33, a single miss already puts the lower bound at 0.909, so under this rule R6 could
  pass only with zero misses. A CI-bound rule needs more evaluable test cases or an
  explicitly re-argued threshold, decided before the data are seen.
- **Proposed rule for the next declaration (from §3):** define R6's population by reference
  L3 z-coverage (a coverage QC rule), not by SMA-oriented in-plane truncation. Report "L3 not
  fully in scan" as its own exclusion reason instead of routing it through Q1 on a
  provisional window.

---

## 6. The 5 SAROS exclusions

All five are C4KC-KiTS.

- **case_010**: hard Q1 (in-plane truncation at the model's L3): 7.6 % of the body boundary
  on the image edge (limit 5 %), on 15/15 L3 slices.
- **case_037**: hard Q1: 5.01 % (limit 5 %), on 14/33 L3 slices. Just over the limit.
- **case_055**: hard Q1: 40.2 %, on 6/6 L3 slices.
- **case_145**: hard Q1: 15.4 %, on 7/12 L3 slices.
- **case_187**: rejected at conversion: non-uniform slice spacing (41 slices; 4.16–5.0 mm).
  No prediction.

For completeness, the 3 SAROS **review** cases (counted in all scans, not in retained):
case_066, case_075, case_160, each with soft Q1.

The four QC-excluded cases have SMA errors of −18.5, −18.9, −16.8 and −11.6 %, in the same
range as the retained cases.

---

## Limitations of this analysis

- Post hoc and descriptive. Every threshold-like choice made here (rim width, 50 mm,
  HU bands) was made after seeing the data.
- SAROS annotates one slice in five (5 mm grid), so the L3 comparison rests on 1–3 slices per
  case (53 slices across 36 cases).
- SAROS L3 slices are chosen by the model's own `total` L3 output, which is circular (see
  `circularity_note` in the gate entry). R6 validates L3 localisation separately, on the
  TotalSegmentator test split.
- Muscle identities in §2 are not available from saved outputs, so anatomical statements
  there are hypotheses based on three cases.
