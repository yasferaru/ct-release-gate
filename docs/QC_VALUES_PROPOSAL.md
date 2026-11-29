# QC values: proposal for review (2026-11-29)

**Status: approved 2026-11-29 by Yasmyna Feraru** (all five values as proposed, written
into `config/qc.yaml`; decisions D-A to D-C below). The text that follows is the proposal as
reviewed.

**Original status: proposal only.** `config/qc.yaml` is unchanged except for the Q3 key rename in §2
(values still `null`); nothing is declared, nothing committed. A named person decides each
value and writes it into `qc.yaml`; `ctgate gate declare` refuses until none is null.

Research use only. Nothing here is a claim of clinical validity.

Order of preference for each value (as requested): literature → anatomy → calibration on
TotalSegmentator **train**-split cases only. Every value says which basis it has and how
confident I am.

---

## 1. How the code uses each open value

All five live in `src/ctgate/qc/flags.py`. Array layout `hu[x, y, z]`, RAS (x → patient
left, y → anterior, z → superior). The **torso** on a slice is the largest 8-connected
component of HU > `Q1.body_hu_threshold` (−500), holes filled.

**Which slices QC looks at (important for every value below).** `ctgate qc` runs before the
model, on the *provisional* L3 window: the middle `provisional_l3.window_fraction` (40 %) of
the slices that contain body. **QC is never re-run on the model's L3 range.**
`qc.yaml` says it is ("re-evaluated on the model's L3 range after inference; both results are
kept"), and `predict` would prefer model-L3 QC rows if any existed, but no code produces them.
For an abdomen CT the provisional window is 120–200 mm of z, i.e. several vertebral levels,
not L3. See §5, decision D-A.

| Key | Used in | Exactly what it does |
|---|---|---|
| `Q2.min_component_area_cm2` | `arm_mask` → `q2_arms_in_field` | On each window slice: label 8-connected components of muscle HU (`Q2.muscle_hu_min..max` = −29..150). Ignore any component that touches the torso. A component **counts** if its centroid lies left or right of the torso's left-right extent **and** its area (pixels × in-plane pixel area) is **>** this value. Any counted component on any slice → Q2 **soft** (route *review*), and the readout and scoring restrict muscle to the torso component for that case. Q2 is never hard. Value reported: largest counted area (cm²). |
| `Q3.spine_box_half_width_mm` | `spine_box` | Per slice, a box centred left-right on the torso **centroid**: x from centroid − half width to centroid + half width (rounded to pixels). |
| `Q3.spine_box_depth_mm` | `spine_box` | The box runs from the torso's **most posterior** pixel forwards (anteriorly) by this depth. So it contains posterior subcutaneous fat, paraspinal muscles, posterior elements, canal, and (if deep enough) the vertebral body and what lies in front of it. |
| `Q3.min_metal_volume_mm3` (was `min_metal_voxels`) | `q3_metal` | Voxels with HU > `metal_hu_threshold` (2500) inside the box, **summed over all window slices**, times voxel volume. Volume ≥ this → Q3 **soft** (*review*). |
| `Q3.metal_volume_hard_mm3` (was `streak_voxel_count_hard`) | `q3_metal` | Same volume > this → Q3 **hard** (*exclude*: out of the retained metrics, counted in the R5 excluded fraction). |

Note on Q3 hard: the architecture PDF (§4) says "exclude if **streaks** overlap the
paraspinal muscles". The code measures the **amount of metal** in a spine box, a proxy:
it never looks at streaks. The to-do has carried this as "accept for v1 or add a real streak
measure"; still open (§5, D-B).

## 2. Voxel counts → volumes (implemented)

A voxel count means a different amount of metal at every voxel size: among the 40 primary
SAROS cases, case_053 has 0.684 × 0.684 × 1.0 mm voxels (0.47 mm³) and case_226 has
0.967 × 0.967 × 5.0 mm (4.7 mm³), 10× apart. The same screw would therefore be "soft" in one scan and "hard" in another.
Because the count is also summed over the window's slices, thin-slice scans count more
slices too.

Changed (tests in `tests/test_qc.py`):
- keys renamed `min_metal_voxels` → `min_metal_volume_mm3`, `streak_voxel_count_hard` →
  `metal_volume_hard_mm3`, both left **null**; the old keys are now refused by the schema;
- `q3_metal` reports the volume (mm³) and keeps the voxel count and voxel volume in its
  evidence;
- test: the same 3 × 3 × 60 mm rod at 1 × 1 × 5 mm and at 1 × 1 × 1 mm voxels gives 5× more
  voxels but the same volume and the same decision.

A remaining resolution effect is physical, not unit: partial volume and blooming change how
many voxels of a small object exceed 2500 HU. Thin slices keep small metal above threshold;
thick slices (or resampled data, see §4) average it down.

## 3. Proposed values

| Key | Proposal | Basis | Confidence |
|---|---|---|---|
| `Q2.min_component_area_cm2` | **5** | calibration (literature supports the concept only) | medium-low |
| `Q3.spine_box_half_width_mm` | **40** | calibration of anatomy on reference labels | medium |
| `Q3.spine_box_depth_mm` | **120** | calibration of anatomy on reference labels (a trade-off, see below) | low-medium |
| `Q3.min_metal_volume_mm3` | **100** | calibration noise floor + device size | low |
| `Q3.metal_volume_hard_mm3` | **1000** | device size (literature); **not calibrated** | low |

**Literature I could verify** (each citation checked against the article page or its full
text on 2026-11-29). None of them gives one of the five numbers directly:
- Nowak S et al. (11 authors), 2022, *End-to-end automated body composition analyses with
  integrated quality control for opportunistic assessment of sarcopenia in CT*, Eur Radiol
  32(5):3142–3151, doi:10.1007/s00330-021-08313-x. They name "parts of the arms included in
  the tissue segmentation" as a cause of poor segmentation quality. Their QC is a predicted-
  Dice model, not an arm rule, so there's **no area threshold** to take from it.
- Wang H, Li Y, Zhang H, Meng D, Zheng Y, *InDuDoNet+: A Deep Unfolding Dual Domain Network
  for Metal Artifact Reduction in CT Images*, arXiv:2112.12660 (v2 2022; preprint submitted
  to Medical Image Analysis). On clinical SpineWeb CTs with spinal implants, "the clinical
  metal masks are segmented with a thresholding of 2500 HU", following Liao et al. 2019 and
  Yu et al. 2020. Their comparison of 500 / 1000 / 2500 / 4000 HU is **visual only**.
- Siemionow KB et al. (5 authors), 2021, *Autonomous lumbar spine pedicle screw planning
  using machine learning: A validation study*, J Craniovertebral Junction Spine
  12(3):223–227, doi:10.4103/jcvjs.jcvjs_94_21. Table 2, L3: mean screw diameter 5.9 mm
  (4.5–8.5), length 46.6 mm (40–55), angle 23.4°. These are **software-planned** screws on
  20 CTs, not implanted screws.
- Not usable: a polytrauma paper (ScienceDirect S0020138322003345) quoted in search results
  as "242 of 536 slices with hands/arms in the field of view". The page refused access, so
  I couldn't verify it, and I don't cite it.

### Calibration (TotalSegmentator train split only)

`scripts/qc_calibration.py`, seed **20261201**. Outputs, including the exact case list
(`cases.csv`), are in `runs/qc_calibration/`.
- 1,082 train cases; **488** have the reference `vertebrae_L3` label fully inside the scan.
  **30** were drawn from those at random.
- meta.csv identifies **neither metal nor arm position** (no implant terms in pathology or
  study type), so no metal cases could be added. Arms-down cases were identified from the
  **reference humerus label** reaching the L1 level or lower: 28 of the 488. **8** of them
  were added with the same seed.
- Never read: SAROS, TotalSeg test or val (the script asserts split == "train").
- Two windows per case. *Reference L3* = slices of the reference L3 label, which is what QC
  would see if it ran on the model's L3. *Provisional* = what `ctgate qc` uses today. In 8 of
  the 38 cases the provisional window **does not overlap L3 at all** (whole-body scans).
- Every calibration CT is 1.5 × 1.5 × 1.5 mm (TotalSegmentator resampled its dataset).
  Partial volume at 1.5 mm lowers the peak HU of small metal, so metal volumes here are
  probably **underestimates** for native-resolution SAROS CTs (0.68–0.98 mm in-plane).

**Q2 arms.** Largest muscle-HU component that doesn't touch the torso and lies lateral to it,
in cm² (`min_component_area_cm2` set to 0 to see everything):

| Group | n | Reference L3 window | Provisional window |
|---|---:|---|---|
| random, not arms-down | 30 | median 0.2, p95 1.1, **max 3.3** (s1137) | median 0.2, max 3.3 |
| arms-down (humerus label) | 8 | 61.7, 29.1, 27.2, 19.3, 5.5, 1.7, 0.05, 0 | 61.7, 54.6, 49.4, 37.0, 28.1, 24.0, 23.0, 0 |

**5 cm²** lies above every non-arms case (max 3.3, the next highest 1.3) and below 5 of 8
arms-down cases at the reference L3 (7 of 8 in the provisional window). s1321 (5.5) is
close to the line. The arms-down cases near 0 most likely have the arm **touching the torso**:
it then merges into the torso component, and Q2 can't see it by design (D-C). Small n (8
positives); 1.5 mm data.

**Q3 box anatomy.** How far the reference L3 vertebra (whole vertebra, incl. transverse
processes) reaches on its widest slice, random sample (n = 30):
- left-right from the torso centroid: p5 **42**, median 51, p95 80 mm;
- forwards from the posterior torso edge to its anterior border: p5 104, median **124**,
  p95 148 mm.
- Outlier s1120: 186 / 238 mm. Its torso centroid is probably displaced by something merged
  into the torso component. It's kept in the distribution.

Share of each reference organ's voxels on the L3 slices that fall inside a candidate box
(all 38 cases):

| Organ | 40×100 | **40×120** | 40×140 | 50×120 |
|---|---:|---:|---:|---:|
| kidney L / R | 0.7 / 0.7 % | 1.1 / 1.3 % | 1.6 / 2.0 % | 5.2 / 6.0 % |
| aorta | 0.1 % | 10.2 % | 53.4 % | 10.4 % |
| inferior vena cava | 0.7 % | 17.5 % | 63.8 % | 17.6 % |
| duodenum | 1.5 % | 7.1 % | 21.4 % | 10.7 % |
| erector spinae (autochthon) L / R | 62 / 61 % | 62 / 61 % | 62 / 61 % | 77 / 76 % |
| iliopsoas L / R | 38 / 36 % | 58 / 53 % | 63 / 57 % | 81 / 76 % |

Reaching the anterior edge of L3: depth 100 mm in 3 % of cases, **120 mm in 47 %**,
140 mm in 82 %.

- **Half width 40 mm.** That's the 5th percentile of the vertebra's lateral reach, so the box
  stays within the vertebra's own width in about 95 % of patients. It covers the vertebral
  body and the pedicles, which is where screws pass (planned L3 screws: 46.6 mm long, 23°
  angle). Kidneys stay ≤ 1.3 % inside. At 50 mm, s1137's **hip prosthesis** (real metal, see
  below) enters the box in the provisional window. At 40 mm it doesn't.
- **Depth 120 mm** is a trade-off. Posterior hardware (screw heads, rods) sits in the
  posterior 100 mm in nearly every patient. Metal in the vertebral body (interbody cages,
  cement) is reached in only about half the patients at 120 mm. Going to 140 mm reaches it
  in 82 % but puts half the aorta and IVC in the box, where dense contrast becomes a
  false-metal risk. In this sample, though, no voxel above 2500 HU came from a vessel. A
  box anchored on the model's own L3 mask would remove the trade-off, but QC would have to
  run after the model (D-A).

**Q3 metal.** Volume above 2500 HU inside the box:
- **40×120, both windows, all 38 cases: 0 mm³ except s0545, 13.5–23.6 mm³.** I looked at the
  image: those are 4–7 isolated voxels (about 3,000 HU) **on the posterior skin surface**,
  most likely an external marker or electrode, not spinal.
- Highest HU anywhere in the 40×120 box: median 1,378, p90 1,866. So **bone stays below
  2500 HU** in all 38 cases at 1.5 mm.
- Outside the box, the torso contains metal-range voxels in 14 of 38 cases. Examples:
  - s1137: **hip arthroplasty**, 68,685 mm³ in the provisional window (pelvis), confirmed on
    the image;
  - s0545: a small object in the anterior abdomen (probably clips; one slice looked at);
  - the rest is probably dense contrast in angiography / polytrauma scans.
- No case in the sample has spinal hardware.

- **Soft 100 mm³.** About 4× the largest non-hardware amount seen in the box (23.6 mm³), and
  about 8 % of one planned L3 pedicle screw. It's an observed noise floor plus margin, not a
  measured point where hardware starts.
- **Hard 1000 mm³.** About 0.8 of the volume of one planned L3 pedicle screw
  (π × 2.95² × 46.6 ≈ 1,270 mm³, Siemionow 2021). The intent is that any screw-based fixation
  at this level is excluded, while clips or skin objects never are. It is **untested on
  real hardware**. Blooming would raise the apparent volume; titanium (lower HU than steel),
  thick slices and resampling would lower it. Also, while QC uses the provisional window,
  metal from several levels adds up (D-A).

## 4. Already-set QC values, with sources

| Key | Value | Source | Note |
|---|---|---|---|
| `ingest.max_direction_deviation` | 1e-3 | audit 2026-11-29 | 16 of 89 TotalSeg test CTs deviate by 1e-4–5e-4 (header rounding); every accepted image is logged. Own decision, no literature. |
| `provisional_l3.basis` / `window_fraction` | body z-extent / 0.40 | own design (to-do, prompt 4) | The PDF doesn't specify. In 8 of 38 calibration cases the window misses L3 entirely. |
| `Q1.body_hu_threshold` | −500 | architecture PDF §4 ("HU > −500, largest component") | Also defines the torso for Q2/Q3. |
| `Q1.edge_touch_fraction_exclude` | 0.05 | PDF §4 ("exclude if > 5 % of body boundary … else review") | Soft if > 0. No literature checked. |
| `Q2.muscle_hu_min` / `max` | −29 / 150 | PDF §5 muscle window (same as `readout.yaml`) | Usually attributed to Mitsiopoulos et al. 1998, J Appl Physiol 85(1):115–122, doi:10.1152/jappl.1998.85.1.115. The abstract doesn't state the range, and I didn't check the full text. Treat the attribution as unverified. |
| `Q3.metal_hu_threshold` | 2500 | PDF §4 ("2,500–3,000 HU") | Same value as Wang et al. (InDuDoNet+) for spinal implants. Calibration: bone ≤ 1,866 HU at p90 in the box, never > 2500. |
| `Q3.metal_hu_threshold_alternative` | 3000 | PDF §4 | Documented, not used by the code. |
| `Q4.z_gap_tolerance_factor` | 1.5 | own choice | The PDF says "deviate from the median spacing", without a number. NIfTI inputs make Q4 not assessable. |
| `Q5.phase_source_order` / `phases` | metadata, then `totalseg_get_phase` / 4 phases | PDF §4 | The estimator isn't wired yet, so phase is "unknown" without metadata. |
| `routing` | retain / review / exclude | PDF §4 | — |

## 5. Decisions for the owner before declaring

- **D-A. QC never runs on the model's L3.** `qc.yaml` says it does. Every Q2/Q3 value above
  currently applies to a window that spans several levels and, in whole-body scans, can miss
  L3 completely (8 of 38 here). The options:
  - (a) implement the model-L3 re-evaluation before the first real run. It's a QC behaviour
    change, so it would get its own task and tests;
  - (b) accept the provisional window, fix the `qc.yaml` text, and state it as a limitation.
  The proposed values are reasonable under either option, but the metal volumes were
  thought through for one vertebra's worth of slices.
- **D-B. Q3 hard is a metal-amount proxy, not a streak detector.** The PDF says "exclude if
  streaks overlap the paraspinal muscles". This code/PDF difference is carried over from
  earlier; CLAUDE.md asks you to decide it.
- **D-C. Q2 can't see an arm that touches the torso.** It's part of the torso component then.
  2 of the 8 arms-down cases measure ≈ 0 at the reference L3. Accept and state it, or change
  the method (e.g., use a body-part model).

## 6. Decisions (2026-11-29)

- Values: all five approved as proposed.
- D-A: implemented. QC is re-run on the TotalSegmentator `total` L3 vertebral-body range
  from the primary scope's totalseg run, the same window for every model. Routing for
  metrics uses it, and the provisional result is kept.
- D-B: accepted for v1 as "metal volume near the spine". Streak detection is future work.
  The deviation is noted in `docs/AUDIT_2026-11-29.md`.
- D-C: accepted as a limitation. Future work: arms from `total` humerus labels on L3 slices.

