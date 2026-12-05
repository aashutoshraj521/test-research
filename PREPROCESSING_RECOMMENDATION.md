# Authoritative Preprocessing Validation Summary & Architectural Recommendation

**Task Scope Status**: Preprocessing Validation and Dataset Architecture Preparation **COMPLETE**.  
**Stop Gate**: Full ImageNet-1K foreground extraction, synthetic background composition, downstream classifier training, Maximum Logit Score (MLS), and Open Set Recognition (OSR) evaluation are **strictly out of scope** for this stage and must not begin until independent review sign-off.

---

## 1. Authoritative Final Pipeline Recommendation

Based on paired evaluation across `1,000` source images, `2,352` target bounding boxes (`153` Tier-1 visually verified masks across `128` images; `2,145` valid Tier-2 boxes across `996` images), `11,366` connected components, and `209` image-grouped reference annotations:

- **Default Recommended Pipeline (`C2 + D0`, Fixed-Radius)**:
  1. Run **strict 1-pixel 8-connected component decomposition** on the **undilated** `HQ-SAM 2` binary mask (`sam2.1_hq_hiera_large.pt`, `logits > 0.5`).
  2. Identify reference component **`C1`** by maximum foreground pixel area overlapping `corrected_bbox_xyxy` (preserving `C1`'s full predicted mask outside the box), and emit **Largest-Component QC flags** (`ref_qc_review_flag`, covering low confidence `< 0.70`, near-ties, `< 50%` dominant fraction, or `in_box != global_largest`).
  3. On multi-component masks (`>= 2` components), extract frozen **DINOv2 ViT-g/14** (`vit_giant_patch14_dinov2.lvd142m`) features on tight masked RGB crops using **foreground-weighted masked average patch pooling**, compute cosine similarity strictly to `C1`, and **retain secondary components with `dinov2_cos_sim_masked >= 0.300`** (`C2`), combining via **logical OR** (`C1 | retained(Ci)`). Flag `< 25 px` fragments (`insufficient_visual_info_lt25px`) and borderline similarities (`[0.26, 0.34)`).
  4. Apply **`D0` (`0 px` fixed boundary expansion)**, keeping original RGB pixels untouched without clipping `HQ-SAM 2` predictions to imperfect XML boxes.
- **Validated Opt-In Scale-Adaptive Alternative (`C2 + D_adapt`)**:
  - When downstream tasks benefit from softer edge-halo retention on larger masks, apply **`D_adapt`** *after* component filtering using exact Euclidean distance transform guarded against rejected components (`(edt <= r) & ~rejected_union`), where `r = 0 px` (`area < 4,096 px`), `r = 1 px` (`4,096–32,767 px`), `r = 2 px` (`area >= 32,768 px`).
- **Non-Destructive Master Archive Policy (`MASTER_DATASET_SPEC.md`)**: Permanently archive **`raw` (`C0+D0`)**, **`component_filtered` (`C2+D0`)**, and **`boundary_expanded`** masks and RGBA foregrounds along with `float16` DINOv2 embeddings and [METADATA_SCHEMA.json](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/METADATA_SCHEMA.json) Parquet records so alternative filtering rules or `D_adapt` require zero segmentation re-inference.

---

## 2. Evidence-Based Answers to All 11 Final Research Questions

### Q1. Which boundary expansion radius best preserves genuine object information?
**Verdict: `D0` (`0 px`) is optimal among fixed radii, while pre-specified scale-adaptive `D_adapt` (`0/1/2 px`) yields the best adaptive trade-off; the initial `D2` (`2 px`) hypothesis is falsified.**  
On primary Tier-1 (`N = 153, G = 128` image clusters), **`D2` significantly degrades Mean IoU by `-0.029452`** (`0.855220 -> 0.825768`, 95% CI `[-0.040789, -0.018853]`, `p = 0.000`), drops Boundary IoU by **`-0.043675`** (`p = 0.000`), and degrades even clean isolated single-target full-GT images (`N = 420`, `-0.008080 mIoU, p = 0.000`). **`D1` (`1 px`)** recovers `+72,001` genuine Tier-1 FG pixels (`recall: 0.9122 -> 0.9446`), yet yields `-0.002722` mIoU (`p = 0.342`) because gains on large objects are offset by small-object contamination. Because no fixed radius delivers a defensible improvement across all object scales without disproportionate contamination, **`D0` (`0 px`)** is selected as the recommended fixed radius. When scale-adaptive dilation is permitted, **`D_adapt`** (`r = 0` `< 4,096 px`, `r = 1` `4,096–32,767 px`, `r = 2` `>= 32,768 px`) achieves the highest Tier-1 mIoU (`0.856916`, `+0.001696, p = 0.288`), highest Boundary F1 (`0.885729`, `+0.006229, p = 0.026`), lowest failure rate (`3.27%` vs. `3.92%`), and significant Tier-2 gains (`+0.004054 mIoU, p = 0.000`). Meanwhile, dilation must **never** be clipped to XML boxes (`109 / 153` Tier-1 GT masks extend `32,820 px` beyond XML edges; `D1` recovers `+1,680` genuine outside-box FG px on `76` Tier-1 instances). ([BOUNDARY_PRESERVATION_REPORT.md](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/BOUNDARY_PRESERVATION_REPORT.md), [DILATION_COMPARISON.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/DILATION_COMPARISON.csv))

### Q2. How much additional background does dilation introduce?
**Dilation introduces rapidly escalating background contamination (`58,411 px` at `D1` -> `472,193 px` at `D5` across Tier-1), falling below 50% genuine FG precision at `D2`.**  
On Tier-1 (`N = 153`), the `boundary_ring = expanded AND NOT original` adds:
- **`D1`**: `+58,411` unwanted BG px vs. `+72,001` genuine FG px (`55.21%` micro / `50.02%` macro ring FG precision; FG contamination `6.54% -> 9.86%`; BG leakage `1.17% -> 1.42%`).
- **`D2`**: **`+137,747` unwanted BG px** vs. `+116,291` FG px (**`45.78%` micro / `39.39%` macro ring FG** — majority background; FG contamination doubles `6.54% -> 13.95%`).
- **`D3`**: `+243,208` BG vs. `+146,778` FG (`37.64%` ring FG; contamination `18.42%`; fail rate jumps `3.92% -> 7.19%`).
- **`D5`**: `+472,193` BG vs. `+180,690` FG (`27.68%` ring FG; contamination `25.79%`; fail rate `13.07%`).
- **`D_adapt`**: `+92,373` BG vs. `+98,751` FG (`51.67%` micro / `52.56%` macro ring FG; contamination `8.23%`; mean area increase `+4.20%` vs. `+16.35%` for `D2`).

### Q3. Does the optimal dilation radius depend on object size?
**Yes — strongly (`p = 0.028` harm on Small `< 4,096 px` vs. `p = 0.000` gain on Large `>= 32,768 px`).**  
Perimeter-to-area scaling causes fixed-pixel halos to overwhelm small and thin objects ([DILATION_SIZE_ANALYSIS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/DILATION_SIZE_ANALYSIS.csv)):
- **Very Small (`< 1,024 px`, `n = 17`)**: `D1` expands area by `+20.1%` (`29.6%` ring FG, `-0.0265 mIoU`); `D2` expands by `+40.8%` (`20.2%` ring FG, `-0.0921 mIoU`, contamination `35.54%`). Optimal = **`0 px`**.
- **Small (`< 4,096 px`, `n = 46`)**: `D1` significantly degrades mIoU (`-0.018957, p = 0.028`, Boundary IoU `-0.024066, p = 0.009`, contamination `12.23% -> 18.73%`), and `D2` crashes mIoU (`-0.077805, p = 0.000`). Optimal = **`0 px`**.
- **Thin Structures (`n = 61`)**: `D1` yields `-0.010114` (`p = 0.136`, `43.4%` ring FG); `D2` crashes `-0.061816` (`p = 0.000`, `23.86%` contam). Optimal = **`0 px`**.
- **Medium (`4,096–32,767 px`, `n = 64`)**: `D1` is positive/neutral on Tier-1 (`+0.003917, p = 0.229`, `51.3%` ring FG) and positive on Tier-2 (`+0.008763`), whereas `D2` degrades Tier-1 (`-0.015723, p = 0.019`). Optimal = **`0–1 px` (`1 px` in `D_adapt`)**.
- **Large (`>= 32,768 px`, `n = 43`)**: `D1` significantly improves Tier-1 mIoU (`+0.004766, p = 0.000`, BIoU `+0.011730, p = 0.042`, `60.7%` ring FG, only `+2.37%` area); Tier-2 Large gains even at `D2` (`+0.007615`, `58.4%` ring FG). Optimal = **`1–2 px`**.

### Q4. How frequently do disconnected components occur?
**In roughly one-third of all instances (`33.29%` = `783 / 2,352`), heavily concentrated in tiny `< 10 px` speckles alongside genuine occluded segments.**  
Strictly **1-pixel 8-connected** decomposition on the `2,352` undilated `HQ-SAM 2` masks yields **`11,366` total components** (`2,352` `C1` references and **`9,014` secondary components**; [PER_COMPONENT_RESULTS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PER_COMPONENT_RESULTS.csv)):
- **All instances (`N = 2,352`)**: `783` (`33.29%`) have `>= 2` components (`7,093 / 9,014 = 78.69%` secondary fragments are `< 10 px` including `3,660` `1 px` speckles; `1,180 = 13.09%` are `>= 25 px`; `634 = 7.03%` are `>= 100 px`).
- **Tier-1 Verified (`N = 153`)**: `44` (`28.76%`) multi-component (`483` secondary: `77.23% < 10 px`, `12.63% >= 25 px`).
- **Tier-2 Valid (`N = 2,145`)**: `740` (`34.50%`) multi-component (`8,644` secondary: `78.51% < 10 px`, `13.17% >= 25 px`).
- **Occlusion effect**: Partially occluded instances (`diff_partially_occluded = 1`) have **`44.11%`** multi-component frequency vs. **`31.10%`** for non-occluded targets (`1.42×` higher).

### Q5. How reliably does the largest component represent the target object?
**Reliable in `90.20%` (Tier-1) / `81.77%` (Tier-2 valid) of cases, but `18.23%` of Tier-2 `C1` regions exhibit internal defects that secondary filtering cannot fix.**  
In [LARGEST_COMPONENT_AUDIT.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/LARGEST_COMPONENT_AUDIT.csv), selecting `C1` by in-box foreground pixel area differs from global largest area in only `1 / 2,352` (`0.04%`) instance. However, `C1` itself cannot be assumed clean:
- **Tier-1 (`N = 153`)**: `138` (`90.20%`) `VALID_TARGET_OBJECT`, `9` (`5.88%`) `COMBINATION_TARGET_AND_UNWANTED`, `5` (`3.27%`) `PARTIAL_TARGET_UNDERSEGMENTED`, `1` (`0.65%`) `INCORRECT_SEGMENTATION_REGION`.
- **Tier-2 Valid (`N = 2,145`)**: `1,754` (`81.77%`) `VALID_TARGET_OBJECT`, `161` (`7.51%`) `PARTIAL_TARGET_UNDERSEGMENTED`, `155` (`7.23%`) `COMBINATION_TARGET_AND_UNWANTED` (e.g., `umbrella + woman`), `58` (`2.70%`) `INCORRECT_SEGMENTATION_REGION`, and `17` (`0.79%`) `NEIGHBORING_OBJECT` (mostly misboxed peer XMLs).
Automated QC flags (`ref_qc_review_flag = 1`, triggered on `117 / 2,352 = 4.97%` instances) are mandatory downstream.

### Q6. Can DINOv2 feature similarity distinguish genuine disconnected object parts from unwanted regions?
**Partially — effective for high-recall occlusion preservation (`98.14%` secondary FG pixel recall) and moderate background filtering (`AUROC = 0.691–0.790`), but unreliable on `< 25 px` speckles (`AUROC = 0.488`) and fails on lookalike co-occurring objects (`AUROC = 0.363`).**  
- **Masked Patch Pooling (`C2`) vs. CLS Ablation**: Across the `204` unambiguous manual references (`127` images, image-grouped split; [COMPONENT_SIMILARITY_ANALYSIS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/COMPONENT_SIMILARITY_ANALYSIS.csv)), foreground-weighted patch pooling yields `AUROC = 0.6480` (cal) / `0.6384` (held-out) and retains **`98.14%` of genuine secondary FG pixels** (`91.67%` component recall), whereas CLS pooling collapses (`50.55%` pixel recall, `19.44%` component recall) due to neutral padding dilution.
- **Background vs. Other-Object contrast**: On `genuine_target_part` (`108`) vs. `unwanted_background` (`83`), `C2` achieves `AUROC = 0.6913` (`C3` sim+geom reaches `0.7896`). Conversely, on `genuine_target_part` vs. **`other_object` (`13`)**, `C2` drops to **`AUROC = 0.3625` (`FAR = 100%`)** because visually similar adjacent peers (e.g., adjacent knife blades in a `cleaver` box, `sim = 0.922`; adjacent green `strawberry`, `0.715`) resemble `C1` more than heterogeneous target parts (`frilled lizard` tail `0.233`, `mantis` antenna `0.223`).
- **Tiny fragments (`< 25 px`)**: Across all `483` Tier-1 secondary components (`77.2% < 10 px`), `C2` yields `AUROC = 0.4876` (vs. `0.6438` for `>= 25 px`), confirming DINOv2 lacks discriminative signal on tiny fragments (`insufficient_visual_info_lt25px = 1`).

### Q7. What similarity threshold provides the best validated trade-off?
**$\tau_{\text{sim}} = 0.300$ (`C2` pure masked DINOv2 cosine similarity), calibrated strictly on the image-grouped calibration split (`n = 116`) with an uncertainty review band `[0.260, 0.340)`.**  
At `tau_sim = 0.300`, `C2` achieves **`F1 = 0.7244`**, **`Recall = 92.00%`** (`96.70%` FG pixel recall), `Precision = 59.74%`, `FRR = 8.00%`, and `FAR = 81.58%` on held-out evaluation (`n = 88`; [SIMILARITY_THRESHOLD_ANALYSIS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/SIMILARITY_THRESHOLD_ANALYSIS.csv)). Raising `tau` higher (e.g., `0.40+`) destroys occluded target recall without solving lookalike peer objects. Adding geometric features (`C3`, `tau_c3 = 0.380`) reaches higher calibration F1 (`0.7368`), but generalizes worse on held-out F1 (`0.7143`, `FRR: 8% -> 20%`) and aggressively drops tiny genuine edge parts (`33.3%` recall `< 25 px`, `6` false rejections on Tier-1 `suspension bridge` cables). Cosine similarity must **never** be interpreted as a calibrated probability.

### Q8. How much genuine foreground is lost through largest-component-only filtering?
**`C1` (largest-only) discards `12,034` genuine FG pixels (`0.25%` overall / `1.10%` on multi-comp) in Tier-1 and `792,044` genuine FG pixels (`1.59%` overall / `3.51%` on multi-comp) in Tier-2 valid — rising to `4.5–4.6%` on occluded/thin objects and `>20%` IoU loss on spindly classes.**  
Specifically, dropping secondary components (`C1`) destroys:
- **Tier-1 (`N = 153`)**: `12,034 px` lost (`0.25%` of `C0` genuine FG; `1.10%` on `44` multi-comp instances; FG loss rate rises `11.82% -> 14.67%` and failure rate doubles `4.55% -> 9.09%`).
- **Tier-2 Valid (`N = 2,145`)**: **`792,044` genuine FG pixels lost** (`1.59%` of `C0` FG; **`3.51%`** on `740` multi-comp instances), causing a statistically significant mIoU drop (`-0.013684, p = 0.000`; `-0.039664, p = 0.000` on multi-comp; failure rate `18.11% -> 25.00%`).
- **Tier-2 Single-Target Full-GT (`N = 420`)**: **`359,830` genuine FG pixels lost** (`1.43%` of `C0` FG; `-0.017715 mIoU, p = 0.000`).
- **Disproportionality ([COMPONENT_FILTERING_DISPROPORTIONALITY.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/outputs/instance_eval/COMPONENT_FILTERING_DISPROPORTIONALITY.csv))**: Occluded targets suffer `4.5×` worse `C1` degradation (`-0.03217` vs. `-0.00715` mIoU), and classes like `vine snake` (`-0.329 mIoU`), `stethoscope` (`-0.247`), `mink` (`-0.206`), and `cornet` (`-0.119`) break catastrophically. By contrast, `C2` loses only `291 px` (`0.006%`) in Tier-1 and `11,864 px` (`0.024%`) in Tier-2 valid — preserving **98.5%** of the foreground destroyed by `C1`.

### Q9. Does similarity-based filtering outperform both largest-component-only and all-component retention?
**`C2` overwhelmingly outperforms `C1` (largest-only) under occlusion (`p = 0.000` on Tier-2), and matches `C0` (all-component retention) statistically on macro IoU (`p = 0.535` / `0.324`) while cleanly removing `3,379 / 9,014` low-similarity fragments.**  
In [COMPONENT_STRATEGY_COMPARISON.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/COMPONENT_STRATEGY_COMPARISON.csv):
- **`C2` vs. `C1` (Largest-Only)**: `C2` decisively beats `C1` on Tier-2 Valid (`+0.013655 mIoU, 95% CI [+0.0108, +0.0168], p = 0.000`), Tier-2 Multi-Comp (`+0.039582, p = 0.000`, `fail rate: 25.00% -> 18.11%`), and Single-Target Full-GT (`+0.017830, p = 0.000`), and halves Tier-1 Multi-Comp failures (`9.09% -> 4.55%`).
- **`C2` vs. `C0` (All Components)**: `C2` achieves slightly higher point estimates on Tier-1 (`0.855295` vs. `0.855220`, `+0.000075, p = 0.535`) and Single-Target Full-GT (`0.882738` vs. `0.882622`, `+0.000115, p = 0.151`), and is statistically indistinguishable on Tier-2 (`-0.000028, p = 0.324`), because the `3,379` fragments rejected by `C2` are mostly small background specks (`24,912 px` = `0.046%` of Tier-2 area). Thus `C2` provides clean noise removal without sacrificing `C0`'s occlusion robustness.

### Q10. Which combination of component filtering and dilation produces the best foreground extraction?
**`C2 + D0` (recommended fixed-radius default) and `C2 + D_adapt` (recommended opt-in scale-adaptive configuration), executed strictly with 1-px 8-CC filtering BEFORE guarded dilation `(edt <= r) & ~rejected_union`.**  
Running dilation before CC bridges `68.2%` of multi-component Tier-1 instances (`30 / 44`) and `67.8%` of Tier-2 (`502 / 740`), and naive post-filtering dilation re-introduces up to `728 px` (Tier-1) / `10,340 px` (Tier-2) of rejected components ([COMBINED_PREPROCESSING_COMPARISON.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/COMBINED_PREPROCESSING_COMPARISON.csv)). With guarded post-filtering dilation (`0` re-introduced pixels):
- **`C2 + D0`** (fixed-radius winner): Tier-1 `mIoU = 0.855295`, `BIoU = 0.739997`, `BF1 = 0.879794`, `Contam = 6.52%`, `Fail = 3.92%`; Tier-2 Single Full-GT `0.882738`.
- **`C2 + D_adapt`** (overall numerical best if adaptive halo is desired): Tier-1 `mIoU = 0.857098` (`+0.001878 vs C0+D0`), `BF1 = 0.886629`, lowest `Fail = 3.27%`, and significant Tier-2 gain (`+0.004030, p = 0.000`).

### Q11. What limitations remain in the proposed preprocessing methodology?
1. **Lookalike peer-object failure (`AUROC = 0.3625`)**: DINOv2 similarity cannot distinguish visually identical peer instances inside an overlapping prompt box (e.g., adjacent knife blades or strawberries); downstream extraction should integrate peer bounding-box spatial ownership flags.
2. **`< 25 px` tiny fragment ambiguity (`AUROC = 0.4876`)**: Tiny speckles lack reliable visual structure for DINOv2; `C2` errs conservatively on the side of recall (`81.6%` held-out FAR on small/hard negatives), leaving tiny noise pieces flagged (`insufficient_visual_info_lt25px = 1`).
3. **Internal `C1` merges & misboxed XMLs (`18.23%` Tier-2 `C1` defects)**: Disconnected-component filtering cannot separate `155` `COMBINATION_TARGET_AND_UNWANTED` cases (e.g., `umbrella + person`) or `17` `NEIGHBORING_OBJECT` cases where unwanted pixels are 8-connected inside `C1` itself; automated QC flags catch `72 / 391` non-VALID Tier-2 cases (`117 / 2,352` overall), leaving remaining merges to downstream review.
4. **Silent JPEG corruption & calibration sample size**: `10` cohort JPEGs emit libjpeg corruption/extraneous-byte warnings silently (`ILSVRC2012_val_00020005.JPEG` has a green corrupted region), requiring explicit stderr capture (`jpeg_decode_warning`). Additionally, `209` manual component labels (`13` `other_object`) limit statistical precision on rare peer-object failure modes, and `45` Tier-1 overlapping-split masks rely on visually verified Sobel watershed rather than manual human polygons.

---

## 3. Complete Validation & Architecture Package Inventory

- **Boundary Preservation**: [BOUNDARY_PRESERVATION_REPORT.md](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/BOUNDARY_PRESERVATION_REPORT.md), `DILATION_COMPARISON.csv`, `PER_INSTANCE_DILATION_RESULTS.csv`, `DILATION_SIZE_ANALYSIS.csv`, `BOUNDARY_PAIRED_BOOTSTRAP_CIS.csv`, `BOUNDARY_VISUAL_COMPARISONS/` (`15` PNGs)
- **Connected Components, Filtering & Integrity**: [CONNECTED_COMPONENT_REPORT.md](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/CONNECTED_COMPONENT_REPORT.md), `COMPONENT_STRATEGY_COMPARISON.csv`, `PER_COMPONENT_RESULTS.csv`, `COMPONENT_SIMILARITY_ANALYSIS.csv`, `SIMILARITY_THRESHOLD_ANALYSIS.csv`, `COMPONENT_REFERENCE_ANNOTATIONS.csv`, `LARGEST_COMPONENT_AUDIT.csv`, `COMPONENT_FILTERING_FAILURES.csv`, `COMBINED_PREPROCESSING_COMPARISON.csv`, `outputs/instance_eval/COHORT_INTEGRITY_AUDIT.json`, `outputs/instance_eval/COMPONENT_FILTERING_DISPROPORTIONALITY.csv`, `COMPONENT_VISUAL_COMPARISONS/` (`18` PNGs)
- **Master Dataset Architecture**: [MASTER_DATASET_SPEC.md](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/MASTER_DATASET_SPEC.md), [METADATA_SCHEMA.json](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/METADATA_SCHEMA.json), [PREPROCESSING_CONFIG.yaml](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PREPROCESSING_CONFIG.yaml), [PREPROCESSING_RECOMMENDATION.md](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PREPROCESSING_RECOMMENDATION.md), `scripts/`, `PREPROCESSING_VALIDATION_REVIEW.zip`
