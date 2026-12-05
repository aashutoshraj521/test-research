# Experiment A: Boundary Preservation Validation Report

**Model Baseline Reused**: Frozen `HQ-SAM 2` (`sam2.1_hq_hiera_large.pt`, `logits > 0.5`, BBox-prompted, `1,000` source images / `2,352` target bounding boxes; no segmentation re-inference performed)  
**Primary Quantitative Reference**: `153` visually verified Tier-1 instance masks (`128` images: `55 single_clean`, `53 multi_disjoint`, `45 multi_overlap_split`)  
**Supplementary Reference**: `2,145` valid Tier-2 approximate instance references (`996` images, excluding `207` upstream XML/ImageNet-S class mismatches), plus `420` isolated single-target full-image GT instances

> **Reference Mask Provenance Note**: Among the `153` Tier-1 verified instance masks, `55 single_clean` come directly from single-target ImageNet-S GT, `53 multi_disjoint` were extracted via connected-component ownership inside target boxes, and **`45 multi_overlap_split`** masks were algorithmically separated across overlapping same-class bounding boxes using **Sobel-gradient marker-controlled watershed** and subsequently visually verified (not independently hand-drawn pixel-by-pixel by human annotators).

---

## 1. Executive Summary & Selection Verdict

1. **The initial `D2` (`2 px`) expansion hypothesis is falsified**: Across the primary Tier-1 set (`N = 153`, `G = 128` image clusters), `D2` significantly **degrades Mean IoU by `-0.029452`** (`0.855220 -> 0.825768`, 95% clustered CI `[-0.040789, -0.018853]`, `p = 0.000`), **drops Boundary IoU by `-0.043675`** (`p = 0.000`), and **more than doubles foreground contamination from `6.54%` to `13.95%`**. Only **`45.78%` micro (`39.39%` macro)** of `D2` boundary-ring pixels are genuine foreground (`+116,291` FG vs. **`+137,747` unwanted BG**). Even on isolated single-target full-GT images (`N = 420`), `D2` degrades mIoU by **`-0.008080`** (`p = 0.000`).
2. **`D1` (`1 px`) is sharply size-dependent and non-significant on overall Tier-1**: On Tier-1 (`N = 153`), `D1` changes mIoU by `-0.002722` (`p = 0.342`, CI `[-0.008956, +0.003195]`), recovering `+72,001` FG px while introducing `+58,411` BG px (`55.21%` micro / `50.02%` macro ring precision). Size stratification reveals why: `D1` **hurts Small (`< 4,096 px`, `n = 46`)** significantly (`-0.018957 mIoU, p = 0.028`; `-0.024066 BIoU, p = 0.009`), is neutral on Medium (`n = 64`: `+0.003917, p = 0.229`), and **significantly improves Large (`>= 32,768 px`, `n = 43`)** (`+0.004766 mIoU, p = 0.000`; `+0.011730 BIoU, p = 0.042`). On supplementary Tier-2 (`N = 2,145`), `D1` improves unclipped mIoU by `+0.004710` (`p = 0.000`), driven by medium/large objects.
3. **Final Recommendation**:
   - **Recommended fixed-radius expansion**: **`D0` (`0 pixels`)**, because no fixed radius (`D1, D2, D3, D5`) yields a statistically defensible primary Tier-1 improvement without introducing disproportionate contamination on small (`18.7%` at `D1`) and thin (`16.8%` at `D1`) objects.
   - **Pre-specified Scale-Adaptive Alternative (`D_adapt`)**: Defined *a priori* as `r = 0` (`area < 4,096 px`), `r = 1` (`4,096 <= area < 32,768 px`), `r = 2` (`area >= 32,768 px`). `D_adapt` achieves the **highest Tier-1 mIoU (`0.856916`)**, highest Dice (`0.915288`), highest Boundary F1 (`0.885729`, `+0.006229, p = 0.026`), and lowest failure rate (`3.27%` vs. `3.92%` for `D0`), while improving Tier-2 (`+0.004054 mIoU, p = 0.000`) and Tier-2 single full-GT (`+0.004627 mIoU, p = 0.000`).
4. **Do NOT clip dilation to XML bounding boxes**: `109 / 153` (`71.2%`) Tier-1 GT masks extend outside their XML boxes (`32,820 px`), and `D1` recovers **`+1,680` genuine foreground pixels outside XML boxes** across `76` Tier-1 instances (`+7,597 px` on `420` single full-GT).

---

## 2. Explicit Metric Definitions & Evaluation Protocol

All expansions were computed at **original native image resolution** using an **exact Euclidean distance transform (`scipy.ndimage.distance_transform_edt`)** clamped strictly to native image bounds `(H, W)` (matching `skimage.morphology.disk(r)` bit-exact in unit tests, and **never** clipped to XML boxes). Boundary uncertainty ring:

`boundary_ring(r) = expanded_mask(r) AND NOT original_mask(D0)`

Denoting valid evaluated pixel counts `TP, FP, FN, TN` (excluding ignore=`255` and shared overlapping same-class GT masks unless box-partitioned):
- **Mean IoU**: $\frac{1}{N} \sum \frac{TP}{TP + FP + FN}$; **Dice Coefficient**: $\frac{1}{N} \sum \frac{2 TP}{2 TP + FP + FN}$.
- **Boundary IoU**: $\text{IoU}(B_{\text{pred}}, B_{\text{gt}})$ using fixed relative boundary band thickness $d = \max(1, \text{round}(0.02 \cdot \sqrt{H^2 + W^2}))$ across all variants (`CONFIG.yaml`).
- **Boundary F1**: contour harmonic mean precision/recall at consistent Chamfer tolerance $\tau = \max(1, \text{round}(0.008 \cdot \sqrt{H^2 + W^2}))$ across all variants.
- **Foreground Precision**: $\frac{TP}{TP + FP}$; **Foreground Recall**: $\frac{TP}{TP + FN}$.
- **Foreground Loss Rate**: $1 - \text{Recall} = \frac{FN}{TP + FN}$.
- **Background Leakage Rate**: $\text{FPR} = \frac{FP}{TN + FP}$ (fraction of valid background pixels leaked into predicted foreground).
- **Foreground Contamination Rate**: $1 - \text{Precision} = \frac{FP}{TP + FP}$ (fraction of predicted foreground pixels that are false positive background).
- **Ring FG Precision (micro / macro)**: $\frac{\sum \text{ring\_fg}}{\sum (\text{ring\_fg} + \text{ring\_bg})} \times 100$ and $\text{mean}_i(\frac{\text{ring\_fg}_i}{\text{ring\_valid}_i}) \times 100$.
- **Foreground Area Increase %**: $\frac{|\text{expanded}| - |\text{orig}|}{|\text{orig}|} \times 100$; **Segmentation Failure Rate**: fraction with `IoU < 0.50` or degenerate empty/full mask.
- **Inference**: Source-image-clustered paired bootstrap (`n_boot = 2,000`, `seed = 42`), resampling `G = 128` Tier-1 images (`G = 996` Tier-2, `G = 420` single full-GT) with replacement.

---

## 3. Primary Tier-1 (`N = 153`) & Supplementary Tier-2 Comparison (`DILATION_COMPARISON.csv`)

### 3.1 Tier-1 Primary Evaluation (`N = 153`, `G = 128` Images)

| Variant | Radius | mIoU | Dice | Boundary IoU | Boundary F1 | Precision | Recall | FG Loss | BG Leakage | FG Contam | Fail Rate | `ΔmIoU vs D0` `[95% CI]` (p) | `ΔBIoU vs D0` (p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`D0`** | 0 px | 0.855220 | 0.914094 | **0.739820** | 0.879501 | **0.934600** | 0.912164 | 0.0878 | **0.0117** | **0.0654** | 3.92% | baseline | baseline |
| **`D1`** | 1 px | 0.852498 | 0.912745 | 0.737341 | 0.883753 | 0.901379 | 0.944594 | 0.0554 | 0.0142 | 0.0986 | 3.92% | `-0.002722 [-0.008956, +0.003195]` (0.342) | `-0.002479` (0.563) |
| **`D2`** | 2 px | 0.825768 | 0.895929 | 0.696144 | 0.881603 | 0.860547 | 0.958854 | 0.0411 | 0.0176 | 0.1395 | 3.92% | **`-0.029452 [-0.040789, -0.018853]` (0.000)** | **`-0.043675` (0.000)** |
| **`D3`** | 3 px | 0.789255 | 0.871732 | 0.632767 | 0.865225 | 0.815848 | 0.966731 | 0.0333 | 0.0221 | 0.1842 | 7.19% | **`-0.065965 [-0.081724, -0.051076]` (0.000)** | **`-0.107053` (0.000)** |
| **`D5`** | 5 px | 0.723981 | 0.825185 | 0.507677 | 0.682793 | 0.742085 | **0.975074** | **0.0249** | 0.0319 | 0.2579 | 13.07% | **`-0.131239 [-0.153352, -0.109778]` (0.000)** | **`-0.232142` (0.000)** |
| **`D_adapt`** | 0/1/2 | **0.856916** | **0.915288** | 0.739492 | **0.885729** | 0.917714 | 0.931609 | 0.0684 | 0.0157 | 0.0823 | **3.27%** | `+0.001696 [-0.001409, +0.004830]` (0.288) | `-0.000328` (0.930) |

- Note on `D0` sanity alignment: Tier-1 `D0` metrics match the prior `HQ-SAM 2` benchmark in `INSTANCE_MODEL_COMPARISON.csv` bit-exact (`mIoU = 0.855220`, `BIoU = 0.739820`, `BF1 = 0.879501`, `Dice = 0.914094`, `Prec = 0.934600`, `Rec = 0.912164`, `Fail = 0.039216`).
- Direct paired `D2 vs. D1`: Tier-1 mIoU `-0.026730` (`p = 0.000`, CI `[-0.032900, -0.020870]`); Tier-2 mIoU `-0.017826` (`p = 0.000`); Tier-2 single full-GT `-0.013058` (`p = 0.000`). Direct paired `D_adapt vs. D1`: Tier-1 mIoU `+0.004418` (`p = 0.090`).

### 3.2 Boundary Uncertainty Ring & Outside-Bounding-Box Recovery (`N = 153` Tier-1 / `2,352` All)

| Variant | T1 Add. Retained Px (Total / Mean) | T1 Genuine FG Recovered Px | T1 Unwanted BG Introduced Px | T1 Ring FG % (Micro / Macro) | T1 Mean Area Inc. % | T1 Out-of-Box Ring FG / BG Px | All 2,352 Add. Px / Out-of-Box Add. Px |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`D0`** | 0 / 0.0 | 0 | 0 | — | 0.00% | 0 / 0 | 0 / 0 |
| **`D1`** | 130,412 / 852.4 | 72,001 | 58,411 | **55.21% / 50.02%** | +8.19% | **1,680** (76 inst) / 1,511 | 1,714,660 / 64,645 |
| **`D2`** | 254,038 / 1,660.4 | 116,291 | **137,747** | 45.78% / 39.39% | +16.35% | 2,983 (85 inst) / 4,716 | 3,354,604 / 159,284 |
| **`D3`** | 389,986 / 2,548.9 | 146,778 | **243,208** | 37.64% / 31.42% | +25.78% | 4,081 (94 inst) / 10,739 | 5,150,221 / 303,934 |
| **`D5`** | 652,883 / 4,267.2 | 180,690 | **472,193** | 27.68% / 22.71% | +44.86% | 6,275 (99 inst) / 32,137 | 8,618,003 / 751,354 |
| **`D_adapt`** | 191,124 / 1,249.2 | 98,751 | 92,373 | 51.67% / **52.56%** | **+4.20%** | 2,426 (62 inst) / 2,235 | 2,249,804 / 80,554 |

- **Outside-box extension is real and pervasive**: At baseline `D0`, `1,395 / 2,352` masks (`251,770 px`) already extend outside XML boxes, and `109 / 153` (`71.2%`) Tier-1 verified GT masks extend past box coordinates (`32,820 px`, e.g., `fox squirrel` tail in `BOUNDARY_VISUAL_COMPARISONS/outside_bbox_fg_01_ILSVRC2012_val_00049770__box_00.png`).

### 3.3 Supplementary Tier-2 (`N = 2,145`) & Single-Target Full-GT (`N = 420`)

| Variant | Tier-2 Unclipped mIoU | Tier-2 `ΔmIoU vs D0` (p) | Tier-2 BIoU | Tier-2 Ring FG % | Tier-2 Single Full (`N=420`) mIoU | Single Full `ΔmIoU vs D0` (p) | Single Full Ring FG % |
|---|---:|---|---:|---:|---:|---|---:|
| **`D0`** | 0.768541 | baseline | 0.646312 | — | 0.882622 | baseline | — |
| **`D1`** | **0.773251** | **`+0.004710` (0.000)** | **0.652199** | **57.81%** | **0.887601** | **`+0.004978` (0.000)** | **61.07%** |
| **`D2`** | 0.755425 | **`-0.013116` (0.000)** | 0.621229 | 48.83% | 0.874543 | **`-0.008080` (0.000)** | 51.97% |
| **`D3`** | 0.728343 | **`-0.040198` (0.000)** | 0.570765 | 41.43% | 0.850941 | **`-0.031682` (0.000)** | 43.63% |
| **`D5`** | 0.676533 | **`-0.092008` (0.000)** | 0.466446 | 32.58% | 0.802009 | **`-0.080613` (0.000)** | 33.10% |
| **`D_adapt`** | 0.772595 | **`+0.004054` (0.000)** | 0.649693 | 55.49% | 0.887249 | **`+0.004627` (0.000)** | 56.01% |

---

## 4. Object-Size, Thinness & Stratum Analysis (`DILATION_SIZE_ANALYSIS.csv`)

Fixed-pixel expansion introduces **strongly disproportionate background contamination on small and thin objects** because boundary perimeter grows linearly with object scale while interior area scales quadratically (`BOUNDARY_VISUAL_COMPARISONS/boundary_summary_chart.png` Panel C and `small_thin_fail_01_ILSVRC2012_val_00044487__box_00.png` `puck` `204 px`). Note that size strata below (`Small < 4,096 px`, `Medium 4,096–32,767 px`, `Large >= 32,768 px`, `Very Small < 1,024 px`) are grouped by **ground-truth pixel area**, whereas `D_adapt` selects dilation radius strictly from the **predicted undilated mask area** (which leaves all `17` Very Small `< 1,024 px` instances at `r = 0`, while `1` borderline Small GT instance with `pred_area >= 4,096` receives `r = 1`):

| Tier-1 Stratum (`N`, Clusters `G`) | `D0` mIoU / Contam | `D1` `ΔmIoU` (p) / Contam / Ring FG% | `D2` `ΔmIoU` (p) / Contam / Ring FG% | `D_adapt` `ΔmIoU` (p) / Contam |
|---|---|---:|---:|---:|
| **Very Small `< 1,024 px`** (`17 / 15`) | 0.7162 / 18.79% | `-0.0265` / 26.84% / **29.6%** | `-0.0921` / **35.54%** / **20.2%** | `0.0000` (`r=0`) / 18.79% |
| **Small `< 4,096 px`** (`46 / 38`) | 0.7858 / 12.23% | **`-0.018957` (0.028)** / 18.73% / **35.0%** | **`-0.077805` (0.000)** / **26.31%** / **23.5%** | `-0.000762` (0.739) / 12.32% |
| **Medium `4,096–32,767 px`** (`64 / 56`) | 0.8545 / 5.09% | `+0.003917` (0.229) / 7.81% / 51.3% | **`-0.015723` (0.019)** / 11.38% / 40.3% | `+0.003270` (0.307) / 7.80% |
| **Large `>= 32,768 px`** (`43 / 42`) | 0.9306 / 2.61% | **`+0.004766` (0.000)** / 3.42% / **60.7%** | `+0.001840` (0.497) / 4.53% / 52.8% | `+0.001984` (0.468) / 4.49% |
| **Thin Structure** (`61 / 51`) | 0.8013 / 10.93% | `-0.010114` (0.136) / 16.83% / 43.4% | **`-0.061816` (0.000)** / **23.86%** / 33.5% | `-0.001162` (0.675) / 12.78% |
| **Non-Thin** (`92 / 77`) | 0.8910 / 3.63% | `+0.002180` / 5.24% / **60.5%** | `-0.007993` / 7.37% / 51.4% | `+0.003592` / 5.21% |
| **Fur / Feather Fine** (`62 / 54`) | 0.8966 / 5.33% | `-0.007509` / 8.53% / 55.9% | `-0.034327` / 12.29% / 45.8% | `+0.000468` / 6.63% |
| **Tier-1 `multi_overlap_split`** (`45 / 23`) | 0.8475 / 3.40% | `+0.006587` (0.238) / 5.99% / 54.0% | `-0.008332` (0.323) / 9.43% / 43.3% | `+0.004108` (0.158) / 4.80% |

On **Tier-2 unclipped** (`N = 2,145`), the same scale gradient holds: Small (`n = 655`) drops at `D1` (`-0.003619`) and crashes at `D2` (`-0.044560`, `contam = 29.49%`); Medium (`n = 992`) improves at `D1` (`+0.008763`, `52.5%` ring FG); Large (`n = 498`) gains at `D1` (`+0.007592`, **`66.0%` ring FG**) and `D2` (`+0.007615`, `58.4%` ring FG).

---

## 5. Why Morphological Dilation Must Remain Post-Filtering & Minimal

Even when boundary uncertainty capture is desired via `D_adapt`, applying `D1` or `D2` directly on an unfiltered mask inflates small objects by **+15.4% (`D1`) / +31.1% (`D2`)** (`+14.4% / +28.8%` on thin objects) and **+40.8% (`D2`)** on objects `< 1,024 px` while recovering mostly background noise (`20–35%` FG precision). Under fixed radii across all object scales, **`D0` (`0 px`)** strictly maximizes precision and Tier-1 Boundary IoU (`0.739820`) with zero synthetic halo risk; when scale-adaptive expansion is desired for large/medium objects (`>= 4,096 px`), **`D_adapt`** protects small objects with `0 px` while lifting Boundary F1 (`+0.006229, p = 0.026`), lowering failure rate (`3.27%`), and recovering `98,751` edge foreground pixels.

---

## 6. Deliverables Produced in Experiment A

- `BOUNDARY_PRESERVATION_REPORT.md` (this report)
- `DILATION_COMPARISON.csv` (`6` variants × full Tier-1, Tier-2 unclipped/box-clipped, Tier-2 single full-GT, and all-2,352 metrics)
- `PER_INSTANCE_DILATION_RESULTS.csv` (`14,112` rows = `2,352` instances × `6` variants)
- `DILATION_SIZE_ANALYSIS.csv` (`90` rows across Tier-1 and Tier-2 size/thinness/stratum slices)
- `BOUNDARY_PAIRED_BOOTSTRAP_CIS.csv` (`339` clustered paired bootstrap `n_boot=2000` confidence intervals)
- `BOUNDARY_VISUAL_COMPARISONS/` (`boundary_summary_chart.png` + `14` per-instance comparison panels)
