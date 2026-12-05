# Failure Analysis & Error Taxonomy: Box-Guided Foreground Extraction on ImageNet

This document provides a systematic quantitative and qualitative breakdown of segmentation errors and failure modes observed across all 11 evaluated models (2,000 verified ImageNet-S validation images spanning 673 WordNet classes, 3,352 target bounding boxes; 22,000 total model-image runs).

All experimental protocol code and evaluation artifacts are linked directly:
- Benchmark runner & prompt wrappers: [scripts/run_model.py](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/scripts/run_model.py)
- Metric calculation & failure criteria: [scripts/common_metrics.py](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/scripts/common_metrics.py)
- Quantitative per-image & per-class logs: [PER_IMAGE_RESULTS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PER_IMAGE_RESULTS.csv), [PER_CLASS_RESULTS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PER_CLASS_RESULTS.csv)
- Difficult-subset summary table: [DIFFICULT_CASE_COMPARISON.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/outputs/analysis/DIFFICULT_CASE_COMPARISON.csv)
- Qualitative panels: [VISUAL_COMPARISONS/](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS)

---

## 1. Failure Definition and Quantitative Breakdown

Per [scripts/common_metrics.py](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/scripts/common_metrics.py), an image-level segmentation attempt is flagged along two complementary axes:
1. **`empty_or_error` (degenerate mask)**: Runtime exception (`had_error == True`), completely empty prediction (`pred_area_pixels == 0`), or completely saturated full-frame prediction (`pred_area_pixels == width * height`).
2. **`failure` (segmentation failure)**: `empty_or_error == 1` **or** `iou < 0.50`.

Every model completed all 2,000 images with **zero runtime exceptions (`had_error = 0`)**. The breakdown across degenerate predictions, severe misses (`IoU < 0.10`), partial failures (`0.10 <= IoU < 0.50`), and dominant error direction (`FN > FP` under-segmentation vs. `FP > FN` over-segmentation among failed images) is summarized below:

| Model | Empty (`pred=0`) | Full (`pred=H*W`) | Degenerate Rate | Total Failures (`<0.50` or deg.) | Failure Rate | Severe (`IoU < 0.10`) | Partial (`0.10-0.50`) | `FN > FP` Failures | `FP > FN` Failures | Clean `IoU >= 0.90` Count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GrabCut** | 89 | 0 | 4.45% | 668 | 33.40% | 231 | 437 | 392 | 276 | 280 |
| **SAM ViT-H** | 1 | 0 | 0.05% | 215 | 10.75% | 47 | 168 | 93 | 122 | 974 |
| **HQ-SAM** | 0 | 0 | 0.00% | 200 | 10.00% | 23 | 177 | 94 | 106 | 1015 |
| **SAM 2 Large** | 0 | 0 | 0.00% | 196 | 9.80% | 31 | 165 | 107 | 89 | 1013 |
| **SAM 2.1 Large** | 0 | 0 | 0.00% | 196 | 9.80% | 30 | 166 | 91 | 105 | 1028 |
| **HQ-SAM 2** | 0 | 0 | 0.00% | 177 | 8.85% | 20 | 157 | 76 | 101 | **1069** |
| **EfficientViT-SAM-XL1** | 0 | 0 | 0.00% | 193 | 9.65% | 28 | 165 | 62 | 131 | 1027 |
| **SAM 3 (PVS)** | 0 | 2* | 0.10%* | 181 | 9.05% | 27 | 152 | 83 | 98 | 1049 |
| **SAM 3 (PCS)** | 5 | 0 | 0.25% | 222 | 11.10% | 50 | 172 | 127 | 95 | 924 |
| **SAM 3.1 (PCS)** | 43 | 0 | 2.15% | 277 | 13.85% | 89 | 188 | 188 | 89 | 893 |
| **SAM 3.1 (PVS)** | 0 | 0 | 0.00% | **169** | **8.45%** | 23 | 146 | 70 | 99 | 1050 |

*\*Important diagnostic note on SAM 3 (PVS):* The 2 `pred == H*W` triggers occurred on [ILSVRC2012_val_00003799](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PER_IMAGE_RESULTS.csv) (`dishwasher`, GT foreground fills `99.73%` of image, `IoU = 0.9973`) and `ILSVRC2012_val_00037699` (`prison`, GT foreground fills `99.82%` of image, `IoU = 0.9982`). Neither was an actual IoU failure (`IoU > 0.997`), meaning `SAM 3 (PVS)` had **zero catastrophic degenerate collapses** alongside `HQ-SAM`, `SAM 2 Large`, `SAM 2.1 Large`, `HQ-SAM 2`, `EfficientViT-SAM-XL1`, and `SAM 3.1 (PVS)` (`0.00%` true collapse rate). Conversely, `SAM ViT-H` produced `1` true empty mask (`ILSVRC2012_val_00025879`, `n01983481 American lobster`, `IoU = 0.000`).

---

## 2. Clean vs. Difficult Subset Performance & Difficult-Case Failure Rates

Across the 2,000 manifest images, only **65 images (3.25%)** carry zero difficult-case attribute flags (`any_diff == False`). On those clean single-object images, every SAM model achieves **0.912–0.936 mIoU** and **0.00%–1.54% failure rate** (`GrabCut` lags at `0.8062 mIoU`, `7.69%` failure). Practically all benchmark failures occur in the **1,935 images (96.75%)** carrying one or more structural challenges:

| Difficult Subset | Images (`n`) | GrabCut | SAM ViT-H | HQ-SAM | SAM 2 L | SAM 2.1 L | HQ-SAM 2 | EffViT-XL1 | SAM 3 PVS | SAM 3 PCS | SAM 3.1 PCS | SAM 3.1 PVS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small foreground (`<5%` area) | 410 | 59.51% | 17.80% | 17.56% | 15.85% | 16.10% | 16.59% | 19.76% | **15.37%** | 17.56% | 21.71% | 16.34% |
| Large foreground (`>40%` area) | 402 | 17.66% | 10.45% | 8.46% | 11.44% | 10.45% | 6.97% | 6.47% | 7.71% | 12.94% | 18.16% | **5.47%** |
| Multiple target boxes (`>=2`) | 576 | 40.62% | 16.49% | 16.32% | 14.93% | 15.10% | 14.76% | 15.62% | 14.24% | 17.01% | 19.97% | **14.06%** |
| Multiple different categories | 324 | 50.00% | 21.60% | 21.91% | 21.91% | 21.30% | 20.99% | 20.99% | 19.14% | 21.60% | 23.15% | **18.21%** |
| Similar FG/BG colors | 688 | 49.71% | 12.65% | 12.94% | 12.50% | 12.06% | 11.34% | 11.63% | 10.90% | 13.52% | 16.42% | **10.32%** |
| Camouflaged objects | 292 | 39.04% | 11.30% | 13.36% | 12.33% | 11.30% | 9.93% | **8.56%** | 9.59% | 13.36% | 17.12% | 8.90% |
| Complex / cluttered background | 499 | 41.88% | 11.42% | 10.62% | 11.02% | 10.82% | 10.02% | 10.22% | 9.82% | 11.62% | 14.83% | **9.42%** |
| Thin object structures | 589 | 61.29% | 16.64% | 15.96% | **13.92%** | 14.77% | 14.43% | 18.00% | **13.92%** | 14.60% | 17.15% | 14.09% |
| Fur, hair, feathers & fine edges | 644 | 18.79% | 4.81% | 4.19% | 3.88% | 4.19% | **3.57%** | **3.57%** | 3.73% | 5.12% | 9.16% | 4.04% |
| Partially occluded objects | 690 | 42.32% | 16.81% | 15.94% | 15.22% | 15.51% | 14.64% | 15.51% | 14.06% | 15.36% | 18.41% | **13.91%** |
| Objects touching image boundary | 902 | 30.93% | 11.97% | 10.53% | 10.42% | 10.64% | 8.98% | 9.76% | 9.20% | 12.42% | 16.52% | **8.43%** |

*Table values: Failure rate (`IoU < 0.50` or degenerate mask). Mean IoU and Boundary IoU per subset are reported in [DIFFICULT_CASE_COMPARISON.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/outputs/analysis/DIFFICULT_CASE_COMPARISON.csv).*

---

## 3. Model-Family Specific Failure Conditions

### 3.1 OpenCV GrabCut (GMM + Graph-Cut Baseline)
- **Failure mechanism**: GrabCut initializes Gaussian Mixture Models strictly from color histograms inside vs. outside the bounding box and minimizes a boundary-length energy term.
- **Collapse onto empty masks (`89 / 2,000 = 4.45%`)**: Compared to the overall dataset distribution, GrabCut's empty predictions are strongly concentrated in **cluttered backgrounds (`71.9%` vs. `24.9%` overall)**, **similar FG/BG colors (`59.6%` vs. `34.4%`)**, **small objects (`55.1%` vs. `20.5%`, mean `fg_ratio = 0.096` vs. `0.237`)**, and **thin structures (`53.9%` vs. `29.4%`)**. When background textures inside a slightly loose box match outside colors—or when thin objects cover a tiny minority of box pixels—the background GMM absorbs the entire interior (`harmonica` `0.000 mIoU`, `maypole` `0.011 mIoU`, `spotted salamander` `0.023 mIoU`, `ILSVRC2012_val_00036583 panpipe` `IoU = 0.000`, `ILSVRC2012_val_00029533 sewing machine` `IoU = 0.000`).
- **Camouflage & low-contrast dropout**: On [difficult_camouflaged_ILSVRC2012_val_00022185.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/difficult_camouflaged_ILSVRC2012_val_00022185.png) (`ram`, `FG = 82.9%`), GrabCut drops the right fleece half completely (`FGLoss = 54.65%`, `BGLeak = 42.14%`, `IoU = 0.417`) while every SAM variant scores `0.949–0.968 IoU`.

### 3.2 SAM 3 (PCS) and SAM 3.1 (PCS) — Detector-Coupled Empty Masks & Boundary Erosion
Unlike point/box-conditioned interactive decoders (PVS), **Promptable Concept Segmentation (`SAM 3 (PCS)` and `SAM 3.1 (PCS)`)** maps a geometric box prompt through a concept/presence-scored object detector (`"visual"` token + detection threshold / `output_prob_thresh=0.5`):
- **Empty-prediction failures (`SAM 3.1 (PCS)`: `43` empty masks / `2.15%`; `SAM 3 (PCS)`: `5` empty masks / `0.25%`)**: Whereas interactive decoders always return a mask aligned to the box geometry, PCS returns `0` pixels whenever no candidate proposal clears its presence/confidence gate. Notably, `SAM 3.1 (PCS)`'s `43` empty masks have higher mean `fg_ratio` (`0.3539` vs. `0.2372` overall) and skew disproportionately toward **objects touching boundaries (`62.8%` vs. `45.1%`)**, **large objects (`37.2%` vs. `20.1%`)**, and **small objects (`32.6%` vs. `20.5%`)**—indicating detector suppression on extreme-scale or heavily truncated boxes (e.g., `ILSVRC2012_val_00010156 jacamar`, `ILSVRC2012_val_00034901 chambered nautilus`, `ILSVRC2012_val_00000547 goose`, `ILSVRC2012_val_00029447 orange`).
- **Selective dropout on large/textured interiors**: In [difficult_large_ILSVRC2012_val_00002577.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/difficult_large_ILSVRC2012_val_00002577.png) (`loudspeaker`, 7 boxes), `SAM 3 (PCS)` completely omits the dark center subwoofer (`IoU = 0.449`, `FGLoss = 55.0%`), whereas every other SAM variant reaches `0.934–0.951 IoU`. Similarly, in [random_02_ILSVRC2012_val_00031272.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/random_02_ILSVRC2012_val_00031272.png) (`organ`, 6 boxes), `SAM 3 (PCS)` (`IoU = 0.770`, `B-IoU = 0.096`, `FGLoss = 22.9%`) and `SAM 3.1 (PCS)` (`B-IoU = 0.353`, `FGLoss = 3.8%`) fracture large textured surfaces with internal holes (`HQ-SAM 2` achieves `0.981 IoU`, `0.782 B-IoU`).
- **Multi-box degradation**: On `>= 2` target boxes (`n = 576`), `SAM 3.1 (PCS)` failure rate rises to `19.97%` (`mIoU = 0.7173`) vs. `14.06%` for `SAM 3.1 (PVS)` (`mIoU = 0.7668`) and `14.76%` for `HQ-SAM 2` (`mIoU = 0.7714`).
- **Unexpected PCS strength (distractor rejection)**: When the target object sits *behind* a sharper foreground distractor inside the same box, PCS's semantic/concept filtering can reject the distractor! In [failure_04_hq_sam2_ILSVRC2012_val_00003137.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_04_hq_sam2_ILSVRC2012_val_00003137.png) (`rapeseed`, a highway guardrail crosses a yellow rapeseed field inside the box), **every PVS/SAM1/SAM2 model** locks onto the metal guardrail (`IoU = 0.000–0.004`, `FGLoss = 98.9%–100.0%`), whereas **`SAM 3 (PCS)`** ignores the guardrail and segments the yellow rapeseed (`IoU = 0.646`, `FGLoss = 24.0%`, `BGLeak = 0.29%`). Likewise in [difficult_small_ILSVRC2012_val_00028560.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/difficult_small_ILSVRC2012_val_00028560.png) (`wok`), `SAM 3.1 (PCS)` rejects both campfire smoke and a secondary non-target pot (`IoU = 0.823`, `BGLeak = 0.46%`), where `HQ-SAM 2` fails (`IoU = 0.446`, `BGLeak = 4.79%`).

### 3.3 SAM ViT-H & EfficientViT-SAM-XL1 — Thin Structure & Leakage Trade-offs
- **Thin structures & small objects**: `SAM ViT-H` exhibits `16.64%` failure rate on thin structures (`mIoU = 0.7173`) and `17.80%` on small objects (`0.7258`). `EfficientViT-SAM-XL1` suffers the highest neural failure rates on small objects (`19.76%`, `mIoU = 0.7126`) and thin structures (`18.00%`, `mIoU = 0.7121`, `B-IoU = 0.6616`). In [random_01_ILSVRC2012_val_00047074.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/random_01_ILSVRC2012_val_00047074.png) (`four-poster`), `SAM ViT-H` and `EfficientViT-SAM-XL1` drop almost the entire thin wooden bedframe (`FGLoss = 99.25%` and `98.15%`, vs. `11.53%` for `HQ-SAM 2`).
- **Lightweight decoder over-segmentation (`FP > FN` bias)**: `EfficientViT-SAM-XL1` has the highest overall neural `BG leakage` (`3.38%`, `p = 0.000` worse than `HQ-SAM 2` `2.68%` and `SAM 2 Large` `2.23%`), and `131` of its `193` failures (`67.9%`) have `FP > FN`—reflecting distilled global token representations with weaker local background suppression around tight object boundaries (`IoU = 0.389` on [random_04_ILSVRC2012_val_00030621.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/random_04_ILSVRC2012_val_00030621.png) `ski`, spilling onto skier boots). Yet ironically, it excels on large camouflaged interiors (`0.8278 mIoU` on `diff_camouflaged`, `0.8729 mIoU` on `diff_large`, `0.927 IoU` on [difficult_multi_category_ILSVRC2012_val_00044162.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/difficult_multi_category_ILSVRC2012_val_00044162.png) `radiator`).

### 3.4 SAM 2 Large / SAM 2.1 Large / HQ-SAM 2 / SAM 3 (PVS) / SAM 3.1 (PVS) — Boundary Precision vs. Distractor & Co-Category Confusion
- **Standard SAM 2 / 2.1 under-segmentation on large interiors & fine edges**: Without HQ early-layer feature fusion, `SAM 2 Large` (`11.44%` failure, `0.5428` B-IoU) and `SAM 2.1 Large` (`10.45%` failure, `0.5415` B-IoU) omit fine foreground details on `diff_large` (`FGLoss = 15.55%` / `14.98%`), whereas `HQ-SAM 2` reduces `diff_large` failure rate to `6.97%` (`FGLoss = 11.02%`) and raises Boundary IoU by `+4.85 pp` to `0.5900`.
- **SAM 3 (PVS) / SAM 3.1 (PVS) boundary softness**: `SAM 3.1 (PVS)` achieves the **lowest overall failure rate (`8.45%`)** and leads `diff_multi_category` (`0.7300 mIoU`, `18.21%` failure), `diff_large` (`5.47%` failure), `diff_partially_occluded` (`13.91%`), and `diff_touch_boundary` (`8.43%`). However, resizing directly to `1008x1008` without an HQ early-layer skip refinement module caps its Boundary IoU at `0.6558`—significantly below `SAM 3 (PVS)` (`0.6687`, `p = 0.000`) and `-2.69 pp` behind `HQ-SAM 2` (`0.6827`, `p = 0.000`).
- **HQ-SAM 2 failure profile (`n = 177`)**: Among `HQ-SAM 2`'s 177 failures, **101 (57.1%)** involve partial occlusion, **85 (48.0%)** thin structures, **78 (44.1%)** similar foreground/background colors, **68 (38.4%)** small objects, and **68 (38.4%)** multi-category scenes (`53` have `other_fg_in_box_ratio > 0.05`, meaning a non-target annotated category occupies >5% of the prompt box area!). Of `HQ-SAM 2`'s `20` catastrophic (`IoU < 0.10`) failures, `9` (45%) are multi-category box collisions. Rarely, HQ high-resolution refinement also pulls faint steam/smoke or nearby reflections (`difficult_small_ILSVRC2012_val_00028560.png` `wok`, `BGLeak = 4.79%`).

---

## 4. Visual Root-Cause Catalogue (Non-Cherry-Picked Inspection)

Direct pixel-level inspection of all 6 worst-case `HQ-SAM 2` failure panels (`failure_01`–`failure_06`), randomly sampled panels, and difficult-subset panels isolates four distinct failure archetypes:

| Visual Panel | Target Class (`WNID`) | Boxes & FG% | Measured IoU Range (SAM / GrabCut) | Root Cause & Visual Mechanism |
|---|---|---|---|---|
| [failure_01_hq_sam2_ILSVRC2012_val_00011705.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_01_hq_sam2_ILSVRC2012_val_00011705.png) | `oxcart` (`n03868242`) | 3 boxes, `1.0%` | SAM: `0.0001–0.0012` / GrabCut: `0.0017` | **Co-category dominance inside box**: Three ImageNet XML boxes enclose the draft oxen (labeled `other_fg` orange in ImageNet-S), while the `oxcart` wooden shafts cover only `1.0%`; all models segment the dominant oxen (`FGLoss = 93.6%–99.7%`). |
| [failure_02_hq_sam2_ILSVRC2012_val_00009733.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_02_hq_sam2_ILSVRC2012_val_00009733.png) | `viaduct` (`n04532670`) | 2 boxes, `12.9%` | SAM: `0.0000–0.0249` / GrabCut: `0.2338` | **Box-induced foreground distractor**: Boxes frame a nearer modern concrete parapet wall and foreground train car directly overlapping the distant masonry viaduct arches (`orange` train on top); every SAM model locks onto the foreground concrete wall (`FGLoss = 90.4%–100.0%`). |
| [failure_03_hq_sam2_ILSVRC2012_val_00039549.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_03_hq_sam2_ILSVRC2012_val_00039549.png) | `spotlight` (`n04286575`) | 1 box, `0.1%` | SAM: `0.0000–0.0044` / GrabCut: `0.0021` | **Loose box context mismatch**: XML box covers the entire blue-lit guitarist and beam cone (`orange` non-target GT), whereas ImageNet-S GT marks only the tiny `0.1%` ceiling light fixture at the top. Models segment either the guitarist or the beam cone (`BGLeak` up to `33.96%`). |
| [failure_04_hq_sam2_ILSVRC2012_val_00003137.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_04_hq_sam2_ILSVRC2012_val_00003137.png) | `rapeseed` (`n11879895`) | 1 box, `1.6%` | PVS/SAM1/2: `0.000–0.004` / **SAM 3 (PCS): `0.6461`** | **Occluding sharp foreground bar**: A steel highway guardrail slices horizontally through the box in front of yellow rapeseed flowers. Interactive box prompts latch 100% onto the guardrail; **only `SAM 3 (PCS)` rejects the bar** to recover the distant yellow field. |
| [failure_05_hq_sam2_ILSVRC2012_val_00029447.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_05_hq_sam2_ILSVRC2012_val_00029447.png) | `orange` (`n07747607`) | 4 boxes, `36.1%` | SAM: `0.0063–0.0080` / GrabCut & `SAM 3.1 (PCS)`: `0.0000` | **Instance-vs-Semantic GT annotation mismatch**: A harvester dumps hundreds of oranges (`36.1%` semantic GT), while ImageNet XML annotated only **4 tiny bottom-left oranges**; SAM models accurately extract those 4 fruits (`BGLeak = 0.00%`) yet score `<0.01 IoU` vs. pile GT. |
| [failure_06_hq_sam2_ILSVRC2012_val_00028476.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_06_hq_sam2_ILSVRC2012_val_00028476.png) | `maypole` (`n03733131`) | 1 box, `1.5%` | SAM: `0.0015–0.0083` / GrabCut: `0.0101` | **Annotation boundary discrepancy**: XML box frames the colorful hanging streamers and holders on the right, whereas ImageNet-S GT traces solely the bare horizontal wooden pole running left outside the box. |
| [random_01_ILSVRC2012_val_00047074.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/random_01_ILSVRC2012_val_00047074.png) | `four-poster` (`n03388549`) | 1 box, `3.1%` | SAM: `0.0007–0.0863` / GrabCut: `0.0394` | **Part-whole semantic ambiguity**: Prompt box covers bedposts + mattress (`other_fg` orange). All models include the mattress (`BGLeak = 22.3%–36.8%`); `HQ-SAM 2` recovers thin posts best (`FGLoss = 11.5%`) vs. `SAM ViT-H` (`99.3%`) and `EfficientViT` (`98.2%`). |
| [difficult_thin_structure_ILSVRC2012_val_00029533.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/difficult_thin_structure_ILSVRC2012_val_00029533.png) | `sewing machine` (`n04179913`) | 3 boxes, `1.5%` | SAM: `0.3753–0.4662` / GrabCut: `0.0000` | **Incomplete multi-instance GT**: XML provides 3 valid boxes across 3 shop sewing machines, while ImageNet-S GT masked only the bottom-center unit; SAM models cleanly extract all 3 (`FGLoss = 5.7%–12.8%`). |
| [difficult_multi_category_ILSVRC2012_val_00044162.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/difficult_multi_category_ILSVRC2012_val_00044162.png) | `radiator` (`n04040759`) | 1 box, `25.9%` | **EffViT: `0.9274`**, `SAM 3 PCS: 0.8981` vs. `HQ-SAM: 0.4411`, `SAM 3.1 PCS: 0.2426` | **Central non-target occluder (cat)**: Orange cat lies centered over white radiator slats. `HQ-SAM` (`BGLeak = 33.1%`) and `GrabCut` (`59.2%`) absorb the cat/pad; `EfficientViT-SAM-XL1` (`BGLeak = 0.19%`) and `SAM 3 (PCS)` (`0.01%`) carve cleanly around the cat. |

---

## 5. Class-Level Failure Extremes (`n >= 3` Evaluated Images)

Across 673 WordNet classes in [PER_CLASS_RESULTS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PER_CLASS_RESULTS.csv), the lowest-performing classes reflect structural combinations of thin skeletal geometry and box-to-GT category granularity conflicts rather than random noise:

- **Hardest Classes for `HQ-SAM 2` (`n >= 3`)**: `maypole` (`n=8`, `mIoU 0.2711`, fail `75.0%`), `oxcart` (`n=5`, `0.2985`, fail `80.0%`), `knot` (`n=4`, `0.3472`, fail `75.0%`), `swing` (`n=3`, `0.3728`, fail `66.7%`), `prison` (`n=3`, `0.3995`, fail `100.0%`), `hermit crab` (`n=5`, `0.4080`, fail `80.0%`), `ski` (`n=7`, `0.4464`, fail `71.4%`), `organ` (`n=4`, `0.4482`, fail `75.0%`), `four-poster` (`n=11`, `0.4504`, fail `54.5%`), and `aircraft carrier` (`n=3`, `0.4555`, fail `33.3%`). (Among `n=2` classes, `joystick` scored `0.1959` due to high foreground loss `0.8039`).
- **Hardest Classes for `GrabCut` (`n >= 3`)**: `harmonica` (`n=3`, `0.0000 mIoU`, `100%` fail), `maypole` (`n=8`, `0.0111`, `100%` fail), `spotted salamander` (`n=3`, `0.0228`, `100%` fail), `harvestman` (`n=4`, `0.0669`, `100%` fail), and `hatchet` (`n=3`, `0.0862`, `100%` fail).
- **Operational Implication for Large-Scale Extraction**: Approximately half of the ~8.5%–8.9% residual `<0.50` IoU failures in `HQ-SAM 2` and `SAM 3.1 (PVS)` trace directly to *ImageNet box-vs-semantic-GT ambiguity* (loose boxes enclosing occluding co-categories or incomplete instance box coverage) rather than decoder failure—confirmed by the `0.00%` failure rate on clean single-object scenes. Where co-occurring occluders exist inside a box, PVS/SAM models prioritize the most contiguous frontmost object filling the box geometry, whereas PCS detector modes occasionally filter distractors (`rapeseed`, `wok`) at the cost of significantly higher empty-mask dropouts (`2.15%` in `SAM 3.1 (PCS)`).
