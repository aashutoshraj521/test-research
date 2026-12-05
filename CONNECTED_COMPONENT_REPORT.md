# Connected-Component Detection, Semantic Component Filtering & Combined Pipeline Report

**Stage**: Preprocessing Validation (Experiments B & C, Largest-Component Audit, `C0–C3` Comparison, Combined `C0–C3 × D0–D_adapt` Interaction)  
**Segmentation Baseline Reused**: Frozen `HQ-SAM 2` (`sam2.1_hq_hiera_large.pt`, `logits > 0.5`, BBox-prompted, `1,000` images / `2,352` instances; no re-inference needed)  
**Primary Ground Truth**: `153` visually verified Tier-1 instances (`128` images: `55 single_clean`, `53 multi_disjoint`, `45 multi_overlap_split` [gradient watershed + visual verification])  
**Supplementary Evidence**: `2,145` valid Tier-2 instances (`996` images; `420` isolated single-target full-GT images) + `209` manually reviewed secondary component reference labels (`127` images, strict image-grouped split)

---

## 1. Executive Summary

1. **Multi-component fragmentation is common (`33.29%` of instances), heavily skewed toward tiny speckles, and essential to preserve under occlusion**: Strictly **1-pixel 8-connected** decomposition of the `2,352` undilated `HQ-SAM 2` masks yields **`11,366` components** (`2,352` primary `C1` references and **`9,014` secondary components** across `783` multi-component instances). Most secondary fragments (`7,093 / 9,014 = 78.7%`) are `< 10 px` (`3,660` are single-pixel speckles), while `1,180` are `>= 25 px` and `634` are `>= 100 px`.
2. **Naive keep-largest filtering (`C1`) causes statistically significant foreground destruction**: Dropping all secondary components degrades Tier-2 valid mIoU by **`-0.013684`** (`p = 0.000`, `fail rate: 10.82% -> 13.19%`), Tier-2 multi-component (`n = 740`) by **`-0.039664`** (`p = 0.000`, `fail rate: 18.11% -> 25.00%`), and clean single-target full-GT (`n = 420`) by **`-0.017715`** (`p = 0.000`). On Tier-1 multi-component instances (`n = 44`), `C1` increases FG loss (`11.82% -> 14.67%`) and doubles failure rate (`4.55% -> 9.09%`).
3. **Largest-Component Audit (`LARGEST_COMPONENT_AUDIT.csv`) proves `C1` itself cannot be assumed clean**: GT-overlap auditing of all `2,352` reference components (paired with visual verification of all `153` Tier-1 instances and `36` top-flagged `C1` audit panels) shows **`90.20%` (`138 / 153`)** Tier-1 and **`81.77%` (`1,754 / 2,145`)** Tier-2 valid `C1` regions are clean `VALID_TARGET_OBJECT`. Remaining defects (`161` `PARTIAL_TARGET_UNDERSEGMENTED`, `155` `COMBINATION_TARGET_AND_UNWANTED`, `58` `INCORRECT_SEGMENTATION_REGION`, `17` `NEIGHBORING_OBJECT` in Tier-2 valid) occur inside `C1` itself and cannot be resolved by secondary-component filtering alone. Automated QC flags (`117 / 2,352 = 4.97%`) prioritize low-confidence (`conf < 0.70`), tied, or fragmented instances for downstream review.
4. **Frozen DINOv2 ViT-g/14 (`C2`) provides conservative similarity filtering (`tau_sim = 0.300`) with clear, documented domain limits**:
   - **Masked foreground patch pooling vs. CLS ablation**: Masked patch pooling (`C2`) retains **`98.14%` of genuine secondary foreground pixels** across all `204` unambiguous manual references (`91.67%` component recall), whereas the CLS-token ablation collapses to `50.55%` pixel recall (`19.44%` component recall) due to neutral padding dilution.
   - **Background vs. Co-occurring Same-Class Failure**: On `genuine_target_part` vs. `unwanted_background` (`n = 191`), `C2` reaches `AUROC = 0.6913` (`C3` sim+geom reaches `0.7896`). However, on `genuine_target_part` vs. `other_object` (`n = 121`), `C2` drops to `AUROC = 0.3625` (`100%` FAR at `0.300`) because visually similar peer objects (e.g., adjacent knife blades in a `cleaver` box, `cos_sim = 0.922`; adjacent `strawberry`, `0.715`) have *higher* DINOv2 similarity to `C1` than occluded or distinct parts of the target itself (e.g., `frilled lizard` tail tip `0.233`, `liner` mast `0.250`).
   - **Small components (`< 25 px`)**: DINOv2 similarity offers minimal discrimination below `25 px` (on all `483` Tier-1 secondary components dominated by speckles, `AUROC = 0.4876`, vs. `0.6438` for `>= 25 px`).
5. **Combined Pipeline Interaction & Selection**:
   - Even `D1` applied *before* connected-component analysis artificially merges **`30 / 44` (`68.2%`)** Tier-1 and **`502 / 740` (`67.8%`)** Tier-2 multi-component instances. Connected-component analysis and filtering **must run strictly on undilated masks**.
   - Guarded dilation (`dilated & ~rejected_mask`) guarantees `0` re-introduced rejected pixels (unlike naive dilation, which re-introduces up to `728 px` Tier-1 / `10,340 px` Tier-2 at `D5`).
   - **Recommended fixed-radius configuration**: **`C2 + D0`** (conservative DINOv2 masked-similarity filtering `tau_sim = 0.300` + `0 px` expansion: Tier-1 `mIoU = 0.855295`, `BIoU = 0.739997`, `BF1 = 0.879794`, `fail = 3.92%`), paired with QC flags for `C1` audit, `< 25 px` fragments, and uncertainty-band (`[0.26, 0.34)`) review. If scale-adaptive dilation is enabled, **`C2 + D_adapt`** (`0/1/2 px`) achieves the best overall Tier-1 (`0.857098`, `fail = 3.27%`) and Tier-2 (`+0.004030, p = 0.000`) performance.

---

## 2. Experiment B: Disconnected Component Detection & Reference Selection

### 2.1 Connectivity & Measurement Protocol (`scripts/analyze_components.py`)

- **Input**: Undilated binary `HQ-SAM 2` instance masks (`outputs/instance_eval/masks/<instance_id>.png`). No dilation, closing, or hole filling is applied prior to connected-component extraction.
- **Connectivity**: Strict **1-pixel 8-connectivity** (`cv2.connectedComponents(..., connectivity=8)`). Spatial proximity (`2 px` and `3 px` morphological proximity flags `within_2px_of_ref`, `within_3px_of_ref`) is recorded strictly as diagnostic metadata rather than used to merge components.
- **Primary Reference `C1` Policy**: Rank components primarily by `component_area_within_target_box` (pixels intersecting `[x1, y1, x2, y2]`), tie-breaking by total pixel area; preserve the **entire full predicted mask** of `C1` (including pixels extending outside the box).
  - Across all `2,352` instances, `C1` selected by in-box area differs from global largest area in only **`1 / 2,352` (`0.04%`)** instance (`ref_differs_from_global_largest = 1`), and `ref_zero_in_box = 0`.

### 2.2 Disconnected Component Statistics (`COMPONENT_METADATA.csv`)

| Slice | Instances | Multi-Comp Instances (`>=2`) | Total Components | Secondary Components (`C2..Cn`) | Sec Area `< 10 px` | Sec Area `< 25 px` | Sec Area `>= 25 px` | Sec Area `>= 100 px` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All Instances** | 2,352 | **783 (33.29%)** | **11,366** | **9,014** | 7,093 (78.69%) | 7,834 (86.91%) | 1,180 (13.09%) | 634 (7.03%) |
| **Tier-1 Verified** | 153 | 44 (28.76%) | 636 | 483 | 373 (77.23%) | 422 (87.37%) | 61 (12.63%) | 37 (7.66%) |
| **Tier-2 Valid** | 2,145 | 740 (34.50%) | **10,789** | **8,644** | 6,786 (78.51%) | 7,506 (86.83%) | 1,138 (13.17%) | 610 (7.06%) |

- **`3,660 / 9,014` (`40.60%`)** of all secondary components are **`1 px` isolated boundary speckles**.
- Recorded per-component fields (`80` columns in `PER_COMPONENT_RESULTS.csv`): `component_id`, `component_area_px`, `component_bbox_xyxy_json`, `component_centroid_x/y`, `relative_component_area`, `largest_component_fraction`, `distance_from_ref_px`, `within_2px_of_ref`, `within_3px_of_ref`, `overlap_with_target_box_ratio`, `overlap_with_neighbor_box_ratio`, `touches_image_boundary`, `is_reference`.

---

## 3. Largest-Component (`C1`) Visual Audit & Quality-Control Flags (`LARGEST_COMPONENT_AUDIT.csv`)

We visually inspected all `153` Tier-1 instances (`tier1_qa_sheets/sheet_01..14.png`) plus the top `36` Tier-1/worst-precision flagged `C1` cases (`outputs/instance_eval/lca_audit_sheets/lca_audit_01..04.png`), paired with deterministic geometric and ground-truth overlap auditing across all `2,352` instances:

| Audit Category | Tier-1 Verified (`N=153`) | Tier-2 Valid (`N=2,145`) | Annotation Mismatch (`N=207`) | All Instances (`N=2,352`) | Meaning & Primary Root Cause |
|---|---:|---:|---:|---:|---|
| **`VALID_TARGET_OBJECT`** | **138 (90.20%)** | **1,754 (81.77%)** | 0 | **1,754 (74.57%)** | Clean primary target region |
| **`COMBINATION_TARGET_AND_UNWANTED`** | 9 (5.88%) | 155 (7.23%) | 0 | 155 (6.59%) | `C1` merges target + person/background/peer (e.g., `umbrella + woman`) |
| **`PARTIAL_TARGET_UNDERSEGMENTED`** | 5 (3.27%) | 161 (7.51%) | 0 | 161 (6.85%) | `C1` misses significant occluded/thin target parts |
| **`INCORRECT_SEGMENTATION_REGION`** | 1 (0.65%) | 58 (2.70%) | 0 | 58 (2.47%) | `C1` locks onto wrong region inside/near box |
| **`NEIGHBORING_OBJECT`** | 0 (0.00%) | **17 (0.79%)** | 0 | 17 (0.72%) | `C1` locks onto peer object (mostly misboxed ILSVRC2012 XMLs, e.g., `hamster`/`guinea pig`, `warplane`/`aircraft carrier`, `joystick`/`remote control`) |
| **`ANNOTATION_MISMATCH_EXCLUDED`** | 0 | 0 | 207 | 207 (8.80%) | Excluded upstream XML/ImageNet-S class mismatch |

- **Tier-1 Stratum Breakdown**: `single_clean`: `53 / 55` `VALID` (`2` `COMBINATION`); `multi_disjoint`: `44 / 53` `VALID` (`7 COMBINATION`, `1 INCORRECT`, `1 PARTIAL`); `multi_overlap_split`: `41 / 45` `VALID` (`4 PARTIAL`).
- **Automated Quality-Control Flags (`ref_qc_review_flag = 1`)**: Flags **`117 / 2,352` (`4.97%`)** instances using `analyze_components.py`'s non-mutually-exclusive triggers: `LOW_HQSAM2_CONF_LT70` (`conf < 0.70`, `95` total), `LARGEST_COMP_FRAC_LT50` (`C1 < 50%` of total mask, `23`), `NEAR_TIE_WITH_SECONDARY` (`C2 >= 0.80 * C1` in-box or total area, `22`), `REF_DIFFERS_FROM_GLOBAL_LARGEST` (`1`), plus zero-hit safety guards `REF_ZERO_IN_TARGET_BOX` (`0`), `REF_LOW_BOX_OVERLAP_LT50` (`0`), and `REF_PEER_BOX_OR_OBJECT_INTRUSION` (`>= 25%` exclusive peer box or `>= 1` disjoint peer GT object, `0`). These flags capture `95 / 598` all non-`VALID` / mismatch instances (`72 / 391` non-`VALID` Tier-2 instances). Crucially, **`COMBINATION_TARGET_AND_UNWANTED` (`155`)** errors occur inside a single merged `C1` mask (see `COMPONENT_VISUAL_COMPARISONS/lca_fail_umbrella_ILSVRC2012_val_00015275__box_01.png`) and require downstream QC or peer-exclusion rather than disconnected-component filtering.

---

## 4. Experiment C: Semantic Feature Extraction & Similarity Threshold Calibration

### 4.1 Frozen DINOv2 ViT-g/14 Specification (`outputs/instance_eval/dinov2_run_meta.json`)

| Parameter | Exact Value Recorded |
|---|---|
| **Architecture & Variant** | `vit_giant_patch14_dinov2.lvd142m` (frozen, zero gradient updates) |
| **Checkpoint** | `checkpoints/vit_giant_patch14_dinov2.safetensors` (`4,545,971,222` bytes) |
| **Checkpoint SHA-256** | `949077749c7a414f3443a007cf021d085bc11deb0b08959a6e32e170b1e8e359` |
| **Parameters / Embed Dim** | `1,136,479,232` parameters / `1536`-D (`patch_size = 14`, `num_prefix_tokens = 1`) |
| **Input Resolution & Grid** | `518 × 518` RGB (`37 × 37` spatial patch grid = `1,369` patch tokens) |
| **Crop & Masking** | Tight component bounding box -> normalized ImageNet RGB (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`) -> background & **other disconnected components** set strictly to `0.0` in normalized space (ImageNet mean RGB) |
| **Aspect Ratio Preservation** | Longest side scaled to `518` (`cv2.INTER_AREA` downscale, `cv2.INTER_CUBIC` upscale), centered zero-padding to `518 × 518` |
| **Pooling & Similarity** | **Masked Patch Pooling**: foreground-fraction weighted average over `37 × 37` patch tokens + L2 norm (`CLS` token saved separately for ablation). Direct cosine similarity `dot(f(C1), f(Ci))` with zero transitive chaining (`C2 -> C3` forbidden). |
| **Small Component Handling** | Weight fallback to `patch_max` then center patch if sum `< 1e-6`; `< 25 px` (`7,834` components) explicitly flagged `insufficient_visual_info_lt25px = 1` |
| **Software & Runtime** | `timm 1.0.31`, `torch 2.10.0+cu128`, `bfloat16` autocast + `float32` pooling, `NVIDIA RTX 4000 Ada Generation` (`Peak VRAM = 6,881.4 MB`, **`1,131.0 s`** for `11,366` components) |

### 4.2 Manual Reference Subset (`COMPONENT_REFERENCE_ANNOTATIONS.csv`)

Visual inspection of `21` component QA contact sheets (`outputs/instance_eval/component_qa_sheets/comp_qa_01..21.png`) produced **`209` manually verified secondary component labels** across **`127` source images**, partitioned with a **strict image-grouped split** (zero source-image overlap between splits):

| Split | Images | Total | `genuine_target_part` | `unwanted_background` | `other_object` | `ambiguous` |
|---|---:|---:|---:|---:|---:|---:|
| **`calibration`** | 65 | 117 | 58 | 50 | 8 | 1 |
| **`held_out_eval`** | 62 | 92 | 50 | 33 | 5 | 4 |
| **Combined** | **127** | **209** | **108** | **83** | **13** | **5** |

Difficult stress-test tags represented across the `209` components: `occluded_target` (`55`), `overlapping_neighbor_box` (`49`), `diff_appearance_same_obj` (`45`), `small_insufficient_info` (`39`), `similar_appearance_diff_obj` (`12`).

### 4.3 Calibration & Held-Out Discrimination (`SIMILARITY_THRESHOLD_ANALYSIS.csv`, `COMPONENT_SIMILARITY_ANALYSIS.csv`)

Thresholds were selected **strictly on the calibration unambiguous set (`n = 116`)** by maximizing F1 (tie-broken by balanced accuracy):
- **Pure DINOv2 Masked Similarity (`C2`)**: calibrated **$\tau_{\text{sim}} = 0.300$**.
- **DINOv2 + Geometry L2 Logistic (`C3`, evaluated separately)**: fit strictly on calibration with standardized weights `{'cos_sim': +0.2199, 'box_ov': +0.3976, 'excl_peer': +0.2997, 'log_dist': -0.6125, 'norm_dist': +0.5249, 'log_area': +0.8645}`, bias `+0.0308`; calibrated **$\tau_{\text{c3}} = 0.380$** (calibrated probability-style linear combination score; NOT claimed to represent a true posterior probability across domain shifts).

| Subset / Method | Threshold | N (Pos/Neg) | AUROC | AUPRC | Precision | Recall | F1 | FAR | FRR | FG Px Recall | Unwanted Px Rem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`calibration` — `C2` (Masked Pool)** | 0.300 | 116 (58/58) | 0.6480 | 0.6979 | 0.5408 | 0.9138 | 0.6795 | 0.7759 | 0.0862 | **98.76%** | 10.09% |
| **`calibration` — `CLS Ablation`** | 0.300 | 116 (58/58) | 0.6974 | 0.7262 | 0.9167 | **0.1897** | 0.3143 | 0.0172 | **0.8103** | **42.95%** | 90.51% |
| **`calibration` — `C3` (Sim+Geom)** | 0.380 | 116 (58/58) | **0.7818** | **0.8014** | 0.6533 | 0.8448 | **0.7368** | 0.4483 | 0.1552 | **99.40%** | 18.23% |
| **`held_out_eval` — `C2` (Masked Pool)** | 0.300 | 88 (50/38) | 0.6384 | 0.6760 | 0.5974 | **0.9200** | **0.7244** | 0.8158 | **0.0800** | **96.70%** | 0.80% |
| **`held_out_eval` — `CLS Ablation`** | 0.300 | 88 (50/38) | 0.6300 | 0.6744 | 0.6250 | **0.2000** | 0.3030 | 0.1579 | **0.8000** | **68.20%** | 44.17% |
| **`held_out_eval` — `C3` (Sim+Geom)** | 0.380 | 88 (50/38) | **0.6805** | **0.6826** | 0.6452 | 0.8000 | 0.7143 | 0.5789 | 0.2000 | **98.93%** | 2.80% |
| `held_out_ambig_as_neg` — `C2` | 0.300 | 92 (50/42) | 0.6343 | 0.6529 | 0.5679 | 0.9200 | 0.7023 | 0.8333 | 0.0800 | 96.70% | 0.75% |
| `held_out_ambig_as_neg` — `C3` | 0.380 | 92 (50/42) | 0.6781 | 0.6560 | 0.6250 | 0.8000 | 0.7018 | 0.5714 | 0.2000 | 98.93% | 2.74% |

#### Critical Diagnostic Breakdowns (`COMPONENT_SIMILARITY_ANALYSIS.csv`, `COMPONENT_FILTERING_FAILURES.csv`)

1. **Why CLS Token Fails Despite Similar AUROC**: With small masked crops padded into `518×518` ImageNet-mean gray, the CLS token collapses toward an empty-canvas baseline (`mean_sim_pos = 0.1789` cal / `0.1944` eval vs. masked pooling `0.4496` cal / `0.4627` eval), discarding **`49.45%` of genuine secondary foreground pixels** across all `204` references (`F1 = 0.3088`). Weighted masked pooling over foreground-occupied patches preserves **`98.14%` of genuine secondary pixels**.
2. **Background Rejection vs. Other-Object Failure**:
   - `genuine_target_part` (`108`) vs. `unwanted_background` (`83`): `C2` achieves **`AUROC = 0.6913`** (`mean_pos = 0.4556 ± 0.1510`, `mean_neg = 0.3606 ± 0.0882`); `C3` reaches **`AUROC = 0.7896`** (`F1 = 0.7639`, `FAR = 0.4337`).
   - `genuine_target_part` (`108`) vs. **`other_object` (`13`)**: `C2` drops to **`AUROC = 0.3625` (`FAR = 100.0%`!)** (`C3`: `AUROC = 0.4231`, `FAR = 92.3%`). Adjacent co-occurring objects have **higher** similarity (`mean = 0.5137 ± 0.1617`) than heterogeneous parts of the same object (`mean = 0.4556`) — e.g., neighbor steak knife in `cleaver` box (`sim = 0.922`, `ILSVRC2012_val_00000564__box_00__comp_002`), green `strawberry` neighbor (`0.715`), `jackfruit` slice (`0.678`), adjacent `cornet` (`0.602`). Meanwhile, legitimate heterogeneous target parts score near threshold: `frilled lizard` tail tip (`0.233`), `mantis` antenna (`0.223`), `liner` white mast (`0.250`), `electric guitar` headstock (`0.275–0.281`), `cougar` whisker (`0.294`).
3. **Small Components (`< 25 px`) vs. Larger Fragments (`>= 100 px`)**:
   - On `< 25 px` (`n = 37`: `12` FG / `25` BG), `C2` accepts all `12/12` FG (`FAR = 52%`, `47.5%` BG px removed); `C3` aggressively suppresses tiny components via `+0.8645 log_area`, removing **`85.12%` of unwanted pixels** (`FAR = 12%`) while rejecting `8/12` tiny FG pieces (`121 px` total). Across all `483` Tier-1 secondary components (dominated by `< 10 px` speckles), `C2` has `AUROC = 0.4876`, confirming tiny fragments lack stable DINOv2 texture representation; on Tier-1 components `>= 25 px` (`n = 61`: `34` FG / `27` BG), `C2` reaches `AUROC = 0.6438`, `F1 = 0.7442`, `Recall = 94.1%` (`99.50%` FG px recall).
   - On `>= 100 px` (`n = 105`: `72` FG / `33` BG), `C3` achieves **`F1 = 0.8284`**, **`Recall = 97.22%`** (`99.77%` FG px recall).
4. **Failure Log (`COMPONENT_FILTERING_FAILURES.csv`, `116` error rows)**: Across the `204` unambiguous manual references, `106` rows show `C2` or `C3` errors (`68` `FALSE_ACCEPTANCE_BACKGROUND` on `0.30–0.45` rock/grass/shadow patches, `25` `FALSE_REJECTION_GENUINE_PART` on occluded straps/antennas/tails/whiskers, and `13` `FALSE_ACCEPTANCE_OTHER_OBJECT` where `12 / 12` tagged `similar_appearance_diff_obj`). Additionally, `10` remaining Tier-1 `>= 25 px` non-manual secondary components (`tier1_gt_ge25px`) exhibit errors (`4` background false acceptances on `walking stick`, `frilled lizard`, `Maltese dog`, plus **`6` `C3` false rejections** of genuine `suspension bridge` cables/pillars where `C2` preserved `100%` recall). Across all `9,014` secondary components, `C2` accepts `5,635` and rejects `3,379`, while `C3` accepts `1,029` and rejects `7,985` (mostly `< 25 px` speckles). Note: `SIMILARITY_THRESHOLD_ANALYSIS.csv` sweeps `[-0.10, 1.00]` (`56` thresholds) so the CLS ablation (which has `2,259 / 11,366` negative cosine similarities down to `-0.0759`) spans full `[0, 1]` recall/FAR in `component_summary_charts.png`.

---

## 5. Component Filtering Strategy Comparison (`C0–C3`, `COMPONENT_STRATEGY_COMPARISON.csv`)

Source-image-clustered paired bootstrap (`n_boot = 2,000`, seed `42`):

| Slice | Strategy | mIoU | Boundary IoU | Boundary F1 | FG Loss | FG Contam | Fail Rate | `ΔmIoU vs C0` `[95% CI]` (p) | `ΔmIoU vs C1` `[95% CI]` (p) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **Tier-1 All** (`153 / 128`) | `C0` (All) | 0.855220 | 0.739820 | 0.879501 | 0.0878 | 0.0654 | 3.92% | baseline | `+0.001125 [-0.0054, +0.0067]` (0.717) |
| | `C1` (Largest Only) | 0.854095 | 0.739007 | 0.876207 | 0.0960 | **0.0606** | 5.23% | `-0.001125 [-0.0067, +0.0054]` (0.717) | baseline |
| | **`C2` (Sim >= 0.300)** | **0.855295** | **0.739997** | 0.879794 | 0.0880 | 0.0652 | **3.92%** | `+0.000075 [-0.0001, +0.0003]` (0.535) | `+0.001200 [-0.0054, +0.0068]` (0.696) |
| | `C3` (Sim+Geom >= 0.380) | 0.855178 | 0.739869 | **0.879838** | 0.0881 | 0.0652 | **3.92%** | `-0.000042 [-0.0002, +0.0001]` (0.720) | `+0.001083 [-0.0054, +0.0066]` (0.716) |
| **Tier-1 Multi-Comp** (`44 / 40`) | `C0` (All) | 0.789923 | 0.668731 | 0.828142 | 0.1182 | 0.1096 | 4.55% | baseline | `+0.003913 [-0.0205, +0.0219]` (0.743) |
| | `C1` (Largest Only) | 0.786009 | 0.665904 | 0.816690 | 0.1467 | 0.0927 | **9.09%** | `-0.003913 [-0.0219, +0.0205]` (0.743) | baseline |
| | **`C2` (Sim >= 0.300)** | **0.790182** | **0.669348** | 0.829164 | 0.1186 | 0.1089 | **4.55%** | `+0.000259 [-0.0003, +0.0012]` (0.544) | `+0.004172 [-0.0203, +0.0220]` (0.715) |
| | `C3` (Sim+Geom >= 0.380) | 0.789776 | 0.668902 | **0.829314** | 0.1190 | 0.1089 | **4.55%** | `-0.000147 [-0.0008, +0.0006]` (0.665) | `+0.003766 [-0.0205, +0.0213]` (0.742) |
| **Tier-2 Valid All** (`2,145 / 996`) | `C0` (All) | **0.768541** | 0.646312 | **0.809999** | 0.1810 | 0.0909 | 10.82% | baseline | **`+0.013684 [+0.0108, +0.0168]` (0.000)** |
| | `C1` (Largest Only) | 0.754857 | 0.633674 | 0.794062 | 0.1984 | 0.0886 | **13.19%** | **`-0.013684 [-0.0168, -0.0108]` (0.000)** | baseline |
| | `C2` (Sim >= 0.300) | 0.768513 | **0.646342** | 0.809800 | 0.1812 | 0.0908 | 10.82% | `-0.000028 [-0.0001, +0.0000]` (0.324) | **`+0.013655 [+0.0108, +0.0168]` (0.000)** |
| | `C3` (Sim+Geom >= 0.380) | 0.768483 | 0.646329 | 0.809142 | 0.1814 | 0.0906 | 10.82% | `-0.000058 [-0.0001, +0.0000]` (0.154) | **`+0.013626 [+0.0107, +0.0167]` (0.000)** |
| **Tier-2 Multi-Comp** (`740 / 498`) | `C0` (All) | **0.705135** | 0.561337 | **0.729426** | 0.2392 | 0.1096 | 18.11% | baseline | **`+0.039664 [+0.0316, +0.0476]` (0.000)** |
| | `C1` (Largest Only) | 0.665471 | 0.524704 | 0.683228 | 0.2897 | 0.1029 | **25.00%** | **`-0.039664 [-0.0476, -0.0316]` (0.000)** | baseline |
| | `C2` (Sim >= 0.300) | 0.705053 | **0.561423** | 0.728849 | 0.2397 | 0.1092 | 18.11% | `-0.000082 [-0.0002, +0.0001]` (0.307) | **`+0.039582 [+0.0315, +0.0474]` (0.000)** |
| | `C3` (Sim+Geom >= 0.380) | 0.704968 | 0.561386 | 0.726941 | 0.2403 | 0.1087 | 18.11% | `-0.000167 [-0.0004, +0.0001]` (0.173) | **`+0.039497 [+0.0315, +0.0473]` (0.000)** |
| **Tier-2 Single Full GT** (`420 / 420`) | `C0` (All) | 0.882622 | 0.719908 | 0.862950 | 0.0742 | 0.0524 | 3.33% | baseline | **`+0.017715 [+0.0109, +0.0246]` (0.000)** |
| | `C1` (Largest Only) | 0.864908 | 0.702315 | 0.846294 | 0.0959 | 0.0491 | 5.24% | **`-0.017715 [-0.0246, -0.0109]` (0.000)** | baseline |
| | **`C2` (Sim >= 0.300)** | **0.882738** | **0.720226** | **0.863519** | 0.0743 | 0.0522 | **3.33%** | `+0.000115 [-0.0000, +0.0003]` (0.151) | **`+0.017830 [+0.0111, +0.0248]` (0.000)** |
| | `C3` (Sim+Geom >= 0.380) | 0.882688 | 0.720144 | 0.863122 | 0.0744 | 0.0521 | 3.33% | `+0.000066 [-0.0001, +0.0003]` (0.452) | **`+0.017781 [+0.0110, +0.0247]` (0.000)** |

**Why `C2` vs. `C0` deltas are small on macro IoU**: Rejected speckles (`3,379 / 9,014`) carry tiny total pixel area (`5,024,391 -> 5,022,988 px` in Tier-1 = `0.028%` area removed; `53,782,340 -> 53,757,428 px` in Tier-2 = `0.046%`), whereas `C2` preserves large occluded foreground regions (`Camel`, `Scorpion`, `Balloon` basket) that `C1` destroys (`p = 0.000`). Visually, `C2` removes tiny isolated debris and noisy specks cleanly without sacrificing occlusion robustness (`COMPONENT_VISUAL_COMPARISONS/success_occlusion_camel_ILSVRC2012_val_00002271__box_02.png`, `success_bg_reject_balloon_ILSVRC2012_val_00031463__box_00.png`). Neither `C2` (`other_cat_leak = 823,140 px`) nor `C3` (`822,558 px`) eliminates cross-object leakage inside `C0` (`823,331 px`), because cross-category spillover primarily sits inside `C1` or high-similarity same-domain neighbors.

---

## 6. Combined Filtering + Boundary Interaction (`C0–C3 × D0–D_adapt`, `COMBINED_PREPROCESSING_COMPARISON.csv`)

### 6.1 Order-of-Operations & Topology Findings

1. **Dilation before CC destroys component independence**: Even `1 px` dilation (`C0+D1`) artificially bridges disjoint 1px 8-connected components in **`30 / 44` (`68.2%`)** multi-component Tier-1 instances (`326` component merges) and **`502 / 740` (`67.8%`)** multi-component Tier-2 instances (`5,043` merges), while removing `533` Tier-1 / `5,970` Tier-2 internal holes AND **creating `21` Tier-1 / `566` Tier-2 new enclosed holes** by closing loops across gaps (e.g., `mantis` `ILSVRC2012_val_00019527__box_00` jumps `6 -> 11` holes under `C0+D1`). At `D2` (`C0+D2`), `33 / 44` Tier-1 and `566 / 740` Tier-2 instances merge; at `D5`, `41 / 44` and `656 / 740` merge. Connected-component analysis **must run strictly on undilated masks**.
2. **Naive vs. Guarded Post-Filtering Dilation & Gap Contamination**: Naive dilation after rejecting components (`dilate(M_filt)`) re-introduces pixels belonging to explicitly rejected components (`C2+D2`: `50 px` Tier-1 / `725 px` Tier-2; `C3+D2`: `88 px` / `1,399 px`; `C3+D5`: `728 px` / `10,340 px`), and retains unnecessary gap pixels within `3 px` of rejected components (`bg_near_rejected_gap_px_total`: `416` Tier-1 / `7,913` Tier-2 at `C2+D1`, rising to `2,320` / `51,546` at `C2+D5`) as well as bridging gaps between retained components (`bg_bridging_accepted_px_total`: `445` Tier-1 / `4,869` Tier-2 at `C2+D1`, `3,200` / `39,398` at `C2+D2`). Our **guarded dilation rule (`dilated & ~M_rejected`)** guarantees **`rejected_px_guarded_reintro_total = 0`** across all combinations.

### 6.2 Top Combined Configurations (`Tier-1`, `Tier-2 Valid`, `Tier-2 Single Full GT`)

| Combo | Tier-1 mIoU | Tier-1 BF1 | Tier-1 Fail | Tier-1 `ΔmIoU` (p) | Tier-2 mIoU | Tier-2 `ΔmIoU` (p) | Tier-2 Single mIoU | Reintro Naive (T1/T2) | Guarded | Conn. Formed (T1/T2) | Holes Rem / Created (T2) |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| **`C0+D0`** | 0.855220 | 0.879501 | 3.92% | baseline | 0.768541 | baseline | 0.882622 | 0 / 0 | 0 | 0 / 0 | 0 / 0 |
| **`C2+D0` (Rec. Fixed)** | **0.855295** | **0.879794** | **3.92%** | `+0.000075` (0.535) | 0.768513 | `-0.000028` (0.324) | 0.882738 | 0 / 0 | **0** | **0 / 0** | **0 / 0** |
| **`C3+D0`** | 0.855178 | 0.879838 | 3.92% | `-0.000042` (0.720) | 0.768483 | `-0.000058` (0.154) | 0.882688 | 0 / 0 | **0** | 0 / 0 | 0 / 0 |
| **`C0+D1`** | 0.852498 | 0.883753 | 3.92% | `-0.002722` (0.342) | **0.773251** | `+0.004710` (0.000) | 0.887601 | 0 / 0 | 0 | 326 / 5,043 | 5,970 / 566 |
| **`C2+D1`** | 0.852594 | 0.884688 | 3.92% | `-0.002626` (0.358) | 0.773199 | `+0.004658` (0.000) | **0.887792** | 0 / 0 | **0** | 249 / 3,045 | 6,514 / 422 |
| **`C2+D_adapt` (Rec. Adapt)** | **0.857098** | **0.886629** | **3.27%** | `+0.001878` (0.237) | 0.772572 | **`+0.004030` (0.000)** | 0.887456 | 44 / 493 | **0** | 278 / 3,536 | 7,225 / 373 |
| **`C3+D_adapt`** | 0.856934 | **0.887122** | **3.27%** | `+0.001714` (0.266) | 0.772447 | `+0.003906` (0.000) | 0.887297 | 76 / 943 | **0** | 16 / 315 | 8,492 / 319 |
| **`C2+D2`** | 0.826033 | 0.882993 | 3.92% | **`-0.029187` (0.000)** | 0.755381 | **`-0.013160` (0.000)** | 0.874870 | 50 / 725 | **0** | 286 / 3,981 | 7,718 / 550 |
| **`C1+D0`** | 0.854095 | 0.876207 | 5.23% | `-0.001125` (0.717) | 0.754857 | **`-0.013684` (0.000)** | 0.864908 | 0 / 0 | 0 | 0 / 0 | 0 / 0 |

---

## 7. Dataset Integrity, Class Retention & Component-Filtering Disproportionality (`COHORT_INTEGRITY_AUDIT.json`, `COMPONENT_FILTERING_DISPROPORTIONALITY.csv`)

1. **Duplicate & Source Image Integrity (`1,000` cohort images)**:
   - **Exact & Near-Duplicates**: `0` exact SHA-256 byte-hash collisions and `0` `64-bit dHash (Hamming <= 4)` near-duplicates across the `1,000` cohort images (within-image duplicate boxes remain isolated in `DUPLICATE_EXTRACTION_PAIRS.csv`: `46` pairs at `mask_iou >= 0.70`).
   - **EXIF & Corrupt JPEG Validation**: `2` images carry EXIF orientation tag `0` (undefined, `0` rotated orientations 3/6/8), while **libjpeg emits `10` decode corruption warnings** (`Corrupt JPEG data: bad Huffman code` / `extraneous bytes before marker 0xd9`) across images such as `ILSVRC2012_val_00020005.JPEG` (visible green corruption in the lower third; visible in `COMPONENT_VISUAL_COMPARISONS/c3_reject_c2_accept_daisy_ILSVRC2012_val_00020005__box_00.png`). Because `cv2.imread`/`PIL` decode corrupted Huffman streams silently without raising exceptions, production ingestion must capture libjpeg stderr warnings and emit `CORRUPT_JPEG_DECODE` (`jpeg_decode_warning = true` in `METADATA_SCHEMA.json`).
2. **Class Coverage Before & After Exclusions**:
   - Full validation cohort covers **`673` WordNet classes (`2,352` target boxes)**. Excluding the `207` upstream annotation mismatches (`ANNOTATION_MISMATCHES.csv`) leaves **`670` classes (`2,145` valid Tier-2 boxes)**; exactly `3` single-instance classes are excluded from Tier-2 valid due to mismatch (`n02980441 castle`, `n02948072 candle`, `n02606052 rock beauty`). Under `C0`, `C1`, `C2`, and `C3`, **zero instances become empty (`0 / 2,352` dropped)**, so class retention after component filtering remains `100%` (`673 / 673` raw; `670 / 670` Tier-2 valid).
3. **Disproportionate Effects Across Occlusion, Object Size & Categories (`COMPONENT_FILTERING_DISPROPORTIONALITY.csv`)**:

| Condition / Stratum (`Tier-2 Valid`, `N=2,145`) | N | Multi-Comp Rate | `C1 - C0 ΔmIoU` | `C1` Area Lost | `C2 - C0 ΔmIoU` | `C2` Area Removed | `C2` Inst. Modified | `C3` Inst. Modified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Partially Occluded (`diff_partially_occluded=1`)** | 560 | **44.11%** | **`-0.03217`** | **4.48%** | `+0.00003` | 0.062% | 24.64% | 33.57% |
| Non-Occluded (`diff_partially_occluded=0`) | 1,585 | 31.10% | `-0.00715` | 0.99% | `-0.00005` | 0.041% | 17.92% | 26.18% |
| **Thin Structure (`diff_thin_structure=1`)** | 789 | 34.73% | **`-0.01863`** | **4.59%** | `0.00000` | 0.062% | 19.14% | 24.71% |
| Non-Thin (`diff_thin_structure=0`) | 1,356 | 34.37% | `-0.01081` | 1.61% | `-0.00004` | 0.045% | 19.99% | 30.09% |
| **Small (`diff_small=1`)** | 370 | 34.05% | **`-0.01795`** | **2.86%** | `+0.00006` | 0.042% | 17.30% | 23.24% |
| Large (`diff_large=1`) | 415 | 38.55% | `-0.00843` | 1.50% | `-0.00003` | 0.055% | 23.86% | 35.66% |
| Single-Target (`is_multi_target=0`) | 420 | 41.43% | `-0.01761` | 1.60% | `+0.00012` | 0.037% | 26.19% | 36.19% |

- **Occlusion & Thinness Impact**: Occluded objects exhibit **`1.42×` higher fragmentation** (`44.11%` vs. `31.10%`) and suffer **`4.5×` worse `C1` IoU destruction** (`-0.03217` vs. `-0.00715`; thin objects lose `4.59%` of area under `C1`), whereas **`C2` preserves occluded and thin targets cleanly** (`+0.00003` and `0.00000` ΔmIoU).
- **Category-Level Impact**: Multi-part, elongated, and occluded ImageNet categories suffer severe `C1` degradation (`vine snake` `-0.329 mIoU`, `stethoscope` `-0.247`, `mink` `-0.206`, `cornet` `-0.119`, `walking stick` `-0.087`, `park bench` `-0.086`, `electric guitar` `-0.086`, `harp` `46,477 px` lost). Even under **`C2`**, categories with thin distant legs/wings (`ostrich` `-0.0049 mIoU`, `limpkin` `-0.0040`, `crane` `-0.0028`, `cockroach` `-0.0027`, `sulphur butterfly` `-0.0022`) incur minor recall drops on detached extremities near `0.300`, whereas background-noisy classes (`coral reef` `+0.0105 mIoU`, `violin` `+0.0019`, `liner` `+0.0017`) improve cleanly.

---

## 8. Modal Occlusion, Duplicate Extractions & Limitations

1. **Modal vs. Amodal Foreground Representation**: Following open-set object preservation requirements, masks retain **visible (modal) pixels only** combined via logical OR (`C1 | retained(Ci)`). Occluded gaps are never inpainted, shifted, or synthesized. Instead, occlusion fragmentation flags (`is_multi_component`, `num_components`, `largest_component_fraction`) are recorded in Master Parquet metadata so downstream OSR learners can condition on occlusion state.
2. **Same-Class Duplicate Bounding Boxes (`DUPLICATE_EXTRACTION_PAIRS.csv`)**: In `1,000` images, **`46` box pairs** have `HQ-SAM 2` mask IoU `>= 0.70` and **`103` pairs** have mask containment `>= 0.85` out of `124` same-class overlapping box pairs. Consistent with ImageNet preprocessing policy (one sample per valid box), duplicates are **retained in the Master Dataset** with explicit `duplicate_extraction_group_id` / `max_peer_mask_iou` linkage fields so deduplication happens deterministically at train/eval view generation rather than destructively upstream.
3. **Key Methodological Limitations**:
   - **DINOv2 ViT-g/14 fails to suppress lookalike co-occurring instances** (`other_object` `AUROC = 0.3625`); spatial ownership against annotated peer boxes remains essential whenever peer bounding boxes overlap the target box.
   - **Zero meaningful DINOv2 discrimination below `< 25 px`** (`AUROC = 0.4876` on all Tier-1 secondary specks). At `C2` (`tau_sim = 0.300`), `7,834` tiny components are handled softly (`insufficient_visual_info_lt25px = 1`), whereas `C3` rejects most `< 25 px` speckles aggressively (`log_area` weight `+0.8645`) at the cost of tiny genuine edge fragments.
   - **Reference subset sample size**: Calibration (`117`) and held-out (`92`) cover `127` source images (`13` total `other_object`, `5` `ambiguous`), so confidence around rare peer-object cases reflects qualitative stress-testing rather than large-sample statistical precision.
   - **Upstream `C1` combination masks**: `155` Tier-2 instances include attached non-target pixels inside `C1` itself; disconnected-component filtering only addresses components separated by `> 1 px` from `C1`.

---

## 9. Deliverables Produced in Experiments B & C

- `CONNECTED_COMPONENT_REPORT.md` (this report)
- `COMPONENT_STRATEGY_COMPARISON.csv` (`20` rows across `5` evaluation slices × `C0..C3`)
- `PER_COMPONENT_RESULTS.csv` (`11,366` rows × `80` columns, all decisions + metrics)
- `COMPONENT_SIMILARITY_ANALYSIS.csv` (`48` subset × method rows incl. CLS ablation & difficulty slices)
- `SIMILARITY_THRESHOLD_ANALYSIS.csv` (`336` calibration & held-out threshold sweep rows spanning `[-0.10, 1.00]`)
- `COMPONENT_REFERENCE_ANNOTATIONS.csv` (`209` visually verified component labels, `127` images)
- `LARGEST_COMPONENT_AUDIT.csv` (`2,352` reference component visual & GT audit records)
- `COMPONENT_FILTERING_FAILURES.csv` (`116` categorized failure cases across manual ref + remaining Tier-1 `>= 25 px`)
- `COMBINED_PREPROCESSING_COMPARISON.csv` (`96` rows across `4` slices × `4` filtering × `6` boundary strategies)
- `outputs/instance_eval/COHORT_INTEGRITY_AUDIT.json` & `outputs/instance_eval/COMPONENT_FILTERING_DISPROPORTIONALITY.csv`
- `COMPONENT_VISUAL_COMPARISONS/` (`component_summary_charts.png` + `17` 2×5 multi-panel diagnostic figures)
