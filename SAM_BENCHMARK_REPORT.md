# Benchmark Report: Selection of the Best SAM Model for Bounding-Box-Guided ImageNet Foreground Extraction

**Selected Optimal Model:** **`HQ-SAM 2`** (`sam2.1_hq_hiera_large.pt`) — **0.8299 mIoU** (`0.8456` class-balanced mIoU), **0.8896 Dice**, **0.6827 Boundary IoU**, **0.8302 Boundary F1**, **10.64% foreground loss** (`89.36%` recall), **2.68% background leakage** (`91.48%` precision), **8.85% failure rate**, **97.8 ms/image** mean latency, **1,590.5 MB** peak GPU VRAM.

---

## 1. Executive Summary & Scope

This benchmark evaluates **11 segmentation models and prompting configurations** (OpenCV GrabCut, SAM ViT-H, HQ-SAM, SAM 2 Large, SAM 2.1 Large, HQ-SAM 2, EfficientViT-SAM-XL1, SAM 3 PVS, SAM 3 PCS, SAM 3.1 PCS, and SAM 3.1 PVS) for extracting target-category foreground objects from ImageNet images using ground-truth ILSVRC2012 bounding boxes.

- **Evaluation corpus**: **2,000 stratified images** across **673 WordNet classes (WNIDs)** (`3,352` target-class bounding boxes), strictly verified for 5-way correspondence against pixel-level ImageNet-S validation segmentation masks after excluding missing, mismatched, corrupt, and empty annotations from the `12,419`-image ImageNet-S validation pool.
- **Primary selection finding**: **`HQ-SAM 2`** achieves the highest overall accuracy across primary region, boundary, and foreground-preservation metrics, beating every SAM generation—including the newest **March 27, 2026 SAM 3.1** release—with statistically significant paired bootstrap gains (`p <= 0.030` in mIoU against all 10 competitors; `p = 0.000` in Boundary IoU, Boundary F1, and Dice against all 9 other deep models except `SAM 3.1 (PVS)` Dice `p = 0.114`).
- **Strict experimental boundary**: This study covers **dataset preprocessing and segmentation quality evaluation only**. No classifier training, open-set recognition (OSR), maximum logit score (MLS), synthetic noise, or background replacement was performed.

All primary deliverables and reproducible scripts are linked in the workspace root:
- Complete configuration: [CONFIG.yaml](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/CONFIG.yaml)
- Evaluated image manifest: [EVALUATION_MANIFEST.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/EVALUATION_MANIFEST.csv)
- Quantitative results: [MODEL_COMPARISON.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/MODEL_COMPARISON.csv), [PER_IMAGE_RESULTS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PER_IMAGE_RESULTS.csv), [PER_CLASS_RESULTS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PER_CLASS_RESULTS.csv)
- Failure taxonomy & case studies: [FAILURE_ANALYSIS.md](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/FAILURE_ANALYSIS.md)
- Visual panels & charts: [VISUAL_COMPARISONS/](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS)
- Scripts: [download_assets.py](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/scripts/download_assets.py), [prepare_dataset.py](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/scripts/prepare_dataset.py), [run_model.py](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/scripts/run_model.py), [evaluate_results.py](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/scripts/evaluate_results.py), [generate_visuals.py](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/scripts/generate_visuals.py), [common_metrics.py](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/scripts/common_metrics.py)

---

## 2. Investigated Models, Official Verification & Box-Prompt Interfaces

Before implementation, we verified official repositories, release notes/dates, highest-capacity checkpoints, and bounding-box interfaces directly inside `repos/` and `checkpoints/`.

### 2.1 Evaluated Model Catalog

| Model (Report Name) | Tag | Release / Paper Reference | Official Repository & Verified Commit | Verified Checkpoint & Size | Bounding-Box Prompt Interface |
|---|---|---|---|---|---|
| **GrabCut** | `grabcut` | OpenCV `cv2.grabCut` baseline | [`opencv/opencv`](https://github.com/opencv/opencv) (`cv2 4.10.0`) | N/A (CPU GMM + Graph-Cut) | `cv2.GC_INIT_WITH_RECT` (`iterCount=5`), native resolution |
| **SAM ViT-H** | `sam_vit_h` | SAM 1 ([arXiv:2304.02643](https://ai.facebook.com/research/publications/segment-anything/)) | [`facebookresearch/segment-anything`](https://github.com/facebookresearch/segment-anything) (`dca509fe`) | `sam_vit_h_4b8939.pth` (2,445.75 MB) | `SamPredictor.predict(box=[x1,y1,x2,y2], multimask_output=False)` |
| **HQ-SAM** | `hq_sam` | Released `2023/06/13` ([arXiv:2306.01567](https://arxiv.org/abs/2306.01567), NeurIPS 2023) | [`SysCV/sam-hq`](https://github.com/SysCV/sam-hq) (`e696978d`) | `sam_hq_vit_h.pth` (2,451.84 MB) | `SamPredictor.predict(box=..., multimask_output=False, hq_token_only=False)` |
| **SAM 2 Large** | `sam2_large` | SAM 2 ([arXiv:2408.00714](https://arxiv.org/abs/2408.00714)) | [`facebookresearch/sam2`](https://github.com/facebookresearch/sam2) (`2b90b9f5`) | `sam2_hiera_large.pt` (856.35 MB) | `SAM2ImagePredictor.predict(box=..., multimask_output=False)` |
| **SAM 2.1 Large** | `sam2_1_large` | Released `2024-09-29` (`sam2.1_hiera_l`, `224.4M` params) | [`facebookresearch/sam2`](https://github.com/facebookresearch/sam2) (`2b90b9f5`) | `sam2.1_hiera_large.pt` (856.48 MB) | `SAM2ImagePredictor.predict(box=..., multimask_output=False)` |
| **HQ-SAM 2** | `hq_sam2` | Released `2024-11-17` (on SAM 2.1 Hiera-Large) | [`SysCV/sam-hq/tree/main/sam-hq2`](https://github.com/SysCV/sam-hq/tree/main/sam-hq2) (`e696978d`) | `sam2.1_hq_hiera_large.pt` (857.20 MB) | `SAM2ImagePredictor.predict(box=..., multimask_output=False, hq_token_only=False)` |
| **EfficientViT-SAM-XL1** | `efficientvit_sam_xl1` | CVPR 2024 eLVM ([arXiv:2402.05008](https://arxiv.org/abs/2402.05008), `203.3M` params) | [`mit-han-lab/efficientvit`](https://github.com/mit-han-lab/efficientvit) (`de7d7733`) | `efficientvit_sam_xl1.pt` (776.31 MB) | `EfficientViTSamPredictor.predict(box=..., multimask_output=True)` -> `argmax(iou_predictions)` |
| **SAM 3 (PVS)** | `sam3_pvs` | SAM 3 Nov 2025 ([arXiv:2511.16719](https://arxiv.org/abs/2511.16719)) | [`facebookresearch/sam3`](https://github.com/facebookresearch/sam3) (`31cb7e62`) | `sam3.pt` (3,290.24 MB) | Interactive PVS branch via `Sam3Image.predict_inst(box=..., multimask_output=False)` |
| **SAM 3 (PCS)** | `sam3_pcs` | SAM 3 Nov 2025 ([arXiv:2511.16719](https://arxiv.org/abs/2511.16719)) | [`facebookresearch/sam3`](https://github.com/facebookresearch/sam3) (`31cb7e62`) | `sam3.pt` (3,290.24 MB) | `Sam3Processor.add_geometric_prompt(box=[cx,cy,w,h], label=True)` (`conf >= 0.5`) |
| **SAM 3.1 (PCS)** | `sam3_1` | Released `2026-03-27` (`Object Multiplex`) | [`facebookresearch/sam3`](https://github.com/facebookresearch/sam3) (`31cb7e62`) | `sam3.1_multiplex.pt` (3,340.49 MB) | `Sam3MultiplexVideoPredictor add_prompt(bounding_boxes=[x,y,w,h])` (`det >= 0.4`, `prob > 0.5`) |
| **SAM 3.1 (PVS)** | `sam3_1_pvs` | Released `2026-03-27` (`Object Multiplex` tracker) | [`facebookresearch/sam3`](https://github.com/facebookresearch/sam3) (`31cb7e62`) | `sam3.1_multiplex.pt` (3,340.49 MB) | `Sam3MultiplexVideoPredictor` tracker `add_prompt(points=[[x1,y1],[x2,y2]], point_labels=[2,3])` |

### 2.2 Literature vs. Our Benchmark Scope & Key Implementation Verification

Published metrics from official repositories evaluate datasets and tasks distinct from ImageNet box-guided semantic foreground extraction:
- In its official README, **SAM 2.1 Large** reports video segmentation scores (`SA-V test 79.5 J&F`, `MOSE val 74.6 J&F`, `LVOS v2 80.6 J&F` at `39.5 FPS`), not ImageNet-S static box mIoU.
- **EfficientViT-SAM-XL1** reports `79.927` GT-box COCO val2017 mIoU and `47.8` COCO / `44.4` LVIS mAP under ViTDet boxes.
- **SAM 3.1** release notes (`RELEASE_SAM3p1.md`) focus on multi-object video concept segmentation and Object Multiplex throughput (`~7x` speedup at 128 objects on H100; `30.5 cgF1` on SA-V, `52.9 cgF1` on YT-Temporal-1B vs. `50.8` for SAM 3; `61.5 val mAP` on OVIS vs. `60.5`), noting explicitly *"Mixed results on SA-Co/VEval video benchmarks"*.

Importantly, inspecting `sam3.pt` and `sam3.1_multiplex.pt` (1,623 tensors: `1,166` detector keys + `457` tracker keys) revealed that both SAM 3 and SAM 3.1 expose **two distinct box-prompt pathways**:
1. **PCS (Promptable Concept Segmentation / Detector-Coupled)**: Queries the DETR-like concept detector using a normalized bounding box (`"visual"` exemplar in SAM 3; `bounding_boxes` in SAM 3.1 Multiplex) filtered by a learned presence/detection confidence gate (`0.5` output threshold).
2. **PVS (Promptable Visual Segmentation / Interactive Box-Corner Tracker)**: Queries the SAM-style mask decoder directly from top-left (`label=2`) and bottom-right (`label=3`) box corner embeddings without detector presence suppression (`predict_inst` in SAM 3; `tracker.add_new_points` after initializing `cached_frame_outputs[0] = {}` in SAM 3.1).

All quantitative numbers reported in Sections 5–10 below come **exclusively from our own controlled experiments** running every pathway identically on the same 2,000 images.

---

## 3. Dataset Construction & 5-Way Correspondence Audit

### 3.1 Verified Source Matching
Ground-truth segmentation evaluation used the **ImageNet-S (`ImageNetS919`) validation set** ([repo](https://github.com/LUSSeg/ImageNet-S), commit `b2312ba7`) paired with **ILSVRC2012 validation images** (`data/ILSVRC2012_img_val.tar`, sequentially verified `50,000` JPEGs) and **ILSVRC2012 PASCAL VOC bounding-box XMLs**. Note that ImageNet-S encodes ground-truth class IDs inside lossless PNG pixels via `class_id = R + G * 256` (`0` = background, `1..919` = ImageNet-S class IDs, `1000` = ignore).

Using [scripts/prepare_dataset.py](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/scripts/prepare_dataset.py), every image in the `12,419`-image ImageNet-S validation split underwent strict 5-way validation (Image ID stem <-> WordNet ID folder label <-> ImageNet classification label <-> XML bounding-box `<name>` WNID <-> ImageNet-S pixel `class_id`):

| Audit Category | Count | Share of `12,419` | Disposition |
|---|---:|---:|---|
| Total ImageNet-S validation masks inspected | `12,419` | `100.00%` | Audited |
| Excluded — missing ILSVRC2012 XML file | `3,318` | `26.72%` | Explicitly excluded & logged |
| Excluded — XML object WNID mismatches folder/image WNID | `1,140` | `9.18%` | Explicitly excluded & logged |
| Excluded — corrupt image or mask decode failure | `3` | `0.02%` | Explicitly excluded & logged |
| Excluded — zero target-class pixels in GT mask (`fg == 0`) | `2` | `0.02%` | Explicitly excluded & logged |
| **Verified valid matched pool** | **`7,956`** | **`64.06%`** | **673 distinct WordNet classes** |

### 3.2 Stratified Evaluation Manifest (`n = 2,000`)
From the `7,956` verified images across `673` WNIDs, deterministic stratified sampling (`seed = 42`) built [EVALUATION_MANIFEST.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/EVALUATION_MANIFEST.csv) preserving **all `673` verified classes** and deliberately enriching every challenging condition:
- **Evaluated images**: `2,000` across `673` classes (`100%` class coverage of the matched pool).
- **Target bounding boxes**: `3,352` total boxes (`1,424` single-box images, `576` multi-box images up to `16` boxes per image).
- **Spatial dimensions & coverage**: Width `[80, 3264]` (median `500 px`), Height `[65, 3072]` (median `375 px`), GT foreground area ratio `[0.00012, 0.9982]` (median `17.54%`, mean `23.72%`).
- **XML dimension discrepancy checks**: Rescaling logic (`sx = img_w / xml_w`, `sy = img_h / xml_h`) executed on every image; `0` out of `2,000` manifest images had differing XML vs. JPEG dimensions (`dim_corrected = 0`).

---

## 4. Foreground Extraction Protocol & Reproducibility

For all 2,000 manifest images and all 11 models:
1. Original uncompressed RGB image read at native resolution; GT class ID retrieved from ImageNet-S directory WNID.
2. Only XML bounding boxes matching the image-level target WNID were selected and passed as `[x1, y1, x2, y2]` box prompts (converted to `[cx, cy, w, h]` or `[xmin, ymin, w, h]` normalized coordinates where required by SAM 3 / 3.1 APIs, or box corners `[label=2, label=3]` in SAM 3.1 PVS). No class text prompts, manual points, or GT masks were supplied to any model.
3. Images containing `K >= 2` target boxes (`576` images) segmented each box independently and merged per-instance binary masks via pixel-wise **logical OR**.
4. Where a model supported multi-mask ambiguity without fused HQ tokens (`EfficientViT-SAM-XL1` with `multimask_output=True`, and PCS detector modes outputting multiple box/mask proposals), selection used model-internal predicted IoU / score (`argmax(iou_predictions)` or `score * (0.1 + box_IoU(pred_box, prompt_box))`). All other interactive SAM predictors used their official single-mask box mode (`multimask_output=False`, or `dynamic_multimask_via_stability=True` in SAM 2 / 2.1).
5. **Output compliance**: Binary masks (`uint8 {0, 1}`) and foreground extractions (original uint8 RGB pixel values preserved bit-for-bit on predicted foreground with background set to zero) were saved as lossless PNGs at original resolution and verified across all 22,000 outputs during evaluation.
6. **Hardware & Environment**: Windows 11 (`10.0.26200-SP0`), `Intel(R) Xeon(R) w7-2595X` (26 cores / 52 logical processors), single `NVIDIA RTX 4000 Ada Generation` (19.99 GB VRAM), Python `3.12.10`, PyTorch `2.10.0+cu128`, seed `42`. Full settings reside in [CONFIG.yaml](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/CONFIG.yaml).

---

## 5. Quantitative Evaluation Results

All values below are direct outputs from [MODEL_COMPARISON.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/MODEL_COMPARISON.csv) over identical `N = 2,000` images (`673` classes, `error_count = 0`). Arrows indicate desired direction (`^` higher is better, `v` lower is better).

### 5.1 Primary Comparison Table (Section 9 Format + Key Secondary Columns)

| Model | mIoU (`^`) | Dice (`^`) | Boundary IoU (`^`) | Precision (`^`) | Recall (`^`) | FG Loss (`v`) | BG Leakage (`v`) | Time/img (ms) (`v`) | Failure Rate (`v`) | Boundary F1 (`^`) | Peak VRAM (MB) (`v`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GrabCut** | 0.5864 | 0.6841 | 0.3652 | 0.7446 | 0.7132 | 0.2868 | 0.0661 | 3445.5 | 33.40% | 0.5212 | 0.0 (CPU) |
| **SAM ViT-H** | 0.8018 | 0.8659 | 0.6409 | 0.9074 | 0.8566 | 0.1434 | 0.0319 | 816.6 | 10.75% | 0.8010 | 5741.2 |
| **HQ-SAM** | 0.8161 | 0.8793 | 0.6584 | 0.9142 | 0.8759 | 0.1241 | 0.0235 | 830.9 | 10.00% | 0.8112 | 5887.3 |
| **SAM 2 Large** | 0.8171 | 0.8788 | 0.6633 | **0.9186** | 0.8733 | 0.1267 | 0.0223 | 94.7 | 9.80% | 0.8150 | 1644.5 |
| **SAM 2.1 Large** | 0.8185 | 0.8802 | 0.6633 | 0.9154 | 0.8773 | 0.1227 | 0.0244 | 94.2 | 9.80% | 0.8138 | 1644.6 |
| **HQ-SAM 2** | **0.8299** | **0.8896** | **0.6827** | 0.9148 | **0.8936** | **0.1064** | 0.0268 | 97.8 | 8.85% | **0.8302** | 1590.5 |
| **EfficientViT-SAM-XL1** | 0.8176 | 0.8800 | 0.6607 | 0.9017 | 0.8896 | 0.1104 | 0.0338 | **64.3** | 9.65% | 0.8194 | **1087.5** |
| **SAM 3 (PVS)** | 0.8229 | 0.8839 | 0.6687 | 0.9165 | 0.8810 | 0.1190 | 0.0263 | 171.7 | 9.05% | 0.8189 | 4476.0 |
| **SAM 3 (PCS)** | 0.7996 | 0.8648 | 0.6347 | 0.9117 | 0.8556 | 0.1444 | **0.0167** | 307.1 | 11.10% | 0.7941 | 5097.5 |
| **SAM 3.1 (PCS)** | 0.7767 | 0.8422 | 0.6103 | 0.8973 | 0.8276 | 0.1724 | 0.0183 | 546.3 | 13.85% | 0.7675 | 5982.3 |
| **SAM 3.1 (PVS)** | 0.8261 | 0.8870 | 0.6558 | 0.9160 | 0.8863 | 0.1137 | 0.0264 | 475.2 | **8.45%** | 0.8098 | 5741.7 |

### 5.2 Dispersion (SD), Bootstrap 95% CIs, Micro-IoU & Latency Tail

| Model | mIoU +/- SD | mIoU 95% CI | Class-Balanced mIoU | Micro-IoU | Dice +/- SD | B-IoU +/- SD | Median / P95 Time (ms) | Empty / Degenerate Rate |
|---|---|---|---|---:|---:|---:|---:|---:|
| **GrabCut** | 0.5864 +/- 0.2991 | [0.5729, 0.5992] | 0.6119 | 0.6396 | 0.6841 +/- 0.2980 | 0.3652 +/- 0.2272 | 1681.3 / 9476.0 | 4.45% |
| **SAM ViT-H** | 0.8018 +/- 0.2241 | [0.7920, 0.8112] | 0.8177 | 0.7998 | 0.8659 +/- 0.1971 | 0.6409 +/- 0.2227 | 813.5 / 868.6 | 0.05% |
| **HQ-SAM** | 0.8161 +/- 0.2072 | [0.8072, 0.8250] | 0.8329 | 0.8327 | 0.8793 +/- 0.1734 | 0.6584 +/- 0.2153 | 826.7 / 883.3 | 0.00% |
| **SAM 2 Large** | 0.8171 +/- 0.2109 | [0.8080, 0.8261] | 0.8324 | 0.8252 | 0.8788 +/- 0.1800 | 0.6633 +/- 0.2118 | 90.0 / 117.1 | 0.00% |
| **SAM 2.1 Large** | 0.8185 +/- 0.2089 | [0.8096, 0.8276] | 0.8340 | 0.8221 | 0.8802 +/- 0.1770 | 0.6633 +/- 0.2127 | 89.6 / 119.5 | 0.00% |
| **HQ-SAM 2** | **0.8299** +/- **0.1986** | [0.8214, 0.8385] | **0.8456** | **0.8430** | **0.8896** +/- **0.1634** | **0.6827** +/- **0.2052** | 91.1 / 126.5 | 0.00% |
| **EfficientViT-SAM-XL1** | 0.8176 +/- 0.2075 | [0.8085, 0.8266] | 0.8342 | 0.8318 | 0.8800 +/- 0.1749 | 0.6607 +/- 0.2085 | **61.1 / 84.8** | 0.00% |
| **SAM 3 (PVS)** | 0.8229 +/- 0.2039 | [0.8140, 0.8320] | 0.8374 | 0.8194 | 0.8839 +/- 0.1725 | 0.6687 +/- 0.2058 | 164.3 / 215.9 | 0.10%* |
| **SAM 3 (PCS)** | 0.7996 +/- 0.2224 | [0.7897, 0.8095] | 0.8141 | 0.7957 | 0.8648 +/- 0.1966 | 0.6347 +/- 0.2207 | 247.9 / 571.2 | 0.25% |
| **SAM 3.1 (PCS)** | 0.7767 +/- 0.2506 | [0.7656, 0.7870] | 0.7917 | 0.7670 | 0.8422 +/- 0.2318 | 0.6103 +/- 0.2389 | 399.3 / 1373.5 | 2.15% |
| **SAM 3.1 (PVS)** | 0.8261 +/- **0.1986** | [0.8174, 0.8350] | 0.8404 | 0.8231 | 0.8870 +/- 0.1660 | 0.6558 +/- 0.2095 | 295.8 / 1317.0 | 0.00% |

*\*SAM 3 (PVS)'s 0.10% empty_or_error reflects 2 near-full-frame images (`fg_ratio > 0.997`) where the predicted mask filled `100%` (`IoU > 0.997`), not empty failures.*

Visual charts summarizing these trends are saved in [summary_model_comparison.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/summary_model_comparison.png) and [summary_accuracy_vs_latency.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/summary_accuracy_vs_latency.png).

---

## 6. Statistical Significance Testing (Paired Bootstrap `n_boot = 2,000`)

Paired bootstrap resampling (`seed = 42`, `alpha = 0.05`, two-sided p-value) across all `N = 2,000` paired image scores ([PAIRED_BOOTSTRAP_CIS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/outputs/analysis/PAIRED_BOOTSTRAP_CIS.csv)) establishes that **`HQ-SAM 2` is statistically superior to every other model on mIoU and Boundary IoU**:

| Paired Comparison (`A` minus `B`) | `Delta mIoU` [95% CI] (`p`) | `Delta Dice` [95% CI] (`p`) | `Delta Boundary IoU` [95% CI] (`p`) | `Delta FG Loss` [95% CI] (`p`) | `Delta BG Leakage` [95% CI] (`p`) |
|---|---|---|---|---|---|
| **HQ-SAM 2** vs. **GrabCut** | **+0.2434** [+0.2324, +0.2542] (`p=0.000`) | **+0.2055** [+0.1941, +0.2169] (`p=0.000`) | **+0.3175** [+0.3077, +0.3270] (`p=0.000`) | **-0.1804** [-0.1930, -0.1681] (`p=0.000`) | **-0.0392** [-0.0447, -0.0339] (`p=0.000`) |
| **HQ-SAM 2** vs. **SAM ViT-H** | **+0.0281** [+0.0228, +0.0331] (`p=0.000`) | **+0.0236** [+0.0187, +0.0288] (`p=0.000`) | **+0.0418** [+0.0370, +0.0467] (`p=0.000`) | **-0.0370** [-0.0426, -0.0318] (`p=0.000`) | **-0.0050** [-0.0088, -0.0013] (`p=0.007`) |
| **HQ-SAM 2** vs. **HQ-SAM** | **+0.0138** [+0.0103, +0.0172] (`p=0.000`) | **+0.0103** [+0.0071, +0.0136] (`p=0.000`) | **+0.0243** [+0.0207, +0.0279] (`p=0.000`) | **-0.0178** [-0.0216, -0.0140] (`p=0.000`) | +0.0034 [+0.0008, +0.0063] (`p=0.011`) |
| **HQ-SAM 2** vs. **SAM 2 Large** | **+0.0128** [+0.0096, +0.0163] (`p=0.000`) | **+0.0108** [+0.0078, +0.0141] (`p=0.000`) | **+0.0194** [+0.0164, +0.0224] (`p=0.000`) | **-0.0203** [-0.0240, -0.0167] (`p=0.000`) | +0.0046 [+0.0023, +0.0067] (`p=0.000`) |
| **HQ-SAM 2** vs. **SAM 2.1 Large** | **+0.0113** [+0.0083, +0.0146] (`p=0.000`) | **+0.0093** [+0.0065, +0.0125] (`p=0.000`) | **+0.0194** [+0.0164, +0.0225] (`p=0.000`) | **-0.0163** [-0.0202, -0.0128] (`p=0.000`) | +0.0024 [+0.0002, +0.0045] (`p=0.032`) |
| **HQ-SAM 2** vs. **EfficientViT-SAM-XL1** | **+0.0122** [+0.0081, +0.0165] (`p=0.000`) | **+0.0095** [+0.0058, +0.0136] (`p=0.000`) | **+0.0220** [+0.0175, +0.0263] (`p=0.000`) | -0.0040 [-0.0083, +0.0002] (`p=0.064`) | **-0.0070** [-0.0105, -0.0039] (`p=0.000`) |
| **HQ-SAM 2** vs. **SAM 3 (PVS)** | **+0.0069** [+0.0033, +0.0109] (`p=0.000`) | **+0.0057** [+0.0022, +0.0095] (`p=0.000`) | **+0.0139** [+0.0102, +0.0177] (`p=0.000`) | **-0.0126** [-0.0170, -0.0084] (`p=0.000`) | +0.0006 [-0.0023, +0.0033] (`p=0.693`) |
| **HQ-SAM 2** vs. **SAM 3 (PCS)** | **+0.0303** [+0.0250, +0.0359] (`p=0.000`) | **+0.0248** [+0.0196, +0.0302] (`p=0.000`) | **+0.0479** [+0.0429, +0.0530] (`p=0.000`) | **-0.0380** [-0.0440, -0.0323] (`p=0.000`) | +0.0101 [+0.0071, +0.0132] (`p=0.000`) |
| **HQ-SAM 2** vs. **SAM 3.1 (PCS)** | **+0.0532** [+0.0459, +0.0609] (`p=0.000`) | **+0.0474** [+0.0402, +0.0550] (`p=0.000`) | **+0.0723** [+0.0661, +0.0789] (`p=0.000`) | **-0.0661** [-0.0741, -0.0583] (`p=0.000`) | +0.0085 [+0.0056, +0.0114] (`p=0.000`) |
| **HQ-SAM 2** vs. **SAM 3.1 (PVS)** | **+0.0038** [+0.0004, +0.0077] (`p=0.030`) | +0.0026 [-0.0006, +0.0062] (`p=0.114`) | **+0.0269** [+0.0232, +0.0308] (`p=0.000`) | **-0.0073** [-0.0115, -0.0032] (`p=0.000`) | +0.0004 [-0.0026, +0.0031] (`p=0.746`) |

Additional critical generational comparisons from [PAIRED_BOOTSTRAP_CIS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/outputs/analysis/PAIRED_BOOTSTRAP_CIS.csv):
- **HQ-SAM vs. SAM ViT-H**: `+0.0143` mIoU (`p = 0.000`), `+0.0175` B-IoU (`p = 0.000`), `-0.0193` FG Loss (`p = 0.000`), `-0.0084` BG Leakage (`p = 0.000`).
- **SAM 2.1 Large vs. SAM 2 Large**: `+0.0015` mIoU (`p = 0.255`, not significant), `+0.00001` B-IoU (`p = 0.988`), though lower FG Loss (`-0.0040`, `p = 0.009`) traded for slightly higher BG Leakage (`+0.0021`, `p = 0.002`).
- **SAM 3.1 (PVS) vs. SAM 3 (PVS)**: `+0.0032` mIoU (`p = 0.003`), `-0.0053` FG Loss (`p = 0.000`), **but `-0.0129` lower Boundary IoU** (`p = 0.000`) and `-0.0092` lower Boundary F1 (`p = 0.000`); BG Leakage difference negligible (`+0.0002`, `p = 0.868`).
- **SAM 3 (PCS) vs. SAM 3.1 (PCS)**: `SAM 3 (PCS)` significantly outperforms `SAM 3.1 (PCS)` by `+0.0229` mIoU (`p = 0.000`), `+0.0244` B-IoU (`p = 0.000`), and `-0.0280` FG Loss (`p = 0.000`), with no significant difference in BG Leakage (`p = 0.093`).
- **SAM 3 (PVS) vs. SAM 2.1 Large**: `+0.0044` mIoU (`p = 0.015`), `+0.0055` B-IoU (`p = 0.000`).

---

## 7. Per-Class Performance & Consistency Across 673 Categories

From [PER_CLASS_RESULTS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/PER_CLASS_RESULTS.csv) across all 673 evaluated WordNet classes:

| Model | Class-Balanced mIoU (`^`) | Cross-Class SD (`v`) | Median Class mIoU (`^`) | Class IQR (`Q25–Q75`) | Classes `>= 0.80` (`^`) | Classes `< 0.50` (`v`) | Mean Class Failure Rate (`v`) |
|---|---:|---:|---:|---|---:|---:|---:|
| **GrabCut** | 0.6119 | 0.2149 | 0.6470 | 0.4508–0.7932 (0.3424) | 23.33% | 30.91% | 29.57% |
| **SAM ViT-H** | 0.8177 | 0.1509 | 0.8722 | 0.7459–0.9305 (0.1847) | 66.27% | 5.65% | 9.20% |
| **HQ-SAM** | 0.8329 | 0.1398 | 0.8799 | 0.7637–0.9360 (0.1723) | 70.73% | 4.31% | 8.36% |
| **SAM 2 Large** | 0.8324 | 0.1453 | 0.8867 | 0.7727–0.9350 (0.1622) | 70.88% | 4.31% | 8.46% |
| **SAM 2.1 Large** | 0.8340 | 0.1429 | 0.8855 | 0.7725–0.9349 (0.1624) | 71.17% | 3.71% | 8.48% |
| **HQ-SAM 2** | **0.8456** | 0.1358 | **0.8930** | **0.7942–0.9427 (0.1486)** | **74.00%** | 3.57% | 7.51% |
| **EfficientViT-SAM-XL1** | 0.8342 | 0.1397 | 0.8848 | 0.7783–0.9347 (0.1564) | 70.73% | **3.42%** | 8.07% |
| **SAM 3 (PVS)** | 0.8374 | 0.1403 | 0.8889 | 0.7860–0.9351 (0.1491) | 71.92% | 3.86% | 7.87% |
| **SAM 3 (PCS)** | 0.8141 | 0.1503 | 0.8666 | 0.7475–0.9248 (0.1773) | 66.72% | 5.94% | 9.62% |
| **SAM 3.1 (PCS)** | 0.7917 | 0.1624 | 0.8500 | 0.6993–0.9199 (0.2206) | 61.07% | 8.62% | 12.20% |
| **SAM 3.1 (PVS)** | 0.8404 | **0.1350** | 0.8876 | 0.7867–0.9368 (0.1501) | 72.36% | 3.57% | **7.23%** |

- **Top easiest categories (`n >= 3` images) for `HQ-SAM 2`**: `brain coral` (`0.9770`), `chambered nautilus` (`0.9760`), `great grey owl` (`0.9700`), `giant panda` (`0.9688`), `Border terrier` (`0.9678`), `Arctic fox` (`0.9678`), `Chihuahua` (`0.9675`), `loudspeaker` (`0.9675`), `Persian cat` (`0.9672`), and `chiton` (`0.9668`)—all `0%` failure rate.
- **Hardest categories (`n >= 3`)**: `maypole` (`0.2711`), `oxcart` (`0.2985`), `knot` (`0.3472`), `swing` (`0.3728`), `prison` (`0.3995`), `hermit crab` (`0.4080`), `ski` (`0.4464`), `organ` (`0.4482`), and `four-poster` (`0.4504`), where slender bars/ropes or part-vs-whole box overlaps dominate (detailed in [FAILURE_ANALYSIS.md](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/FAILURE_ANALYSIS.md)).

---

## 8. Difficult-Case Evaluation (All 11 Challenge Subsets)

Full metrics across all 11 subsets are archived in [DIFFICULT_CASE_COMPARISON.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/outputs/analysis/DIFFICULT_CASE_COMPARISON.csv) and visualized in [summary_difficult_cases_heatmap.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/summary_difficult_cases_heatmap.png). Below is Mean IoU (`mIoU`) across every subset (exact failure rates and Boundary IoUs appear in [FAILURE_ANALYSIS.md](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/FAILURE_ANALYSIS.md)):

| Subset | `n` | GrabCut | SAM 1 | HQ-SAM | SAM 2 L | SAM 2.1 L | HQ-SAM 2 | EffViT-XL1 | SAM 3 PVS | SAM 3 PCS | SAM 3.1 PCS | SAM 3.1 PVS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small FG (`<5%`) | 410 | 0.4050 | 0.7258 | 0.7302 | 0.7407 | **0.7420** | 0.7417 | 0.7126 | 0.7407 | 0.7254 | 0.6973 | 0.7407 |
| Large FG (`>40%`) | 402 | 0.7045 | 0.8257 | 0.8508 | 0.8298 | 0.8343 | 0.8693 | **0.8729** | 0.8555 | 0.8010 | 0.7587 | 0.8664 |
| Multi-target (`>=2` boxes) | 576 | 0.5348 | 0.7479 | 0.7576 | 0.7622 | 0.7644 | **0.7714** | 0.7577 | 0.7625 | 0.7423 | 0.7173 | 0.7668 |
| Multi-category scenes | 324 | 0.4853 | 0.7040 | 0.7071 | 0.7115 | 0.7163 | 0.7214 | 0.7173 | 0.7241 | 0.7081 | 0.6883 | **0.7300** |
| Similar FG/BG color | 688 | 0.4652 | 0.7696 | 0.7809 | 0.7787 | 0.7850 | **0.7973** | 0.7890 | 0.7940 | 0.7628 | 0.7437 | 0.7959 |
| Camouflaged | 292 | 0.5342 | 0.7909 | 0.7996 | 0.7935 | 0.8006 | 0.8217 | **0.8278** | 0.8199 | 0.7721 | 0.7525 | 0.8255 |
| Cluttered background | 499 | 0.4961 | 0.7875 | 0.7978 | 0.7984 | 0.8030 | **0.8102** | 0.8001 | 0.8048 | 0.7886 | 0.7645 | 0.8069 |
| Thin structures | 589 | 0.3957 | 0.7173 | 0.7299 | 0.7455 | 0.7457 | **0.7467** | 0.7121 | 0.7444 | 0.7366 | 0.7151 | 0.7450 |
| Fur, feathers & fine edges | 644 | 0.6762 | 0.8775 | 0.8884 | 0.8887 | 0.8893 | **0.8977** | 0.8871 | 0.8910 | 0.8691 | 0.8340 | 0.8927 |
| Partially occluded | 690 | 0.5199 | 0.7431 | 0.7586 | 0.7630 | 0.7646 | **0.7788** | 0.7595 | 0.7719 | 0.7563 | 0.7287 | 0.7750 |
| Touching image boundary | 902 | 0.5996 | 0.7922 | 0.8103 | 0.8100 | 0.8106 | **0.8294** | 0.8204 | 0.8198 | 0.7875 | 0.7520 | 0.8258 |

**Boundary IoU leadership across subsets**: **`HQ-SAM 2` ranks #1 in Boundary IoU on 10 of 11 subsets** (reaching `0.7390` on `fur_feather_fine`, `0.6736` on `cluttered_bg`, `0.6460` on `partially_occluded`, `0.6009` on `camouflaged`, `0.5900` on `large`, and `0.6396` on `touch_boundary`), only essentially tying `SAM 2.1 Large` on `diff_small` (`0.7095` vs. `0.7104`). Meanwhile, `SAM 3.1 (PVS)` leads `multi_category` mIoU (`0.7300`) thanks to strong semantic disambiguation of competing nearby objects, and `EfficientViT-SAM-XL1` slightly edges `HQ-SAM 2` in region mIoU on `diff_large` (`0.8729` vs. `0.8693`) and `diff_camouflaged` (`0.8278` vs. `0.8217`) via higher recall (`88.96%` overall) at the cost of higher background leakage.

---

## 9. Qualitative Visual Comparisons (Random, Difficult & Failure Examples)

All 26 side-by-side panels (`Original Image`, `BBox Prompt`, `GT Mask`, `GT Extracted FG`, predicted binary masks, extracted foregrounds, and `TP Green / FN Red / FP Blue` error overlays) are stored in [VISUAL_COMPARISONS/](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS). Highlights verified by direct visual inspection:

- **Representative random examples (`random_01`–`random_06`)**:
  - [random_02_ILSVRC2012_val_00031272.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/random_02_ILSVRC2012_val_00031272.png) (`organ`, 6 boxes, `FG=88.2%`): `HQ-SAM 2` achieves `0.9807 IoU / 0.7821 B-IoU` (`FGLoss=0.46%`), whereas `SAM 3 (PCS)` suffers heavy interior perforation (`0.7704 IoU`, `FGLoss=22.90%`, `B-IoU=0.0959`) and `GrabCut` leaks background across walls/shadows (`BGLeak=68.39%`).
  - [random_04_ILSVRC2012_val_00030621.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/random_04_ILSVRC2012_val_00030621.png) (`ski`, 2 boxes, `FG=0.8%`): Tiny snow-on-snow skis cause `10/11` models to drop below `0.50` IoU (spilling onto adjacent ski boots or losing tips; `SAM 3.1 PCS` drops `68.1%`), with `SAM 2 Large` (`0.6562 IoU`) isolating the blades most cleanly.
  - [random_01_ILSVRC2012_val_00047074.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/random_01_ILSVRC2012_val_00047074.png) (`four-poster`, `FG=3.1%`): `HQ-SAM 2` (`FGLoss=11.5%`) and `SAM 3.1 (PVS)` (`14.4%`) retain delicate wooden bedposts that `SAM ViT-H` (`99.3%` FGLoss) and `EfficientViT` (`98.2%`) lose entirely, though all PVS models include the non-target bed mattress enclosed by the bed box.
- **Difficult-case comparisons (`difficult_*`)**:
  - [difficult_camouflaged_ILSVRC2012_val_00022185.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/difficult_camouflaged_ILSVRC2012_val_00022185.png) (`ram`, `FG=82.9%`): `GrabCut` loses half the dark/grey animal (`IoU=0.4173`), while `HQ-SAM 2` (`0.9661`), `SAM 3 (PVS)` (`0.9669`), and `SAM 3.1 (PVS)` (`0.9677`) trace fleece contours accurately.
  - [difficult_multi_category_ILSVRC2012_val_00044162.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/difficult_multi_category_ILSVRC2012_val_00044162.png) (`radiator` behind orange cat): `HQ-SAM` absorbs the cat (`IoU=0.4411`) and `SAM 3.1 (PCS)` loses most slats (`IoU=0.2426`), whereas `EfficientViT-SAM-XL1` (`0.9274`) and `SAM 3 (PCS)` (`0.8981`) cleanly mask only the radiator behind the cat.
  - [difficult_large_ILSVRC2012_val_00002577.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/difficult_large_ILSVRC2012_val_00002577.png) (`loudspeaker`, 7 boxes): All interactive models score `0.934–0.951 IoU` (`HQ-SAM 2` highest B-IoU `0.7620`), while `SAM 3 (PCS)` drops the large dark central subwoofer (`IoU=0.4495`, `FGLoss=55.0%`).
  - [difficult_small_ILSVRC2012_val_00028560.png](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/difficult_small_ILSVRC2012_val_00028560.png) (`wok`, 2 boxes): `SAM 3.1 (PCS)` achieves `0.8226 IoU / 0.46% BGLeak`, avoiding smoke/flame artifacts that degrade `HQ-SAM 2` (`0.4464 IoU`, `4.79%` BGLeak).
- **Worst-case failures (`failure_01`–`failure_06`)**:
  - Primarily driven by genuine ImageNet box-vs-semantic GT conflicts ([oxcart](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_01_hq_sam2_ILSVRC2012_val_00011705.png), [viaduct](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_02_hq_sam2_ILSVRC2012_val_00009733.png), [spotlight](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_03_hq_sam2_ILSVRC2012_val_00039549.png), [orange](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_05_hq_sam2_ILSVRC2012_val_00029447.png), [maypole](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_06_hq_sam2_ILSVRC2012_val_00028476.png)) and front-layer guardrail occlusion in [rapeseed](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/VISUAL_COMPARISONS/failure_04_hq_sam2_ILSVRC2012_val_00003137.png) (`IoU=0.000–0.004` across all PVS/SAM1/SAM2 models vs. `0.6461` for `SAM 3 (PCS)`).

---

## 10. Answers to All 8 Final Research Questions

1. **Which SAM model produces the most accurate foreground masks?**
   **`HQ-SAM 2`** produces the most accurate masks across **mIoU (`0.8299`, 95% CI `[0.8214, 0.8385]`)**, **class-balanced mIoU (`0.8456`)**, **micro-IoU (`0.8430`)**, and **Dice (`0.8896`)**, ranking #1 ahead of `SAM 3.1 (PVS)` (`0.8261` mIoU) and `SAM 3 (PVS)` (`0.8229` mIoU).

2. **Which model preserves the maximum amount of genuine foreground information?**
   **`HQ-SAM 2`** preserves the highest foreground completeness with **`89.36%` recall** and the **lowest foreground pixel loss rate (`10.64%`)**, outperforming `EfficientViT-SAM-XL1` (`11.04%` loss), `SAM 3.1 (PVS)` (`11.37%` loss), and `SAM 3 (PVS)` (`11.90%` loss).

3. **Which model retains the fewest unwanted background pixels?**
   - By **image-wide background leakage rate (`FP / (TN + FP)`)**, **`SAM 3 (PCS)`** retains the fewest background pixels overall (**`1.67%`**, ahead of `SAM 3.1 (PCS)` at `1.83%`), because its detector confidence threshold strictly suppresses uncertain peripheral textures—at the expense of higher foreground loss (`14.44%`) and `5` (`SAM 3 PCS`) to `43` (`SAM 3.1 PCS`) empty masks.
   - By **foreground precision (`TP / (TP + FP)`)**—and among robust zero-collapse interactive models—**`SAM 2 Large`** achieves the highest precision (**`91.86%`**, lowest `bg_fdr = 8.14%`) and lowest PVS background leakage (**`2.23%`** vs. `HQ-SAM 2` `2.68%`).

4. **Which model produces the most accurate object boundaries?**
   **`HQ-SAM 2`** achieves the highest boundary quality by a decisive margin: **`0.6827` Boundary IoU** and **`0.8302` Boundary F1**, surpassing the #2 boundary model (`SAM 3 (PVS)`: `0.6687` B-IoU, `0.8189` B-F1) by `+1.39 pp` Boundary IoU (`p = 0.000`) and surpassing `SAM 3.1 (PVS)` (`0.6558`) by `+2.69 pp` (`p = 0.000`), thanks to fusing high-resolution early/late Hiera features with an HQ output token.

5. **Which model performs most consistently across different object categories?**
   Consistency across the `673` evaluated ImageNet classes is co-led by **`SAM 3.1 (PVS)`** and **`HQ-SAM 2`**:
   - **`SAM 3.1 (PVS)`** exhibits the lowest cross-class standard deviation (**`0.1350`**) and lowest mean per-class failure rate (**`7.23%`**), performing especially consistently on multi-category scenes (`0.7300 mIoU`, `18.21%` fail).
   - **`HQ-SAM 2`** holds the highest class-balanced macro mIoU (**`0.8456`**), highest median class mIoU (**`0.8930`**), narrowest class interquartile range (**`0.1486`**), and highest fraction of classes achieving `>= 0.80 mIoU` (**`74.00%`**, `498 / 673` classes vs. `72.36%` for `SAM 3.1 (PVS)`).

6. **Does the newest SAM model outperform previous generations for bounding-box-guided static image segmentation?**
   **Partially—only in its interactive PVS mode against older un-refined models, and NOT against `HQ-SAM 2`:**
   - Using its default concept-detection (**PCS**) API (`Sam3MultiplexVideoPredictor`), the newest `SAM 3.1 (PCS)` (`0.7767 mIoU`, `13.85%` fail, `2.15%` empty) **underperforms every older SAM generation**, including `SAM ViT-H` (`0.8018`) and `SAM 3 (PCS)` (`0.7996`), because Multiplex PCS is designed for multi-object concept/video queries rather than single-box mask refinement.
   - Using its tracker **PVS** box-corner mode, **`SAM 3.1 (PVS)` (`0.8261 mIoU`) does outperform `SAM 3 (PVS)` (`0.8229`), `SAM 2.1 Large` (`0.8185`), `HQ-SAM` (`0.8161`), and `SAM ViT-H` (`0.8018`)**, and reaches the lowest overall failure rate (`8.45%`), yet **still trails `HQ-SAM 2` (`0.8299 mIoU`, `0.6827 B-IoU`)** while consuming `4.86x` more compute time and `3.61x` more GPU memory.

7. **Is the performance difference statistically meaningful?**
   **Yes.** Using 2,000-image paired bootstrap resampling (`n_boot = 2,000`), **`HQ-SAM 2`'s superiority is statistically significant (`p <= 0.030`) over every evaluated model** in mIoU (`+0.0038` over `SAM 3.1 (PVS)`, `p = 0.030`; `+0.0069` over `SAM 3 (PVS)`, `p = 0.000`; `+0.0113` over `SAM 2.1 Large`, `p = 0.000`; `+0.0281` over `SAM ViT-H`, `p = 0.000`; `+0.2434` over `GrabCut`, `p = 0.000`) and highly significant (`p = 0.000`) over every model in **Boundary IoU** (`+0.0139` to `+0.3175`) and **FG loss reduction** (except `EfficientViT-SAM-XL1` on FG loss alone, `p = 0.064`). All `p`-values and 95% CIs are documented in [PAIRED_BOOTSTRAP_CIS.csv](file:///c:/Users/Aashutosh%20Raj/Desktop/test%20research/outputs/analysis/PAIRED_BOOTSTRAP_CIS.csv).

8. **Which model should be selected for large-scale ImageNet foreground extraction?**
   **Select `HQ-SAM 2` (`sam2.1_hq_hiera_large.pt`)** as the primary segmentation extractor for large-scale ImageNet dataset preprocessing:
   - It delivers the best overall accuracy (**`0.8299` mIoU**, **`0.8896` Dice**, **`0.6827` Boundary IoU**, **`10.64%` FG loss**, **`0%` empty-mask collapses**).
   - It simultaneously unlocks ~`4.9x–8.5x` faster throughput (`97.8 ms/image`, >10 images/s on a single RTX 4000 Ada) and `3.6x–3.7x` lower VRAM (`1.59 GB`) than SAM 3.1 / SAM ViT-H / HQ-SAM, reducing single-GPU wall time per 1,000,000 images from ~`132.0` hours (`SAM 3.1 PVS`) and ~`226.8` hours (`SAM ViT-H`) to ~`27.2` hours (`HQ-SAM 2`, extrapolated linearly from measured mean per-image inference latency).
   - *Optional secondary heuristic for multi-category cluttered crops*: if downstream pipelines specifically flag ambiguous occluded multi-category boxes (`diff_multi_category` where a non-target foreground object may sit in front), `SAM 3.1 (PVS)` (`8.45%` fail overall, `18.21%` vs. `20.99%` on `diff_multi_category`) or `SAM 3 (PCS)` (as an auxiliary guardrail/distractor filter) can be inspected, but **`HQ-SAM 2` remains the single strongest and most balanced choice overall**.
