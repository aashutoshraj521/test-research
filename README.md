# Open Set Recognition experiments

Start with the [project status](docs/PROJECT_STATUS.md), [six-experiment evidence index](docs/EXPERIMENT_INDEX.md) and [change history](docs/CHANGELOG.md). The benchmark below covers the first two studies. The index also covers boundary preservation, component filtering, DINOv2 calibration and combined preprocessing.

Historical selections and pipeline recommendations are experimental. Researcher approval is required for adoption. The [implementation record](https://github.com/aashutoshraj521/osr-research/blob/main/docs/IMPLEMENTATION_RECORD.md) governs finalized decisions.

The ViPER [reference audit](docs/VIPER_REFERENCE_AUDIT.md), [CPU and CUDA comparison](docs/VIPER_NUMERICAL_EQUIVALENCE.md) and [standard benchmark protocol](docs/VIPER_BENCHMARK_PROTOCOL.md) document the architecture and Table 1 reproduction. See the [reproduction report](docs/VIPER_REPRODUCTION_REPORT.md) for trial status and the [ImageNet experiment protocol](docs/VIPER_EXPERIMENT_PROTOCOL.md) for the separate, approval-gated study.

## SAM ImageNet Foreground Extraction Benchmark & Instance Verification

Controlled experimental evaluation selecting the optimal Segment Anything Model (SAM) variant for bounding-box-guided foreground extraction on ImageNet (`ILSVRC2012` bounding boxes evaluated against pixel-level `ImageNet-S` ground truth).

**Benchmark recommendation:** **`HQ-SAM 2`** (`sam2.1_hq_hiera_large.pt`) — superior region and boundary accuracy across both image-level evaluation (`N = 2,000` images, `673` WordNet classes, `11` models) and independent per-instance verification (`2,352` boxes across `1,000` images; `153` manually visually verified instance masks), running `4.9x–27.8x` faster than SAM 3.1 / SAM ViT-H at `1.59 GB` peak VRAM.

---

## Key Reports & Deliverables

### 1. Full 11-Model Image-Level Benchmark (`N = 2,000` images, `673` classes)
- **[SAM_BENCHMARK_REPORT.md](SAM_BENCHMARK_REPORT.md)** — Complete methodology, 5-way ImageNet/ImageNet-S correspondence audit (`12,419 -> 7,956 -> 2,000`), paired bootstrap confidence intervals (`n_boot = 2,000`), difficult-case analyses, and direct answers to all 8 research questions.
- **[FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)** — Quantitative & visual root-cause taxonomy covering degenerate collapses, PCS vs. PVS trade-offs, thin-structure losses, and bounding-box vs. semantic GT mismatches.
- **[CONFIG.yaml](CONFIG.yaml)** — Full reproducible environment, library versions, hardware configuration, exact upstream repository commits, and difficulty thresholds.
- **[EVALUATION_MANIFEST.csv](EVALUATION_MANIFEST.csv)** — Stratified 2,000-image cohort metadata (`3,352` target bounding boxes).
- **[MODEL_COMPARISON.csv](MODEL_COMPARISON.csv)** | **[PER_IMAGE_RESULTS.csv](PER_IMAGE_RESULTS.csv)** | **[PER_CLASS_RESULTS.csv](PER_CLASS_RESULTS.csv)**
- Supporting analysis: [PAIRED_BOOTSTRAP_CIS.csv](outputs/analysis/PAIRED_BOOTSTRAP_CIS.csv), [DIFFICULT_CASE_COMPARISON.csv](outputs/analysis/DIFFICULT_CASE_COMPARISON.csv)
- Qualitative comparisons: [VISUAL_COMPARISONS/](VISUAL_COMPARISONS/)

### 2. Instance-Level Verification (`HQ-SAM 2` vs. `SAM 3.1 (PVS)`)
- **[INSTANCE_BENCHMARK_REPORT.md](INSTANCE_BENCHMARK_REPORT.md)** — Independent per-box extraction verification across all `576` multi-target images (`1,928` boxes) + `424` stratified single-target images (`2,352` instances total across all `673` classes). Includes a **Tier-1 manually visually verified instance-GT subset (`N = 153`)** and **Tier-2 approximate box-constrained evaluation (`N = 2,145` valid boxes)**, plus duplicate-extraction and confidence-calibration audits.
- **[INSTANCE_MODEL_COMPARISON.csv](INSTANCE_MODEL_COMPARISON.csv)** | **[PER_INSTANCE_RESULTS.csv](PER_INSTANCE_RESULTS.csv)** | **[ANNOTATION_MISMATCHES.csv](ANNOTATION_MISMATCHES.csv)**
- Supporting analysis: [INSTANCE_PAIRED_BOOTSTRAP_CIS.csv](outputs/instance_eval/INSTANCE_PAIRED_BOOTSTRAP_CIS.csv), [CONFIDENCE_CORRELATION.csv](outputs/instance_eval/CONFIDENCE_CORRELATION.csv), [DUPLICATE_EXTRACTION_PAIRS.csv](outputs/instance_eval/DUPLICATE_EXTRACTION_PAIRS.csv), [TIER1_VERIFIED.csv](outputs/instance_eval/TIER1_VERIFIED.csv)
- Instance visual panels: [INSTANCE_VISUAL_COMPARISONS/](INSTANCE_VISUAL_COMPARISONS/)

---

## Summary Results

### Image-Level Benchmark (`N = 2,000`, `673` classes)

| Model | mIoU | Dice | Boundary IoU | Precision | Recall | FG Loss | BG Leakage | Time/img | Failure Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GrabCut | 0.5864 | 0.6841 | 0.3652 | 0.7446 | 0.7132 | 0.2868 | 0.0661 | 3445.5 ms | 33.40% |
| SAM ViT-H | 0.8018 | 0.8659 | 0.6409 | 0.9074 | 0.8566 | 0.1434 | 0.0319 | 816.6 ms | 10.75% |
| HQ-SAM | 0.8161 | 0.8793 | 0.6584 | 0.9142 | 0.8759 | 0.1241 | 0.0235 | 830.9 ms | 10.00% |
| SAM 2 Large | 0.8171 | 0.8788 | 0.6633 | **0.9186** | 0.8733 | 0.1267 | 0.0223 | 94.7 ms | 9.80% |
| SAM 2.1 Large | 0.8185 | 0.8802 | 0.6633 | 0.9154 | 0.8773 | 0.1227 | 0.0244 | 94.2 ms | 9.80% |
| **HQ-SAM 2** | **0.8299** | **0.8896** | **0.6827** | 0.9148 | **0.8936** | **0.1064** | 0.0268 | 97.8 ms | 8.85% |
| EfficientViT-SAM-XL1 | 0.8176 | 0.8800 | 0.6607 | 0.9017 | 0.8896 | 0.1104 | 0.0338 | **64.3 ms** | 9.65% |
| SAM 3 (PVS) | 0.8229 | 0.8839 | 0.6687 | 0.9165 | 0.8810 | 0.1190 | 0.0263 | 171.7 ms | 9.05% |
| SAM 3 (PCS) | 0.7996 | 0.8648 | 0.6347 | 0.9117 | 0.8556 | 0.1444 | **0.0167** | 307.1 ms | 11.10% |
| SAM 3.1 (PCS) | 0.7767 | 0.8422 | 0.6103 | 0.8973 | 0.8276 | 0.1724 | 0.0183 | 546.3 ms | 13.85% |
| SAM 3.1 (PVS) | 0.8261 | 0.8870 | 0.6558 | 0.9160 | 0.8863 | 0.1137 | 0.0264 | 475.2 ms | **8.45%** |

### Instance-Level Verification (Tier-1 Verified `N = 153` Instances & Tier-2 Valid `N = 2,145`)

| Model | T1 mIoU | T1 Boundary IoU | T1 Dice | T1 FG Loss | T1 Failure Rate | T2 Box-Clipped mIoU | Box Decode Time | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HQ-SAM 2** | **0.8552** | **0.7398** | **0.9141** | **8.78%** | **3.92%** | **0.7728** | **11.41 ms** | **1,590.5 MB** |
| SAM 3.1 (PVS) | 0.8458 | 0.7168 | 0.9076 | 9.69% | 5.23% | 0.7687 | 316.75 ms | 5,741.9 MB |

*Paired bootstrap (`HQ-SAM 2 - SAM 3.1 PVS`) on Tier-1: `+0.0094` mIoU (`p = 0.004`), `+0.0230` Boundary IoU (`p = 0.000`), `-0.91 pp` FG Loss (`p = 0.003`). Both models exhibit `0.00%` distinct-box duplicate collapses; duplicate pairs (`mask_iou >= 0.70`, `4.62%` / `4.82%`) stem entirely from redundant overlapping ILSVRC2012 XML boxes.*

---

## Reproducibility & Scripts

All evaluation scripts live in [`scripts/`](scripts/):
- [`download_assets.py`](scripts/download_assets.py) — Downloads checkpoints and ILSVRC2012/ImageNet-S archives (checkpoints, raw datasets, virtual environment, and raw mask PNG outputs are excluded from Git via `.gitignore`).
- [`prepare_dataset.py`](scripts/prepare_dataset.py) — Runs 5-way annotation validation and stratified cohort selection.
- [`run_model.py`](scripts/run_model.py), [`evaluate_results.py`](scripts/evaluate_results.py), [`generate_visuals.py`](scripts/generate_visuals.py) — Full 11-model image-level pipeline.
- [`run_instance_inference.py`](scripts/run_instance_inference.py), [`build_verified_instance_gt.py`](scripts/build_verified_instance_gt.py), [`evaluate_instance_results.py`](scripts/evaluate_instance_results.py), [`generate_instance_visuals.py`](scripts/generate_instance_visuals.py) — Instance-level verification pipeline.
