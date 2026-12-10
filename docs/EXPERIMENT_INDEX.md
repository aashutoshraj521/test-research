# Experiment evidence index

[Measured findings and limitations](PROJECT_STATUS.md) · [History](CHANGELOG.md)

Studies 1–2 entered in bdc05f6 and 3–6 in 78cef89. These questions summarize the comparisons retrospectively. Later studies reuse the instance cohort. Historical recommendations require researcher approval.

## 1. SAM selection

Which method preserves foreground best on the same 2,000 images? Compare union masks, difficult cases and paired intervals.

- [SAM_BENCHMARK_REPORT.md](../SAM_BENCHMARK_REPORT.md) · [FAILURE_ANALYSIS.md](../FAILURE_ANALYSIS.md) · [CONFIG.yaml](../CONFIG.yaml) · [EVALUATION_MANIFEST.csv](../EVALUATION_MANIFEST.csv)
- [MODEL_COMPARISON.csv](../MODEL_COMPARISON.csv) · [PER_IMAGE_RESULTS.csv](../PER_IMAGE_RESULTS.csv) · [PER_CLASS_RESULTS.csv](../PER_CLASS_RESULTS.csv) · [outputs/analysis/PAIRED_BOOTSTRAP_CIS.csv](../outputs/analysis/PAIRED_BOOTSTRAP_CIS.csv) · [outputs/analysis/DIFFICULT_CASE_COMPARISON.csv](../outputs/analysis/DIFFICULT_CASE_COMPARISON.csv) · [outputs/predictions/](../outputs/predictions/) · [VISUAL_COMPARISONS/](../VISUAL_COMPARISONS/)
- [scripts/download_assets.py](../scripts/download_assets.py) · [scripts/prepare_dataset.py](../scripts/prepare_dataset.py) · [scripts/run_model.py](../scripts/run_model.py) · [scripts/evaluate_results.py](../scripts/evaluate_results.py) · [scripts/generate_visuals.py](../scripts/generate_visuals.py) · [scripts/common_metrics.py](../scripts/common_metrics.py)

## 2. Instance verification

Does the ranking hold per box across 1,000 images? Use verified Tier 1 for primary inference and approximate Tier 2 for sensitivity checks.

- [INSTANCE_BENCHMARK_REPORT.md](../INSTANCE_BENCHMARK_REPORT.md) · [INSTANCE_MODEL_COMPARISON.csv](../INSTANCE_MODEL_COMPARISON.csv) · [PER_INSTANCE_RESULTS.csv](../PER_INSTANCE_RESULTS.csv) · [ANNOTATION_MISMATCHES.csv](../ANNOTATION_MISMATCHES.csv)
- [outputs/instance_eval/INSTANCE_MANIFEST.csv](../outputs/instance_eval/INSTANCE_MANIFEST.csv) · [outputs/instance_eval/TIER1_VERIFIED.csv](../outputs/instance_eval/TIER1_VERIFIED.csv) · [outputs/instance_eval/TIER1_QA_LOG.csv](../outputs/instance_eval/TIER1_QA_LOG.csv) · [outputs/instance_eval/INSTANCE_PAIRED_BOOTSTRAP_CIS.csv](../outputs/instance_eval/INSTANCE_PAIRED_BOOTSTRAP_CIS.csv) · [outputs/instance_eval/CONFIDENCE_CORRELATION.csv](../outputs/instance_eval/CONFIDENCE_CORRELATION.csv) · [outputs/instance_eval/DUPLICATE_EXTRACTION_PAIRS.csv](../outputs/instance_eval/DUPLICATE_EXTRACTION_PAIRS.csv) · [INSTANCE_VISUAL_COMPARISONS/](../INSTANCE_VISUAL_COMPARISONS/)
- [scripts/run_instance_inference.py](../scripts/run_instance_inference.py) · [scripts/build_verified_instance_gt.py](../scripts/build_verified_instance_gt.py) · [scripts/evaluate_instance_results.py](../scripts/evaluate_instance_results.py) · [scripts/generate_instance_visuals.py](../scripts/generate_instance_visuals.py)

## 3. Boundary preservation

Does expansion recover more foreground than background? Compare fixed and adaptive radii against unchanged masks by size and image cluster.

- [BOUNDARY_PRESERVATION_REPORT.md](../BOUNDARY_PRESERVATION_REPORT.md) · [PREPROCESSING_CONFIG.yaml](../PREPROCESSING_CONFIG.yaml) · [DILATION_COMPARISON.csv](../DILATION_COMPARISON.csv) · [DILATION_SIZE_ANALYSIS.csv](../DILATION_SIZE_ANALYSIS.csv) · [BOUNDARY_PAIRED_BOOTSTRAP_CIS.csv](../BOUNDARY_PAIRED_BOOTSTRAP_CIS.csv) · [PER_INSTANCE_DILATION_RESULTS.csv](../PER_INSTANCE_DILATION_RESULTS.csv)
- [scripts/run_boundary_experiment.py](../scripts/run_boundary_experiment.py) · [scripts/generate_boundary_visuals.py](../scripts/generate_boundary_visuals.py) · [BOUNDARY_VISUAL_COMPARISONS/](../BOUNDARY_VISUAL_COMPARISONS/)

## 4. Connected components

Can the largest in-box component stand alone? Audit 11,366 components and inspect losses under occlusion.

- [CONNECTED_COMPONENT_REPORT.md](../CONNECTED_COMPONENT_REPORT.md) · [LARGEST_COMPONENT_AUDIT.csv](../LARGEST_COMPONENT_AUDIT.csv) · [PER_COMPONENT_RESULTS.csv](../PER_COMPONENT_RESULTS.csv) · [COMPONENT_STRATEGY_COMPARISON.csv](../COMPONENT_STRATEGY_COMPARISON.csv) · [COMPONENT_FILTERING_FAILURES.csv](../COMPONENT_FILTERING_FAILURES.csv) · [outputs/instance_eval/COMPONENT_FILTERING_DISPROPORTIONALITY.csv](../outputs/instance_eval/COMPONENT_FILTERING_DISPROPORTIONALITY.csv)
- [scripts/analyze_components.py](../scripts/analyze_components.py) · [scripts/build_component_reference_set.py](../scripts/build_component_reference_set.py) · [scripts/generate_component_visuals.py](../scripts/generate_component_visuals.py) · [COMPONENT_VISUAL_COMPARISONS/](../COMPONENT_VISUAL_COMPARISONS/)

## 5. DINOv2 threshold calibration

Can similarity distinguish genuine parts from distractors? Compare masked pooling and CLS. Of 209 references, 204 unambiguous labels were split by image into 116 calibration and 88 evaluation labels.

- [CONNECTED_COMPONENT_REPORT.md](../CONNECTED_COMPONENT_REPORT.md) · [COMPONENT_REFERENCE_ANNOTATIONS.csv](../COMPONENT_REFERENCE_ANNOTATIONS.csv) · [COMPONENT_SIMILARITY_ANALYSIS.csv](../COMPONENT_SIMILARITY_ANALYSIS.csv) · [SIMILARITY_THRESHOLD_ANALYSIS.csv](../SIMILARITY_THRESHOLD_ANALYSIS.csv)
- [scripts/run_dinov2_components.py](../scripts/run_dinov2_components.py) · [scripts/evaluate_components_and_combined.py](../scripts/evaluate_components_and_combined.py) · [outputs/instance_eval/COMPONENT_METADATA_SCORED.csv](../outputs/instance_eval/COMPONENT_METADATA_SCORED.csv) · [COMPONENT_VISUAL_COMPARISONS/](../COMPONENT_VISUAL_COMPARISONS/)

## 6. Combined preprocessing

Does filtering before guarded dilation improve on raw masks? Compare C0 (all), C1 (largest in box), C2 (masked similarity) and other variants across radii.

- [PREPROCESSING_RECOMMENDATION.md](../PREPROCESSING_RECOMMENDATION.md) · [PREPROCESSING_CONFIG.yaml](../PREPROCESSING_CONFIG.yaml) · [COMBINED_PREPROCESSING_COMPARISON.csv](../COMBINED_PREPROCESSING_COMPARISON.csv) · [outputs/instance_eval/PER_INSTANCE_COMBINED_RESULTS.csv](../outputs/instance_eval/PER_INSTANCE_COMBINED_RESULTS.csv)
- [scripts/evaluate_components_and_combined.py](../scripts/evaluate_components_and_combined.py) · [scripts/test_preprocessing_math.py](../scripts/test_preprocessing_math.py) · [COMPONENT_VISUAL_COMPARISONS/](../COMPONENT_VISUAL_COMPARISONS/) · [BOUNDARY_VISUAL_COMPARISONS/](../BOUNDARY_VISUAL_COMPARISONS/)

## Supporting material

[Instance outputs](../outputs/instance_eval/) include cohort, candidate and run logs. The [dataset specification](../MASTER_DATASET_SPEC.md) and [metadata schema](../METADATA_SCHEMA.json) describe proposed storage. Use GitHub raw view for large tables.


## Phase A software fixture, 2026-12-09
Can class-blind shapes reduce external padding at equal pixels? Seven synthetic rectangles with alternating column masks exercise the hypothesis. [Fixture](../scripts/test_osr_buckets.py) and [prototype](../scripts/osr_buckets.py) extend 70cc605. Run .venv/Scripts/python.exe scripts/test_osr_buckets.py from root. [Results](bucket_fixture.json) in square, log K-means, grid order give 53.57%, 28.57%, 7.14% mean external padding at 112 pixels each. One partial batch each. No classifier. These deterministic in-sample software checks have no statistical uncertainty estimate or generalization claim. Extreme ratios initially violated area after snapping. Project infeasible centers to nearest admissible log ratio. Nearest mask sampling can erase thin stripes. Defer any selection pending approval and held-out geometry.

## ViPER implementation preparation

The ViT-B/16 work audited the published method and implemented its available source behavior in a guarded research framework. Evidence in the [reference audit](VIPER_REFERENCE_AUDIT.md), [implementation](VIPER_IMPLEMENTATION.md), [protocol](VIPER_EXPERIMENT_PROTOCOL.md) and [verification report](VIPER_VERIFICATION_REPORT.md) covers dataset-independent checks. Training, benchmark reproduction and ImageNet conclusions remain pending.

## ViPER Table 1 benchmark reproduction
See the [standard benchmark protocol](VIPER_BENCHMARK_PROTOCOL.md) for source provenance, CIFAR and Tiny-ImageNet inputs, and numerical reproduction status.

See the [CPU and CUDA comparison](VIPER_NUMERICAL_EQUIVALENCE.md), [Table 1 status](VIPER_REPRODUCTION_REPORT.md), and [machine-readable results](../results/viper_reproduction/table1.json). Controlled inputs match the released code at installed timm 1.0.31. Full benchmark trials remain pending.

The [CIFAR-10 inventory](../results/viper_reproduction/cifar10-inventory.json) records the verified archive checksum, sample counts, five cohort hashes and exact transform checks.

The [combined CIFAR inventory](../results/viper_reproduction/cifar-inventory.json) covers CIFAR-10, CIFAR+10 and CIFAR+50. The known samples and labels match between CIFAR+10 and CIFAR+50 in every paired trial.

The [full benchmark inventory](../results/viper_reproduction/benchmark-inventory.json) adds five Tiny-ImageNet trials and records all 20 cohort hashes. The [reproduction report](VIPER_REPRODUCTION_REPORT.md) explains the remaining historical checkpoint blocker.
