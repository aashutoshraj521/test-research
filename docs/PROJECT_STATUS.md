# Experimental status

Updated 2026-12-07. Documentation setup complete. No current or ongoing experiment identified. No experiments were run during setup.

## Completed studies and measured findings

See the [evidence index](EXPERIMENT_INDEX.md) for each report, CSV, script and visual directory. Results below come from saved evaluations.

| Study | Finding | Evidence commit |
|---|---|---|
| [SAM benchmark](../SAM_BENCHMARK_REPORT.md) | Across 2,000 images and 673 classes, HQ-SAM 2 led 11 methods with 0.8299 mean IoU and 0.6827 boundary IoU. Failure rate was 8.85%. | [bdc05f6](https://github.com/aashutoshraj521/test-research/commit/bdc05f6) |
| [Instance verification](../INSTANCE_BENCHMARK_REPORT.md) | On 153 verified masks from 128 images, HQ-SAM 2 scored 0.8552 mean IoU versus 0.8458 for SAM 3.1 PVS. Paired difference 0.0094 (95% CI 0.0025 to 0.0183). | bdc05f6 |
| [Boundary preservation](../BOUNDARY_PRESERVATION_REPORT.md) | Two-pixel dilation reduced verified mean IoU by 0.02945 (95% CI -0.04079 to -0.01885). Zero pixels performed best among fixed radii. | [78cef89](https://github.com/aashutoshraj521/test-research/commit/78cef89) |
| [Connected components](../CONNECTED_COMPONENT_REPORT.md) | 783 of 2,352 masks had multiple components. Largest-only filtering discarded 12,034 genuine foreground pixels on verified masks. | 78cef89 |
| [DINOv2 calibration](../SIMILARITY_THRESHOLD_ANALYSIS.csv) | At cosine threshold 0.300, 88 held-out labels yielded 92% recall, 59.74% precision and 81.58% false acceptance. | 78cef89 |
| [Combined preprocessing](../COMBINED_PREPROCESSING_COMPARISON.csv) | Verified mean IoU was 0.855220 raw, 0.855295 filtered without dilation and 0.857098 filtered with adaptive dilation. Neither gain over raw was significant (p = 0.535 and 0.237). | 78cef89 |

## Failures and limits

[Thin structures and annotation mismatches](../FAILURE_ANALYSIS.md) complicate scoring. The 2,145 valid Tier-2 boxes use approximate references. They cannot substitute for verified masks. Fixed dilation added background, especially on small objects. Largest-only filtering lost occluded parts, and similarity was unreliable on tiny fragments. See [component failures](../COMPONENT_FILTERING_FAILURES.csv) and [visual examples](../COMPONENT_VISUAL_COMPARISONS/). These studies measure extraction quality. Downstream OSR performance remains unknown.

## Pending review

ChatGPT should independently review the [pipeline proposal](../PREPROCESSING_RECOMMENDATION.md) and [archive proposal](../MASTER_DATASET_SPEC.md). Researcher approval remains pending here for HQ-SAM 2, masked DINOv2 filtering at 0.300 without dilation (C2+D0), optional adaptive dilation and retention of raw variants. Review the high false acceptance rate and uncertain gains over raw masks before adoption. Keep full extraction, compositing, training, maximum-logit scoring and OSR evaluation on hold pending sign-off.
### 2026-12-09 Phase A — Prototype frozen log-ratio and grid bucket searches (parent 9e38561)
Preparation only. No acquisition, production or training. See docs/EXPERIMENT_INDEX.md for evidence and outstanding gates.

### 2026-12-09 Phase A — Measure synthetic padding and retain partial geometry batches (parent 70cc605)
Preparation only. No acquisition, production or training. See docs/EXPERIMENT_INDEX.md for evidence and outstanding gates.

## 2026-12-10 ViPER reference audit
Started on clean experimental main at 985613adb98d2065d02b3c9fd1d7cc543da6f0a8, synchronized with origin/main. Working branch codex/viper-osr. Verified the paper link, upstream revision and source discrepancies in [the reference audit](VIPER_REFERENCE_AUDIT.md). Next implement the ViT/VPT and objective modes. Missing official entry point and exact historical pretrained artifact remain open. Implementation and synthetic verification only.

## 2026-12-10 ViT and VPT architecture
Implemented fixed-grid timm ViT-B/16 and deep layer prompts, with explicit local checkpoint validation. Six small-tensor model tests passed. Next verify both objectives and run the full-size synthetic pass.

## 2026-12-10 ViPER permutation and objectives
Five objective tests passed. One full ViT-B/16 CUDA synthetic forward/backward verified 85,895,430 total, 96,774 trainable, 85,798,656 frozen parameters for K=6. Next add guarded configuration and epoch-boundary state.

## 2026-12-10 Guarded training and resume
Added five disabled-by-default profiles, the authorized CLI entry points and epoch-boundary optimizer, scheduler, RNG, and checkpoint state. Four synthetic framework tests passed. CLI denied an unauthorized invocation before loading data. Next checkpoint the canonical manifest adapter and OSR metrics.

## 2026-12-10 Matched data adapter
Added the schema 1.2 foreground Parquet projection, explicit source-group cohort, shared WNID labels and instance exposures. Seven temporary-image tests passed. Production integration still requires an approved cohort, class split and final manifests. Next verify scoring and semantic probes.

## 2026-12-10 OSR metrics and semantic interfaces
Eight OSR tests passed, including AUROC agreement with SciPy on tied fixtures and distinct reference endpoint diagnostics. Four semantic fixture tests passed. Added cross-condition evaluation hooks. Next run the combined verification and record evidence.

## 2026-12-10 Dataset-independent verification
Final combined verification for this checkpoint passed 40 tests in 14.476 seconds (0 failures, 0 skips). Covers objective, architecture, inputs, checkpoint resume, atomic and exclusive writes, calibration, semantic interfaces and CLI gates. CUDA smoke and dependency evidence will be recorded in the final report. No production dataset, training, preprocessing, or artifact acquisition was initiated.

## 2026-12-10 ViPER implementation handoff
Final combined suite passed 41 tests in 23.008 seconds, including the safetensors loader. See [implementation](VIPER_IMPLEMENTATION.md), [future commands and protocol](VIPER_EXPERIMENT_PROTOCOL.md), and [verification report](VIPER_VERIFICATION_REPORT.md). Production data verification, official benchmark reproduction and evaluation of the ImageNet hypothesis remain pending. Next require completed preprocessing, approved WNID splits and matched cohort, artifact approval and explicit training authorization. The canonical osr-research checkout was verified clean at 4f130c6e7a0ca13ba2602cca9bf36b56cd9ceeea.

## 2026-12-10 Paper-equation mode approved for VIT-E01 and VIT-E02

Applied the researcher-approved paper position and loss equations to the primary pair at λ = 0.5. All five profiles passed configuration validation with Python site packages disabled. The resolved primary settings differ only in experiment ID, image condition and output path. The released reference and ablations match the previous revision. Production validation and training still require the inputs and authorization listed in the [experiment protocol](VIPER_EXPERIMENT_PROTOCOL.md). The existing dataset transfer was inspected read-only.

## 2026-12-10 ViPER standard benchmark reproduction startup
Verified paper, upstream revision, resource isolation, and dataset endpoints. The historical checkpoint and source for the README training entry point are missing. See the [benchmark protocol](VIPER_BENCHMARK_PROTOCOL.md).

## 2026-12-10 ViPER numerical equivalence and benchmark tooling

The controlled comparison passed 73 checks per device on CPU and RTX 4000 Ada. The latest suite passed 46 tests in 24.765 s. Added HTTPS archive acquisition, a split and inventory adapter, and a single-trial runner with raw logits and checkpoint recovery. The [numerical report](VIPER_NUMERICAL_EQUIVALENCE.md) has measured errors. The [Table 1 report](VIPER_REPRODUCTION_REPORT.md) retains all trials as pending while archives transfer and the historical checkpoint remains unconfirmed. Source and acquisition planning is at `ce2a3ee`. The experimental branch holds all benchmark work.

## 2026-12-10 Verified CIFAR-10 archive and cohorts

Verified the official archive against its reference MD5, inventoried 60,000 images, saved all five CIFAR-10 OSR trial manifests and matched 15 reference transforms exactly. The [inventory](../results/viper_reproduction/cifar10-inventory.json) records the archive and manifest hashes. Five focused benchmark tests passed in 0.369 s, including ordered range recovery. CIFAR-100 and Tiny-ImageNet transfer and verification continue. CIFAR-10 training remains blocked on historical weight provenance. The numerical equivalence checkpoint is `9aa9679`.

## 2026-12-10 Verified all CIFAR benchmark inputs

Confirmed CIFAR-100 archive integrity, all 15 CIFAR trial manifests, and exact upstream membership, target mapping and transform checks on 45 partitions. CIFAR+10 and CIFAR+50 share known training and test IDs in every matched trial. The full ViPER suite passed 47 tests in 22.252 s and pip reported no broken requirements. Evidence is in the [CIFAR inventory](../results/viper_reproduction/cifar-inventory.json). Tiny-ImageNet is in progress. The CIFAR-10 checkpoint is `c894a6e`.

## 2026-12-10 Completed standard benchmark input verification

Verified all three archives, decoded 120,000 Tiny-ImageNet JPEGs, and built 20 released cohort manifests. Sixty membership/label checks and 60 transformed-tensor checks matched the upstream source exactly. The latest suite passed 47 tests in 25.156 s with exit 0, and `pip check` reported no broken requirements. The [full inventory](../results/viper_reproduction/benchmark-inventory.json) records digests and counts. The [reproduction report](VIPER_REPRODUCTION_REPORT.md) records zero completed training trials, the historical checkpoint gate and the independent ImageNet transfer snapshot. Resume with the paired CIFAR-10 pilot after confirming weight provenance or receiving explicit authorization for the pinned-default reconstruction. The CIFAR+ checkpoint is `f29618b`.
