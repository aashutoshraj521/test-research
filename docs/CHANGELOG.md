# Experimental changelog

## 2026-12-07

Added permanent instructions, [status](PROJECT_STATUS.md), [evidence index](EXPERIMENT_INDEX.md) and README navigation. Converted workstation links to relative paths. No experimental data or methods changed.

## Earlier evidence imports

- [78cef89](https://github.com/aashutoshraj521/test-research/commit/78cef89) added boundary, component, threshold and combined studies plus dataset design proposals.
- [bdc05f6](https://github.com/aashutoshraj521/test-research/commit/bdc05f6) added the SAM benchmark and instance verification.
2026-12-09 Phase A synthetic geometry checks and batch accounting. See docs/EXPERIMENT_INDEX.md.

## 2026-12-10

Added the ViPER ViT-B/16 implementation, released and paper objective modes, five guarded profiles, paired data validation, resumable training, open-set evaluation and semantic probe interfaces. See [ViPER verification](VIPER_VERIFICATION_REPORT.md).

Applied the researcher-approved ViPER paper equations to VIT-E01 and VIT-E02. See the [experiment protocol](VIPER_EXPERIMENT_PROTOCOL.md) for the exact modes and scope.

## 2026-12-10 Standard ViPER benchmarks
Reverified the paper and official release, documented reproduction blockers, and recorded the benchmark acquisition plan.

Compared the pinned authors' model and trainer with the local implementation on CPU and CUDA. Added serial verified acquisition, public benchmark cohort construction, checkpointed trial execution, tests and reproducibility evidence.

Verified CIFAR-10, built five released trial manifests, verified train and evaluation transforms against upstream, and added bounded range recovery.

Verified CIFAR-100 and all 15 CIFAR benchmark manifests, including exact membership and mapped-label checks against the released filters.

Verified Tiny-ImageNet archive integrity and all 20 primary benchmark cohorts. Recorded archive and cohort digests and the unresolved pretrained checkpoint gate.
