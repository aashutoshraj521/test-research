# ViPER reproduction report

## Table 1 AUROC

| Benchmark | Method | Published (%) | Measured mean (%) | SD | Difference (pp) | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| CIFAR-10 | VPT | 93.0 | — | — | — | Red, trials incomplete |
| CIFAR-10 | VPT + ViPER | 96.8 | — | — | — | Red, trials incomplete |
| CIFAR+10 | VPT | 95.8 | — | — | — | Red, trials incomplete |
| CIFAR+10 | VPT + ViPER | 97.9 | — | — | — | Red, trials incomplete |
| CIFAR+50 | VPT | 92.5 | — | — | — | Red, trials incomplete |
| CIFAR+50 | VPT + ViPER | 98.1 | — | — | — | Red, trials incomplete |
| Tiny-ImageNet | VPT | 95.7 | — | — | — | Red, trials incomplete |
| Tiny-ImageNet | VPT + ViPER | 97.6 | — | — | — | Red, trials incomplete |

### Paired ViPER improvement

| Benchmark | Published gain (pp) | Measured gain (pp) | Uncertainty | Status |
| --- | ---: | ---: | --- | --- |
| CIFAR-10 | 3.8 | — | — | Pending |
| CIFAR+10 | 2.1 | — | — | Pending |
| CIFAR+50 | 5.6 | — | — | Pending |
| Tiny-ImageNet | 1.9 | — | — | Pending |

The [machine-readable results](../results/viper_reproduction/table1.json) include all 40 pending benchmark-method trials. Secondary Tables 2–4, full training logs, learning curves, ROC and OSCR curves, score distributions, trial uncertainty and baseline versioning are pending. The [numerical equivalence report](VIPER_NUMERICAL_EQUIVALENCE.md) contains actual controlled-input loss, gradient and architecture evidence. The [benchmark protocol](VIPER_BENCHMARK_PROTOCOL.md) records hardware, acquisition and training settings.

## Verified inputs and remaining gate

The [inventory](../results/viper_reproduction/benchmark-inventory.json) records verified archive digests for CIFAR-10, CIFAR-100 and Tiny-ImageNet and manifest hashes for all 20 released splits. All 60 partition memberships and 60 sampled transforms agreed exactly with the released code. The runner supports the first CIFAR-10 VPT and ViPER pair with one local pretrained artifact and matching cohort and seeds.

The verified source checkout is fixed at `04e293a5eff006e423d1bba711971d40be6fe63f`. The released code's untagged timm request leaves the authors' historical weight identity unresolved. Its README training module is absent across the released history. The existing AugReg2 candidate is attributable to timm 1.0.31. Approval to use it for a labeled reconstruction, or provenance for the authors' exact artifact, is required before starting the benchmark pilot under the researcher's checkpoint constraint. No model artifact was acquired, no benchmark training checkpoint exists, and no measured AUROC or training-duration estimate is available.

## Independent ImageNet acquisition

The final read-only snapshot showed the existing ImageNet training transfer at 3,310 of 70,524 verified pieces, with 6,941,573,120 of 147,897,477,120 verified bytes. The live partial measured 6,945,767,424 bytes. Validation remained complete at 6,744,924,160 bytes and 3,217 verified pieces, with SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`. The original downloader processes and lock file were present, and D: had 972,801,802,240 bytes free. The ViPER acquisition process exited successfully. The canonical repository matched `4f130c6` and its `origin/main`. No foreground processing or ImageNet training was launched.

## Scientific limits

Pretraining can expose the ViT encoder to concepts from downstream unknown classes. The scope is pretrained downstream OSR, with only designated known classes in the benchmark training batches. Calibration based on the final test set limits interpretation of threshold-dependent metrics. The score temperature and OE reduction affect the numerical comparison, and the historical score/training path, artifact and per-trial random seeds cannot be reconstructed from the release alone. The controlled checks ran on an RTX 4000 Ada with torch 2.10.0+cu128, timm 1.0.31 and Python 3.12.10. The paper reports an RTX 3090.

**NOT VERIFIED — DO NOT START FOREGROUND EXPERIMENTS.** The historical pretrained asset is unidentified and no full benchmark trial has produced AUROC.
