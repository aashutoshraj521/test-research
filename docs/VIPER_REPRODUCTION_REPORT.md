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

Pretraining can expose the ViT encoder to concepts from downstream unknown classes. The scope is pretrained downstream OSR, with only designated known classes in the benchmark training batches. Calibration based on the final test set limits interpretation of threshold-dependent metrics. The score temperature and OE reduction affect the numerical comparison, and the historical score/training path, artifact and per-trial random seeds cannot be reconstructed from the release alone. The controlled checks ran on an RTX 4000 Ada with torch 2.10.0+cu128, timm 1.0.31 and Python 3.12.10. The paper reports an RTX 3090.

**NOT VERIFIED — DO NOT START FOREGROUND EXPERIMENTS.** The historical pretrained asset is unidentified and no full benchmark trial has produced AUROC.
