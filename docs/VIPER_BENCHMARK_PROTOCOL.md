# ViPER standard benchmark reproduction

## Source and acquisition checkpoint · 2026-12-10

The [CVF paper](https://openaccess.thecvf.com/content/CVPR2026F/papers/Wang_Disrupting_Positional_Encoding_for_Effective_Open_Set_Recognition_CVPRF_2026_paper.pdf) matched SHA-256 `56cb12874b82bd77a10d933c6abb741747c42ba689ca4d8b7a2007f867ee6890`. Its page 1 link identifies [the authors' release](https://github.com/helloxjb/ViPER-main/tree/04e293a5eff006e423d1bba711971d40be6fe63f). The clean local reference and remote HEAD both resolved to `04e293a5eff006e423d1bba711971d40be6fe63f`. The repository has no redistribution license. The upstream checkout and original split definitions stay outside this Git repository.

The README entry point imports `train_for_attention_diff.fit`, whose source is absent. The released `train.py` uses uniform-label cross-entropy, SGD at 0.03 and selection on known test accuracy. The paper specifies squared probability deviations and SGD at 0.01. With installed timm, `models/vpt.py` adds positions twice, including on clean inputs. The paper adds them once. See the [component-by-component source audit](VIPER_REFERENCE_AUDIT.md).

The pretrained request uses the untagged `vit_base_patch16_224` identifier. The paper and release omit the historical timm version, weight tag, filename and digest. The installed timm default is a pinned candidate. Its correspondence to the paper's checkpoint remains unverified. The source provides five class lists for every primary benchmark, but the entry point exits after one trial and supplies only seed 223. The seeds and run configuration used for Table 1 remain unavailable.

## Approved inputs

| Archive | Source | Expected bytes | Reference MD5 |
| --- | --- | ---: | --- |
| CIFAR-10 Python | [University of Toronto](https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz) | 170,498,071 | `c58f30108f718f92721af3b95e74349a` |
| CIFAR-100 Python | [University of Toronto](https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz) | 169,001,437 | `eb9058c3a382ffc7106e4002c42a8d85` |
| Tiny-ImageNet-200 | [Stanford CS231n](https://cs231n.stanford.edu/tiny-imagenet-200.zip) | 248,100,043 | [`90528d7ca1a48142e341f4ef8d21d0de`](https://zenodo.org/records/10720917) |

All three official hosts returned HTTP 200 and the listed lengths for HTTPS HEAD. Acquire serially with a bandwidth limit and use `%LOCALAPPDATA%/OSR-ViPER` on C: to avoid writes on the ImageNet drive. Use one benchmark GPU job at a time and check live device activity before launch. The RTX 4000 Ada initially reported 19,162 of 20,475 MiB free at 0% utilization. The Xeon w7-2595X has 26 cores and 52 logical processors. Windows reported 116,442,776 of 133,848,376 KiB RAM free.

At startup the ImageNet training manifest recorded 2,302 of 70,524 pieces and 4,827,643,904 of 147,897,477,120 verified bytes. The partial file length was 4,836,032,512 bytes. Validation remained complete with 3,217 of 3,217 pieces, 6,744,924,160 bytes and verified SHA-256 `c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0`. Two downloader processes and the existing lock file were observed. D: had 974,915,731,456 bytes free. The inspection used lock-free status and file metadata.

The experimental branch started at `f0f34aa`, synchronized with `origin/codex/viper-osr`. The canonical checkout was clean at `4f130c6`, synchronized with `origin/main`. This checkpoint contains zero completed benchmark trials.

## Released Table 1 protocol

| Benchmark | Known classes | Unknown classes | Known training | Known test | Unknown test |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 | 6 | 4 | 768 | 6,000 | 4,000 |
| CIFAR+10 | 4 | 10 | 512 | 4,000 | 1,000 |
| CIFAR+50 | 4 | 50 | 512 | 4,000 | 5,000 |
| Tiny-ImageNet | 20 | 180 | 2,560 | 1,000 | 9,000 |

Counts in this table follow from the released class lists, released cap of 128 known training images per class and standard archive class sizes. The adapter reads the pinned split literals locally, selects the first 128 images per class in loader order and preserves all known and unknown test samples. CIFAR+10 and CIFAR+50 use the same CIFAR-10 known classes for every split, with distinct CIFAR-100 unknown sets. Checkpoint reuse requires equal known sample and transform manifests, initialization, data streams, and training configuration for the matched trial. Tiny-ImageNet uses sorted WNIDs as in ImageFolder and uses the supplied validation annotations to recover class labels. The 10,000 unlabeled challenge images are outside Table 1.

Training uses bilinear resize to 224 × 224, torchvision RandAugment, tensor conversion, and dataset-specific normalization. Evaluation uses the same resize and normalization without augmentation. CIFAR uses mean (0.4914, 0.4822, 0.4465) and standard deviation (0.247, 0.2435, 0.2616). Tiny-ImageNet uses mean (0.4802, 0.4481, 0.3975) and standard deviation (0.2764, 0.2689, 0.2816). Released inference uses clean positions and max softmax at temperature 20, with higher values favoring known samples.

The available trainer uses SGD with momentum 0.9, weight decay 0.0001, no Nesterov, cosine annealing with T_max=50 and eta_min=0 per epoch, FP32, λ=0.5, 50 epochs, batch size 16 and evaluation batch size 128. The data loader uses 16 workers by default and keeps partial batches. The local runner uses zero workers on Windows to preserve memory and keep augmentation RNG in the checkpointed process. Its separate RNG streams pair methods within each trial. Trial 0 uses the released master seed 223 for initialization. Later trials use the repository's SHA-256 seed derivation. The released routine selects checkpoints on known test accuracy and evaluates unknowns every epoch. The local runner retains known test selection, performs unknown inference on the selected checkpoint and reports test-swept F1 only as a descriptive statistic. The missing author training module and unknown historical settings limit comparisons with the published means.

The untagged model name does not identify a single artifact across timm versions. For example, [timm 0.9.16](https://github.com/huggingface/pytorch-image-models/blob/v0.9.16/timm/models/vision_transformer.py#L1054) defines AugReg for this backbone. [timm 1.0.24](https://github.com/huggingface/pytorch-image-models/blob/v1.0.24/timm/models/vision_transformer.py#L1667) lists AugReg2 ahead of AugReg. The current default is [the AugReg2 candidate](https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k). No released requirement lock, model identifier, or digest ties either choice to Table 1. The full four-commit upstream history lacks the missing trainer source.

## Local commands

```powershell
$root = Join-Path $env:LOCALAPPDATA 'OSR-ViPER'
$ref = Join-Path $root 'reference'
& .venv/Scripts/python.exe -B -u -m scripts.acquire_viper_benchmarks "$root/archives" --connections 4 --bytes-per-second 1048576
& .venv/Scripts/python.exe -B -m scripts.viper_benchmark_data --archives "$root/archives" --upstream $ref --output "$root/inventory"
```

The runner expects a verified inventory, confirmed pretrained file and trusted SHA-256. Its `--upstream` argument is the separate reference checkout. The initial paired pilot is trial 0 for CIFAR-10. Run a single method at a time and preserve the output directory across interruptions. Model and optimization checkpoints stay outside Git.

```powershell
& .venv/Scripts/python.exe -B -u -m scripts.run_viper_benchmark --archives "$root/archives" --inventory "$root/inventory" --output "$root/runs" --upstream $ref --weights $verifiedWeights --sha256 $trustedSha256 --weight-source $recordedProvenance --benchmark cifar10 --trial 0 --method vpt
```

Use `--method viper` for the other half of the pair. The runner records raw logits and independently checks AUROC against a rank-based calculation. See the [numerical equivalence report](VIPER_NUMERICAL_EQUIVALENCE.md) for the measurements available before training and the [reproduction report](VIPER_REPRODUCTION_REPORT.md) for Table 1 status.

## CIFAR-10 acquisition milestone

Resumed a 75,243,520-byte partial with up to four in-flight 4 MiB ranges and a combined cap of 1 MiB/s. Each range used HTTPS, the pinned ETag and exact range and length checks. The process writes ranges in order and promotes only after the full size and reference MD5 match. CIFAR-10 completed at 170,498,071 bytes and SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`.

`scripts.viper_benchmark_data --benchmarks cifar10` verified 50,000 training and 10,000 test images, class coverage, five manifests, and 15 exact seeded comparisons with the released train and test transforms. Each trial has 768 known training, 6,000 known test and 4,000 unknown test images. The [aggregate inventory](../results/viper_reproduction/cifar10-inventory.json) records manifest hashes. The exact per-image selections remain in `%LOCALAPPDATA%/OSR-ViPER/inventory-cifar10`.

## CIFAR+10 and CIFAR+50 acquisition milestone

CIFAR-100 completed at 169,001,437 bytes with reference MD5 `eb9058c3a382ffc7106e4002c42a8d85` and SHA-256 `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`. The loader counted 50,000 training and 10,000 test images across 100 fine-label classes. It uses CIFAR-100 test images for the two unknown cohorts.

The [CIFAR inventory](../results/viper_reproduction/cifar-inventory.json) records all 15 trial manifests, 45 exact membership and remapped-label comparisons with the upstream filters, and 45 exact transformed-tensor comparisons. Across every paired trial, CIFAR+10 and CIFAR+50 have identical known training and test IDs and labels. Final checkpoint reuse depends on matching method, artifact, RNG and settings at execution time.

## Full benchmark input verification

The [final aggregate inventory](../results/viper_reproduction/benchmark-inventory.json) records all three archive hashes and all 20 cohort hashes. Tiny-ImageNet matched reference MD5 `90528d7ca1a48142e341f4ef8d21d0de` at 248,100,043 bytes, with SHA-256 `6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821`. The validation annotations matched all 10,000 labeled validation images and all 200 classes. The loader successfully decoded 100,000 train, 10,000 validation and 10,000 unlabeled challenge images. Only the train and validation partitions enter the trial manifests.

The full inventory command exited 0 in 97.632 s. All 60 train/known-test/unknown-test memberships and remapped labels matched the released filtering code, and all 60 seeded transformed examples matched the upstream tensors exactly. This validates the released splits and adapters. Training remains pending historical checkpoint confirmation.

Exact sample IDs, class lists and pending per-trial rows are local under `%LOCALAPPDATA%/OSR-ViPER/inventory`, including `table1-with-cohorts.json`. Its planned seeds are local reproducibility settings. The archive and inventory files are independent of the canonical ImageNet-1K inputs.
