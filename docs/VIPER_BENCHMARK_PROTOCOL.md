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
