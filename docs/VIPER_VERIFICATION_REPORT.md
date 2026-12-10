# ViPER verification report

Verification completed 2026-12-10 on the experimental feature branch. Stage validation, optimization-state restoration, metric comparisons and semantic probes used generated tensors, temporary image files or temporary manifests. The CUDA check used one random-initialized ViT-B/16 with six synthetic classes and an input batch of one. It performed forward and backward passes without an optimizer update.

## Evidence gates

| Gate | Outcome |
| --- | --- |
| 1. Paper methodology | Verified from the CVF paper, particularly §3.2, equations 2–5 and §4. |
| 2. Official source repository | Verified from the PDF annotation, author handle, README, code and remote revision. The published entry-point dependency and historical weights remain unresolved. |
| 3. Architecture | Verified fixed-grid ViT-B/16 with 12 blocks and 12 heads, 16-pixel patches, 768 channels and 3,072 MLP width. |
| 4. Positional shuffling | Verified CLS invariance, token order, seed behavior, tensor preservation and both position modes. |
| 5. Loss | Verified both reductions, combined loss, numerical behavior, gradient flow and CE-only ablation. |
| 6. VPT | Verified deep prompt insertion and replacement, trainable parameter counts and frozen encoder behavior. |
| 7. Dataset-independent tests | 41 passed, zero failed, zero skipped in the final combined run. |
| 8. Production data integration | Pending real manifests, approved splits and explicit authorization for dataset-dependent checks. |
| 9. Official benchmark numbers | Pending authorized benchmark run and resolution of unpublished reference details. |
| 10. ImageNet hypothesis | Pending approved paired training, shared-condition evaluation and independent interpretation. |

## Commands run

Working directory was the experimental repository. The test suite uses `unittest`; the CUDA smoke is an independent command.

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_viper_model.py -v
.venv/Scripts/python.exe -m unittest discover -s tests -p test_viper_objective.py -v
.venv/Scripts/python.exe -m scripts.viper_smoke --device cuda
.venv/Scripts/python.exe -m unittest discover -s tests -p test_viper_engine.py -v
.venv/Scripts/python.exe -m unittest discover -s tests -p test_viper_data.py -v
.venv/Scripts/python.exe -m unittest discover -s tests -p test_viper_metrics.py -v
.venv/Scripts/python.exe -m unittest discover -s tests -p 'test_viper_*.py' -v
.venv/Scripts/python.exe -m compileall -q viper_osr scripts tests
.venv/Scripts/python.exe -m viper_osr validate-config ViPER-released-reference
.venv/Scripts/python.exe -m viper_osr train VIT-E01
.venv/Scripts/python.exe -m pip check
.venv/Scripts/hf.exe download --help
git diff --check
```

The unauthorized training command exited 2 with the expected authorization message before data or ML imports. CLI tests also used Python `-S` to validate all five profiles, tested ablation authorization, checked missing-manifest errors, and blocked sockets while importing the code and constructing a random-initialized model. The initial standalone data test hit Windows DLL error 1114 after PyArrow was imported ahead of torch. Import order was corrected, and the final combined run passed in 23.008 seconds. Both the PyTorch state-dict and safetensors formats were verified on synthetic files. A controlled state-restoration test compared the next synthetic update and sampler draw after reloading the optimizer, scheduler, model and RNG state. Tests also confirmed rollback of an interrupted atomic write and rejection of a second run writer.

| Suite | Tests |
| --- | ---: |
| CLI safety | 4 |
| Data | 8 |
| Engine and resume | 5 |
| Evaluation metrics | 8 |
| ViT and VPT | 7 |
| Objective | 5 |
| Semantic interfaces | 4 |
| Total | 41 |

## CUDA smoke output

```json
{
  "device": "NVIDIA RTX 4000 Ada Generation",
  "patches": [1, 196, 768],
  "cls": [1, 768],
  "logits": [1, 6],
  "prompts": [12, 10, 768],
  "total": 85895430,
  "trainable": 96774,
  "frozen": 85798656,
  "losses": {"total": 2.953381061553955, "ce": 2.0171866416931152, "oe": 1.8723887205123901}
}
```

The smoke confirmed finite, nonzero gradients for each trainable parameter tensor and no gradients for the frozen encoder. The loss values belong only to the synthetic check.

Windows 11 build 26200, Python 3.12.10, NVIDIA RTX 4000 Ada Generation with nominal 20 GB VRAM, NVIDIA Windows driver 32.0.15.8097, CUDA build 12.8. Verified imports and used torch 2.10.0+cu128, torchvision 0.25.0+cu128, timm 1.0.31, NumPy 1.26.4, Pillow 13.0.0, SciPy 1.13.1, PyArrow 17.0.0 and safetensors 0.8.0. Hugging Face Hub CLI 2.5.0 exposed the documented flags. `pip check` reported no broken requirements.

## Scope and operational state

Work started from clean experimental `main` at `985613adb98d2065d02b3c9fd1d7cc543da6f0a8`, even with its fetched remote. The canonical `osr-research` checkout was read-only at `4f130c6e7a0ca13ba2602cca9bf36b56cd9ceeea`. No production preprocessing, training, dataset acquisition, ViT checkpoint download or benchmark result generation was initiated.

Read-only acquisition snapshot during wrap-up. These are manifest values and a file length observed while the pre-existing transfer was active. The partial-file observation and manifest snapshot can differ because updates continue.

| Archive | Manifest status | Recorded bytes | Verified pieces | Verified SHA-256 |
| --- | --- | ---: | --- | --- |
| Devkit | Complete | 2,568,145 | — | b59243268c0d266621fd587d2018f69e906fb22875aca0e295b48cafaa927953 |
| Training boxes | Complete | 20,861,852 | — | 395504df384abb02bc48b0ae53fbed9cffe7a0920fd900cdbb73aa8fbcc34fd7 |
| Validation images | Complete | 6,744,924,160 | 3,217 / 3,217 | c7e06a6c0baccf06d8dbeb6577d71efff84673a5dbdd50633ab44f8ea0456ae0 |
| Training images | Downloading | 3,468,689,408 / 147,897,477,120 | 1,654 / 70,524 | Pending |

The training partial file length was 3,477,078,016 bytes. Two `download_torrent.py` processes were visible, `writer.lock` was present, and D: had 976,291,987,456 free bytes. The transfer and lock were left to their existing owner.

## Milestones

- `dbe740d` paper and released source audit
- `032d4de` ViT and VPT architecture
- `935cd16` position and loss verification
- `d213201` guarded training and checkpointing
- `d731c90` paired data adapter and splits
- `2ceb6c3` evaluation and semantic diagnostics
- `f61f81a` dataset-independent verification and guards
- Final documentation is the subsequent commit adding this report on `codex/viper-osr`.

See [the experiment protocol](VIPER_EXPERIMENT_PROTOCOL.md) for exact commands and required future data. Selecting the production class split, matching and weighting policy, fixed-size transform, and pretrained artifact remains a research approval decision.

## 2026-12-10 Approved profile configuration check

Ran `.venv/Scripts/python.exe -B -S -m viper_osr validate-config PROFILE` for all five profiles. VIT-E01 and VIT-E02 resolved to a single position addition, one shared permutation per shuffled batch and squared-error OE. Compared all resolved settings against the preceding Git revision and found exactly the three approved overrides on the two primary profiles. The released reference and both ablations matched their preceding resolved settings, and all five profiles require explicit training authorization. This check used configuration validation only. No training, dataset acquisition or checkpoint acquisition was initiated.
