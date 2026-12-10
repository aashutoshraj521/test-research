# ViPER numerical equivalence

## Matched ViT-B/16 check

On 2026-12-10, [the comparison script](../scripts/viper_equivalence.py) read the upstream VPT model and the released training and score functions directly from the pinned Git commit. The training function ran one real update on a fixed synthetic batch of two images. Both models shared the same synthetic encoder, head and prompt values. The shuffled pass injected a fixed 196-entry rotation followed by an identity draw, retaining the upstream two-draw composition. On CPU the harness replaced the upstream CUDA-only synchronization call with a no-op. The CUDA check kept it.

| Device | Comparisons passed | Largest absolute difference | Largest mean absolute difference | Largest relative L2 error |
| --- | ---: | ---: | ---: | ---: |
| CPU | 73 | 0 | 0 | 0 |
| NVIDIA RTX 4000 Ada | 73 | 2.3842e-7 | 2.3842e-7 | 8.0020e-8 |

FP32 comparisons used absolute tolerance 1e-6 and relative tolerance 1e-5 to accommodate kernel and loss reduction rounding. The sole CUDA differences were one float32 step in the uniform-label cross-entropy and its weighted total. All compared tokens, logits, scores, gradients and parameter updates matched exactly on that device. Both implementations used learning rate 0.02997040092642407 after the first scheduler step.

| Device | Clean CE | Uniform-target CE | Joint loss at λ = 0.5 |
| --- | ---: | ---: | ---: |
| CPU | 2.01578069 | 1.94888949 | 2.99022532 |
| CUDA | 2.00490165 | 1.94914067 | 2.97947192 |

The synthetic inputs differed between CPU and CUDA because their RNGs generate different streams from seed 223. Each device comparison used identical inputs between implementations. All 41 existing ViPER tests passed in 25.697 s, including the four-patch vector invariants, the paper's squared loss and the rank-statistic AUROC cross-check. The measured per-tensor errors and `requires_grad` accounting are saved with the [CPU](../results/viper_reproduction/equivalence-cpu.json) and [CUDA](../results/viper_reproduction/equivalence-cuda.json) checks.

After adding the standard benchmark adapter and telemetry, the suite passed 46 tests in 24.765 s. The additional tests cover class namespace and sampling order, image transforms, score orientation and raw logits, and epoch telemetry and checkpoint restoration with known-test selection.

## Observed tensor shapes and parameter groups

The two independent implementations produced these shapes on both devices in both branches.

| Point | Shape |
| --- | --- |
| RGB input | 2 × 3 × 224 × 224 |
| 16 × 16 patch projection | 2 × 196 × 768 |
| Learned CLS token | 1 × 1 × 768 |
| Positional parameter | 1 × 197 × 768 |
| Positioned image sequence | 2 × 197 × 768 |
| Each of the 12 block inputs and outputs | 2 × 207 × 768 |
| Final normalization | 2 × 207 × 768 |
| Selected CLS representation | 2 × 768 |
| Classifier logits | 2 × 6 |

For K = 6, the model has 85,895,430 total parameters. The 85,798,656 frozen backbone parameters include 151,296 positional parameters. The 96,774 trainable parameters comprise 92,160 prompt parameters and 4,614 head parameters. Each block uses 12 attention heads of width 64 and an MLP of width 3,072. Installed timm uses a stride-16 convolution and row-major patch flattening, linear QKV with bias and scale 1/sqrt(64), pre-layer normalization, residual attention and GELU MLP branches, followed by final LayerNorm and CLS pooling. With this configuration, attention, projection and stochastic-depth rates are zero. The released encoder stays in evaluation mode while prompt embeddings and classifier receive gradients.

```mermaid
flowchart LR
  A["224 × 224 RGB"] --> B["16 × 16 patch projection"]
  B --> C["Prepend CLS and add positions"]
  P["ViPER patch-position permutation"] -. "Shuffled branch" .-> C
  C --> D["Insert 10 layer-1 prompts after CLS"]
  D --> E["Transformer block 1"]
  E --> F["Replace prompts before each block 2–12"]
  F --> G["Final LayerNorm and CLS selection"]
  G --> H["K-way linear classifier"]
```

The paper adds one positional vector to each token. The released implementation first adds clean positions and then adds the clean or shuffled positions a second time. Both paths preserve the image patch content and order, and keep the CLS position fixed across branches. Neither path assigns positional vectors to visual prompts.

## Commands

```powershell
$root = Join-Path $env:LOCALAPPDATA 'OSR-ViPER'
& .venv/Scripts/python.exe -B -m scripts.viper_equivalence --upstream $ref --device cpu --output "$root/equivalence-cpu.json"
& .venv/Scripts/python.exe -B -m scripts.viper_equivalence --upstream $ref --device cuda --output "$root/equivalence-cuda.json"
& .venv/Scripts/python.exe -B -m unittest discover -s tests -p 'test_viper_*.py' -v
```

`$ref` is the separate checkout of [the authors' pinned release](https://github.com/helloxjb/ViPER-main/tree/04e293a5eff006e423d1bba711971d40be6fe63f). The observations establish agreement on the controlled inputs at installed timm 1.0.31. The [benchmark protocol](VIPER_BENCHMARK_PROTOCOL.md) records unresolved historical checkpoint and Table 1 details.
