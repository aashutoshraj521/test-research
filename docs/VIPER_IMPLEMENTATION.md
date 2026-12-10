# ViPER implementation

[Reference audit](VIPER_REFERENCE_AUDIT.md) · [Experiment protocol and commands](VIPER_EXPERIMENT_PROTOCOL.md) · [Verification](VIPER_VERIFICATION_REPORT.md)

`viper_osr` implements fixed-grid timm ViT-B/16 with image size 224, 16-pixel patches, 196 patch tokens, 768-dimensional features, 12 attention heads, 12 encoder blocks, 3,072 MLP units, learned absolute positions and CLS pooling. The known-class split sets the linear head width K. The head has no dedicated unknown output.

Deep VPT inserts ten learned tokens after CLS at every layer. Each block after the first receives new layer-specific prompts in place of the previous block's output prompts. Initialization is uniform on ±sqrt(6/(3·16²+768)). Dropout is zero by default. The prompt tensor and classifier head are trainable. The frozen encoder retains evaluation behavior throughout optimization. See [the verification report](VIPER_VERIFICATION_REPORT.md) for measured counts.

## Position and loss modes

| Setting | Released reference | Paper equation |
| --- | --- | --- |
| Clean input sequence | Token + original PE + original PE | Token + original PE |
| Shuffled input sequence | Token + original PE + shuffled PE | Token + shuffled PE |
| RNG consumption | Two composed full permutations | One full permutation |
| OE | Batch mean of cross-entropy against uniform soft labels | Batch mean of the sum over K squared probability deviations from 1/K |
| Total | Clean-label CE + λ·OE | Clean-label CE + λ·OE |

The modes share the same batch-wide permutation distribution. A fresh permutation is drawn on each shuffled forward. CLS retains its original embedding and positional index. Prompts are inserted after the image positions are added, so their order does not depend on the permutation. Both forwards use the same pixels, patch order and model parameters. The disabled objective runs one clean forward and CE only. The researcher approved equations 2–5 for `VIT-E01` and `VIT-E02` on 2026-12-10. Both profiles set `position_mode` to `paper`, `permutation` to `full_batch_shared_one_draw`, and `oe_mode` to `paper_squared`, with λ = 0.5. `ViPER-released-reference` uses the released mode.

## Offline initialization

The authors request the untagged timm model with automatic pretraining. The historical model tag, timm version and checkpoint hash remain unresolved. The installed timm 1.0.31 resolves the following pinned candidate, trained on ImageNet-21K with AugReg2 and fine-tuned on ImageNet-1K. [Model card](https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k)

| Field | Pinned candidate |
| --- | --- |
| Repository | timm/vit_base_patch16_224.augreg2_in21k_ft_in1k |
| Artifact revision | 063c6c38a5d8510b2e57df480445e94b231dad2c |
| Artifact | model.safetensors, 346,284,714 bytes |
| Expected SHA-256 | 32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b |
| Candidate model card normalization | RGB mean (0.5, 0.5, 0.5), std (0.5, 0.5, 0.5) |
| Source of digest | Hugging Face LFS metadata read without acquiring the file |

The runtime uses the dataset-specific statistics from the released code as listed in the profiles. It always constructs timm with downloading disabled, then verifies the local artifact bytes against the trusted SHA-256. It discards the pretrained head and uses the seeded K-way head. The loader reports missing head keys and discarded head keys, rejects missing or unexpected backbone keys, and validates tensor shapes before applying the state. It accepts bare timm `.safetensors` or a tensor-only PyTorch state dict. An explicit random initialization mode serves synthetic testing or a separately approved experiment.

## Optimization and resume

SGD uses one group, momentum 0.9, weight decay 0.0001 and default dampening and Nesterov behavior. Cosine annealing steps once per completed epoch with T_max equal to 50 and eta_min 0. The default training batch size is 16, in FP32 without gradient clipping or warmup. The released reference uses LR 0.03. The ImageNet profiles provisionally use the paper-reported LR 0.01.

The trainer saves an atomic `latest.pt` at each epoch boundary and publishes `best.pt` from the latest state when known validation Top-1 improves. A run directory has one OS-locked writer. Resume pairs the model with optimizer and scheduler state, training history, epoch and step, class map, manifest/cohort/split digests, explicit stream seeds, local weight provenance, package and hardware details, and Python, NumPy, torch CPU/CUDA and loader/permutation RNG states. The non-persistent sampler starts a new epoch from the saved generator state. If an interruption happens during best publication, resume can rebuild it from a committed improving epoch. Independent trials use indices 0 through 4, each started explicitly. The paired profiles use identical initialization and sampler stream derivation. The training run enables deterministic PyTorch algorithms and deterministic cuDNN with benchmarking disabled. Hardware, runtime or stochastic kernel changes can affect reproducibility. Resume is verified at epoch boundaries using small synthetic state; no mid-epoch guarantee is made.

## Inference and diagnostics

Prediction uses clean positions, evaluation mode and inference mode. The primary released score is max softmax(logits / 20), high for known classes. Reusable alternatives are MLS, ordinary MSP and negative energy with configurable temperature. Known validation score order statistics set the inclusive acceptance threshold. AUROC and OSCR integrate tie-grouped, endpoint-complete curves. OSCR uses correct known classifications for CCR. FPR@95TPR uses the first attainable known TPR at least 0.95 and its complement gives TNR. AUIN and AUOUT use trapezoidal precision–recall area. Balanced detection accuracy optimized on test thresholds is descriptive. The released reference profile additionally records its closest-95%-TPR FPR and its OSCR with the omitted final endpoint for comparison. Open-set macro F1 uses one aggregated unknown class and the validation-calibrated threshold.

The evaluator writes the profile, checkpoint SHA-256, class mapping, calibration and test scores, predicted indices, top-ranked classes, true labels, instance IDs, box indices, WNIDs, source IDs, source/split/condition provenance and measured metrics into local JSON. Tables from the paper live in the audit. The semantic module exposes normalized CLS and image-patch features, centroid compactness and separation, retrieval excluding same-source gallery records, aligned background-only and swapped probes, attribution mass, hard/easy subsets, PE-shuffled similarity and prompt-aware attention rollout.
