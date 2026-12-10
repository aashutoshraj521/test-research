# ViPER experiment protocol

All profiles are set to require explicit execution authorization. The two ablations require separate authorization. The reference profile represents the available author source for the README's CIFAR-10 example and incorporates the documented validation safeguards. Reproduction of the paper's benchmark values awaits the exact upstream checkpoint and run path.

| Profile | Training input | ViPER |
| --- | --- | --- |
| ViPER-released-reference | Original CIFAR-10 with released square resize, RandAugment and CIFAR normalization | Released two-addition behavior and uniform CE |
| VIT-E01 | Full original RGB of each matched eligible target instance | Paper equations 2–5 |
| VIT-E02 | Corresponding stored centered foreground RGB | Paper equations 2–5 |
| VIT-A01 | Same original inputs as VIT-E01 | Off |
| VIT-A02 | Same foreground inputs as VIT-E02 | Off |

On 2026-12-10 the researcher approved single-addition positional embeddings, one full patch-position permutation per shuffled batch, and squared-error outlier exposure with λ = 0.5 for VIT-E01 and VIT-E02. The pair shares one cohort, known WNID order, trial seeds, head initialization, checkpoint candidate, transform geometry rules, update budget, sampling order, objective and score. The prototype uses one exposure per eligible annotated instance per epoch in both conditions. Multiple instances from the same source repeat its full original in VIT-E01, each retaining its own box WNID. This can increase the influence of multi-box sources and a full photograph can contain several objects. Keep the instance-level sampler pending final production review. There is no unmatched baseline in this protocol.

The ImageNet adapter consumes native RGB data based on the adopted C2 + D_adapt policy. It decodes RGB with EXIF orientation, bilinearly resizes within a 224 square, centers on black, and normalizes once with the released ImageNet profile's mean and standard deviation. Aspect ratio is preserved and no augmentation alters the background. Fixed-grid positions prevent accidental bucket or interpolation use. Differences between full-image and cropped-foreground inputs include object scale and framing. This comparison alone cannot isolate those factors from background content. The canonical five-condition experiment remains the authority on the broader comparison.

## Input contract

- Supply the canonical foreground `annotations/metadata.parquet` and the two dataset roots. The adapter projects the v1.2.0 columns `instance_id`, `source_image_id`, `source_split`, `box_idx`, `wnid`, `disposition`, `active_membership`, `bbox_image_path`, `final_image_path`, `source_image_sha256` and `final_image_sha256`. The two image paths are relative to their respective roots. The fixture CSV accepts the same projected columns.
- Supply a downstream cohort CSV with header `instance_id,partition`. Derive it from the canonical active split CSVs and approved OSR grouping. The CLI checks activity, uniqueness, known/unknown membership, class coverage, original paths, same-source grouping and exact-source SHA-256 across train/validation/test. `--verify-images` additionally checks declared image digests and complete RGB decoding. Use one identical cohort in all ImageNet profiles.
- Supply a class split JSON with ordered `known_train` WNIDs, plus `known_validation`, `known_test`, `unknown_test` and optional `unknown_validation` lists. The two known evaluation subsets refer to the known training vocabulary. The two unknown lists are disjoint from each other and from the known vocabulary. Optional `unknown_difficulty` maps unknown test WNIDs to researcher-approved categories. The CLI uses known validation data for checkpoint selection and calibration.
- The CIFAR-10 reference can read a local offline image projection with numeric class identifiers as strings, six known classes and four unknown test classes. Use the researcher-reviewed release class split and first 128 file-order training examples per known class, with an independent known-validation cohort compatible with the leakage-safe protocol. Supply the projection as a CSV and the image folder as `--bbox-root`. Presenting it as an exact execution of the released benchmark requires resolving the missing entry point.

## Future PowerShell commands

Run from the experimental repository. Configuration validation is available now and needs no training data, ML libraries or weights.

```powershell
$py = '.venv/Scripts/python.exe'
foreach ($profile in 'ViPER-released-reference','VIT-E01','VIT-E02','VIT-A01','VIT-A02') {
    & $py -m viper_osr validate-config $profile
}
```

After preprocessing and split approval, place the approved cohort and class split at the example local paths below, or set the three manifest/cohort/split command arguments to the actual paths. These commands are for future execution.

```powershell
$dataArgs = @(
    '--manifest', 'D:/OSR-Datasets/ImageNet-Instance-Foreground/annotations/metadata.parquet',
    '--class-split', 'data/viper/approved-class-split.json',
    '--cohort', 'data/viper/approved-cohort.csv',
    '--bbox-root', 'D:/OSR-Datasets/ImageNet-BBox',
    '--foreground-root', 'D:/OSR-Datasets/ImageNet-Instance-Foreground'
)
& $py -m viper_osr validate-data VIT-E01 @dataArgs --verify-images
```

If the researcher authorizes the pinned pretrained candidate, obtain it explicitly and verify the resulting local bytes. The candidate can contain pretraining exposure to downstream unknown classes. The approved preprocessing components HQ-SAM 2 and DINOv2 may also have semantic exposure. Describe runs with those inputs as downstream OSR with pretrained representations.

```powershell
$weights = 'checkpoints/viper/model.safetensors'
$sha = '32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b'
& .venv/Scripts/hf.exe download timm/vit_base_patch16_224.augreg2_in21k_ft_in1k model.safetensors --revision 063c6c38a5d8510b2e57df480445e94b231dad2c --local-dir checkpoints/viper
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $weights).Hash.ToLowerInvariant() -ne $sha) {
    throw 'ViPER candidate checkpoint SHA-256 mismatch'
}
```

Start each approved run and trial individually. Per-trial output directories end in `trial-00` through `trial-04`. Use the same trial number, three input files and weight SHA-256 for a comparison. Resume from the selected output directory's `latest.pt` and omit pretrained arguments.

```powershell
& $py -m viper_osr train VIT-E01 @dataArgs --weights $weights --sha256 $sha --trial 0 --authorize-training
& $py -m viper_osr train VIT-E02 @dataArgs --weights $weights --sha256 $sha --trial 0 --authorize-training
& $py -m viper_osr train VIT-E01 @dataArgs --trial 0 --resume outputs/viper/VIT-E01/trial-00/latest.pt --authorize-training
```

Evaluate both trained models on both shared conditions. Use the known validation cohort under the same input condition to calibrate each checkpoint. Inspect the scores and known acceptance target separately from the measured test fields.

```powershell
foreach ($profile in 'VIT-E01','VIT-E02') {
    $best = "outputs/viper/$profile/trial-00/best.pt"
    foreach ($condition in 'original','foreground') {
        & $py -m viper_osr evaluate $profile @dataArgs --checkpoint $best --trial 0 --test-condition $condition
    }
}
```

The current VIT-A01 and VIT-A02 profiles inherit the released clean position path. A matched ablation of the approved primary pair requires the single-addition clean path and separate researcher authorization. After that alignment and authorization, use these commands.

```powershell
& $py -m viper_osr train VIT-A01 @dataArgs --weights $weights --sha256 $sha --trial 0 --authorize-training --authorize-ablation
& $py -m viper_osr train VIT-A02 @dataArgs --weights $weights --sha256 $sha --trial 0 --authorize-training --authorize-ablation
```

Future semantic probes use verified source-group and class labels. Background-only and swapped probes consume aligned raw RGB and canonical foreground masks, including genuinely black foreground pixels. Use the approved storage loader or diagnostic regeneration when required. Attention localization, attribution, retrieval and background-only accuracy are supporting diagnostics and do not establish better semantic learning on their own.
