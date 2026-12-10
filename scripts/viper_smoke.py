"""One random-input ViT-B/16 forward/backward; no optimizer or datasets."""

import argparse
import json

import torch

from viper_osr.model import build_model, parameter_report
from viper_osr.objective import training_objective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(42)
    model, _ = build_model(dict(
        model="vit_base_patch16_224", initialization="random", resolution=224,
        prompt_tokens=10, prompt_dropout=0.0, position_mode="released",
    ), 6)
    model.to(device)
    pixels = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad():
        patches = model.encoder.patch_embed(pixels)
        cls, patch = model.embeddings(pixels)
        logits = model(pixels)
    assert patches.shape == patch.shape == (1, 196, 768)
    assert cls.shape == (1, 768) and logits.shape == (1, 6)
    assert model.encoder.pos_embed.shape == (1, 197, 768)
    assert model.prompts.shape == (12, 10, 768)
    assert len(model.encoder.blocks) == model.encoder.blocks[0].attn.num_heads == 12
    assert model.encoder.blocks[0].mlp.fc1.out_features == 3072
    losses = training_objective(
        model, pixels, torch.tensor([1], device=device), enabled=True, weight=.5,
        mode="released_uniform_ce", generator=torch.Generator(device=device).manual_seed(7),
    )
    losses.total.backward()
    for param in model.parameters():
        assert (param.grad is not None) == param.requires_grad
        if param.grad is not None:
            assert torch.isfinite(param.grad).all() and torch.count_nonzero(param.grad)
    counts = parameter_report(model)
    assert counts["trainable"] == 92160 + 769 * 6
    print(json.dumps({
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "patches": list(patches.shape), "cls": list(cls.shape), "logits": list(logits.shape),
        "prompts": list(model.prompts.shape), "total": counts["total"],
        "trainable": counts["trainable"], "frozen": counts["frozen"],
        "losses": dict(zip(losses._fields, (x.item() for x in losses), strict=True)),
    }))


if __name__ == "__main__":
    main()
