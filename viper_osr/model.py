"""Fixed-grid ViT with frozen timm blocks and layer-specific visual prompts."""

import hashlib
import hmac
import math
import re
from pathlib import Path

import torch
from torch import nn
from timm import create_model


def shuffled_positions(positions, *, permutation=None, generator=None, draws=1):
    """Apply one shared patch-position permutation while retaining CLS."""
    count = positions.shape[1] - 1
    if permutation is None:
        permutation = torch.randperm(count, device=positions.device, generator=generator)
        if draws == 2:
            order = torch.randperm(count, device=positions.device, generator=generator)
            permutation = permutation[order]
    else:
        expected = torch.arange(count, device=positions.device)
        if (
            permutation.device != positions.device
            or permutation.dtype != torch.long
            or permutation.shape != expected.shape
            or not torch.equal(permutation.sort().values, expected)
        ):
            raise ValueError("Expected a full patch permutation on the position tensor's device")
    return torch.cat((positions[:, :1], positions[:, 1:].index_select(1, permutation)), dim=1)


class PromptedViT(nn.Module):
    def __init__(self, encoder, *, prompt_tokens=10, prompt_dropout=0.0, position_mode="released"):
        super().__init__()
        if position_mode not in {"released", "paper"}:
            raise ValueError(f"Unsupported position mode: {position_mode}")
        if encoder.num_prefix_tokens != 1 or encoder.no_embed_class or encoder.dynamic_img_size:
            raise ValueError("VPT needs a fixed grid and one position-embedded CLS token")
        if encoder.pos_embed is None or encoder.global_pool != "token":
            raise ValueError("VPT needs absolute positions and CLS pooling")
        self.encoder = encoder
        self.position_mode = position_mode
        self.prompt_dropout = nn.Dropout(prompt_dropout)
        self.encoder.requires_grad_(False)
        self.encoder.head.requires_grad_(True)
        dim = encoder.embed_dim
        self.prompts = nn.Parameter(torch.empty(len(encoder.blocks), prompt_tokens, dim))
        bound = math.sqrt(6 / (3 * math.prod(encoder.patch_embed.patch_size) + dim))
        nn.init.uniform_(self.prompts, -bound, bound)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def position_tokens(self, images, *, shuffle=False, permutation=None, generator=None):
        patches = self.encoder.patch_embed(images)
        cls = self.encoder.cls_token.expand(patches.shape[0], -1, -1)
        tokens = torch.cat((cls, patches), dim=1)
        positions = self.encoder.pos_embed
        released = self.position_mode == "released"
        if released:
            tokens = self.encoder.pos_drop(tokens + positions)
        if shuffle or permutation is not None:
            positions = shuffled_positions(
                positions, permutation=permutation, generator=generator, draws=2 if released else 1,
            )
        return self.encoder.norm_pre(self.encoder.pos_drop(tokens + positions))

    def forward_features(self, images, *, shuffle=False, permutation=None, generator=None):
        tokens = self.position_tokens(
            images, shuffle=shuffle, permutation=permutation, generator=generator,
        )
        previous_prompts = 0
        for block, prompt in zip(self.encoder.blocks, self.prompts, strict=True):
            visual = self.prompt_dropout(prompt.expand(tokens.shape[0], -1, -1))
            tokens = torch.cat((tokens[:, :1], visual, tokens[:, 1 + previous_prompts:]), dim=1)
            tokens = block(tokens)
            previous_prompts = prompt.shape[0]
        tokens = self.encoder.norm(tokens)
        return tokens

    def embeddings(self, images, **kwargs):
        tokens = self.forward_features(images, **kwargs)
        return tokens[:, 0], tokens[:, 1 + self.prompts.shape[1]:]

    def forward(self, images, *, shuffle=False, generator=None):
        return self.encoder.forward_head(
            self.forward_features(images, shuffle=shuffle, generator=generator)
        )


def load_local_backbone(encoder, path, digest):
    """Verify a local timm state dict and retain the newly initialized K-way head."""
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("A trusted SHA-256 is required for local pretrained weights")
    with Path(path).open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if not hmac.compare_digest(actual, digest.lower()):
            raise ValueError(f"Pretrained checkpoint SHA-256 mismatch: {actual}")
        if Path(path).suffix == ".safetensors":
            from safetensors.torch import load
            stream.seek(0)
            state = load(stream.read())
        else:
            stream.seek(0)
            state = torch.load(stream, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Expected a timm state dictionary")
    head_keys = {name for name in encoder.state_dict() if name.startswith("head.")}
    expected = {name: value for name, value in encoder.state_dict().items() if name not in head_keys}
    supplied = {name: value for name, value in state.items() if name not in head_keys}
    missing = sorted(expected.keys() - supplied.keys())
    unexpected = sorted(supplied.keys() - expected.keys())
    incompatible = sorted(
        name for name in supplied.keys() & expected.keys()
        if not isinstance(supplied[name], torch.Tensor) or supplied[name].shape != expected[name].shape
    )
    if missing or unexpected or incompatible:
        raise ValueError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}, shapes={incompatible}")
    encoder.load_state_dict(supplied, strict=False)
    return {"sha256": actual, "missing": sorted(head_keys), "unexpected": [],
            "discarded": sorted(head_keys & state.keys())}


def build_model(config, num_classes, *, weights=None, sha256=None):
    if config["model"] != "vit_base_patch16_224" or config["resolution"] != 224:
        raise ValueError("ViPER requires the configured fixed-grid ViT-B/16 at 224 px")
    if num_classes < 2:
        raise ValueError("OSR requires at least two known classes")
    encoder = create_model(config["model"], pretrained=False, num_classes=num_classes)
    provenance = {"initialization": config["initialization"]}
    if config["initialization"] == "local_pretrained":
        if weights is None:
            raise ValueError("Provide a local verified pretrained checkpoint")
        provenance.update(load_local_backbone(encoder, weights, sha256))
    elif config["initialization"] != "random" or weights is not None or sha256 is not None:
        raise ValueError("Random initialization accepts no checkpoint arguments")
    model = PromptedViT(
        encoder, prompt_tokens=config["prompt_tokens"], prompt_dropout=config["prompt_dropout"],
        position_mode=config["position_mode"],
    )
    return model, provenance


def parameter_report(model):
    names = {"trainable": {}, "frozen": {}}
    for name, tensor in model.named_parameters():
        names["trainable" if tensor.requires_grad else "frozen"][name] = tensor.numel()
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(names["trainable"].values()),
        "frozen": sum(names["frozen"].values()),
        "parameters": names,
    }
