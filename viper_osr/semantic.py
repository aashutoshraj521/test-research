"""Interfaces for future frozen-model, paired semantic diagnostics."""

import torch
from torch.nn import functional as F


CROSS_CONDITIONS = (
    ("original", "original"), ("original", "foreground"),
    ("foreground", "original"), ("foreground", "foreground"),
)


@torch.inference_mode()
def extract_embeddings(model, images, *, shuffled=False, generator=None):
    model.eval()
    cls, patches = model.embeddings(images, shuffle=shuffled, generator=generator)
    return {"cls": cls, "patches": patches}


def class_geometry(features, labels):
    """Mean squared distance to class centroid and mean inter-centroid distance."""
    classes = torch.unique(labels)
    if len(classes) < 2 or (classes < 0).any() or len(features) != len(labels):
        raise ValueError("Class geometry needs aligned features from at least two known classes")
    means = torch.stack([features[labels == label].mean(0) for label in classes])
    compactness = {
        int(label): float((features[labels == label] - centroid).square().sum(-1).mean())
        for label, centroid in zip(classes, means, strict=True)
    }
    return {"within_mean_sq_distance": compactness,
            "between_mean_distance": float(torch.pdist(means.float()).mean())}


def retrieval_accuracy(query, gallery, query_labels, gallery_labels, query_groups, gallery_groups, k=1):
    """Cosine retrieval hit rate with all same-source gallery examples excluded."""
    if k < 1 or len(query) == 0 or len(gallery) < k:
        raise ValueError("Retrieval requires nonempty queries and a positive supported k")
    if not (len(query) == len(query_labels) == len(query_groups)
            and len(gallery) == len(gallery_labels) == len(gallery_groups)):
        raise ValueError("Retrieval identities, labels and feature counts must align")
    similarities = F.normalize(query.float(), dim=-1) @ F.normalize(gallery.float(), dim=-1).T
    for row, group in zip(similarities, query_groups, strict=True):
        exclude = torch.tensor([g == group for g in gallery_groups], device=row.device)
        if (~exclude).sum() < k:
            raise ValueError(f"Fewer than {k} non-matching gallery sources for a query")
        row.masked_fill_(exclude, -torch.inf)
    nearest = similarities.argsort(descending=True, stable=True)[:, :k]
    return (gallery_labels[nearest] == query_labels[:, None]).any(-1).float().mean()


def background_probe(rgb, foreground_mask, replacement=None):
    """Build a background-only or swapped probe from aligned raw RGB and Boolean masks."""
    if (rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.dtype != torch.uint8
            or foreground_mask.shape != rgb.shape[:1] + rgb.shape[2:]
            or foreground_mask.dtype != torch.bool):
        raise ValueError("Expected NCHW uint8 RGB and an aligned NHW Boolean mask")
    mask = foreground_mask.unsqueeze(1)
    if replacement is None:
        return rgb.masked_fill(mask, 0)
    if replacement.shape != rgb.shape or replacement.dtype != rgb.dtype:
        raise ValueError("Replacement must match the RGB tensor")
    return torch.where(mask, rgb, replacement)


def feature_similarity(clean, shuffled):
    return {
        key: F.cosine_similarity(clean[key], shuffled[key], dim=-1)
        for key in ("cls", "patches")
    }


def difficulty_subsets(rows):
    categories = sorted({r["difficulty"] for r in rows if r["partition"] == "unknown_test"
                         and r["difficulty"]})
    known = [r for r in rows if r["partition"] == "known_test"]
    return {
        category: known + [r for r in rows if r["partition"] == "unknown_test"
                           and r["difficulty"] == category]
        for category in categories
    }


def foreground_attribution(attribution, foreground_fraction):
    """Fraction of absolute attribution mass over a supplied aligned foreground map."""
    if attribution.shape != foreground_fraction.shape or attribution.ndim < 2:
        raise ValueError("Attribution and foreground membership must align per sample")
    if (not torch.isfinite(attribution).all() or not torch.isfinite(foreground_fraction).all()
            or (foreground_fraction < 0).any() or (foreground_fraction > 1).any()):
        raise ValueError("Expected finite attribution and membership in [0, 1]")
    weights = attribution.abs().flatten(1)
    totals = weights.sum(-1)
    return (weights * foreground_fraction.flatten(1)).sum(-1) / totals.masked_fill(totals == 0, torch.nan)


@torch.inference_mode()
def attention_rollout(model, images):
    """CLS-to-patch rollout through residual attention with deep-prompt replacement."""
    model.eval()
    count = model.prompts.shape[1]
    rollout = None

    def accumulate(attention, args, _output):
        nonlocal rollout
        tokens = args[0]
        batch, length, _ = tokens.shape
        qkv = attention.qkv(tokens).reshape(batch, length, 3, attention.num_heads, -1)
        query, key, _ = qkv.permute(2, 0, 3, 1, 4).unbind()
        query, key = attention.q_norm(query), attention.k_norm(key)
        affinity = ((query.float() * attention.scale) @ key.float().transpose(-2, -1))
        affinity = affinity.softmax(-1).mean(1)
        affinity = (affinity + torch.eye(length, device=tokens.device)) / 2
        if rollout is None:
            rollout = affinity
        else:
            # Replaced prompts carry no ancestry from the previous layer's tokens.
            rollout[:, 1:1 + count] = 0
            rollout = affinity @ rollout

    handles = [block.attn.register_forward_hook(accumulate) for block in model.encoder.blocks]
    try:
        model.forward_features(images)
    finally:
        for handle in handles:
            handle.remove()
    return rollout[:, 0, 1 + count:]
