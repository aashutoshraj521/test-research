"""Two ViPER objectives tied to the paper and released source respectively."""

from typing import NamedTuple

import torch
from torch.nn import functional as F


class Loss(NamedTuple):
    total: torch.Tensor
    ce: torch.Tensor
    oe: torch.Tensor


def outlier_loss(logits, mode):
    logits = logits.float()
    if mode == "paper_squared":
        return (logits.softmax(dim=-1) - 1 / logits.shape[-1]).square().sum(dim=-1).mean()
    if mode == "released_uniform_ce":
        return -logits.log_softmax(dim=-1).mean(dim=-1).mean()
    raise ValueError(f"Unknown ViPER OE reduction: {mode}")


def training_objective(model, images, labels, *, enabled, weight, mode, generator=None,
                       observe_clean=None):
    active = enabled and weight != 0
    if active and not callable(getattr(model, "position_tokens", None)):
        raise TypeError("ViPER requires a model with patch-position shuffling capability")
    clean = model(images)
    if observe_clean is not None:
        observe_clean(clean.detach())
    ce = F.cross_entropy(clean.float(), labels)
    if not active:
        return Loss(ce, ce, ce.new_zeros(()))
    shuffled = model(images, shuffle=True, generator=generator)
    oe = outlier_loss(shuffled, mode)
    return Loss(ce + weight * oe, ce, oe)
