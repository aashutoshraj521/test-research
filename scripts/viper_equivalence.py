"""Compare the independent ViPER model with the authors' pinned source."""

import argparse
import ast
from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
import logging
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import torch
from torch import nn

from viper_osr.engine import initialize, optimizer_and_scheduler, write_report
from viper_osr.model import PromptedViT, parameter_report
from viper_osr.objective import training_objective


UPSTREAM = "04e293a5eff006e423d1bba711971d40be6fe63f"
SETTINGS = {
    "lr": 0.03, "momentum": 0.9, "nesterov": False, "weight_decay": 0.0001,
    "epochs": 50, "eta_min": 0,
}


def reference_source(root, relative):
    """Read the Git object so an edited working-tree file cannot enter the audit."""
    return subprocess.check_output(
        ["git", "-C", str(root), "show", f"{UPSTREAM}:viper/{relative}"],
        encoding="utf-8",
    )


def reference_model(root):
    path = root / "viper/models/vpt.py"
    spec = spec_from_file_location("author_vpt", path)
    module = module_from_spec(spec)
    exec(compile(reference_source(root, "models/vpt.py"), str(path), "exec"), vars(module))
    return module.VPT("vit_base_patch16_224", 6, pretrained=False,
                      prompt_type="deep", prompt_tokens=10)


def reference_training(root):
    # The trainer's W&B and sklearn imports serve other functions. Execute the
    # original train and scoring functions with their actual runtime dependencies.
    path = str(root / "viper/train.py")
    tree = ast.parse(reference_source(root, "train.py"), filename=path)
    names = {"AverageMeter", "train", "compute_msp_with_temperature"}
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    scope = {
        "torch": torch, "F": nn.functional, "time": time,
        "OrderedDict": OrderedDict, "_logger": logging.getLogger("viper_reference"),
    }
    exec(compile(tree, path, "exec"), scope)
    return scope


@contextmanager
def trace(model, output):
    def record(name):
        def hook(_module, inputs, result):
            value = inputs[0] if result is None else result
            output.setdefault(name, []).append(value.detach().clone())
        return hook

    with ExitStack() as stack:
        encoder = model.encoder
        for name, module in (("patch", encoder.patch_embed), ("positions_added", encoder.norm_pre),
                             ("normalized", encoder.norm), ("logits", encoder.head)):
            stack.callback(module.register_forward_hook(record(name)).remove)
        for index, block in enumerate(encoder.blocks):
            before = record(f"block_{index + 1:02d}_in")
            stack.callback(block.register_forward_pre_hook(
                lambda module, inputs, hook=before: hook(module, inputs, None)
            ).remove)
            stack.callback(block.register_forward_hook(record(f"block_{index + 1:02d}_out")).remove)
        yield


def compare(reference, local, *, atol=1e-6, rtol=1e-5):
    torch.testing.assert_close(reference, local, atol=atol, rtol=rtol)
    a, b = reference.detach().double().flatten(), local.detach().double().flatten()
    error = (a - b).abs()
    norm = a.norm()
    return {
        "shape": list(reference.shape),
        "max_absolute": error.max().item(),
        "mean_absolute": error.mean().item(),
        "relative_l2": ((a - b).norm() / norm).item() if norm else None,
        "cosine": (a.dot(b) / (norm * b.norm())).item() if norm and b.norm() else None,
    }


def run(root, device):
    streams = initialize(223, 0, device)
    author = reference_model(root).to(device)
    local = PromptedViT(deepcopy(author.encoder)).to(device)
    with torch.no_grad():
        local.prompts.copy_(torch.cat((author.prompt_embeddings, author.deep_prompt_embeddings)))

    cfg = {"DATASET": {"num_classes": 6},
           "TRAINING": {"split_ratio": 1, "alpha": 0.5, "temperature": 20}}
    upstream = reference_training(root)
    images = torch.rand(2, 3, 224, 224, device=device)
    labels = torch.tensor([0, 5], device=device)
    positions = torch.arange(196, device=device)
    permutation = positions.roll(17)
    author_opt = torch.optim.SGD(author.parameters(), lr=0.03, momentum=0.9, weight_decay=0.0001)
    author_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(author_opt, T_max=50)
    local_opt, local_scheduler = optimizer_and_scheduler(local, SETTINGS)
    a, b, losses, gradients = {}, {}, [], {}

    def store_loss(_module, _inputs, output):
        losses.append(output.detach())

    def store_gradient(name):
        def hook(gradient):
            gradients[name] = gradient.detach().clone()
        return hook

    criterion = nn.CrossEntropyLoss()
    author.eval()
    local.eval()
    eval_trace = {}
    with torch.no_grad():
        eval_trace["clean_inference"] = compare(author(images), local(images))
        eval_trace["position_parameter"] = compare(author.encoder.pos_embed, local.encoder.pos_embed)
        eval_trace["cls_parameter"] = compare(author.encoder.cls_token, local.encoder.cls_token)
        before = author.encoder.pos_embed.detach().clone()
    local.train()
    with ExitStack() as stack:
        stack.enter_context(trace(author, a))
        stack.callback(criterion.register_forward_hook(store_loss).remove)
        for name, param in author.named_parameters():
            if param.requires_grad:
                stack.callback(param.register_hook(store_gradient(name)).remove)
        stack.enter_context(patch.object(torch, "randperm", side_effect=[permutation, positions]))
        stack.enter_context(patch.object(torch.cuda, "synchronize") if device.type == "cpu" else nullcontext())
        upstream["train"](cfg, author, [(images, labels)], criterion, author_opt, 1, str(device))

    with trace(local, b), patch.object(torch, "randperm", side_effect=[permutation, positions]):
        loss = training_objective(local, images, labels, enabled=True, weight=0.5,
                                  mode="released_uniform_ce", generator=streams["permutation"])
        loss.total.backward()
    checks = {**eval_trace}
    for name, branches in a.items():
        for index, (expected, current) in enumerate(zip(branches, b[name], strict=True)):
            checks[f"{'clean' if index == 0 else 'shuffled'}/{name}"] = compare(expected, current)
    checks["ce"] = compare(losses[0], loss.ce)
    checks["oe"] = compare(losses[1], loss.oe)
    checks["total"] = compare(losses[0] + 0.5 * losses[1], loss.total)
    checks["unchanged_reference_positions"] = compare(before, author.encoder.pos_embed, atol=0, rtol=0)
    checks["unchanged_local_positions"] = compare(before, local.encoder.pos_embed, atol=0, rtol=0)
    for index, (expected, current) in enumerate(zip(a["logits"], b["logits"], strict=True)):
        checks[f"softmax_{index}"] = compare(expected.softmax(-1), current.softmax(-1))
    from viper_osr.metrics import knownness
    checks["knownness"] = compare(upstream["compute_msp_with_temperature"](cfg, a["logits"][0]),
                                  knownness(b["logits"][0]))
    for name in ("encoder.head.weight", "encoder.head.bias"):
        checks[f"grad/{name}"] = compare(gradients[name], local.get_parameter(name).grad)
    checks["grad/prompts"] = compare(torch.cat((gradients["prompt_embeddings"],
                                               gradients["deep_prompt_embeddings"])), local.prompts.grad)
    for name, param in local.named_parameters():
        if param.requires_grad:
            if param.grad is None or not param.grad.isfinite().all() or not param.grad.any():
                raise AssertionError(f"Missing, nonfinite or zero gradient in {name}")
        elif param.grad is not None:
            raise AssertionError(f"Gradient on frozen parameter {name}")
    local_opt.step()
    checks["update/prompts"] = compare(
        torch.cat((author.prompt_embeddings, author.deep_prompt_embeddings)), local.prompts)
    for name in ("encoder.head.weight", "encoder.head.bias"):
        checks[f"update/{name}"] = compare(author.get_parameter(name), local.get_parameter(name))
    author_scheduler.step()
    local_scheduler.step()
    if author_scheduler.get_last_lr() != local_scheduler.get_last_lr():
        raise AssertionError("Different scheduler update")
    return {
        "upstream": UPSTREAM, "device": str(device), "weights": "shared synthetic ViT-B/16",
        "torch": torch.__version__, "atol": 1e-6, "rtol": 1e-5,
        "lr_after_update": local_scheduler.get_last_lr(),
        "loss": {name: float(value.detach()) for name, value in zip(loss._fields, loss, strict=True)},
        "model": parameter_report(local), "comparisons": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = run(args.upstream, torch.device(args.device))
    write_report(args.output, report)
    print(json.dumps({key: report[key] for key in ("device", "loss", "lr_after_update")}))
    print(f"{len(report['comparisons'])} comparisons passed")


if __name__ == "__main__":
    main()
