"""Reproducible optimization and atomic epoch-boundary resume."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import shutil
import tempfile
import time

import torch
import numpy as np
from torch.utils.data import DataLoader

from .objective import training_objective


def stream_seed(master, trial, stream):
    if trial == 0 and stream == "global":
        return master
    payload = json.dumps([master, "viper_training", "", "", f"trial:{trial}", None, stream],
                         separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def initialize(seed, trial, device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    global_seed = stream_seed(seed, trial, "global")
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(global_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return {
        "sampling": torch.Generator().manual_seed(stream_seed(seed, trial, "sampling")),
        "validation": torch.Generator().manual_seed(stream_seed(seed, trial, "validation")),
        "permutation": torch.Generator(device=device).manual_seed(
            stream_seed(seed, trial, "positions")
        ),
    }


def loaders(train, validation, cfg, streams):
    return (
        DataLoader(train, batch_size=cfg["batch_size"], shuffle=True,
                   num_workers=cfg["workers"], generator=streams["sampling"],
                   worker_init_fn=seed_worker),
        DataLoader(validation, batch_size=cfg["eval_batch_size"], shuffle=False,
                   num_workers=cfg["workers"], generator=streams["validation"],
                   worker_init_fn=seed_worker),
    )


def optimizer_and_scheduler(model, cfg):
    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
        nesterov=cfg["nesterov"], weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["eta_min"],
    )
    return optimizer, scheduler


def capture_rng(streams, device):
    algorithm, keys, offset, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (algorithm, keys.tolist(), offset, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "streams": {name: generator.get_state() for name, generator in streams.items()},
    }


def restore_rng(state, streams):
    if streams.keys() != state["streams"].keys():
        raise ValueError("Checkpoint RNG streams differ")
    if state["cuda"] and len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("CUDA device count differs from checkpoint")
    random.setstate(state["python"])
    algorithm, keys, *rest = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    for name, generator in streams.items():
        generator.set_state(state["streams"][name])


def environment(device):
    return {
        "python": platform.python_version(), "os": platform.platform(),
        "packages": {name: version(name) for name in
                     ("torch", "timm", "torchvision", "numpy", "Pillow", "pyarrow", "safetensors")},
        "cuda_build": torch.version.cuda, "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                         delete=False) as stream:
            temp = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_report(path, report):
    atomic_write(path, lambda stream: stream.write(
        (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    ))


@dataclass
class TrainingProgress:
    epoch: int
    step: int
    best: float | None
    history: list


def checkpoint(path, model, optimizer, scheduler, streams, device, run, progress, scaler=None):
    state = {
        "schema": 1, "boundary": "epoch", "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng(streams, device), "run": run,
        "epoch": progress.epoch, "step": progress.step, "best": progress.best,
        "history": progress.history,
    }
    atomic_write(path, lambda stream: torch.save(state, stream))


def restore_checkpoint(path, model, optimizer, scheduler, streams, run, scaler=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] != 1 or state["boundary"] != "epoch" or state["run"] != run:
        raise ValueError("Checkpoint is incompatible with this run, configuration or input cohort")
    if (state["scaler"] is None) != (scaler is None):
        raise ValueError("Checkpoint precision policy differs")
    current = model.state_dict()
    if current.keys() != state["model"].keys() or any(
        value.shape != state["model"][key].shape or value.dtype != state["model"][key].dtype
        for key, value in current.items()
    ):
        raise ValueError("Checkpoint model parameters differ")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"], streams)
    return TrainingProgress(state["epoch"], state["step"], state["best"], state["history"])


def optimize_batch(model, optimizer, batch, cfg, device, generator, *, track_accuracy=False):
    model.train()
    labels = batch["label"].to(device)
    if (labels < 0).any():
        raise ValueError("Training batch contains an unknown label")
    optimizer.zero_grad(set_to_none=True)
    correct = []

    def observe_clean(logits):
        correct.append((logits.argmax(-1) == labels).sum())

    losses = training_objective(
        model, batch["image"].to(device), labels, enabled=cfg["viper_enabled"],
        weight=cfg["lambda_oe"], mode=cfg["oe_mode"], generator=generator,
        observe_clean=observe_clean if track_accuracy else None,
    )
    if not torch.isfinite(losses.total):
        raise FloatingPointError("Nonfinite ViPER objective")
    losses.total.backward()
    optimizer.step()
    values = tuple(value.item() for value in losses)
    return (*values, int(correct[0])) if track_accuracy else values


@torch.inference_mode()
def validation_top1(model, data, device):
    model.eval()
    total = correct = 0
    for batch in data:
        labels = batch["label"].to(device)
        if (labels < 0).any():
            raise ValueError("Checkpoint selection requires known validation samples")
        correct += int((model(batch["image"].to(device)).argmax(-1) == labels).sum())
        total += labels.numel()
    if not total:
        raise ValueError("Checkpoint selection requires a nonempty known validation partition")
    return correct / total


@contextmanager
def exclusive_run(output):
    """The OS releases the lock when a process exits, including interruption."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / "writer.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            lock = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            lock = lambda: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            lock()
        except OSError as exc:
            raise PermissionError(f"Training output already has an active writer: {output}") from exc
        yield


def publish_best(latest, best):
    with Path(latest).open("rb") as source:
        atomic_write(best, lambda target: shutil.copyfileobj(source, target))


def fit(model, train, validation, cfg, device, streams, run, output, resume=None, *,
        before_epoch=None, report_epoch=False):
    output = Path(output)
    with exclusive_run(output):
        return _fit(model, train, validation, cfg, device, streams, run, output, resume,
                    before_epoch, report_epoch)


def _fit(model, train, validation, cfg, device, streams, run, output, resume,
         before_epoch, report_epoch):
    optimizer, scheduler = optimizer_and_scheduler(model, cfg)
    latest = output / "latest.pt"
    best = output / "best.pt"
    score_key = ("known_test_top1" if run.get("checkpoint_selection") == "known_test_top1"
                 else "known_validation_top1")
    if resume is None and (latest.exists() or best.exists()):
        raise FileExistsError("Output contains checkpoints. Use --resume or choose a new run directory.")
    if resume is not None and Path(resume).resolve() != latest.resolve():
        raise ValueError("Resume latest.pt in the selected output directory")

    progress = TrainingProgress(0, 0, None, [])
    if resume is not None:
        progress = restore_checkpoint(resume, model, optimizer, scheduler, streams, run)
        prior_best = max((r[score_key] for r in progress.history[:-1]),
                         default=-1.0)
        if progress.best is not None and progress.history[-1][score_key] > prior_best:
            # Recover an interrupted best publication from the committed latest epoch.
            publish_best(latest, best)
        write_report(output / "training.json", {"run": run, "measured": progress.history})
    train_loader, val_loader = loaders(train, validation, cfg, streams)
    for epoch in range(progress.epoch + 1, cfg["epochs"] + 1):
        if before_epoch is not None:
            before_epoch()
        started = time.perf_counter()
        if report_epoch and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        totals = np.zeros(3, dtype=np.float64)
        samples = 0
        correct = 0
        lr = optimizer.param_groups[0]["lr"]
        for batch in train_loader:
            size = len(batch["label"])
            values = optimize_batch(
                model, optimizer, batch, cfg, device, streams["permutation"],
                track_accuracy=report_epoch,
            )
            totals += size * np.asarray(values[:3])
            if report_epoch:
                correct += values[3]
            samples += size
            progress.step += 1
        if not samples:
            raise ValueError("Training partition is empty")
        train_seconds = time.perf_counter() - started
        top1 = validation_top1(model, val_loader, device)
        scheduler.step()
        progress.epoch = epoch
        improved = progress.best is None or top1 > progress.best
        if improved:
            progress.best = top1
        progress.history.append(dict(
            epoch=epoch, global_step=progress.step, lr=lr,
            **{score_key: top1},
            **dict(zip(("total", "ce", "oe"), (totals / samples).tolist(), strict=True)),
        ))
        if report_epoch:
            progress.history[-1].update(
                training_top1=correct / samples, train_seconds=train_seconds,
                samples_per_second=samples / train_seconds,
                elapsed_seconds=time.perf_counter() - started,
                peak_gpu_bytes=(torch.cuda.max_memory_allocated(device)
                                if device.type == "cuda" else None),
                weighted_oe=cfg["lambda_oe"] * progress.history[-1]["oe"],
            )
        checkpoint(latest, model, optimizer, scheduler, streams, device, run, progress)
        if improved:
            publish_best(latest, best)
        write_report(output / "training.json", {"run": run, "measured": progress.history})
        if report_epoch:
            print(json.dumps(progress.history[-1], allow_nan=False), flush=True)
    return progress
