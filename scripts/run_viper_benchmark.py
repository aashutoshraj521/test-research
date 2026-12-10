"""Run one matched Table 1 trial under the available released-code settings."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import torch
import numpy as np
import psutil
import yaml
from scipy.stats import rankdata
from torch.utils.data import DataLoader

from scripts.viper_benchmark_data import (
    BENCHMARKS, class_split, literal_setting, manifest, prepare, trial_datasets,
)
from scripts.viper_equivalence import UPSTREAM, reference_source
from viper_osr.engine import environment, exclusive_run, fit, initialize, write_report
from viper_osr.metrics import classification_from_rankings, cumulative_ties, knownness, unknown_detection
from viper_osr.model import build_model


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configuration(release, method):
    optimizer = release["OPTIMIZER"]["params"]
    settings = release["TRAINING"]
    return {
        "model": "vit_base_patch16_224", "resolution": 224, "initialization": "local_pretrained",
        "prompt_tokens": 10, "prompt_dropout": 0.0, "position_mode": "released",
        "viper_enabled": method == "viper", "oe_mode": "released_uniform_ce",
        "lambda_oe": settings["alpha"] if method == "viper" else 0.0,
        "epochs": settings["epochs"], "batch_size": settings["batch_size"],
        "eval_batch_size": settings["test_batch_size"], "workers": 0,
        "eta_min": 0, "nesterov": False, "temperature": settings["temperature"],
        **optimizer,
    }


def require_foreground_idle():
    for process in psutil.process_iter(("name", "cmdline")):
        name = (process.info["name"] or "").lower()
        command = process.info["cmdline"] or ()
        if name.startswith("python") and any(
            arg.replace("\\", "/").endswith("src/build.py") for arg in command[1:]
        ):
            raise InterruptedError("ImageNet dataset build detected before the next GPU epoch")


@torch.inference_mode()
def evaluate(model, datasets, cfg, device, classes):
    model.eval()
    rows = []
    k = len(classes)
    for dataset in datasets:
        loader = DataLoader(dataset, batch_size=cfg["eval_batch_size"], shuffle=False)
        for batch in loader:
            values = model(batch["image"].to(device)).float()
            rank = values.argsort(dim=-1, descending=True, stable=True).tolist()
            scores = knownness(values, temperature=cfg["temperature"]).tolist()
            for sample, true, original, score, ranking, logits in zip(
                batch["sample_id"], batch["label"].tolist(), batch["class_id"].tolist(), scores, rank,
                values.tolist(), strict=True,
            ):
                rows.append({"id": sample, "label": true, "class_id": original, "score": score,
                             "prediction": ranking[0], "ranking": ranking, "logits": logits})
    known_rows = [row for row in rows if row["label"] >= 0]
    labels = [row["label"] for row in rows]
    scores = [row["score"] for row in rows]
    # This threshold-dependent F1 is the released descriptive statistic.
    # Deployment calibration needs a separate known validation partition.
    positive = np.asarray(labels) >= 0
    tp = cumulative_ties(np.asarray(scores), positive)
    fp = cumulative_ties(np.asarray(scores), ~positive)
    corners = np.r_[0, 1, np.flatnonzero(np.diff(fp[1:], n=2) | np.diff(tp[1:], n=2)) + 2,
                    len(fp) - 1]
    roc_threshold_index = corners[np.abs(tp[corners] / positive.sum() - .95).argmin()]
    ordered_scores = sorted(set(scores), reverse=True)
    threshold = (np.nextafter(ordered_scores[0], np.inf) if roc_threshold_index == 0
                 else np.nextafter(ordered_scores[roc_threshold_index - 1], np.inf))
    osr = unknown_detection(scores, labels, [row["prediction"] for row in rows], k,
                            threshold=threshold, reference=True)
    osr["released_test_swept_macro_f1"] = osr.pop("open_macro_f1")
    osr["released_test_swept_threshold"] = osr.pop("calibrated_threshold")
    osr["balanced_detection_accuracy_at_released_test_threshold"] = osr.pop(
        "balanced_detection_accuracy_calibrated")
    known, unknown = positive.sum(), (~positive).sum()
    rank_auc = (rankdata(scores)[positive].sum() - known * (known + 1) / 2) / (known * unknown)
    if abs(osr["auroc"] - rank_auc) > 1e-12:
        raise AssertionError("ROC integration and rank-based AUROC differ")
    return {
        "known_classification": classification_from_rankings(
            [row["ranking"] for row in known_rows], [row["label"] for row in known_rows], k),
        "unknown_detection": osr,
        "rows": rows,
    }


def run(args):
    release = yaml.safe_load(reference_source(args.upstream, "default_configs.yaml"))
    splits = literal_setting(args.upstream, "split.py", "splits_AUROC")
    stats = literal_setting(args.upstream, "stats.py", "dataset_stats")
    cfg = configuration(release, args.method)
    known, unknown = class_split(splits, args.benchmark, args.trial)
    required = {"tiny-imagenet-200.zip"} if args.benchmark == "tinyimagenet" else {"cifar-10-python.tar.gz"}
    if args.benchmark.startswith("cifarplus"):
        required.add("cifar-100-python.tar.gz")
    data, sources = prepare(args.archives, required=required)
    datasets = trial_datasets(data, splits, stats, release["DATASET"]["num_samples_per_class"],
                              args.benchmark, args.trial)
    cohort = {key: manifest(dataset) for key, dataset in
              zip(("train", "known_test", "unknown_test"), datasets, strict=True)}
    existing = args.inventory / args.benchmark / f"trial-{args.trial:02}.json"
    if json.loads(existing.read_text(encoding="utf-8"))["samples"] != cohort:
        raise ValueError("Selected cohort differs from the independently verified archive inventory")

    require_foreground_idle()
    device = torch.device("cuda")
    streams = initialize(release["SEED"], args.trial, device)
    model, weights = build_model(cfg, len(known), weights=args.weights, sha256=args.sha256)
    model.to(device)
    output = args.output / args.benchmark / f"trial-{args.trial:02}" / args.method
    latest = output / "latest.pt"
    state_path = output / "status.json"
    report_path = output / "evaluation.json"
    run_metadata = {
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "upstream": UPSTREAM, "benchmark": args.benchmark, "trial": args.trial,
        "method": args.method, "known": known, "unknown": unknown, "seed_master": release["SEED"],
        "config": cfg, "config_sha256": digest_json(cfg), "cohort_sha256": digest_json(cohort),
        "archive_sha256": {key: source["sha256"] for key, source in sources.items()},
        "weights": {**weights, "source": args.weight_source}, "runtime": environment(device),
        "checkpoint_selection": "known_test_top1",
    }
    if report_path.exists():
        prior = json.loads(report_path.read_text(encoding="utf-8"))
        if prior["run"] != run_metadata or prior["checkpoint_sha256"] != digest_file(output / "best.pt"):
            raise ValueError("Completed report or checkpoint provenance differs")
        write_report(state_path, {"run": run_metadata, "status": "verified"})
        print(f"Verified completed trial at {output}")
        return

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    write_report(state_path, {"run": run_metadata, "status": "running"})
    try:
        progress = fit(model, *datasets[:2], cfg, device, streams, run_metadata, output,
                       resume=latest if latest.exists() else None,
                       before_epoch=require_foreground_idle, report_epoch=True)
        training_seconds = time.perf_counter() - started
        peak = max(row["peak_gpu_bytes"] for row in progress.history)
        best = output / "best.pt"
        checkpoint = torch.load(best, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"], strict=True)
        evidence = evaluate(model, datasets[1:], cfg, device, known)
        write_report(report_path, {
            "run": run_metadata, "checkpoint_sha256": digest_file(best),
            "best_epoch": checkpoint["epoch"], "epochs_completed": progress.epoch,
            "this_session_training_seconds": training_seconds,
            "peak_epoch_gpu_allocated_bytes": peak,
            "training_seconds_across_epochs": sum(row["train_seconds"] for row in progress.history),
            **evidence,
        })
        write_report(state_path, {"run": run_metadata, "status": "verified"})
    except (KeyboardInterrupt, InterruptedError) as error:
        write_report(state_path, {"run": run_metadata, "status": "interrupted", "reason": str(error)})
        raise
    except Exception as error:
        write_report(state_path, {"run": run_metadata, "status": "failed", "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archives", "upstream", "inventory", "output", "weights"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--weight-source", required=True, help="Provenance of the authorized artifact")
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--trial", type=int, choices=range(5), required=True)
    parser.add_argument("--method", choices=("vpt", "viper"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with exclusive_run(args.output):
        run(args)


if __name__ == "__main__":
    main()
