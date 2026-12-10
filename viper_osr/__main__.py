"""Validate, run, resume or evaluate an explicitly configured ViPER profile."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

from .config import DEFAULT_CONFIG, load_config, require_training_authorization, validate_config


def cli_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate-config", "validate-data", "train", "evaluate"):
        cmd = commands.add_parser(name)
        cmd.add_argument("profile")
        cmd.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        if name == "validate-config":
            continue
        cmd.add_argument("--manifest", type=Path)
        cmd.add_argument("--class-split", type=Path)
        cmd.add_argument("--cohort", type=Path)
        cmd.add_argument("--bbox-root", type=Path)
        cmd.add_argument("--foreground-root", type=Path)
        if name == "validate-data":
            cmd.add_argument("--verify-images", action="store_true")
            continue
        cmd.add_argument("--trial", type=int, default=0, help="Zero-based trial index")
        cmd.add_argument("--device", default="cuda:0")
        cmd.add_argument("--output", type=Path)
        cmd.add_argument("--initialization", choices=("local_pretrained", "random"))
        if name == "train":
            cmd.add_argument("--authorize-training", action="store_true")
            cmd.add_argument("--authorize-ablation", action="store_true")
            cmd.add_argument("--weights", type=Path)
            cmd.add_argument("--sha256")
            cmd.add_argument("--resume", type=Path)
        else:
            cmd.add_argument("--checkpoint", required=True, type=Path)
            cmd.add_argument("--test-condition", choices=("original", "foreground"))
    return parser


def load_inputs(args, cfg):
    from .data import ClassSplit, exposure_summary, paired_samples, read_input

    manifest = read_input(args.manifest or cfg["manifest"], "instance manifest")
    class_split = read_input(args.class_split or cfg["class_split"], "OSR class split")
    cohort = read_input(args.cohort or cfg["cohort"], "source-group cohort")
    benchmark = cfg["input_policy"] == "released_cifar10"
    if args.bbox_root is None or not args.bbox_root.is_dir():
        raise FileNotFoundError("Provide an existing --bbox-root for the original images")
    if not benchmark and (args.foreground_root is None or not args.foreground_root.is_dir()):
        raise FileNotFoundError("Provide an existing --foreground-root for the foreground images")
    classes = ClassSplit.from_json(class_split, benchmark=benchmark)
    samples = paired_samples(manifest, cohort, classes, args.bbox_root, args.foreground_root,
                             benchmark=benchmark)
    if benchmark:
        counts = exposure_summary(samples)["class_counts"]["known_train"]
        if len(classes.classes) != 6 or len(classes.partitions["unknown_test"]) != 4:
            raise ValueError("The CIFAR-10 reference requires six known and four unknown test classes")
        if set(counts.values()) != {cfg["reference_train_examples_per_class"]}:
            raise ValueError("The reference cohort must match the released training count per class")
    provenance = {}
    for key, path in (("manifest", manifest), ("class_split", class_split), ("cohort", cohort)):
        with path.open("rb") as stream:
            provenance[key + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return classes, samples, provenance


def model_config(cfg, initialization):
    updated = dict(cfg)
    if initialization is not None:
        updated["initialization"] = initialization
    validate_config(updated)
    return updated


def train(args, cfg, classes, samples, provenance, output):
    import torch
    from .data import InputTransform, PairedDataset, exposure_summary
    from .engine import environment, fit, initialize, stream_seed
    from .model import build_model, parameter_report

    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda:0")
    run_seed = initialize(cfg["seed"], args.trial, device)
    if args.resume is None:
        pinned = cfg["pretrained_sha256"] if cfg["initialization"] == "local_pretrained" else None
        model, weights = build_model(cfg, len(classes.classes), weights=args.weights,
                                     sha256=args.sha256 or pinned)
        if weights.get("sha256") and weights["sha256"] != pinned:
            weights["artifact_status"] = "Explicit local checkpoint differing from configured candidate"
        elif weights.get("sha256"):
            weights.update(artifact_status=cfg["pretrained_status"], source=cfg["pretrained_source"],
                           revision=cfg["pretrained_revision"])
    else:
        if args.weights is not None or args.sha256 is not None:
            raise ValueError("--resume restores weights from the run checkpoint")
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        weights = state["run"]["weights"]
        del state
        model, _ = build_model(cfg | {"initialization": "random"}, len(classes.classes))
    run = {
        "config": cfg, "trial": args.trial, "class_mapping": classes.classes, "inputs": provenance,
        "weights": weights, "environment": environment(device),
        "seeds": {name: stream_seed(cfg["seed"], args.trial, name) for name in
                  ("global", "sampling", "validation", "positions")},
        "parameter_report": parameter_report(model), "exposure": exposure_summary(samples),
    }
    train_split = PairedDataset(samples, ("known_train",), cfg["condition"],
                                InputTransform(cfg, training=True))
    validation = PairedDataset(samples, ("known_validation",), cfg["condition"], InputTransform(cfg))
    progress = fit(model.to(device), train_split, validation, cfg, device, run_seed, run, output, args.resume)
    print(json.dumps({"epoch": progress.epoch, "global_step": progress.step, "output": str(output)}))


def evaluate(args, cfg, classes, samples, provenance, output):
    import torch
    from torch.utils.data import DataLoader
    from .data import InputTransform, PairedDataset
    from .engine import environment, write_report
    from .metrics import calibration_threshold, evaluate_test_rows, predict_rows
    from .model import build_model

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    run = state["run"]
    if (state["schema"] != 1 or run["config"] != cfg or run["trial"] != args.trial
            or run["class_mapping"] != classes.classes or run["inputs"] != provenance):
        raise ValueError("Evaluation checkpoint does not match the training profile, trial or cohort")
    condition = args.test_condition or cfg["condition"]
    if cfg["input_policy"] == "released_cifar10" and condition != "original":
        raise ValueError("Reference evaluation requires original benchmark images")
    model, _ = build_model(cfg | {"initialization": "random"}, len(classes.classes))
    model.load_state_dict(state["model"], strict=True)
    del state
    device = torch.device(args.device)
    model.to(device)
    load = partial(DataLoader, batch_size=cfg["eval_batch_size"], shuffle=False)
    predict = partial(predict_rows, model, device=device, score=cfg["score"],
                      temperature=cfg["temperature"])
    transform = InputTransform(cfg)
    validation = PairedDataset(samples, ("known_validation",), condition, transform)
    calibration_rows = predict(load(validation))
    threshold = calibration_threshold(calibration_rows, cfg["known_acceptance"])
    testing = PairedDataset(samples, ("known_test", "unknown_test"), condition, transform)
    test_rows = predict(load(testing))
    report = {
        "trial": args.trial, "experiment_id": cfg["experiment_id"],
        "checkpoint": str(args.checkpoint), "trained_on": cfg["condition"], "tested_on": condition,
        "class_mapping": classes.classes, "score": cfg["score"], "temperature": cfg["temperature"],
        "score_direction": "higher_is_known", "calibration_target": cfg["known_acceptance"],
        "calibration_rows": calibration_rows, "test_rows": test_rows,
        "environment": environment(device),
        "measured": evaluate_test_rows(
            test_rows, len(classes.classes), threshold, reference=cfg["input_policy"] == "released_cifar10",
        ),
    }
    with args.checkpoint.open("rb") as stream:
        tag = hashlib.file_digest(stream, "sha256").hexdigest()
    report["checkpoint_sha256"] = tag
    target = output / f"evaluation-{condition}-{tag[:12]}.json"
    write_report(target, report)
    print(target)


def main(argv=None):
    parser = cli_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.profile, args.config)
        if args.command == "train":
            require_training_authorization(cfg, args.authorize_training, args.authorize_ablation)
        if args.command == "validate-config":
            print(json.dumps(cfg, indent=2))
            return
        if args.command in {"train", "evaluate"}:
            if not 0 <= args.trial < cfg["trials"]:
                raise ValueError(f"Trial must be between 0 and {cfg['trials'] - 1}")
            cfg = model_config(cfg, args.initialization)
        classes, samples, provenance = load_inputs(args, cfg)
        if args.command == "validate-data":
            from .data import exposure_summary, verify_paired_images
            report = exposure_summary(samples) | {"inputs": provenance}
            if args.verify_images:
                report["images_verified"] = verify_paired_images(samples)
            print(json.dumps(report, indent=2))
            return
        output = (args.output or Path(cfg["output"])) / f"trial-{args.trial:02d}"
        if args.command == "train":
            train(args, cfg, classes, samples, provenance, output)
        else:
            evaluate(args, cfg, classes, samples, provenance, output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"ViPER: {exc}\n")


if __name__ == "__main__":
    main()
