"""Dataset-independent config validation and explicit execution gates."""

import json
import math
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "viper.json"


def load_config(profile, path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if profile not in config["profiles"]:
        raise ValueError(f"Unknown ViPER profile {profile!r}")
    resolved = config["common"] | config["profiles"][profile] | {"experiment_id": profile}
    validate_config(resolved)
    return resolved


def validate_config(cfg):
    supported = {
        "model": {"vit_base_patch16_224"}, "resolution": {224}, "prompt_type": {"deep"},
        "initialization": {"random", "local_pretrained"}, "condition": {"original", "foreground"},
        "score": {"released_msp", "mls", "msp", "energy"},
        "input_policy": {"letterbox", "released_cifar10"},
        "position_mode": {"released", "paper"},
        "oe_mode": {"released_uniform_ce", "paper_squared"},
        "optimizer": {"SGD"}, "scheduler": {"CosineAnnealingLR"},
        "checkpoint_policy": {"best_known_validation_top1_and_latest_epoch"},
        "threshold_policy": {"known_validation_acceptance"},
    }
    for field, choices in supported.items():
        if cfg.get(field) not in choices:
            raise ValueError(f"Unsupported {field}: {cfg.get(field)!r}")
    expected_permutation = {
        "released": "full_batch_shared_two_draws", "paper": "full_batch_shared_one_draw",
    }[cfg["position_mode"]]
    if cfg["permutation"] != expected_permutation:
        raise ValueError("Permutation policy must match position mode")
    if cfg["training_authorized_by_default"] is not False:
        raise ValueError("Training must require explicit authorization")
    if cfg["input_policy"] == "released_cifar10" and cfg["condition"] != "original":
        raise ValueError("The released CIFAR-10 augmentation requires original inputs")
    for name in ("epochs", "batch_size", "eval_batch_size", "trials", "prompt_tokens"):
        if type(cfg.get(name)) is not int or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("workers", "seed"):
        if type(cfg.get(name)) is not int or cfg[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    for name in ("lambda_oe", "lr", "eta_min", "temperature", "weight_decay", "momentum",
                 "prompt_dropout", "known_acceptance"):
        if not math.isfinite(cfg[name]) or cfg[name] < 0:
            raise ValueError(f"Invalid {name}")
    if not (0 < cfg["known_acceptance"] <= 1 and cfg["temperature"] > 0
            and cfg["lr"] > 0 and cfg["eta_min"] <= cfg["lr"] and cfg["prompt_dropout"] < 1):
        raise ValueError("Invalid optimizer, dropout, temperature or calibration settings")
    for name in ("viper_enabled", "ablation", "nesterov"):
        if type(cfg.get(name)) is not bool:
            raise ValueError(f"{name} must be boolean")
    if cfg["nesterov"] and not cfg["momentum"]:
        raise ValueError("Nesterov SGD requires positive momentum")
    if cfg["ablation"] and (cfg["viper_enabled"] or cfg["lambda_oe"]):
        raise ValueError("Ablations must disable ViPER and set lambda to zero")
    if (len(cfg["mean"]) != 3 or len(cfg["std"]) != 3
            or any(not math.isfinite(x) for x in cfg["mean"] + cfg["std"])
            or any(x <= 0 for x in cfg["std"])):
        raise ValueError("Expected three finite normalization channels and positive standard deviations")


def require_training_authorization(cfg, authorized, ablation_authorized=False):
    if not authorized:
        raise PermissionError("Training is disabled without --authorize-training")
    if cfg["ablation"] and not ablation_authorized:
        raise PermissionError("Optional ablations also require --authorize-ablation")
