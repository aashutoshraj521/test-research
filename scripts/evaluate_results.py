"""Compute per-image, per-class, overall, difficult-case, and paired bootstrap metrics across all evaluated models."""

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_metrics import compute_image_metrics, decode_imagenets_mask, paired_bootstrap_ci


DIFFICULT_COLUMNS = [
    ("diff_small", "Small foreground objects (<5% area)"),
    ("diff_large", "Large foreground objects (>40% area)"),
    ("diff_multi_target", "Multiple target-class instances (>=2 boxes)"),
    ("diff_multi_category", "Multiple objects belonging to different categories"),
    ("diff_similar_color", "Similar foreground and background colors"),
    ("diff_camouflaged", "Camouflaged objects (similar color + weak boundary)"),
    ("diff_cluttered_bg", "Complex or cluttered backgrounds"),
    ("diff_thin_structure", "Thin object structures"),
    ("diff_fur_feather_fine", "Fur, hair, feathers, and fine boundaries"),
    ("diff_partially_occluded", "Partially occluded objects"),
    ("diff_touch_boundary", "Objects touching image boundaries"),
]


MODEL_DISPLAY_NAMES = {
    "grabcut": "GrabCut",
    "sam_vit_h": "SAM ViT-H",
    "hq_sam": "HQ-SAM",
    "sam2_large": "SAM 2 Large",
    "sam2_1_large": "SAM 2.1 Large",
    "hq_sam2": "HQ-SAM 2",
    "efficientvit_sam_xl1": "EfficientViT-SAM-XL1",
    "sam3_pvs": "SAM 3 (PVS)",
    "sam3_pcs": "SAM 3 (PCS)",
    "sam3_1": "SAM 3.1 (PCS)",
    "sam3_1_pvs": "SAM 3.1 (PVS)",
}


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = values[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return float(values.mean()), lo, hi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("EVALUATION_MANIFEST.csv"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model tags to evaluate")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(args.manifest)
    pred_dir = args.output_root / "predictions"
    analysis_dir = args.output_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    # Discover completed models in canonical order + any extras
    canonical_order = list(MODEL_DISPLAY_NAMES.keys())
    found_metas = sorted(pred_dir.glob("*_meta.json"))
    found_tags = [p.name.replace("_meta.json", "") for p in found_metas]
    if args.models:
        model_tags = [t for t in args.models if t in found_tags]
    else:
        ordered = [t for t in canonical_order if t in found_tags]
        extras = [t for t in found_tags if t not in canonical_order]
        model_tags = ordered + extras

    if not model_tags:
        raise RuntimeError(f"No model run outputs found in {pred_dir}")

    print(f"Evaluating {len(model_tags)} models on {len(manifest_df)} images: {model_tags}", flush=True)

    # Pre-decode GT semantic masks once for fast, consistent evaluation
    gt_cache: Dict[str, np.ndarray] = {}
    for _, row in manifest_df.iterrows():
        img_id = str(row["image_id"])
        gt_bgr = cv2.imread(str(row["mask_path"]), cv2.IMREAD_COLOR)
        if gt_bgr is None:
            raise RuntimeError(f"Failed reading GT mask {row['mask_path']}")
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)
        gt_cache[img_id] = decode_imagenets_mask(gt_rgb)

    all_image_rows = []
    meta_by_tag: Dict[str, dict] = {}

    for tag in model_tags:
        meta = json.loads((pred_dir / f"{tag}_meta.json").read_text(encoding="utf-8"))
        meta_by_tag[tag] = meta
        run_df = pd.read_csv(pred_dir / f"{tag}_run.csv")
        run_by_id = {str(r["image_id"]): r for _, r in run_df.iterrows()}
        display_name = MODEL_DISPLAY_NAMES.get(tag, tag)

        for _, mrow in manifest_df.iterrows():
            img_id = str(mrow["image_id"])
            gt_ids = gt_cache[img_id]
            cid = int(mrow["class_id"])
            h, w = gt_ids.shape

            rrow = run_by_id.get(img_id)
            if rrow is None:
                pred_mask = np.zeros((h, w), dtype=bool)
                had_error = True
                err_msg = "missing_prediction_row"
                inf_ms = float("nan")
                vram_mb = float("nan")
                n_sel = 0
            else:
                mask_file = Path(str(rrow["mask_saved_path"]))
                pred_raw = cv2.imread(str(mask_file), cv2.IMREAD_UNCHANGED)
                if pred_raw is None:
                    pred_mask = np.zeros((h, w), dtype=bool)
                    had_error = True
                    err_msg = f"missing_mask_png: {mask_file}"
                else:
                    assert pred_raw.shape == (h, w), f"Shape mismatch {pred_raw.shape} vs {(h, w)}"
                    uniq = set(np.unique(pred_raw).tolist())
                    assert uniq.issubset({0, 1}), f"Non-binary mask values {uniq} in {mask_file}"
                    pred_mask = pred_raw > 0
                    had_error = bool(int(rrow["had_error"]))
                    err_msg = "" if pd.isna(rrow["error_msg"]) else str(rrow["error_msg"])
                inf_ms = float(rrow["inference_time_ms"])
                vram_mb = float(rrow["peak_vram_mb_cum"])
                n_sel = int(rrow["num_selected_masks"])

            metrics = compute_image_metrics(
                pred_mask=pred_mask,
                gt_raw_id_mask=gt_ids,
                target_cid=cid,
                ignore_id=1000,
                boundary_dilation_ratio=0.02,
                boundary_f1_tau_ratio=0.008,
                failure_iou_threshold=0.50,
                had_error=had_error,
            )

            rec = {
                "model_tag": tag,
                "model": display_name,
                "image_id": img_id,
                "wnid": mrow["wnid"],
                "class_id": cid,
                "class_name": mrow["class_name"],
                "width": int(mrow["width"]),
                "height": int(mrow["height"]),
                "num_target_boxes": int(mrow["num_target_boxes"]),
                "fg_ratio": float(mrow["fg_ratio"]),
                "inference_time_ms": inf_ms,
                "peak_vram_mb": vram_mb,
                "num_selected_masks": n_sel,
                "had_error": int(had_error),
                "error_msg": err_msg,
            }
            for col, _ in DIFFICULT_COLUMNS:
                rec[col] = int(mrow[col])
            rec.update(metrics)
            all_image_rows.append(rec)

        print(f"  Scored {tag} ({len(manifest_df)} images)", flush=True)

    per_img_df = pd.DataFrame(all_image_rows)
    per_img_df.to_csv(args.results_dir / "PER_IMAGE_RESULTS.csv", index=False)

    # Per-class aggregation
    class_rows = []
    for (tag, model_name, wnid, cid, cname), grp in per_img_df.groupby(
        ["model_tag", "model", "wnid", "class_id", "class_name"], sort=True
    ):
        class_rows.append(
            {
                "model_tag": tag,
                "model": model_name,
                "wnid": wnid,
                "class_id": int(cid),
                "class_name": cname,
                "n_images": len(grp),
                "miou_mean": float(grp["iou"].mean()),
                "miou_std": float(grp["iou"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "dice_mean": float(grp["dice"].mean()),
                "boundary_iou_mean": float(grp["boundary_iou"].mean()),
                "boundary_f1_mean": float(grp["boundary_f1"].mean()),
                "precision_mean": float(grp["precision"].mean()),
                "recall_mean": float(grp["recall"].mean()),
                "fg_loss_mean": float(grp["fg_loss"].mean()),
                "bg_leakage_mean": float(grp["bg_leakage"].mean()),
                "failure_rate": float(grp["failure"].mean()),
                "mean_time_ms": float(grp["inference_time_ms"].mean()),
            }
        )
    per_class_df = pd.DataFrame(class_rows)
    per_class_df.to_csv(args.results_dir / "PER_CLASS_RESULTS.csv", index=False)

    # Model-level aggregation
    comp_rows = []
    for tag in model_tags:
        grp = per_img_df[per_img_df["model_tag"] == tag]
        meta = meta_by_tag[tag]
        miou_m, miou_lo, miou_hi = bootstrap_mean_ci(grp["iou"].to_numpy(), args.n_boot, args.seed)
        cgrp = per_class_df[per_class_df["model_tag"] == tag]

        tot_tp = float(grp["tp_pixels"].sum())
        tot_fp = float(grp["fp_pixels"].sum())
        tot_fn = float(grp["fn_pixels"].sum())
        micro_iou = tot_tp / max(1.0, tot_tp + tot_fp + tot_fn)

        comp_rows.append(
            {
                "model_tag": tag,
                "model": MODEL_DISPLAY_NAMES.get(tag, tag),
                "n_images": len(grp),
                "n_classes": int(grp["wnid"].nunique()),
                "miou_mean": miou_m,
                "miou_std": float(grp["iou"].std(ddof=1)),
                "miou_ci95_low": miou_lo,
                "miou_ci95_high": miou_hi,
                "class_balanced_miou": float(cgrp["miou_mean"].mean()),
                "class_miou_std": float(cgrp["miou_mean"].std(ddof=1)),
                "micro_iou": micro_iou,
                "dice_mean": float(grp["dice"].mean()),
                "dice_std": float(grp["dice"].std(ddof=1)),
                "boundary_iou_mean": float(grp["boundary_iou"].mean()),
                "boundary_iou_std": float(grp["boundary_iou"].std(ddof=1)),
                "boundary_f1_mean": float(grp["boundary_f1"].mean()),
                "boundary_f1_std": float(grp["boundary_f1"].std(ddof=1)),
                "precision_mean": float(grp["precision"].mean()),
                "precision_std": float(grp["precision"].std(ddof=1)),
                "recall_mean": float(grp["recall"].mean()),
                "recall_std": float(grp["recall"].std(ddof=1)),
                "fg_loss_mean": float(grp["fg_loss"].mean()),
                "fg_loss_std": float(grp["fg_loss"].std(ddof=1)),
                "bg_leakage_mean": float(grp["bg_leakage"].mean()),
                "bg_leakage_std": float(grp["bg_leakage"].std(ddof=1)),
                "bg_fdr_mean": float(grp["bg_fdr"].mean()),
                "failure_rate": float(grp["failure"].mean()),
                "empty_or_error_rate": float(grp["empty_or_error"].mean()),
                "error_count": int(grp["had_error"].sum()),
                "mean_time_ms": float(grp["inference_time_ms"].mean()),
                "median_time_ms": float(grp["inference_time_ms"].median()),
                "p95_time_ms": float(grp["inference_time_ms"].quantile(0.95)),
                "peak_vram_mb": float(meta.get("peak_vram_mb", grp["peak_vram_mb"].max())),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(args.results_dir / "MODEL_COMPARISON.csv", index=False)

    # Difficult-case breakdown
    diff_rows = []
    for col, desc in DIFFICULT_COLUMNS:
        for tag in model_tags:
            sub = per_img_df[(per_img_df["model_tag"] == tag) & (per_img_df[col] == 1)]
            diff_rows.append(
                {
                    "condition_key": col,
                    "condition_label": desc,
                    "model_tag": tag,
                    "model": MODEL_DISPLAY_NAMES.get(tag, tag),
                    "n_images": len(sub),
                    "miou_mean": float(sub["iou"].mean()) if len(sub) else float("nan"),
                    "miou_std": float(sub["iou"].std(ddof=1)) if len(sub) > 1 else float("nan"),
                    "dice_mean": float(sub["dice"].mean()) if len(sub) else float("nan"),
                    "boundary_iou_mean": float(sub["boundary_iou"].mean()) if len(sub) else float("nan"),
                    "boundary_f1_mean": float(sub["boundary_f1"].mean()) if len(sub) else float("nan"),
                    "precision_mean": float(sub["precision"].mean()) if len(sub) else float("nan"),
                    "recall_mean": float(sub["recall"].mean()) if len(sub) else float("nan"),
                    "fg_loss_mean": float(sub["fg_loss"].mean()) if len(sub) else float("nan"),
                    "bg_leakage_mean": float(sub["bg_leakage"].mean()) if len(sub) else float("nan"),
                    "failure_rate": float(sub["failure"].mean()) if len(sub) else float("nan"),
                }
            )
    pd.DataFrame(diff_rows).to_csv(analysis_dir / "DIFFICULT_CASE_COMPARISON.csv", index=False)

    # Paired bootstrap CIs for model differences aligned by manifest image_id order
    boot_rows = []
    pivots = {
        metric: per_img_df.pivot(index="image_id", columns="model_tag", values=metric).loc[
            manifest_df["image_id"].astype(str).tolist()
        ]
        for metric in ["iou", "dice", "boundary_iou", "boundary_f1", "fg_loss", "bg_leakage"]
    }
    for i, tag_a in enumerate(model_tags):
        for tag_b in model_tags[i + 1 :]:
            for metric, piv in pivots.items():
                a_vals = piv[tag_a].to_numpy(dtype=np.float64)
                b_vals = piv[tag_b].to_numpy(dtype=np.float64)
                mean_diff, ci_lo, ci_hi, p_val = paired_bootstrap_ci(
                    a_vals, b_vals, n_boot=args.n_boot, seed=args.seed
                )
                boot_rows.append(
                    {
                        "model_a": MODEL_DISPLAY_NAMES.get(tag_a, tag_a),
                        "model_b": MODEL_DISPLAY_NAMES.get(tag_b, tag_b),
                        "tag_a": tag_a,
                        "tag_b": tag_b,
                        "metric": metric,
                        "mean_diff_a_minus_b": mean_diff,
                        "ci95_low": ci_lo,
                        "ci95_high": ci_hi,
                        "p_value_two_sided": p_val,
                        "stat_significant_005": int(ci_lo > 0.0 or ci_hi < 0.0),
                    }
                )
    pd.DataFrame(boot_rows).to_csv(analysis_dir / "PAIRED_BOOTSTRAP_CIS.csv", index=False)

    print("Evaluation outputs written cleanly:")
    print(" - MODEL_COMPARISON.csv")
    print(" - PER_IMAGE_RESULTS.csv")
    print(" - PER_CLASS_RESULTS.csv")
    print(f" - {analysis_dir / 'DIFFICULT_CASE_COMPARISON.csv'}")
    print(f" - {analysis_dir / 'PAIRED_BOOTSTRAP_CIS.csv'}")


if __name__ == "__main__":
    main()
